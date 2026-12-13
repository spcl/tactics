# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""ICON velocity_tendencies optimization recipe: config propagation, parallelization and fusion, loop cleanup,
hoisting and local memory reduction, tiling, index-set compression, layout permutation, and GPU/CPU offload."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

import dace
import sympy
from dace import SDFG, dtypes
from dace.sdfg import nodes
from dace.sdfg.propagation import propagate_memlets_sdfg
from dace.transformation.dataflow import MapCollapse, MapTiling
from dace.transformation.interstate import LoopToMap
from dace.transformation.interstate.sdfg_nesting import InlineSDFG
from dace.transformation.pass_pipeline import Pipeline
from dace.transformation.passes.canonicalize.finalize import finalize_for_target, offload_to_gpu
from dace.transformation.passes.config_propagation import specialize_variant
from dace.transformation.passes.full_map_fusion import FullMapFusion
from dace.transformation.passes.lift_trivial_if import LiftTrivialIf
from dace.transformation.passes.loop_invariant_code_motion import LoopInvariantCodeMotion
from dace.transformation.passes.loop_local_memory_reduction import LoopLocalMemoryReduction
from dace.transformation.passes.loop_to_reduce import LoopToReduce
from dace.transformation.passes.offset_loop_and_maps import OffsetLoopsAndMaps
from dace.transformation.passes.scalar_fission import ScalarFission
from dace.transformation.passes.simplification.continue_to_condition import ContinueToCondition

from tactics.ir.introspect import tree_rows
from tactics.session import Session
from tactics.stages.compress_indices import (
    IndexConstraint,
    compress_index_arrays,
    fold_index_accesses,
    index_candidates,
)
from tactics.stages.moves import COMPRESS_INDICES, PROPAGATE_CONFIG, config_names

__all__ = [
    "ICON_VT_BLK_MULTI",
    "ICON_VT_BLK_SINGLE",
    "ICON_VT_FIXED_CONFIG",
    "ICON_VT_IDX_ARRAYS",
    "IconVtConfig",
    "RecipeReport",
    "RecipeStep",
    "apply_icon_vt_recipe",
    "optimize_icon_vt_sdfg",
]

#: Always-fixed ICON velocity_tendencies namelist flags.
ICON_VT_FIXED_CONFIG: dict[str, int] = {"lextra_diffu": 1, "ldeepatmo": 0}

#: ICON velocity_tendencies neighbor-index arrays narrowed to uint16 under ``nproma * nblks_* < 65536``.
ICON_VT_IDX_ARRAYS: tuple[str, ...] = (
    "__CG_p_patch__CG_cells__m_edge_idx",
    "__CG_p_patch__CG_cells__m_neighbor_idx",
    "__CG_p_patch__CG_edges__m_cell_idx",
    "__CG_p_patch__CG_edges__m_quad_idx",
    "__CG_p_patch__CG_edges__m_vertex_idx",
    "__CG_p_patch__CG_verts__m_cell_idx",
    "__CG_p_patch__CG_verts__m_edge_idx",
)

#: ICON velocity_tendencies single-block index arrays folded to literal ``1`` under single-block precondition.
ICON_VT_BLK_SINGLE: tuple[str, ...] = (
    "__CG_p_patch__CG_cells__m_neighbor_blk",
    "__CG_p_patch__CG_edges__m_cell_blk",
    "__CG_p_patch__CG_edges__m_vertex_blk",
    "__CG_p_patch__CG_verts__m_cell_blk",
)

#: ICON velocity_tendencies multi-block index arrays narrowed to uint8 under ``nblks_* < 256``.
ICON_VT_BLK_MULTI: tuple[str, ...] = (
    "__CG_p_patch__CG_cells__m_edge_blk",
    "__CG_p_patch__CG_edges__m_quad_blk",
    "__CG_p_patch__CG_verts__m_edge_blk",
)

#: Default symbolic constraints matching ICON velocity_tendencies Stage 5.
ICON_VT_SINGLE_BLOCK_GUARD = "__CG_p_patch__m_nblks_c == 1 && __CG_p_patch__m_nblks_v == 1"
ICON_VT_IDX_UINT16_GUARD = (
    "__CG_global_data__m_nproma * __CG_p_patch__m_nblks_c < 65536 && "
    "__CG_global_data__m_nproma * __CG_p_patch__m_nblks_e < 65536 && "
    "__CG_global_data__m_nproma * __CG_p_patch__m_nblks_v < 65536"
)
ICON_VT_BLK_UINT8_GUARD = (
    "__CG_p_patch__m_nblks_c < 256 && __CG_p_patch__m_nblks_e < 256 && __CG_p_patch__m_nblks_v < 256"
)


@dataclass(frozen=True)
class IconVtConfig:
    """Parameters governing the ICON velocity_tendencies optimization recipe."""

    target: Literal["cpu", "gpu"] = "gpu"
    config_values: Mapping[str, int | float] = field(default_factory=lambda: dict(ICON_VT_FIXED_CONFIG))
    tile_sizes: tuple[int, ...] = (64,)
    gpu_block: tuple[int, ...] = ()
    offset_fortran_loops: bool = False
    compress_indices: bool = True
    fold_single_block: bool = True
    index_arrays_uint16: tuple[str, ...] = ICON_VT_IDX_ARRAYS
    block_arrays_single: tuple[str, ...] = ICON_VT_BLK_SINGLE
    block_arrays_uint8: tuple[str, ...] = ICON_VT_BLK_MULTI
    single_block_guard: str | None = ICON_VT_SINGLE_BLOCK_GUARD
    idx_uint16_guard: str | None = ICON_VT_IDX_UINT16_GUARD
    blk_uint8_guard: str | None = ICON_VT_BLK_UINT8_GUARD
    layout_permutations: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    persistent_transients: bool = True


@dataclass(frozen=True)
class RecipeStep:
    """Outcome of one stage in :class:`RecipeReport`."""

    name: str
    status: Literal["applied", "skipped"]
    detail: str


@dataclass(frozen=True)
class RecipeReport:
    """Ordered record of every stage executed by the ICON VT recipe."""

    steps: tuple[RecipeStep, ...]

    def applied(self) -> list[str]:
        """Names of the stages that modified the program."""
        return [step.name for step in self.steps if step.status == "applied"]


def matching_arrays(sdfg: SDFG, names: tuple[str, ...]) -> list[str]:
    """Names from ``names`` (including ``gpu_<name>`` clones after offload) present in ``sdfg.arrays``."""
    found: list[str] = []
    for name in names:
        if name in sdfg.arrays:
            found.append(name)
        elif f"gpu_{name}" in sdfg.arrays:
            found.append(f"gpu_{name}")
    return found


def guard_symbols_present(sdfg: SDFG, guard: str | None) -> list[IndexConstraint]:
    """Return ``[IndexConstraint(guard)]`` when every symbol in ``guard`` is declared on ``sdfg``, else empty."""
    if not guard or not guard.strip():
        return []
    known = set(sdfg.symbols) | set(sdfg.arrays) | {str(s) for s in sdfg.free_symbols}
    constraint = IndexConstraint(guard.strip())
    parsed = dace.symbolic.pystr_to_symbolic(constraint.python_expr())
    needed = {str(s) for s in parsed.free_symbols} if isinstance(parsed, sympy.Basic) else set()
    return [constraint] if needed <= known else []


def promote_transients_persistent(sdfg: SDFG) -> int:
    """Promote every non-register SDFG-lifetime transient in ``sdfg`` (root and nested) to ``Persistent``."""
    count = 0
    for graph in sdfg.all_sdfgs_recursive():
        for desc in graph.arrays.values():
            if (
                desc.transient
                and desc.lifetime == dtypes.AllocationLifetime.SDFG
                and desc.storage != dtypes.StorageType.Register
            ):
                desc.lifetime = dtypes.AllocationLifetime.Persistent
                count += 1
    return count


def apply_layout_permutations(sdfg: SDFG, permutations: Mapping[str, tuple[str, ...]]) -> int:
    """Apply ``permutations`` (array -> digit order) via ``relayout`` and return the count applied."""
    present = {name: order for name, order in permutations.items() if name in sdfg.arrays}
    if not present:
        return 0
    from relayout.ops import Permute, Requests
    from relayout.passes.sdfg.apply_requests import apply_requests
    from relayout.passes.sdfg.canonicalize_schedule import canonicalize_schedule

    requests = Requests(operations=tuple(Permute(name, order) for name, order in present.items()))
    apply_requests(sdfg, requests, convert=False)
    canonicalize_schedule(sdfg, set(present))
    return len(present)


def apply_cpu_tiling(sdfg: SDFG, tile_sizes: tuple[int, ...]) -> int:
    """Tile outermost eligible ``MapEntry`` nodes of ``sdfg`` along their last dimensions by ``tile_sizes``."""
    if not tile_sizes:
        return 0
    tiled = 0
    for state in sdfg.states():
        entries = [
            node
            for node in state.nodes()
            if isinstance(node, nodes.MapEntry)
            and state.entry_node(node) is None
            and len(node.map.params) >= len(tile_sizes)
        ]
        for entry in entries:
            pad = (1,) * (len(entry.map.params) - len(tile_sizes))
            sizes = list(pad + tile_sizes)
            try:
                MapTiling.apply_to(state.sdfg, map_entry=entry, options={"tile_sizes": sizes, "divides_evenly": False})
                tiled += 1
            except ValueError:
                continue
    return tiled


def run_stage0_config_prop(sdfg: SDFG, config: IconVtConfig) -> RecipeStep:
    """Stage 0: specialize known configuration scalars and prune dead branches."""
    present = {name: val for name, val in config.config_values.items() if name in config_names(sdfg)}
    if not present:
        return RecipeStep("config-prop", "skipped", "no configured symbols present in SDFG")
    specialize_variant(
        sdfg, {k: int(v) if isinstance(v, bool) or float(v).is_integer() else v for k, v in present.items()}
    )
    sdfg.validate()
    return RecipeStep("config-prop", "applied", f"specialized {sorted(present)}")


def run_stage1_parallelize_fuse(sdfg: SDFG) -> RecipeStep:
    """Stage 1: lift reductions, fission scalars, map loops, inline nested SDFGs, collapse and fuse maps."""
    lifted = LoopToReduce(permissive=True).apply_pass(sdfg, {}) or 0
    ContinueToCondition().apply_pass(sdfg, {})
    Pipeline([ScalarFission()]).apply_pass(sdfg, {})
    sdfg.simplify(skip=["ArrayElimination"])
    propagate_memlets_sdfg(sdfg)
    mapped = sdfg.apply_transformations_repeated(LoopToMap, permissive=True)
    sdfg.simplify(skip=["ArrayElimination"])
    inlined = sdfg.apply_transformations_repeated(InlineSDFG)
    sdfg.simplify(skip=["ArrayElimination"])
    collapsed = sdfg.apply_transformations_repeated(MapCollapse)
    fused = FullMapFusion().apply_pass(sdfg, {}) or 0
    sdfg.simplify(skip=["ArrayElimination"])
    sdfg.validate()
    return RecipeStep(
        "parallelize-and-fuse",
        "applied",
        f"reduces={lifted}, mapped={mapped}, inlined={inlined}, collapsed={collapsed}, fused={fused}",
    )


def run_stage2_cleanup(sdfg: SDFG, offset_fortran: bool) -> RecipeStep:
    """Stage 2: lift trivial conditionals, optionally normalize 1-based loops, simplify."""
    lifted = LiftTrivialIf().apply_pass(sdfg, {}) or 0
    if offset_fortran:
        OffsetLoopsAndMaps(offset_expr="-1", begin_expr=None, convert_leq_to_lt=True, normalize_loops=True).apply_pass(
            sdfg, {}
        )
        OffsetLoopsAndMaps(offset_expr="1", begin_expr="-1", convert_leq_to_lt=False, normalize_loops=False).apply_pass(
            sdfg, {}
        )
    sdfg.simplify(skip=["ArrayElimination"])
    sdfg.validate()
    return RecipeStep("cleanup-and-offset", "applied", f"trivial_ifs={lifted}, offset_fortran={offset_fortran}")


def run_stage3_hoist_and_reduce(sdfg: SDFG) -> RecipeStep:
    """Stage 3: hoist loop-invariant code and shrink sliding-window temporaries."""
    hoisted = LoopInvariantCodeMotion().apply_pass(sdfg, {}) or 0
    shrunk = LoopLocalMemoryReduction().apply_pass(sdfg, {}) or {}
    sdfg.validate()
    return RecipeStep("hoist-and-reduce-memory", "applied", f"hoisted={hoisted}, llmr={len(shrunk)}")


def run_stage5_compress_indices(sdfg: SDFG, config: IconVtConfig) -> RecipeStep:
    """Stage 5: fold single-valued block arrays and demote neighbor/block index arrays to uint16/uint8."""
    if not config.compress_indices:
        return RecipeStep("compress-indices", "skipped", "disabled in config")
    details: list[str] = []
    if config.fold_single_block:
        single_blk = matching_arrays(sdfg, config.block_arrays_single)
        single_guard = guard_symbols_present(sdfg, config.single_block_guard)
        if single_blk and single_guard:
            folded = fold_index_accesses(sdfg, single_blk, "1", constraints=single_guard)
            if folded:
                details.append(f"folded {folded} single-block array(s)")
    idx_targets = matching_arrays(sdfg, config.index_arrays_uint16)
    blk_targets = matching_arrays(sdfg, config.block_arrays_uint8)
    if not idx_targets and not blk_targets:
        idx_targets = index_candidates(sdfg)
    if idx_targets:
        idx_constraints = guard_symbols_present(sdfg, config.idx_uint16_guard)
        count = compress_index_arrays(
            sdfg, idx_targets, dtypes.uint16, constraints=idx_constraints, name_suffix="uint16"
        )
        if count:
            details.append(f"uint16({count})")
    if blk_targets:
        blk_constraints = guard_symbols_present(sdfg, config.blk_uint8_guard)
        count = compress_index_arrays(sdfg, blk_targets, dtypes.uint8, constraints=blk_constraints, name_suffix="uint8")
        if count:
            details.append(f"uint8({count})")
    if not details:
        return RecipeStep("compress-indices", "skipped", "no candidate integer index arrays found")
    sdfg.validate()
    return RecipeStep("compress-indices", "applied", ", ".join(details))


def optimize_icon_vt_sdfg(sdfg: SDFG, config: IconVtConfig | None = None) -> tuple[SDFG, RecipeReport]:
    """Run the full ICON velocity_tendencies pipeline on a copy of ``sdfg`` and return ``(optimized, report)``."""
    cfg = config or IconVtConfig()
    out = copy.deepcopy(sdfg)
    steps: list[RecipeStep] = []
    steps.append(run_stage0_config_prop(out, cfg))
    if cfg.layout_permutations:
        count = apply_layout_permutations(out, cfg.layout_permutations)
        steps.append(RecipeStep("relayout", "applied" if count else "skipped", f"permuted {count} array(s)"))
    steps.append(run_stage1_parallelize_fuse(out))
    steps.append(run_stage2_cleanup(out, cfg.offset_fortran_loops))
    steps.append(run_stage3_hoist_and_reduce(out))
    if cfg.target == "cpu" and cfg.tile_sizes:
        tiled = apply_cpu_tiling(out, cfg.tile_sizes)
        steps.append(RecipeStep("tile", "applied" if tiled else "skipped", f"tiled {tiled} map(s) by {cfg.tile_sizes}"))
    if cfg.target == "gpu":
        offload_to_gpu(out)
        finalize_for_target(out, "gpu", validate=True)
        promoted = promote_transients_persistent(out) if cfg.persistent_transients else 0
        steps.append(RecipeStep("gpu-offload", "applied", f"offloaded to GPU; persistent_transients={promoted}"))
    steps.append(run_stage5_compress_indices(out, cfg))
    out.validate()
    return out, RecipeReport(tuple(steps))


def apply_icon_vt_recipe(session: Session, config: IconVtConfig | None = None) -> RecipeReport:
    """Drive the ICON velocity_tendencies recipe through ``session``'s legal moves and scopes."""
    cfg = config or IconVtConfig(target="gpu" if session.targets.gpu else "cpu")
    steps: list[RecipeStep] = []

    if cfg.layout_permutations:
        applied_layouts: list[str] = []
        for name, order in cfg.layout_permutations.items():
            if name in session.sdfg.arrays:
                res = session.apply_move(
                    "relayout", (), operation={"action": "permute", "array": name, "order": list(order)}
                )
                if res.status.name == "APPLIED":
                    applied_layouts.append(name)
        steps.append(
            RecipeStep(
                "relayout",
                "applied" if applied_layouts else "skipped",
                f"permuted {applied_layouts}" if applied_layouts else "no matching layout arrays",
            )
        )

    present_cfg = {name: val for name, val in cfg.config_values.items() if name in config_names(session.sdfg)}
    if present_cfg:
        res = session.apply_move(PROPAGATE_CONFIG, (), config_values=present_cfg)
        steps.append(
            RecipeStep(
                "config-prop",
                "applied" if res.status.name == "APPLIED" else "skipped",
                f"{res.status.name.lower()}: {res.reason}",
            )
        )
    else:
        steps.append(RecipeStep("config-prop", "skipped", "no configured symbols present in session"))

    session.run_defaults("moves")
    steps.append(RecipeStep("default-moves", "applied", "ran Tactics default fusion and structured moves"))

    if cfg.target == "cpu" and cfg.tile_sizes:
        tiled_labels: list[str] = []
        for label, (obj, state) in list(tree_rows(session.sdfg).items()):
            if isinstance(obj, nodes.MapEntry) and state is not None and state.entry_node(obj) is None:
                ndim = len(obj.map.params)
                if ndim >= len(cfg.tile_sizes):
                    sizes = list((1,) * (ndim - len(cfg.tile_sizes)) + cfg.tile_sizes)
                    res = session.apply_move("tile-doall", (label,), tile_sizes=sizes)
                    if res.status.name == "APPLIED":
                        tiled_labels.append(label)
        steps.append(
            RecipeStep(
                "tile",
                "applied" if tiled_labels else "skipped",
                f"tiled {len(tiled_labels)} doall(s) by {cfg.tile_sizes}",
            )
        )

    if cfg.compress_indices:
        compressed: list[str] = []
        idx_names = matching_arrays(session.sdfg, cfg.index_arrays_uint16) or index_candidates(session.sdfg)
        idx_guard = cfg.idx_uint16_guard if guard_symbols_present(session.sdfg, cfg.idx_uint16_guard) else None
        for name in idx_names:
            res = session.apply_move(COMPRESS_INDICES, (), container=name, dtype="uint16", guard=idx_guard)
            if res.status.name == "APPLIED":
                compressed.append(f"{name}:uint16")
        blk_names = matching_arrays(session.sdfg, cfg.block_arrays_uint8)
        blk_guard = cfg.blk_uint8_guard if guard_symbols_present(session.sdfg, cfg.blk_uint8_guard) else None
        for name in blk_names:
            res = session.apply_move(COMPRESS_INDICES, (), container=name, dtype="uint8", guard=blk_guard)
            if res.status.name == "APPLIED":
                compressed.append(f"{name}:uint8")
        steps.append(
            RecipeStep(
                "compress-indices",
                "applied" if compressed else "skipped",
                ", ".join(compressed) if compressed else "no candidate index arrays compressed",
            )
        )

    session.default_scopes()
    placed = session.place()
    steps.append(
        RecipeStep(
            "scopes-and-placement",
            "applied" if placed.status.name == "APPLIED" else "skipped",
            f"{placed.status.name.lower()}: {placed.reason}",
        )
    )
    return RecipeReport(tuple(steps))
