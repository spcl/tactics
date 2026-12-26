# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""ICON velocity_tendencies optimization recipe: config propagation, parallelization and fusion, loop cleanup,
hoisting and local memory reduction, tiling, layout permutation, GPU/CPU offload, transient lifting (session) and
persistent lifetimes. No array changes its element type: index-set compression and integer narrowing are not part of it."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

from dace import SDFG, dtypes
from dace.sdfg import nodes
from dace.sdfg.propagation import propagate_memlets_sdfg
from dace.sdfg.state import SDFGState
from dace.transformation.dataflow import MapCollapse, MapTiling
from dace.transformation.interstate.sdfg_nesting import InlineSDFG
from dace.transformation.pass_pipeline import Pipeline
from dace.transformation.passes.config_propagation import specialize_variant
from dace.transformation.passes.finalize.finalize import finalize_for_target, offload_to_gpu
from dace.transformation.passes.full_map_fusion import FullMapFusion
from dace.transformation.passes.lift_trivial_if import LiftTrivialIf
from dace.transformation.passes.loop_invariant_code_motion import LoopInvariantCodeMotion
from dace.transformation.passes.loop_local_memory_reduction import LoopLocalMemoryReduction
from dace.transformation.passes.loop_to_reduce import LoopToReduce
from dace.transformation.passes.offset_loop_and_maps import OffsetLoopsAndMaps
from dace.transformation.passes.scalar_fission import ScalarFission
from dace.transformation.passes.set_lifetime import set_lifetime
from dace.transformation.passes.simplification.continue_to_condition import ContinueToCondition
from ordered_set import OrderedSet

from tactics.answer_models import Move
from tactics.ir.introspect import tree_rows
from tactics.ir.loops import parallelize_loops
from tactics.records import MoveStatus, Name
from tactics.session import Session
from tactics.stages.categories import MoveName
from tactics.stages.moves import PROPAGATE_CONFIG, config_names
from tactics.stages.storage import LIFT_TRANSIENT, SET_LIFETIME
from tactics.wire import Stage

__all__ = [
    "ICON_VT_FIXED_CONFIG",
    "IconVtConfig",
    "RecipeReport",
    "RecipeStep",
    "apply_icon_vt_recipe",
    "optimize_icon_vt_sdfg",
    "run_storage_moves",
]

#: The moves that turn a doall around doalls into one doall, the one that keeps the most together first.
PERFECT_NEST_KINDS = ("flatten-doalls", "interchange-doall-for", "doall-fission", "hoist-invariant-guard")

#: The ICON velocity_tendencies namelist flag the tuned version is built for. lextra_diffu is left out: ICON runs with it
#: on and the bench with it off.
ICON_VT_FIXED_CONFIG: dict[str, int] = {"ldeepatmo": 0}


class IconTarget(Name):
    """The device the recipe optimizes for."""

    CPU = "cpu"
    GPU = "gpu"


@dataclass(frozen=True)
class IconVtConfig:
    """Parameters governing the ICON velocity_tendencies optimization recipe."""

    target: IconTarget = IconTarget.GPU
    config_values: Mapping[str, int | float] = field(default_factory=lambda: dict(ICON_VT_FIXED_CONFIG))
    tile_sizes: tuple[int, ...] = (64,)
    gpu_block: tuple[int, ...] = ()
    offset_fortran_loops: bool = False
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


def program_lifetime_arrays(sdfg: SDFG) -> list[str]:
    """The temporaries the GPU recipe keeps across calls: those of ``sdfg`` itself, and those of its nests allocated
    once per call, registers left out."""
    names = OrderedSet(
        name
        for graph in sdfg.all_sdfgs_recursive()
        for name, desc in graph.arrays.items()
        if desc.transient
        and (desc.lifetime == dtypes.AllocationLifetime.SDFG or (graph is sdfg and desc.lifetime.is_automatic))
        and desc.storage != dtypes.StorageType.Register
    )
    return sorted(names)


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
    lifted = LoopToReduce().apply_pass(sdfg, {}) or 0
    ContinueToCondition().apply_pass(sdfg, {})
    Pipeline([ScalarFission()]).apply_pass(sdfg, {})
    sdfg.simplify(skip=["ArrayElimination"])
    propagate_memlets_sdfg(sdfg)
    mapped, kept = parallelize_loops(sdfg)
    sdfg.simplify(skip=["ArrayElimination"])
    inlined = sdfg.apply_transformations_repeated(InlineSDFG)
    sdfg.simplify(skip=["ArrayElimination"])
    collapsed = sdfg.apply_transformations_repeated(MapCollapse)
    fused = sum(map(len, (FullMapFusion().apply_pass(sdfg, {}) or {}).values()))
    sdfg.simplify(skip=["ArrayElimination"])
    sdfg.validate()
    return RecipeStep(
        "parallelize-and-fuse",
        "applied",
        f"reduces={lifted}, mapped={mapped}, inlined={inlined}, collapsed={collapsed}, fused={fused}"
        + (f", loops kept: {'; '.join(kept)}" if kept else ""),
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
    if cfg.target == IconTarget.CPU and cfg.tile_sizes:
        tiled = apply_cpu_tiling(out, cfg.tile_sizes)
        steps.append(RecipeStep("tile", "applied" if tiled else "skipped", f"tiled {tiled} map(s) by {cfg.tile_sizes}"))
    if cfg.target == IconTarget.GPU:
        offload_to_gpu(out)
        finalize_for_target(out, "gpu", validate=True)
        steps.append(RecipeStep("gpu-offload", "applied", "offloaded to GPU"))
        if cfg.persistent_transients:
            report = set_lifetime(out, "persistent", program_lifetime_arrays(out))
            detail = f"persistent: {len(report.changed)}, refused: {sorted(report.refused.values())}"
            steps.append(RecipeStep("set-lifetime", "applied" if report.changed else "skipped", detail))
    out.validate()
    return out, RecipeReport(tuple(steps))


def run_storage_moves(session: Session, persistent: bool) -> list[RecipeStep]:
    """Lift every temporary ``lift-transient`` lists, then, when ``persistent``, keep every temporary allocated once
    per call across calls with ``set-lifetime``: the moves' own checks decide what is legal."""
    steps: list[RecipeStep] = []
    lifted: list[str] = []
    while listed := session.list_moves(LIFT_TRANSIENT):
        move = listed[0]
        res = session.apply_move(LIFT_TRANSIENT, move.labels, container=move.container)
        if res.status is not MoveStatus.APPLIED:
            raise RuntimeError(f"listed {LIFT_TRANSIENT} {move.labels} {move.container} did not apply: {res.reason}")
        lifted.append(f"{move.container}@{move.labels[0]}")
    steps.append(
        RecipeStep("lift-transients", "applied" if lifted else "skipped", f"lifted {lifted}" if lifted else "none")
    )
    if not persistent:
        return steps
    wanted = program_lifetime_arrays(session.sdfg)
    kept: list[str] = []
    for move in session.list_moves(SET_LIFETIME):
        if move.lifetime == "persistent" and move.container in wanted:
            res = session.apply_move(SET_LIFETIME, (), container=move.container, lifetime="persistent")
            if res.status is not MoveStatus.APPLIED:
                raise RuntimeError(f"listed {SET_LIFETIME} {move.container} persistent did not apply: {res.reason}")
            kept.append(str(move.container))
    steps.append(RecipeStep("set-lifetime", "applied" if kept else "skipped", f"persistent: {sorted(kept)}"))
    return steps


def holds_a_doall(state: SDFGState, entry: nodes.MapEntry) -> bool:
    """Whether the body of ``entry`` holds a doall, in its nests too."""
    return any(
        isinstance(inner, nodes.MapEntry)
        for node in state.scope_children()[entry]
        for inner in ([n for n, _ in node.sdfg.all_nodes_recursive()] if isinstance(node, nodes.NestedSDFG) else [node])
    )


def next_perfect_nest_move(session: Session, depth: int) -> Move | None:
    """The next move that takes a top-level doall of fewer than ``depth`` dimensions around other doalls towards one
    doall over all of them, or ``None`` when no such doall takes one."""
    for label, (row, state) in session.row_index().items():
        if not isinstance(row, nodes.MapEntry) or state is None or state.entry_node(row) is not None:
            continue
        if len(row.map.params) >= depth or not holds_a_doall(state, row):
            continue
        for kind in PERFECT_NEST_KINDS:
            for move in session.list_moves(kind, labels=[label]):
                if move.labels[0] == label:
                    return move
        # a condition per level around the doalls over cells moves into them, and the nest is perfect
        bodies = [node.sdfg for node in state.scope_children()[row] if isinstance(node, nodes.NestedSDFG)]
        inside = {id(block) for body in bodies for block in body.all_control_flow_blocks(recursive=True)}
        guards = [name for name, (block, _) in session.row_index().items() if id(block) in inside]
        for guard in guards:
            for move in session.list_moves(MoveName.SINK_INVARIANT_GUARD, labels=[guard]):
                return move
    return None


def run_perfect_nests(session: Session, depth: int = 3) -> RecipeStep:
    """Make each top-level doall around other doalls one doall over up to ``depth`` dimensions (levels, blocks and
    cells, as OpenACC collapses them): a GPU kernel over the levels alone has a hundred threads."""
    done: list[str] = []
    while (move := next_perfect_nest_move(session, depth)) is not None:
        res = session.apply_move(move.kind, move.labels)
        if res.status is not MoveStatus.APPLIED:
            raise RuntimeError(f"listed {move.kind} {move.labels} did not apply: {res.reason}")
        done.append(f"{move.kind} {','.join(move.labels)}")
    return RecipeStep("perfect-nests", "applied" if done else "skipped", "; ".join(done) or "none")


def apply_icon_vt_recipe(session: Session, config: IconVtConfig | None = None) -> RecipeReport:
    """Drive the ICON velocity_tendencies recipe through ``session``'s legal moves and scopes."""
    cfg = config or IconVtConfig(target=IconTarget.GPU if session.targets.gpu else IconTarget.CPU)
    steps: list[RecipeStep] = []

    if cfg.layout_permutations:
        applied_layouts: list[str] = []
        refused: list[str] = []
        for name, order in cfg.layout_permutations.items():
            if name in session.sdfg.arrays:
                res = session.apply_move(
                    "relayout", (), operation={"action": "permute", "array": name, "order": list(order)}
                )
                if res.status.name == "APPLIED":
                    applied_layouts.append(name)
                else:
                    refused.append(f"{name}: {res.reason}")
        steps.append(
            RecipeStep(
                "relayout",
                "applied" if applied_layouts else "skipped",
                "; ".join([f"permuted {applied_layouts}"] * bool(applied_layouts) + refused)
                or "no matching layout arrays",
            )
        )

    present_cfg = {name: val for name, val in cfg.config_values.items() if name in config_names(session.sdfg)}
    if present_cfg:
        res = session.apply_move(PROPAGATE_CONFIG, (), config_values={name: [val] for name, val in present_cfg.items()})
        steps.append(
            RecipeStep(
                "config-prop",
                "applied" if res.status.name == "APPLIED" else "skipped",
                f"{res.status.name.lower()}: {res.reason}",
            )
        )
    else:
        steps.append(RecipeStep("config-prop", "skipped", "no configured symbols present in session"))

    session.run_defaults(Stage.MOVES)
    steps.append(RecipeStep("default-moves", "applied", "ran Tactics default fusion and structured moves"))

    if cfg.target == IconTarget.GPU:
        steps.append(run_perfect_nests(session))

    if cfg.target == IconTarget.CPU and cfg.tile_sizes:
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

    steps += run_storage_moves(session, cfg.target == IconTarget.GPU and cfg.persistent_transients)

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
