# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage 2: the table of move kinds (:data:`SPECS`) on the tree rows labels name, judged and applied by DaCe's own
transformations. The planners of fusion and fission, interchange, and library calls have modules of their own."""

from __future__ import annotations

import copy
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import chain
from pathlib import Path
from typing import Any, TypedDict, cast

import dace
import sympy
from dace import dtypes, subsets
from dace.data import Scalar
from dace.libraries.standard.nodes.copy import CopyLibraryNode
from dace.libraries.standard.nodes.copy.common import memory_engine_bulk_reason
from dace.libraries.standard.nodes.external_call import external_calls
from dace.sdfg import nodes
from dace.sdfg.propagation import propagate_memlets_sdfg
from dace.sdfg.scope import is_devicelevel_gpu
from dace.sdfg.state import (
    BreakBlock,
    ConditionalBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    ReturnBlock,
    SDFGState,
)
from dace.sdfg.utils import prune_stale_symbol_mappings, weakly_connected_component
from dace.subsets import Range
from dace.transformation.dataflow import PruneConnectors
from dace.transformation.dataflow.map_for_loop import MapToForLoop
from dace.transformation.dataflow.map_unroll import MapUnroll
from dace.transformation.dataflow.tiling import MapTiling
from dace.transformation.interstate.loop_tiling import LoopTiling
from dace.transformation.interstate.loop_to_map import LoopToMap
from dace.transformation.interstate.loop_unroll import LoopUnroll
from dace.transformation.interstate.move_loop_invariant_if_up import MoveLoopInvariantIfUp, match_loop
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.canonicalize.guards import hoist_candidates, hoist_map_invariant_guards
from dace.transformation.passes.canonicalize.untile_loops import UntileLoops, exact_bounds, map_tile_pairs
from dace.transformation.passes.config_propagation import ConfigPropagation, check_specializable, specialize_variant
from dace.transformation.passes.cpu_specialization.interchange_loops_into_lane_maps import lane_axis_of
from dace.transformation.passes.drop_implied_guards import ImpliedGuard, drop_implied_guard, implied_guards
from dace.transformation.passes.gpu_specialization.block_tile_kernels import is_kernel
from dace.transformation.passes.gpu_specialization.stage_thread_block_data import StageLoadsThroughSharedMemory
from dace.transformation.passes.loop_invariant_code_motion import (
    LoopInvariantCodeMotion,
    hoist_loop_region,
    hoist_map_scope,
    loop_has_invariant_code,
    map_has_invariant_code,
)
from dace.transformation.passes.move_if_into_loop import MoveIfIntoLoop, match_guard
from dace.transformation.passes.multiple_buffering.staging_analysis import find_staged_buffers
from dace.transformation.passes.parallelization.wavefront.skew import WavefrontSkew
from dace.transformation.passes.parallelization.wavefront.statements import occurrence_index
from dace.transformation.passes.vectorization.vectorize_multi_dim import VectorizeMap
from ordered_set import OrderedSet

from tactics.answer_models import PROBE_PIPELINE_DEPTH, PROBE_UNROLL, Device, Legality, Move, MoveKind
from tactics.build.flags import FpMode
from tactics.ir.comm import Place, comm_class
from tactics.ir.extract import find_state_of_node
from tactics.ir.introspect import Row
from tactics.ir.names import in_order, inside_map, top_level_map_entries, tree_label
from tactics.records import CRASHES, Refusal, Refused
from tactics.stages.categories import INVERSE, MOVES, MoveName, category_of
from tactics.stages.convergence import ExitOnConvergence
from tactics.stages.early_exit import Unreadable, add_exit, has_exit, loop_exit_refusal, parse_condition
from tactics.stages.expand import expand_library, expansion, in_doall, set_implementation
from tactics.stages.fusion import (
    plan_loop_fission,
    plan_loop_fusion,
    plan_map_fission,
    plan_map_fusion,
    plan_split_doall,
    plan_subgraph_fission,
)
from tactics.stages.gpu_schedule import MAX_BLOCK_DIMS, gpu_role
from tactics.stages.interchange import (
    iterator_refusal,
    loop_maps,
    plan_flatten_doalls,
    plan_loop_loop,
    plan_loop_map,
    plan_map_loop,
    plan_map_map,
    plan_unflatten_doall,
    plan_untile_doall,
)
from tactics.stages.layout import COMPLEX_TO_REAL, RELAYOUT
from tactics.stages.lib_motion import (
    LIB_AFTER,
    LIB_BEFORE,
    LIB_INTO,
    SPLIT_BLOCKING,
    blocking_rows,
    effect_of,
    library_call_row,
    movable_rows,
    plan_lib_move,
    plan_split_blocking_move,
)
from tactics.stages.rewrite import (
    MIN_TILE_SIZE,
    MIN_TILING_SIZE,
    Rewrite,
    map_body,
    map_if_trial,
    pattern,
    region_rewrite,
    relink,
)
from tactics.stages.sinking import (
    SinkPlan,
    match_if_over_maps,
    predecessor_state,
    push_if_into_maps,
    sink_into_loop,
    sink_into_map,
)
from tactics.stages.sinking import (
    plan_loop as plan_sink_loop,
)
from tactics.stages.sinking import (
    plan_map as plan_sink_map,
)
from tactics.stages.snapshot import REFUSED as SNAPSHOT_REFUSED
from tactics.stages.snapshot import reads_another_doalls_write, snapshot, snapshot_applies
from tactics.stages.storage import (
    LIFT_TRANSIENT,
    PRIVATIZE_TRANSIENT,
    SET_LIFETIME,
    lift,
    lift_rows,
    plan_lift,
)
from tactics.stages.vectorize import (
    DEFAULT_LANES,
    VECTORIZE_DOALL,
    shorter_than_lanes,
    vectorize_config,
    vectorize_refusal,
)

INLINE_LIBRARY = MoveName.INLINE_LIBRARY
SET_IMPLEMENTATION = MoveName.SET_LIBRARY_IMPLEMENTATION
PROPAGATE_CONFIG = MoveName.PROPAGATE_CONFIG
SPECIALIZE_SYMBOL = MoveName.SPECIALIZE_SYMBOL
EARLY_EXIT = MoveName.EARLY_EXIT
COMPRESS_INDICES = MoveName.COMPRESS_INDICES
COMPRESS_INDICES_ASSUMED = MoveName.COMPRESS_INDICES_ASSUMED
SET_FP_MODE = MoveName.SET_FP_MODE
PERSISTENT_KERNEL = MoveName.PERSISTENT_KERNEL
RUN_ON_CPU = MoveName.RUN_ON_CPU
RUN_ON_GPU = MoveName.RUN_ON_GPU
RUN_ON_CPU_PERSISTENT = MoveName.RUN_ON_CPU_PERSISTENT
RUN_ON_GPU_PERSISTENT = MoveName.RUN_ON_GPU_PERSISTENT
CHANGE_PRECISION = MoveName.CHANGE_PRECISION
ROLLBACK = MoveName.ROLLBACK
SET_SCHEDULE_CPU = MoveName.SET_SCHEDULE_CPU
SET_SCHEDULE_GPU = MoveName.SET_SCHEDULE_GPU
SET_PIPELINE_DEPTH = MoveName.SET_PIPELINE_DEPTH
SINK_INVARIANT_CODE = MoveName.SINK_INVARIANT_CODE
SPLIT_DOALL = MoveName.SPLIT_DOALL
RUN_ON_KINDS = frozenset(
    {MoveName.RUN_ON_CPU, MoveName.RUN_ON_GPU, MoveName.RUN_ON_CPU_PERSISTENT, MoveName.RUN_ON_GPU_PERSISTENT}
)
#: What a forced ``for-to-doall`` answers as the transformation that ran.
FORCED_LOOP_TO_MAP = "LoopToMap, forced: the compiler did not prove the iterations independent"
#: The schedules ``set-schedule-cpu`` takes, by the name the agent sends.
CPU_SCHEDULES = {
    "default": dtypes.OMPScheduleType.Default,
    "static": dtypes.OMPScheduleType.Static,
    "dynamic": dtypes.OMPScheduleType.Dynamic,
    "guided": dtypes.OMPScheduleType.Guided,
}


#: The move kinds that work only inside a kernel (a scope): a schedule belongs to the device it is placed on.
SCOPE_KINDS = frozenset({MoveName.SET_SCHEDULE_CPU, MoveName.SET_SCHEDULE_GPU})

#: A row a move takes as either a for loop or a doall.
LOOP_ROW = (LoopRegion, nodes.MapEntry)
#: A row of a persistent run: a for loop, a state, or a doall standing for its state.
RUN_ROW = (LoopRegion, SDFGState, nodes.MapEntry)
#: Where a call moves to: a block, or a doall whose state splits next to it.
ANCHOR_ROW = (ControlFlowBlock, nodes.MapEntry)

#: The move kinds that rewrite a GPU kernel's offloaded body, inside a scope placed on the GPU.
DEVICE_KINDS = frozenset({MoveName.STAGE_LOADS_SHARED, MoveName.COPY_TO_TMA, MoveName.SET_PIPELINE_DEPTH})


#: The move kinds listed with probe sizes: one positive size per dimension of the kernel, in its order (for
#: ``stage-loads-shared``, the thread block: one size per dimension, at most three).
SIZED = frozenset({MoveName.TILE_DOALL, MoveName.TILE_FOR, MoveName.STAGE_LOADS_SHARED})
#: The size a sized move is checked at when it is listed. The agent passes its own to apply it.
PROBE_TILE = 32
#: The smallest OpenMP chunk: one iteration a round.
MIN_CHUNK_SIZE = 1
#: The smallest OpenMP team: one thread.
MIN_TEAM_SIZE = 1
#: How many tile extents ``skew-wavefront`` takes: along the skewed loop, and along the diagonal.
SKEW_TILE_DIMS = 2


def size_argument(kind: str) -> str:
    """The name of the sizes argument ``kind`` takes: ``lanes``, ``block`` or ``tile_sizes``."""
    taken = [name.rstrip("?") for name in SPECS[kind].args]
    return next((name for name in ("lanes", "block") if name in taken), "tile_sizes")


class SizeArguments(TypedDict, total=False):
    """The one sizes keyword argument a move takes (:func:`size_argument`), for ``apply_move(**...)``."""

    tile_sizes: tuple[int, ...]
    lanes: tuple[int, ...]
    block: tuple[int, ...]


def size_arguments(kind: str, sizes: Sequence[int]) -> SizeArguments:
    """``sizes`` as the keyword argument ``kind`` takes."""
    match size_argument(kind):
        case "lanes":
            return {"lanes": tuple(sizes)}
        case "block":
            return {"block": tuple(sizes)}
    return {"tile_sizes": tuple(sizes)}


def chosen_sizes(
    kind: str, tile_sizes: Sequence[int], lanes: Sequence[int], block: Sequence[int]
) -> tuple[int, ...] | Refused:
    """The sizes ``kind`` was given, from the one argument it takes. Refused when another one carries sizes."""
    wanted = size_argument(kind)
    given = {"tile_sizes": tuple(tile_sizes), "lanes": tuple(lanes), "block": tuple(block)}
    wrong = [name for name, sizes in given.items() if sizes and name != wanted]
    if wrong:
        return Refused(f"{kind} takes its sizes as {wanted}, not {', '.join(wrong)}.", Refusal.ARGUMENT)
    return given[wanted]


def probe_sizes(kind: str, rows: Sequence[Row]) -> tuple[int, ...]:
    """The sizes :func:`legal_moves` checks a sized move with: :data:`PROBE_TILE` per dimension, and
    :data:`DEFAULT_LANES` for ``vectorize-doall``."""
    if kind == VECTORIZE_DOALL:
        return (DEFAULT_LANES,)
    if kind not in SIZED:
        return ()
    head = rows[0].obj
    dims = len(head.map.params) if isinstance(head, nodes.MapEntry) else 1
    return (PROBE_TILE,) * (min(dims, MAX_BLOCK_DIMS) if kind == MoveName.STAGE_LOADS_SHARED else dims)


def probe_implementation(kind: str, rows: Sequence[Row]) -> str | None:
    """The implementation :func:`legal_moves` checks ``set-library-implementation`` with: any the node has. The session
    lists one move per implementation it may take."""
    if kind != MoveName.SET_LIBRARY_IMPLEMENTATION:
        return None
    return next(iter(rows[0].obj.implementations), None)


IF_INTO_LOOP_REFUSED = Refused(
    "blocked: the branch is not a single no-else guard whose body ends in one for loop (MoveIfIntoLoop) or is one "
    "state of doalls (push_if_into_maps), or the condition or its prep reads what the loop or doalls write.",
    Refusal.DEPENDENCE,
)
IF_OUT_OF_LOOP_REFUSED = Refused(
    "blocked by MoveLoopInvariantIfUp: the guard is not the loop's only statement, or its condition reads the loop "
    "variable or data the loop writes.",
    Refusal.DEPENDENCE,
)
MAP_IF_REFUSED = "blocked by hoist_map_invariant_guards: {map} holds no if that reads neither its parameters nor what its body writes."


def check_kind(kind: str) -> str:
    if kind not in SPECS:
        # not the whole table: it names kinds this run may not offer (GPU moves on a CPU run); list_move_kinds does
        raise ValueError(f"unknown move kind {kind!r}; list_move_kinds names the kinds this run offers")
    return kind


def plan_sink_invariant_guard(cond_row: Row) -> Rewrite | Refused:
    """``if c: for i: B`` -> ``for i: if c: B``, for the one loop the branch ends in. ``if c: doall i: B`` ->
    ``doall i: if c: B``, for every doall of the branch's one state."""
    cond = cond_row.obj
    if ends_in_one_loop(cond):
        return region_rewrite("MoveIfIntoLoop", cond.sdfg, lambda: MoveIfIntoLoop.push(cond))
    if match_if_over_maps(cond) is not None:
        return region_rewrite("push_if_into_maps", cond.sdfg, lambda: push_if_into_maps(cond))
    return IF_INTO_LOOP_REFUSED


def ends_in_one_loop(cond: ConditionalBlock) -> bool:
    """Whether ``cond`` is a guard MoveIfIntoLoop takes: one branch that ends in one for loop."""
    match = match_guard(cond)
    sinks = match[2].sink_nodes() if match is not None else []
    return len(sinks) == 1 and isinstance(sinks[0], LoopRegion)


def plan_hoist_invariant_guard(row: Row) -> Rewrite | Refused:
    """The invariant guard of the for loop or doall ``row`` names moves above it."""
    if isinstance(row.obj, LoopRegion):
        return plan_loop_if(row)
    return plan_map_if(row)


def guards_of(entry: nodes.MapEntry, state: SDFGState) -> list[ImpliedGuard]:
    """The conjuncts of ``entry``'s guards that a flag of the same guard implies (DaCe's ``implied_guards``)."""
    return [guard for guard in implied_guards(state.sdfg) if guard.guarded is entry]


def plan_drop_implied_guard(row: Row) -> Rewrite | Refused:
    """``doall i: if count != 0 and flag[i]: S`` -> ``doall i: if flag[i]: S``, where the doall that counted ``count``
    added at least 1 wherever ``flag`` holds: the count conjunct never changes the outcome."""
    entry, state = row.doall()
    if not guards_of(entry, state):
        return Refused(
            f"{entry.map.label} has no guard conjunct its own flag implies: drop-implied-guard takes a doall guarded by "
            "a count (count != 0) that a doall before it summed, at least 1 wherever the same guard's flag holds.",
            Refusal.WRONG_ROW_KIND,
        )

    def commit() -> None:
        for guard in guards_of(entry, state):
            drop_implied_guard(guard)

    return Rewrite("drop_implied_guard", commit)


def plan_loop_if(loop_row: Row) -> Rewrite | Refused:
    """``for i: if c: B`` -> ``if c: for i: B``, for a loop-invariant guard."""
    loop = loop_row.loop()
    if match_loop(loop.sdfg, loop) is None:
        return IF_OUT_OF_LOOP_REFUSED
    return region_rewrite("MoveLoopInvariantIfUp", loop.sdfg, lambda: MoveLoopInvariantIfUp.hoist(loop))


def plan_inline_library(row: Row) -> Rewrite | Refused:
    node, state = row.call()
    if (why := library_call_row(node)) is not None:
        return why
    if comm_class(node) is not None:
        return Refused(
            f"{node.label} communicates: code generation expands it at finalize, so it stays a library call.",
            Refusal.WRONG_ROW_KIND,
        )
    implementation = expansion(node)
    if implementation is None:
        return Refused(
            f"{node.label} ({type(node).__name__}) has no vendor-free expansion (only {sorted(node.implementations)}); "
            "it stays a library call.",
            Refusal.WRONG_ROW_KIND,
        )
    return Rewrite(f"{type(node).__name__} expansion ({implementation})", lambda: expand_library(state, node))


def plan_set_implementation(row: Row, implementation: str | None = None) -> Rewrite | Refused:
    node = row.obj
    if (why := library_call_row(node)) is not None:
        return why
    if implementation is None:
        return Refused(f"pass implementation, one of {sorted(node.implementations)}.", Refusal.ARGUMENT)
    if implementation not in node.implementations:
        return Refused(
            f"{node.label} ({type(node).__name__}) has no implementation {implementation!r}; it has {sorted(node.implementations)}.",
            Refusal.ARGUMENT,
        )
    return Rewrite(
        f"{type(node).__name__} implementation {implementation}", lambda: set_implementation(node, implementation)
    )


def check_tile_sizes(sizes: Sequence[int], count: int, smallest: int = MIN_TILE_SIZE) -> bool:
    """Whether ``sizes`` holds ``count`` sizes of at least ``smallest``: the shape every tile-size argument takes."""
    return len(sizes) == count and all(size >= smallest for size in sizes)


def plan_tile_doall(row: Row, tile_sizes: Sequence[int] = ()) -> Rewrite | Refused:
    entry, state = row.doall()
    dims = len(entry.map.params)
    if not check_tile_sizes(tile_sizes, dims) or max(tile_sizes) < MIN_TILING_SIZE:
        return Refused(
            f"{entry.map.label} has {dims} dimension(s) {entry.map.params}: pass tile_sizes, one positive size each "
            "(1 leaves a dimension untiled), at least one of 2 or more.",
            Refusal.ARGUMENT,
        )
    options = {"tile_sizes": tuple(tile_sizes), "divides_evenly": False}
    move = pattern(MapTiling, state.sdfg, {"map_entry": entry}, options=options)
    if move is None:
        return Refused(f"blocked by MapTiling: {entry.map.label} cannot be tiled.", Refusal.DEPENDENCE)

    def commit() -> None:
        move.commit()
        # MapTiling's approximate SymExpr bound is text no DaCe analysis reads back (work depth, the tile pair search)
        entry.map.range = Range([exact_bounds(rng) for rng in entry.map.range])

    return Rewrite(move.name, commit)


def plan_auto_vectorize(row: Row, tile_sizes: Sequence[int], isa: str) -> Rewrite | Refused:
    """Vectorize the top-level doall ``row`` for ``isa`` with ``tile_sizes`` lanes (:class:`VectorizeMap`), tried on a
    copy of the program first, so a refusal is an answer and changes nothing."""
    entry, state = row.doall()
    config = vectorize_config(isa, tile_sizes)
    if isinstance(config, Refused):
        return config
    refused = vectorize_refusal(state, entry, config)
    if refused is not None:
        return refused
    return region_rewrite(
        "VectorizeMap", state.sdfg, lambda: VectorizeMap(config, state, entry).apply_pass(state.sdfg, {})
    )


def plan_stage_loads_shared(row: Row, tile_sizes: Sequence[int] = ()) -> Rewrite | Refused:
    """A GPU kernel stages the tiles of the arrays its threads reuse through shared memory, one thread block of
    ``tile_sizes`` threads per tile."""
    entry, state = row.doall()
    dims = min(len(entry.map.params), MAX_BLOCK_DIMS)
    if not check_tile_sizes(tile_sizes, dims):
        return Refused(
            f"{entry.map.label} has {len(entry.map.params)} dimension(s) {entry.map.params}: pass block, the "
            f"thread block, {dims} positive size(s).",
            Refusal.ARGUMENT,
        )
    options = {"block_size": list(tile_sizes)}
    move = pattern(StageLoadsThroughSharedMemory, state.sdfg, {"map_entry": entry}, options=options)
    if move is None:
        return Refused(
            f"blocked by StageLoadsThroughSharedMemory: {entry.map.label} is no GPU kernel (place its scope on the GPU "
            "and insert the copies first), or reads no array it reuses with a constant footprint per thread.",
            Refusal.DEPENDENCE,
        )
    return move


def kernel_copies(state: SDFGState, entry: nodes.MapEntry) -> list[CopyLibraryNode]:
    """The copy nodes inside the kernel ``entry``: the tiles ``stage-loads-shared`` loads into shared memory."""
    return [n for n in state.scope_subgraph(entry).nodes() if isinstance(n, CopyLibraryNode)]


def plan_copy_to_tma(row: Row) -> Rewrite | Refused:
    """A staged GPU kernel copies its tiles between global and shared memory with the TMA unit (``MemoryEngineBulk``),
    every copy the unit takes. The others keep their block-collective copy."""
    entry, state = row.doall()
    copies = kernel_copies(state, entry)
    reasons = [memory_engine_bulk_reason(node, state) for node in copies]
    taken = [node for node, reason in zip(copies, reasons) if reason is None]
    if not taken:
        why = "; ".join(f"{node.label}: {reason}" for node, reason in zip(copies, reasons))
        return Refused(
            f"{entry.map.label} has no copy the TMA unit takes ({why or 'no staged tile: stage-loads-shared first'}).",
            Refusal.DEPENDENCE,
        )

    def commit() -> None:
        for node in taken:
            node.implementation = "MemoryEngineBulk"

    return Rewrite("MemoryEngineBulk", commit)


def in_gpu_kernel(loop: LoopRegion) -> bool:
    """Whether ``loop`` runs inside a GPU kernel: a nested SDFG holding it sits in GPU device code."""
    sdfg = loop.sdfg
    while sdfg.parent_nsdfg_node is not None:
        state = sdfg.parent
        if is_devicelevel_gpu(state.sdfg, state, sdfg.parent_nsdfg_node):
            return True
        sdfg = state.sdfg
    return False


def plan_set_pipeline_depth(row: Row, depth: int = PROBE_PIPELINE_DEPTH) -> Rewrite | Refused:
    """A kernel loop whose iterations first copy a tile into a buffer runs as a pipeline of ``depth`` stages: the
    buffer gets ``depth`` slots, and the copies of later iterations run while an earlier tile is read. Code generation
    lowers it (DaCe's ``LowerMultipleBuffering``). The move sets the loop's ``pipeline_depth``."""
    loop = row.loop()
    if depth < MIN_TILING_SIZE:
        return Refused(f"pass depth, the stages of {loop.label}'s pipeline: 2 or more; not {depth}.", Refusal.ARGUMENT)
    if not in_gpu_kernel(loop):
        return Refused(
            f"{loop.label} runs on the host: only a loop inside a GPU kernel pipelines its loads (place its scope on "
            "the GPU first).",
            Refusal.DEPENDENCE,
        )
    if loop.has_break:
        return Refused(f"{loop.label} holds a break, past which no later tile may be loaded.", Refusal.DEPENDENCE)
    staged, rejected = find_staged_buffers(loop, loop.sdfg)
    if not staged:
        why = "; ".join(f"{name}: {reason}" for name, reason in rejected.items()) or "it copies no tile into a buffer"
        return Refused(f"{loop.label} stages no buffer to pipeline ({why}).", Refusal.DEPENDENCE)

    def commit() -> None:
        loop.pipeline_depth = depth

    return Rewrite("LowerMultipleBuffering", commit)


def plan_snapshot_reads(row: Row) -> Rewrite | Refused:
    """A doall that reads a slice of an array another doall of its state writes copies the slice first, so the two
    stop touching one array and ``doall-fusion`` can merge them."""
    entry, state = row.doall()
    if state.entry_node(entry) is not None:
        return Refused(
            f"{entry.map.label} is inside another doall; only an outermost doall snapshots its reads.",
            Refusal.WRONG_ROW_KIND,
        )
    if not snapshot_applies(state, entry):
        return SNAPSHOT_REFUSED
    return Rewrite("SnapshotReads", lambda: snapshot(state, entry))


def holds_a_doall(state: SDFGState, entry: nodes.MapEntry) -> bool:
    """Whether another map runs inside the map at ``entry``, in its scope or in a nested SDFG of its body."""
    for node in state.scope_subgraph(entry).nodes():
        if isinstance(node, nodes.MapEntry) and node is not entry:
            return True
        if isinstance(node, nodes.NestedSDFG) and any(
            isinstance(inner, nodes.MapEntry) for inner, owner in node.sdfg.all_nodes_recursive()
        ):
            return True
    return False


def drop_empty_states(region: ControlFlowRegion, blocks: Sequence[ControlFlowBlock]) -> None:
    """Remove each of ``blocks`` that is an empty state between plain edges (no assignment, no condition)."""
    for block in blocks:
        if not isinstance(block, SDFGState) or block.nodes() or block not in region.nodes():
            continue
        ins, outs = region.in_edges(block), region.out_edges(block)
        if (
            len(outs) != 1
            or len(ins) > 1
            or any(e.data.assignments or not e.data.is_unconditional() for e in ins + outs)
        ):
            continue
        successor, was_start = outs[0].dst, region.start_block is block
        region.remove_node(block)
        if ins:
            region.add_edge(ins[0].src, successor, ins[0].data)
        elif was_start:
            region.start_block = region.node_id(successor)


def plan_doall_to_for(row: Row) -> Rewrite | Refused:
    """``doall k: doall j: B`` becomes ``for k: doall j: B``: the outer doall runs in order and the inner doalls stay
    parallel, so its body can fuse with a sequential loop over the same range (``for-fusion``)."""
    entry, state = row.doall()
    if state.entry_node(entry) is not None:
        return Refused(
            f"{entry.map.label} is inside another doall; only an outermost doall becomes a loop.",
            Refusal.WRONG_ROW_KIND,
        )
    if len(entry.map.params) != 1:
        return Refused(
            f"{entry.map.label} has {len(entry.map.params)} dimensions; unflatten-doall it first.",
            Refusal.WRONG_ROW_KIND,
        )
    if not holds_a_doall(state, entry):
        return Refused(
            f"{entry.map.label} holds no doall inside: as a loop it would keep no parallelism.", Refusal.WRONG_ROW_KIND
        )
    sdfg, region = state.sdfg, state.parent_graph
    move = pattern(MapToForLoop, sdfg, {"map_entry": entry})
    if move is None:
        return Refused(f"blocked by MapToForLoop: {entry.map.label} cannot become a loop.", Refusal.DEPENDENCE)
    sequential = move

    def commit() -> None:
        before = set(region.nodes())
        sequential.commit()
        drop_empty_states(region, [state, *(b for b in region.nodes() if b not in before)])

    return region_rewrite(sequential.name, sdfg, commit)


def plan_tile_for(row: Row, tile_sizes: Sequence[int] = ()) -> Rewrite | Refused:
    loop = row.loop()
    if not check_tile_sizes(tile_sizes, 1, MIN_TILING_SIZE):
        return Refused(f"{loop.label} is one for loop: pass tile_sizes with one size of at least 2.", Refusal.ARGUMENT)
    if any(isinstance(jump, BreakBlock) for jump in loop_analysis.loop_jumps(loop)):
        return Refused(
            f"{loop.label} holds a break, which would leave one tile and not the loop.", Refusal.WRONG_ROW_KIND
        )
    where, options = {"loop": loop}, {"tile_size": tile_sizes[0]}
    if not LoopTiling.can_be_applied_to(loop.sdfg, options=options, **where):
        return Refused(f"blocked by LoopTiling: {loop.label} is not a counted loop of stride 1.", Refusal.DEPENDENCE)
    return region_rewrite("LoopTiling", loop.sdfg, lambda: LoopTiling.apply_to(loop.sdfg, options=options, **where))


def plan_untile_for(row: Row) -> Rewrite | Refused:
    loop = row.loop()
    pair = UntileLoops().match_tile_pair(loop)
    if pair is None:
        return Refused(
            f"{loop.label} is not a loop over tiles holding the loop over one tile's points.", Refusal.WRONG_ROW_KIND
        )
    refused = iterator_refusal(loop) or iterator_refusal(pair.inner)
    if refused is not None:
        return refused

    def commit() -> object:
        if not UntileLoops().untile_loop(loop, loop.sdfg):
            return Refused(
                f"{loop.label} no longer untiles; the program changed since the move was listed.",
                Refusal.UNKNOWN_LABEL,
            )
        propagate_memlets_sdfg(loop.sdfg.root_sdfg)
        relink(loop.sdfg)
        return None

    return Rewrite("UntileLoops.untile_loop", commit)


def constant(expr: Any, sdfg: dace.SDFG) -> int | None:
    """``expr`` evaluated with ``sdfg``'s constants, or ``None`` while it reads a symbol with no value."""
    try:
        return int(dace.symbolic.evaluate(expr, sdfg.constants))
    except (TypeError, ValueError, sympy.SympifyError):
        return None


def loop_trips(loop: LoopRegion) -> int | None:
    """How many iterations ``loop`` runs, counted as ``LoopUnroll`` counts them. ``None`` when not constant."""
    bounds = loop_analysis.loop_range(loop)
    if bounds is None:
        return None
    start, end, stride = bounds
    diff, step = constant(cast(sympy.Expr, end) - start, loop.sdfg), constant(stride, loop.sdfg)
    if diff is None or not step:
        return None
    return len(range(0, diff + (1 if step > 0 else -1), step))


def unroll_refusal(label: str, trips: int | None, max_iterations: int) -> Refused | None:
    if trips is None:
        return Refused(
            f"{label} has no constant trip count: its bounds read a symbol with no value; propagate-config a value "
            "for it first.",
            Refusal.WRONG_ROW_KIND,
        )
    if trips > max_iterations:
        return Refused(
            f"{label} runs {trips} iterations, more than max_iterations={max_iterations}; pass a larger cap.",
            Refusal.ARGUMENT,
        )
    return None


def plan_unroll_for(row: Row, max_iterations: int = PROBE_UNROLL) -> Rewrite | Refused:
    loop = row.loop()
    reason = unroll_refusal(loop.label, loop_trips(loop), max_iterations)
    if reason is not None:
        return reason
    refused = iterator_refusal(loop)
    if refused is not None:
        return refused
    move = pattern(LoopUnroll, loop.sdfg, {"loop": loop})
    if move is None:
        return Refused(
            f"blocked by LoopUnroll: {loop.label} holds a break or continue, or is not a counted loop.",
            Refusal.DEPENDENCE,
        )
    return region_rewrite(move.name, loop.sdfg, move.commit)


def plan_unroll_doall(row: Row, max_iterations: int = PROBE_UNROLL) -> Rewrite | Refused:
    entry, state = row.doall()
    if state.entry_node(entry) is not None:
        return Refused(
            f"{entry.map.label} is inside another doall of its state; MapUnroll unrolls only the outer one.",
            Refusal.WRONG_ROW_KIND,
        )
    reason = unroll_refusal(entry.map.label, constant(entry.map.range.num_elements_exact(), state.sdfg), max_iterations)
    if reason is not None:
        return reason
    # MapUnroll copies the whole connected part of the state: another computation in it would run once per copy
    scope = set(state.scope_subgraph(entry).nodes())
    beside = [n for n in weakly_connected_component(state, entry).nodes() if n not in scope]
    if any(not isinstance(n, nodes.AccessNode) for n in beside):
        return Refused(
            f"{entry.map.label} shares arrays with other computations of its state, which MapUnroll would copy with "
            "it; doall-fusion them first.",
            Refusal.WRONG_ROW_KIND,
        )
    move = pattern(MapUnroll, state.sdfg, {"map_entry": entry})
    if move is not None:
        return move
    if entry.map.schedule in dtypes.GPU_SCHEDULES:
        why = "is a GPU doall"
    elif entry.map.schedule is dtypes.ScheduleType.CPU_Persistent:
        why = "is a thread team, each thread of which runs the body once"
    else:
        why = f"has the bounds {entry.map.range}, which read a symbol with no value"
    return Refused(f"blocked by MapUnroll: {entry.map.label} {why}.", Refusal.WRONG_ROW_KIND)


def plan_early_exit(row: Row, condition: str | None = None) -> Rewrite | Refused:
    """``for i: B`` becomes ``for i: B; if condition: break`` (:mod:`tactics.stages.early_exit`)."""
    loop = row.loop()
    refused = loop_exit_refusal(loop)
    if refused is not None:
        return refused
    if condition is None:
        return Refused(
            f"early-exit takes condition, a test over what {loop.label}'s body holds when an iteration ends.",
            Refusal.ARGUMENT,
        )
    try:
        test = parse_condition(condition, loop)
    except Unreadable as why:
        return Refused(f"condition {condition!r}: {why}.", Refusal.ARGUMENT)
    if has_exit(loop, test):
        return Refused(f"{loop.label} already breaks on {condition!r}.", Refusal.ARGUMENT)
    return Rewrite("early-exit", lambda: add_exit(loop, test))


def convergence_exit(
    loop: LoopRegion, containers: Sequence[str] = (), tolerance: float | None = None, every: int = 1
) -> ExitOnConvergence:
    exit_ = ExitOnConvergence()
    exit_.loop = loop
    exit_.watch = list(containers)
    exit_.tolerance = tolerance
    exit_.every = every
    return exit_


def plan_exit_on_convergence(
    row: Row, containers: Sequence[str], tolerance: float | None, every: int
) -> Rewrite | Refused:
    """``for i: B`` leaves once an iteration changes nothing it watches (:mod:`tactics.stages.convergence`)."""
    loop = row.loop()
    exit_ = convergence_exit(loop, containers, tolerance, every)
    refused = exit_.refusal()
    if refused is not None:
        return refused
    why = exit_.unproven()
    name = f"ExitOnConvergence watching {', '.join(exit_.watched())}"
    if why is None:
        name += ", proven: every later iteration would repeat the last one"
    rewrite = region_rewrite(name, loop.sdfg, lambda: exit_.apply(loop.parent_graph, loop.sdfg))
    return replace(rewrite, legality=Legality.CHECKED if why is None else Legality.ASSUMED, unproven=why or "")


def config_names(sdfg: dace.SDFG) -> list[str]:
    """What ``propagate-config`` takes values for: the program's arguments and free symbols."""
    return [name for name, desc in sdfg.arrays.items() if not desc.transient] + sorted(map(str, sdfg.free_symbols))


def configurable(sdfg: dace.SDFG) -> bool:
    """Whether ``propagate-config`` is offered: ``sdfg`` has a scalar argument or a free symbol, and no kernel yet."""
    valued = bool(sdfg.free_symbols) or any(
        isinstance(desc, Scalar) and not desc.transient for desc in sdfg.arrays.values()
    )
    return valued and not external_calls(sdfg)


def loaded(root: dace.SDFG) -> dace.SDFG:
    """``root``, the program ConfigPropagation built, with the variants it calls loaded from their files."""
    for state in root.states():
        for node in state.nodes():
            if isinstance(node, nodes.NestedSDFG):
                node.load_external(state)
    return root


def plan_propagate_config(
    config_values: Mapping[str, Sequence[int | float]], context: PlanContext
) -> Rewrite | Refused:
    """A new program: ``if (args == one of the value tuples) <program specialized for it> else <program>``. The
    variants are written to ``output_dir`` when the move is committed. ConfigPropagation leaves the program as it is."""
    program, output_dir = context.program, context.output_dir
    assert program is not None and output_dir is not None, "propagate-config is planned on a program"
    if external_calls(program):
        return Refused(
            "the program has kernels: propagate-config specializes the program before its scopes.",
            Refusal.WRONG_ROW_KIND,
        )
    names = config_names(program)
    if not config_values:
        return Refused(f"pass config_values: a value for some of {names}.", Refusal.ARGUMENT)
    unknown = sorted(set(config_values) - set(names))
    if unknown:
        return Refused(f"{unknown} name no argument or free symbol of the program; it has {names}.", Refusal.ARGUMENT)
    empty = sorted(name for name, values in config_values.items() if not values)
    if empty:
        return Refused(f"{empty} list no value: give each name at least one.", Refusal.ARGUMENT)
    domains = {name: list(values) for name, values in config_values.items()}
    propagation = ConfigPropagation(domains=domains, output_dir=str(output_dir))
    try:
        for combination in propagation.variant_values():
            check_specializable(program, combination)
    except ValueError as err:
        return Refused(f"blocked by ConfigPropagation: {err}.", Refusal.DEPENDENCE)
    return Rewrite("ConfigPropagation", lambda: loaded(propagation.apply_pass(program, {})))


def plan_specialize_symbol(symbol: str | None, value: int | float | None, context: PlanContext) -> Rewrite | Refused:
    """A new program: a copy with ``symbol`` fixed to ``value`` and the branches that decides dropped."""
    program = context.program
    assert program is not None, "specialize-symbol is planned on a program"
    if external_calls(program):
        return Refused(
            "the program has kernels: specialize-symbol specializes the program before its scopes.",
            Refusal.WRONG_ROW_KIND,
        )
    names = config_names(program)
    if symbol is None or value is None:
        return Refused(
            f"specialize-symbol takes symbol and value, a name of {names} and its one value.", Refusal.ARGUMENT
        )
    if symbol not in names:
        return Refused(f"{symbol!r} names no argument or free symbol of the program; it has {names}.", Refusal.ARGUMENT)
    try:
        check_specializable(program, {symbol: value})
    except ValueError as err:
        return Refused(f"blocked by specialize_variant: {err}.", Refusal.DEPENDENCE)
    fixed = copy.deepcopy(program)
    specialize_variant(fixed, {symbol: value})
    return Rewrite("specialize_variant", lambda: fixed)


def guarded_doalls(sdfg: dace.SDFG) -> Iterator[tuple[Row, ...]]:
    """The doalls whose nested-SDFG body holds a conditional as one of its top-level blocks."""
    for state, entry in map_rows(sdfg):
        body = map_body(state, entry)
        if body is not None and any(isinstance(block, ConditionalBlock) for block in body.sdfg.nodes()):
            yield (Row(entry, state),)


def plan_map_if(row: Row) -> Rewrite | Refused:
    entry, state = row.doall()
    if next(hoist_candidates(state.sdfg, target=entry), None) is None:
        return Refused(MAP_IF_REFUSED.format(map=entry.map.label), Refusal.DEPENDENCE)
    # tried on a copy: a refused lift may still have split the doall's state off or nested it
    trial_state, trial_entry = map_if_trial(entry, state)
    if not hoist_map_invariant_guards(trial_state.sdfg, target=trial_entry):
        return Refused(MAP_IF_REFUSED.format(map=entry.map.label), Refusal.DEPENDENCE)

    def hoist() -> None:
        hoist_map_invariant_guards(state.sdfg, target=entry)
        # each arm's body still takes what only the condition or the other arm reads, and such a nest never inlines
        prune_stale_symbol_mappings(state.sdfg)
        state.sdfg.apply_transformations_repeated(PruneConnectors)

    return region_rewrite("hoist_map_invariant_guards", state.sdfg, hoist)


def plan_skew_wavefront(row: Row, tile_sizes: Sequence[int] = (), target: Device = Device.CPU) -> Rewrite | Refused:
    """Skew the nest of loop ``row`` so each diagonal runs as a doall (DaCe's :class:`WavefrontSkew`, which derives
    the skew from the dependences), tiled along the diagonal where it can. ``tile_sizes``, two extents, replace the
    tiling's defaults."""
    loop = row.loop()
    if tile_sizes and (len(tile_sizes) != SKEW_TILE_DIMS or min(tile_sizes) < MIN_TILE_SIZE):
        return Refused(
            f"{MoveName.SKEW_WAVEFRONT} takes tile_sizes as {SKEW_TILE_DIMS} positive extents (along {loop.label}, then along "
            "the diagonal), or none for DaCe's defaults.",
            Refusal.ARGUMENT,
        )
    skew = WavefrontSkew(target=target)
    if tile_sizes:
        if target is Device.GPU:
            skew.gpu_tile_i, skew.gpu_tile_j = tile_sizes
        else:
            skew.tile_i, skew.tile_j = tile_sizes
    sdfg = loop.sdfg
    plan = skew.plan_or_reason(loop, sdfg, occurrence_index(sdfg))
    if isinstance(plan, str):
        return Refused(f"blocked by WavefrontSkew: {loop.label}: {plan}.", Refusal.DEPENDENCE)
    return region_rewrite("WavefrontSkew", sdfg, lambda: skew.commit(plan, sdfg))


def plan_for_to_doall(row: Row, force: bool = False) -> Rewrite | Refused:
    """The sequential loop ``row`` becomes a doall where DaCe's :class:`LoopToMap` proves its iterations independent.
    With ``force`` the agent vouches for the containers: conflicts between iterations on them are waived, and every
    other condition still holds (bounds, ordered side effects, symbols one iteration hands to the next)."""
    loop = row.loop()
    lift = LoopToMap()
    lift.loop = loop
    lift.keep_small_loops_sequential = False  # the agent asked for this loop
    name = "LoopToMap"
    if not lift.probe():
        refusal = lift.last_refusal
        why = "it gave no reason" if refusal is None else refusal.message
        if not force:
            return Refused(f"blocked by LoopToMap: {loop.label}: {why}.", Refusal.DEPENDENCE)
        returns = [b for b in loop.all_control_flow_blocks(recursive=True) if isinstance(b, ReturnBlock)]
        exits = [*loop_analysis.loop_jumps(loop), *returns]
        if exits:
            # permissive mode would map a body that leaves the loop early, which a map cannot
            return Refused(
                f"{loop.label} holds a {type(exits[0]).__name__}, which leaves the loop early; force does not waive that.",
                Refusal.WRONG_ROW_KIND,
            )
        ordered = loop_analysis.ordered_side_effects(loop)
        if ordered:
            # canonicalization orders such calls through data, a conflict that permissive mode would waive
            return Refused(
                f"{loop.label} holds {ordered[0]}, whose side effect is ordered across iterations; force does not "
                "waive that.",
                Refusal.COMMUNICATION,
            )
        if not lift.can_lift(loop.parent_graph, loop.sdfg, permissive=True):
            refusal = lift.last_refusal
            why = "it gave no reason" if refusal is None else refusal.message
            return Refused(
                f"blocked by LoopToMap, which force does not waive: {loop.label}: {why}.", Refusal.DEPENDENCE
            )
        name = FORCED_LOOP_TO_MAP
    return region_rewrite(name, loop.sdfg, lift.rewrite)


def schedule_text(entry: nodes.MapEntry) -> str:
    """The OpenMP schedule of ``entry`` as ``set-schedule-cpu`` takes it: ``dynamic,16 threads=8``.

    :raises ValueError: DaCe holds a schedule ``set-schedule-cpu`` has no name for."""
    found = entry.map.omp_schedule
    text = next((name for name, value in CPU_SCHEDULES.items() if value == found), None)
    if text is None:
        raise ValueError(
            f"{entry.map.label} has schedule {found}, which set-schedule-cpu does not take; "
            f"it takes {list(CPU_SCHEDULES)}."
        )
    if str(entry.map.omp_chunk_size) != "0":
        text += f",{entry.map.omp_chunk_size}"
    if entry.map.omp_num_threads > 0:
        text += f" threads={entry.map.omp_num_threads}"
    return text


def plan_set_schedule_cpu(
    row: Row, schedule: str | None, chunk: int | None, threads: int | None, in_persistent: bool = False
) -> Rewrite | Refused:
    """The OpenMP schedule of the outermost doall ``row``, its chunk and its team size (``None``: no clause).
    ``in_persistent``: the doall runs inside a persistent kernel, whose team shares its work out statically."""
    entry, state = row.doall()
    label = entry.map.label
    if in_doall(entry, state):
        return Refused(
            f"{label} runs inside another doall, whose threads each run it in order, so a schedule changes nothing; "
            "set the schedule of the outermost doall.",
            Refusal.WRONG_ROW_KIND,
        )
    if in_persistent:
        return Refused(
            f"{label} runs inside a persistent kernel, whose team shares the work of every doall out statically, so a "
            "schedule or a team size changes nothing.",
            Refusal.ARGUMENT,
        )
    if schedule is None or schedule not in CPU_SCHEDULES:
        return Refused(
            f"set-schedule-cpu takes schedule, one of {list(CPU_SCHEDULES)}; not {schedule!r}.", Refusal.ARGUMENT
        )
    if chunk is not None and (chunk < MIN_CHUNK_SIZE or schedule == "default"):
        return Refused(
            f"a chunk is a positive count of iterations, with static, dynamic or guided; not {chunk} with {schedule}.",
            Refusal.ARGUMENT,
        )
    if threads is not None and threads < MIN_TEAM_SIZE:
        return Refused(f"threads is a positive team size; not {threads}.", Refusal.ARGUMENT)

    def commit() -> None:
        entry.map.omp_schedule = CPU_SCHEDULES[schedule]
        entry.map.omp_chunk_size = 0 if chunk is None else chunk
        entry.map.omp_num_threads = 0 if threads is None else threads

    return Rewrite("OpenMP schedule", commit)


def plan_hoist_invariant_code(row: Row) -> Rewrite | Refused:
    """LoopInvariantCodeMotion on the one for loop or doall ``row`` names."""
    if isinstance(row.obj, LoopRegion):
        return plan_hoist_invariant_for(row)
    return plan_hoist_invariant_doall(row)


def plan_sink_invariant_code(row: Row, container: str | None) -> Rewrite | Refused:
    """The statements before the for loop or doall ``row`` names that compute ``container`` move into it."""
    obj = row.obj
    if container is None:
        return Refused(
            f"{MoveName.SINK_INVARIANT_CODE} takes container=, the temporary whose statements sink; list_moves names them.",
            Refusal.ARGUMENT,
        )
    sdfg = obj.sdfg if isinstance(obj, LoopRegion) else row.doall()[1].sdfg
    desc = sdfg.arrays.get(container)
    if desc is None or not desc.transient:
        what = "no container" if desc is None else "an argument, not a temporary"
        return Refused(f"{container} is {what} of {sdfg.label}; only a temporary sinks.", Refusal.ARGUMENT)
    if isinstance(obj, LoopRegion):
        loop = obj
        planned = plan_sink_loop(loop, container)
        rewrite = region_rewrite("sink_into_loop", sdfg, lambda: sink_into_loop(loop, container))
    else:
        entry, state = row.doall()
        planned = plan_sink_map(state, entry, container)
        rewrite = region_rewrite("sink_into_map", sdfg, lambda: sink_into_map(state, entry, container))
    if isinstance(planned, str):
        return Refused(planned, Refusal.DEPENDENCE)
    return rewrite


def sinkable_containers(row: Row) -> list[str]:
    """The temporaries whose statements can sink into the for loop or doall ``row`` names, sorted."""
    obj = row.obj
    if isinstance(obj, LoopRegion):
        source = predecessor_state(obj)
        if source is None:
            return []
        names = {n.data for n in source.data_nodes() if source.in_degree(n) > 0}
        return [name for name in sorted(names) if isinstance(plan_sink_loop(obj, name), SinkPlan)]
    entry, state = row.doall()
    names = {e.data.data for e in state.in_edges(entry) if e.data.data is not None}
    return [name for name in sorted(names) if isinstance(plan_sink_map(state, entry, name), SinkPlan)]


def plan_lift_transient(row: Row, container: str | None) -> Rewrite | Refused:
    """``lift_one`` of dace-extended's LiftTransients on ``container`` of the doall ``row``'s body."""
    refused = plan_lift(row, container)
    if refused is not None:
        return refused
    assert container is not None, "plan_lift requires one"
    entry, state = row.doall()
    return Rewrite("LiftTransients", lambda: lift(state, entry, container))


def plan_hoist_invariant_for(row: Row) -> Rewrite | Refused:
    loop = row.loop()
    if not loop_has_invariant_code(loop):
        return Refused(
            f"nothing in {loop.label} is loop-invariant: every statement reads what an iteration changes.",
            Refusal.DEPENDENCE,
        )
    return region_rewrite("LoopInvariantCodeMotion", loop.sdfg, lambda: hoist_loop_region(loop) > 0)


def plan_hoist_invariant_doall(row: Row) -> Rewrite | Refused:
    entry, state = row.doall()
    # the map whose scope decides invariance: a hoist leaves the whole perfect nest or stays, as in canonical form
    root = LoopInvariantCodeMotion().variant_root(state, entry)
    if not map_has_invariant_code(state, entry, root):
        return Refused(
            f"nothing in {entry.map.label} is invariant: every statement reads what an iteration changes.",
            Refusal.DEPENDENCE,
        )
    return Rewrite("LoopInvariantCodeMotion", lambda: hoist_map_scope(state, entry, root))


#: The tree keyword of each row type a move takes.
ROW_KEYWORDS: dict[type | tuple[type, ...], str] = {
    LoopRegion: "for",
    nodes.MapEntry: "doall",
    ControlFlowBlock: "state",
    SDFGState: "state",
    ConditionalBlock: "if",
    nodes.LibraryNode: "lib_<family>",
    # a library call, or a one-element copy as the tasklet DaCe makes it (``names.is_call``)
    nodes.CodeNode: "lib_<family>",
    LOOP_ROW: "for|doall",
    RUN_ROW: "for|state|doall",
    ANCHOR_ROW: "state|doall",
}
# candidate rows per kind; plan_move judges them


def every_region_block[B: ControlFlowBlock](sdfg: dace.SDFG, kind: type[B]) -> Iterator[B]:
    for region in sdfg.all_control_flow_regions(recursive=True):
        yield from (block for block in region.nodes() if isinstance(block, kind))


def map_rows(sdfg: dace.SDFG) -> Iterator[tuple[SDFGState, nodes.MapEntry]]:
    for owner in sdfg.all_sdfgs_recursive():
        for state in owner.states():
            yield from ((state, n) for n in state.nodes() if isinstance(n, nodes.MapEntry))


def comm_writes(region: ControlFlowRegion) -> dict[str, list[subsets.Subset]]:
    """Per array, extents written by top-level communication rows in ``region``."""
    received: dict[str, list[subsets.Subset]] = {}
    for block in region.nodes():
        if not isinstance(block, SDFGState):
            continue
        for node in block.nodes():
            if comm_class(node) is None or block.entry_node(node) is not None:
                continue
            for name, extent in (effect_of(block, node).write_extents or {}).items():
                received.setdefault(name, []).extend(extent or [])
    return received


def range_cut_params(
    entry: nodes.MapEntry, read: subsets.Subset, received: dict[str, list[subsets.Subset]], name: str
) -> list[tuple[str, str]]:
    """Candidate ``(param, cut)`` split points strictly inside ``entry``'s range separating iterations that read
    ``received[name]`` from those that do not."""
    cuts: list[tuple[str, str]] = []
    for param, (lo, hi, step) in zip(entry.map.params, entry.map.range, strict=True):
        if step != 1:
            continue
        for dim, (first, last, read_step) in enumerate(read):
            below, above = sympy.simplify(first - lo), sympy.simplify(last - hi)
            if not (below.is_number and above.is_number):
                continue
            for part in received[name]:
                if dim >= part.dims():
                    continue
                start, stop, part_step = part[dim]
                ends = (sympy.simplify(start - above), sympy.simplify(stop - below + 1))
                # a cut at either end splits off nothing; one not proven outside the range is offered
                cuts.extend(
                    (param, str(cut))
                    for cut in ends
                    if sympy.simplify(cut - lo).is_positive is not False
                    and sympy.simplify(hi + 1 - cut).is_positive is not False
                )
    return cuts


def split_points(state: SDFGState, entry: nodes.MapEntry) -> list[dict[str, str]]:
    """The cuts ``split-doall`` is listed with on the top-level doall ``entry``: for each element a communication row
    of its region writes and the doall reads, the first and the one past the last iteration that reads it, where that
    cut lies strictly inside the range."""
    received = comm_writes(state.parent_graph)
    cuts: OrderedSet[tuple[str, str]] = OrderedSet([])
    for edge in state.in_edges(entry):
        if edge.data.is_empty() or edge.data.data not in received or edge.data.subset is None:
            continue
        for param, cut in range_cut_params(entry, edge.data.subset, received, edge.data.data):
            cuts.add((param, cut))
    return [{param: cut} for param, cut in cuts]


def doalls_beside_an_exchange(sdfg: dace.SDFG) -> Iterator[tuple[Row, ...]]:
    """The top-level doalls ``split-doall`` is listed on: those with a cut from :func:`split_points`."""
    for state, entry in map_rows(sdfg):
        if state.entry_node(entry) is None and state.sdfg is sdfg and split_points(state, entry):
            yield (Row(entry, state),)


def doall_rows(sdfg: dace.SDFG) -> Iterator[tuple[Row, ...]]:
    return ((Row(entry, state),) for state, entry in map_rows(sdfg))


def top_doalls_where(sdfg: dace.SDFG, pred: Callable[[SDFGState, nodes.MapEntry], bool]) -> Iterator[tuple[Row, ...]]:
    """Every top-level doall of ``sdfg`` that ``pred`` takes, as one-row candidates."""
    return (
        (Row(entry, state),)
        for state, entry in map_rows(sdfg)
        if state.entry_node(entry) is None and pred(state, entry)
    )


def has_many_params(state: SDFGState, entry: nodes.MapEntry) -> bool:
    """Whether ``entry`` has more than one parameter: it may unflatten into nested doalls."""
    return len(entry.map.params) > 1


def has_one_param(state: SDFGState, entry: nodes.MapEntry) -> bool:
    """Whether ``entry`` has one parameter: it may become a sequential loop."""
    return len(entry.map.params) == 1


def every_top_doall(state: SDFGState, entry: nodes.MapEntry) -> bool:
    """Every top-level doall is listed. The probe judges whether it unrolls."""
    return True


def fits_probe_lanes(state: SDFGState, entry: nodes.MapEntry) -> bool:
    """Whether ``entry`` is listed for vectorization: its innermost trip count is no constant below a vector."""
    return shorter_than_lanes(entry, DEFAULT_LANES) is None


def for_rows(sdfg: dace.SDFG) -> Iterator[tuple[Row, ...]]:
    return ((Row(loop),) for loop in every_region_block(sdfg, LoopRegion))


def tile_pair_rows(sdfg: dace.SDFG) -> Iterator[tuple[Row, ...]]:
    for owner in sdfg.all_sdfgs_recursive():
        for state in owner.states():
            yield from ((Row(pair.outer, state), Row(pair.inner, state)) for pair in map_tile_pairs(state))


def library_rows(sdfg: dace.SDFG) -> Iterator[tuple[Row, ...]]:
    for owner in sdfg.all_sdfgs_recursive():
        for state in owner.states():
            yield from ((Row(n, state),) for n in state.nodes() if isinstance(n, nodes.LibraryNode))


def loop_pairs(sdfg: dace.SDFG) -> Iterator[tuple[Row, ...]]:
    for loop in every_region_block(sdfg, LoopRegion):
        out = loop.parent_graph.out_edges(loop)
        if len(out) == 1 and isinstance(out[0].dst, LoopRegion):
            yield Row(loop), Row(out[0].dst)


def map_pairs(sdfg: dace.SDFG) -> Iterator[tuple[Row, ...]]:
    """Map pairs of one state that share a data node, and each map with the next map of its scope, in node order.
    Only neighbors are offered unlinked: every pair of a scope would be quadratic (CloudSC lists 20k), and fusing
    neighbors one after another reaches any horizontal fusion."""
    for owner in sdfg.all_sdfgs_recursive():
        for state in owner.states():
            entries = [n for n in state.nodes() if isinstance(n, nodes.MapEntry)]
            linked = {
                frozenset((state.entry_node(into.src), out.dst))
                for access in state.data_nodes()
                for into in state.in_edges(access)
                if isinstance(into.src, nodes.MapExit)
                for out in state.out_edges(access)
                if isinstance(out.dst, nodes.MapEntry)
            }
            for i, a in enumerate(entries):
                scope = state.entry_node(a)
                neighbor = next((b for b in entries[i + 1 :] if state.entry_node(b) is scope), None)
                for b in entries[i + 1 :]:
                    if b is neighbor or frozenset((a, b)) in linked:
                        yield Row(a, state), Row(b, state)


def body_cuts(sdfg: dace.SDFG) -> Iterator[tuple[Row, ...]]:
    for state, entry in map_rows(sdfg):
        body = map_body(state, entry)
        if body is not None:
            yield from ((Row(entry, state), Row(block)) for block in in_order(body.sdfg)[:-1])


def map_loop_pairs(sdfg: dace.SDFG) -> Iterator[tuple[Row, ...]]:
    for state, entry in map_rows(sdfg):
        body = map_body(state, entry)
        if body is not None and isinstance(loop := body.sdfg.nodes()[0], LoopRegion):
            yield Row(entry, state), Row(loop)


def loop_map_pairs(sdfg: dace.SDFG) -> Iterator[tuple[Row, ...]]:
    for loop in every_region_block(sdfg, LoopRegion):
        inside = loop_maps(loop)
        lanes = len(inside) > 1 and lane_axis_of(loop) is not None and not inside_map(loop.sdfg)
        if len(inside) == 1 or lanes:
            yield Row(loop), Row(inside[0], find_state_of_node(loop.sdfg, inside[0]))


def nested_map_pairs(sdfg: dace.SDFG) -> Iterator[tuple[Row, ...]]:
    for owner in sdfg.all_sdfgs_recursive():
        for state in owner.states():
            pairs = OrderedSet(
                (e.src, e.dst)
                for e in state.edges()
                if isinstance(e.src, nodes.MapEntry) and isinstance(e.dst, nodes.MapEntry)
            )
            yield from ((Row(outer, state), Row(inner, state)) for outer, inner in pairs)


def body_map_pairs(sdfg: dace.SDFG) -> Iterator[tuple[Row, ...]]:
    """A map whose body is a nested SDFG of one state holding exactly one map, with that map."""
    for state, entry in map_rows(sdfg):
        body = map_body(state, entry)
        if body is None or len(body.sdfg.nodes()) != 1:
            continue
        inner_state = body.sdfg.nodes()[0]
        if isinstance(inner_state, SDFGState) and len(inside := list(top_level_map_entries(inner_state))) == 1:
            yield Row(entry, state), Row(inside[0], inner_state)


def perfect_loop_pairs(sdfg: dace.SDFG) -> Iterator[tuple[Row, ...]]:
    """Every loop that holds one other loop alone, with that loop."""
    for outer in every_region_block(sdfg, LoopRegion):
        inside = outer.nodes()
        if len(inside) == 1 and isinstance(inside[0], LoopRegion):
            yield Row(outer), Row(inside[0])


def interchange_map_pairs(sdfg: dace.SDFG) -> Iterator[tuple[Row, ...]]:
    yield from nested_map_pairs(sdfg)
    yield from body_map_pairs(sdfg)


def loop_guards(sdfg: dace.SDFG) -> Iterator[tuple[Row, ...]]:
    """The ifs whose first branch ends in one for loop, or is one state of doalls."""
    for cond in every_region_block(sdfg, ConditionalBlock):
        sinks = cond.branches[0][1].sink_nodes() if cond.branches else []
        if len(sinks) == 1 and isinstance(sinks[0], LoopRegion) or match_if_over_maps(cond) is not None:
            yield (Row(cond),)


def guarded_loops(sdfg: dace.SDFG) -> Iterator[tuple[Row, ...]]:
    """The for loops that hold a conditional as one of their top-level blocks."""
    for loop in every_region_block(sdfg, LoopRegion):
        if any(isinstance(block, ConditionalBlock) for block in loop.nodes()):
            yield (Row(loop),)


@dataclass(frozen=True, slots=True)
class PlanContext:
    """What a plan reads besides its rows and its :class:`~tactics.answer_models.Move`: the program a move of the whole
    program rewrites, the folder ``propagate-config`` writes its variants to, the device the rows run on, and whether
    they run inside a persistent kernel."""

    program: dace.SDFG | None = None
    output_dir: Path | None = None
    target: Device = Device.CPU
    in_persistent: bool = False


#: The move made of these rows, or why it is refused. Nothing is mutated.
Planner = Callable[[Sequence[Row], Move, PlanContext], Rewrite | Refused]


@dataclass(frozen=True, slots=True, kw_only=True)
class MoveSpec:
    """One move kind: all of it but its row in :data:`~tactics.stages.categories.MOVES`."""

    #: The transformation it runs, and what it does.
    runs: str
    does: str
    #: The tree rows it takes, in order.
    shape: tuple[type | tuple[type, ...], ...] = ()
    #: The ``apply_move`` arguments it takes besides its labels, in the names ``apply_move`` validates. ``?`` marks one
    #: it may leave out.
    args: tuple[str, ...] = ()
    #: ``None`` for a kind the session applies itself.
    plan: Planner | None = None
    #: The rows :func:`legal_moves` offers it on. ``None`` for a kind the session lists itself.
    candidates: Callable[[dace.SDFG], Iterator[tuple[Row, ...]]] | None = None
    #: Whether listing plans each candidate. Not where there is no value to probe with, where a probe costs too much, or
    #: where the candidates are probed already: those are judged when applied.
    probed: bool = True
    #: Whether it takes one row or more, each of its shape's one row kind.
    variadic: bool = False


def on_rows(plan: Callable[..., Rewrite | Refused]) -> Planner:
    """The planner of a kind that takes no argument besides its rows."""
    return lambda rows, move, context: plan(*rows)


#: Every move kind, in the order ``list_move_kinds`` prints them.
SPECS: dict[str, MoveSpec] = {
    MoveName.FOR_FUSION: MoveSpec(
        shape=(LoopRegion, LoopRegion),
        runs="LoopFusion",
        does="two adjacent loops over the same range become one loop.",
        plan=on_rows(plan_loop_fusion),
        candidates=loop_pairs,
    ),
    MoveName.FOR_FISSION: MoveSpec(
        shape=(LoopRegion,),
        runs="LoopFission",
        does="a loop of independent statement groups becomes one loop per group.",
        plan=on_rows(plan_loop_fission),
        candidates=for_rows,
    ),
    MoveName.DOALL_FUSION: MoveSpec(
        shape=(nodes.MapEntry, nodes.MapEntry),
        runs="MapFusionVertical / OTFMapFusion / MapFusionHorizontal",
        does="two doalls of one state become one: a producer with its consumer (recomputed there if need be), or an independent pair.",
        plan=on_rows(plan_map_fusion),
        candidates=map_pairs,
    ),
    MoveName.DOALL_FISSION: MoveSpec(
        shape=(nodes.MapEntry,),
        runs="MapFission",
        does="a doall becomes one doall per independent group of outputs. Fuse back the pieces that share data "
        "(doall-fusion).",
        plan=on_rows(plan_map_fission),
        candidates=doall_rows,
    ),
    MoveName.SPLIT_DOALL: MoveSpec(
        shape=(nodes.MapEntry,),
        args=("at",),
        runs="split-doall",
        does="one parameter's range is cut at a point, and the two parts sit side by side in the same state.",
        plan=lambda rows, move, context: plan_split_doall(rows[0], move.at),
        candidates=doalls_beside_an_exchange,
        probed=False,
    ),
    MoveName.SUBGRAPH_FISSION: MoveSpec(
        shape=(nodes.MapEntry, ControlFlowBlock),
        runs="SubgraphFission",
        does="a doall whose body holds several states becomes two doalls, cut after the named state.",
        plan=on_rows(plan_subgraph_fission),
        candidates=body_cuts,
    ),
    MoveName.INTERCHANGE_FOR_DOALL: MoveSpec(
        shape=(LoopRegion, nodes.MapEntry),
        runs="MoveLoopIntoMap",
        does="for t: doall i: B becomes doall i: for t: B (the doall goes outside).",
        plan=on_rows(plan_loop_map),
        candidates=loop_map_pairs,
    ),
    MoveName.INTERCHANGE_DOALL_FOR: MoveSpec(
        shape=(nodes.MapEntry, LoopRegion),
        runs="MapLoopInterchange",
        does="doall i: for t: B becomes for t: doall i: B. The loop must be the whole body of the doall.",
        plan=on_rows(plan_map_loop),
        candidates=map_loop_pairs,
    ),
    MoveName.INTERCHANGE_DOALL_DOALL: MoveSpec(
        shape=(nodes.MapEntry, nodes.MapEntry),
        runs="MapInterchange",
        does="a doall trades places with the doall directly inside it.",
        plan=on_rows(plan_map_map),
        candidates=interchange_map_pairs,
    ),
    MoveName.INTERCHANGE_FOR_FOR: MoveSpec(
        shape=(LoopRegion, LoopRegion),
        runs="the header swap of MinimizeAccessStrides, judged by the exact dependences of WavefrontSkew",
        does="for i: for j: B becomes for j: for i: B. The inner loop must be the whole body of the outer one.",
        plan=on_rows(plan_loop_loop),
        candidates=perfect_loop_pairs,
    ),
    MoveName.INLINE_LIBRARY: MoveSpec(
        shape=(nodes.LibraryNode,),
        runs="LibraryNode.expand (pure, else specialize), then canonicalization",
        does="a library call becomes the plain doalls and statements that compute it.",
        plan=on_rows(plan_inline_library),
        candidates=library_rows,
    ),
    MoveName.SET_LIBRARY_IMPLEMENTATION: MoveSpec(
        shape=(nodes.LibraryNode,),
        args=("implementation",),
        runs="LibraryNode.implementation (implementation, one list_moves offers)",
        does="a library call is built through the named implementation.",
        plan=lambda rows, move, context: plan_set_implementation(rows[0], move.implementation),
        candidates=library_rows,
    ),
    MoveName.TILE_DOALL: MoveSpec(
        shape=(nodes.MapEntry,),
        args=("tile_sizes",),
        runs="MapTiling (tile_sizes, one per dimension)",
        does="doall i: B becomes tile doalls over tiles of tile_sizes.",
        plan=lambda rows, move, context: plan_tile_doall(rows[0], move.tile_sizes),
        candidates=doall_rows,
    ),
    MoveName.UNTILE_DOALL: MoveSpec(
        shape=(nodes.MapEntry, nodes.MapEntry),
        runs="UntileLoops (map tile pairs)",
        does="the inverse of tile-doall: a doall over tiles and the one over a tile's points become one.",
        plan=on_rows(plan_untile_doall),
        candidates=tile_pair_rows,
    ),
    MoveName.FLATTEN_DOALLS: MoveSpec(
        shape=(nodes.MapEntry, nodes.MapEntry),
        runs="MapCollapse",
        does="doall i: doall j: B becomes doall (i, j): B, one parallel space.",
        plan=on_rows(plan_flatten_doalls),
        candidates=interchange_map_pairs,
    ),
    MoveName.UNFLATTEN_DOALL: MoveSpec(
        shape=(nodes.MapEntry,),
        runs="MapExpansion",
        does="the inverse of flatten-doalls: doall (i, j): B becomes doall i: doall j: B.",
        plan=on_rows(plan_unflatten_doall),
        candidates=lambda sdfg: top_doalls_where(sdfg, has_many_params),
    ),
    MoveName.DOALL_TO_FOR: MoveSpec(
        shape=(nodes.MapEntry,),
        runs="MapToForLoop",
        does="the outer doall runs in order and the doalls inside stay parallel.",
        plan=on_rows(plan_doall_to_for),
        candidates=lambda sdfg: top_doalls_where(sdfg, has_one_param),
    ),
    MoveName.SNAPSHOT_READS: MoveSpec(
        shape=(nodes.MapEntry,),
        runs="a doall of its own that copies each slice (SnapshotReads)",
        does="a doall that reads a slice another doall writes copies the slice first.",
        plan=on_rows(plan_snapshot_reads),
        candidates=lambda sdfg: top_doalls_where(sdfg, reads_another_doalls_write),
    ),
    MoveName.TILE_FOR: MoveSpec(
        shape=(LoopRegion,),
        args=("tile_sizes",),
        runs="LoopTiling (tile_sizes, one size)",
        does="for i: B becomes a loop over tiles of the given size and a loop over one tile's points.",
        plan=lambda rows, move, context: plan_tile_for(rows[0], move.tile_sizes),
        candidates=for_rows,
    ),
    MoveName.UNTILE_FOR: MoveSpec(
        shape=(LoopRegion,),
        runs="UntileLoops",
        does="the inverse of tile-for: a loop over tiles and the one over a tile's points become one.",
        plan=on_rows(plan_untile_for),
        candidates=for_rows,
    ),
    MoveName.UNROLL_FOR: MoveSpec(
        shape=(LoopRegion,),
        args=("max_iterations?",),
        runs="LoopUnroll (max_iterations, the largest trip count you accept)",
        does="a constant-trip loop becomes one copy of its body per iteration.",
        plan=lambda rows, move, context: plan_unroll_for(rows[0], move.max_iterations),
        candidates=for_rows,
    ),
    MoveName.UNROLL_DOALL: MoveSpec(
        shape=(nodes.MapEntry,),
        args=("max_iterations?",),
        runs="MapUnroll (max_iterations, the largest trip count you accept)",
        does="a constant-range doall becomes one copy of its body per iteration.",
        plan=lambda rows, move, context: plan_unroll_doall(rows[0], move.max_iterations),
        candidates=lambda sdfg: top_doalls_where(sdfg, every_top_doall),
    ),
    MoveName.HOIST_INVARIANT_CODE: MoveSpec(
        shape=(LOOP_ROW,),
        runs="LoopInvariantCodeMotion on this for loop or doall",
        does="statements that use nothing the iterations change run once, before the loop or doall.",
        plan=on_rows(plan_hoist_invariant_code),
        candidates=lambda sdfg: chain(for_rows(sdfg), doall_rows(sdfg)),
    ),
    MoveName.SINK_INVARIANT_CODE: MoveSpec(
        shape=(LOOP_ROW,),
        args=("container",),
        runs="sink_into_loop or sink_into_map (container, the temporary to sink)",
        does="the statements of one temporary move into the loop or doall that reads it, which can open a fusion.",
        plan=lambda rows, move, context: plan_sink_invariant_code(rows[0], move.container),
        candidates=lambda sdfg: (
            rows for rows in chain(for_rows(sdfg), doall_rows(sdfg)) if sinkable_containers(rows[0])
        ),
        probed=False,
    ),
    MoveName.HOIST_INVARIANT_GUARD: MoveSpec(
        shape=(LOOP_ROW,),
        runs="MoveLoopInvariantIfUp on a for loop; hoist_map_invariant_guards on a doall (tried on a copy; lifts "
        "this doall's if only)",
        does="for i: if c: B becomes if c: for i: B, and doall i: if c: B becomes if c: doall i: B.",
        plan=on_rows(plan_hoist_invariant_guard),
        candidates=lambda sdfg: chain(guarded_loops(sdfg), guarded_doalls(sdfg)),
    ),
    MoveName.DROP_IMPLIED_GUARD: MoveSpec(
        shape=(nodes.MapEntry,),
        runs="drop_implied_guard of DaCe's DropImpliedGuards, on this doall's guards only",
        does="doall i: if count != 0 and flag[i]: S becomes doall i: if flag[i]: S.",
        plan=on_rows(plan_drop_implied_guard),
        candidates=lambda sdfg: (
            (Row(guard.guarded, guard.state),)
            for owner in sdfg.all_sdfgs_recursive()
            for guard in {id(g.guarded): g for g in implied_guards(owner)}.values()
        ),
    ),
    MoveName.SINK_INVARIANT_GUARD: MoveSpec(
        shape=(ConditionalBlock,),
        runs="MoveIfIntoLoop on a branch that ends in one for loop; push_if_into_maps on a branch that is one state of "
        "doalls",
        does="the inverse of hoist-invariant-guard: the test runs every iteration.",
        plan=on_rows(plan_sink_invariant_guard),
        candidates=loop_guards,
    ),
    VECTORIZE_DOALL: MoveSpec(
        shape=(nodes.MapEntry,),
        args=("lanes", "isa?"),
        runs="VectorizeMap (lanes: per vectorized dimension, innermost last; isa)",
        does="the innermost doalls run as vector code of the given lanes, for the given isa.",
        plan=lambda rows, move, context: plan_auto_vectorize(rows[0], move.tile_sizes, move.isa),
        candidates=lambda sdfg: top_doalls_where(sdfg, fits_probe_lanes),
        probed=False,
    ),
    LIB_BEFORE: MoveSpec(
        shape=(nodes.CodeNode, ANCHOR_ROW),
        runs="a state of its own, checked against the read and write sets of every block it crosses",
        does="a library call leaves its state for a new state just before the named block.",
        plan=lambda rows, move, context: plan_lib_move(rows[0], rows[1], Place.BEFORE),
        candidates=movable_rows,
    ),
    LIB_AFTER: MoveSpec(
        shape=(nodes.CodeNode, ANCHOR_ROW),
        runs="a state of its own, checked against the read and write sets of every block it crosses",
        does="as lib-before, into a new state just after the named block.",
        plan=lambda rows, move, context: plan_lib_move(rows[0], rows[1], Place.AFTER),
        candidates=movable_rows,
    ),
    LIB_INTO: MoveSpec(
        shape=(nodes.CodeNode, SDFGState),
        runs="the named state, ordered there by its access nodes and empty edges",
        does="a library call joins an existing state beside it, where it can fuse with what is there.",
        plan=lambda rows, move, context: plan_lib_move(rows[0], rows[1], Place.INTO),
        candidates=lambda sdfg: movable_rows(sdfg, states_only=True),
    ),
    SPLIT_BLOCKING: MoveSpec(
        shape=(nodes.CodeNode,),
        runs="Isend / Irecv / nonblocking collective, and Wait",
        does="a blocking communication row becomes the start operation and a Wait after it.",
        plan=on_rows(plan_split_blocking_move),
        candidates=blocking_rows,
    ),
    MoveName.PROPAGATE_CONFIG: MoveSpec(
        args=("config_values",),
        runs="ConfigPropagation (config_values: for each scalar argument or free symbol, the list of values you expect "
        "at run time)",
        does="the program gets one body specialized for each combination of the listed values, and keeps the original for any other.",
        plan=lambda rows, move, context: plan_propagate_config(move.config_values, context),
        candidates=lambda sdfg: iter([()] if configurable(sdfg) else []),
        probed=False,
    ),
    MoveName.SPECIALIZE_SYMBOL: MoveSpec(
        args=("symbol", "value"),
        runs="specialize_variant (symbol: a scalar argument or free symbol; value: the one value it has on every call)",
        does="the program is built for one value of the symbol and has no body for any other.",
        plan=lambda rows, move, context: plan_specialize_symbol(move.symbol, move.value, context),
        candidates=lambda sdfg: iter([()] if configurable(sdfg) else []),
        probed=False,
    ),
    MoveName.EARLY_EXIT: MoveSpec(
        shape=(LoopRegion,),
        args=("condition",),
        runs="a break at the end of the loop's body (condition: a test over scalars, symbols and array elements such "
        "as err < bound or changed[0] == 0; because: why the skipped iterations change nothing beyond the "
        "tolerance)",
        does="for i: B becomes for i: B, if condition: break. A reduction the condition needs (nothing changed) must "
        "already be a scalar of the program: the move builds none.",
        plan=lambda rows, move, context: plan_early_exit(rows[0], move.condition),
        candidates=lambda sdfg: (
            (Row(loop),) for loop in every_region_block(sdfg, LoopRegion) if loop_exit_refusal(loop) is None
        ),
        probed=False,
    ),
    MoveName.EXIT_ON_CONVERGENCE: MoveSpec(
        shape=(LoopRegion,),
        args=("containers?", "tolerance?", "every?"),
        runs="ExitOnConvergence (containers: the arrays watched, none given: all the loop carries. tolerance: the "
        "largest change of an element that counts as none. every: compare in each every-th iteration. because: "
        "needed when not proven)",
        does="the loop breaks after an iteration that changed nothing watched. Proven without a tolerance when all it "
        "carries is watched and the body reads no counter.",
        plan=lambda rows, move, context: plan_exit_on_convergence(rows[0], move.containers, move.tolerance, move.every),
        candidates=lambda sdfg: (
            (Row(loop),)
            for loop in every_region_block(sdfg, LoopRegion)
            if convergence_exit(loop).loop_refusal() is None
        ),
        probed=False,
    ),
    MoveName.COMPRESS_INDICES: MoveSpec(
        args=("containers", "dtype"),
        runs="compress_index_arrays (containers: read-only integer index arrays; dtype: uint8, uint16, int8 or int16)",
        does="index arrays are read narrowed when a range check on the first call finds that every value fits, else as they were.",
    ),
    MoveName.COMPRESS_INDICES_ASSUMED: MoveSpec(
        args=("containers", "dtype"),
        runs="narrow_index_arrays (containers: read-only integer index arrays; dtype: uint8, uint16, int8 or int16; "
        "because: why every value fits)",
        does="the index arrays are read narrowed, with no check and no other body.",
    ),
    MoveName.SET_FP_MODE: MoveSpec(
        args=("scope", "fp_mode"),
        runs=f"the compiler's floating-point flags of one kernel (scope; fp_mode: {', '.join(FpMode)})",
        does="the kernel is built in that mode only.",
    ),
    MoveName.CHANGE_PRECISION: MoveSpec(
        args=("container", "dtype"),
        runs="a new element type of one array (container; dtype: float64, float32, float16): an internal one, or an argument",
        does="the array is stored, read and written in dtype.",
    ),
    MoveName.PERSISTENT_KERNEL: MoveSpec(
        shape=(RUN_ROW,),
        args=("scope",),
        runs="MegakernelLoops (consecutive rows inside scope, the kernel)",
        does="consecutive rows of one kernel run as one persistent kernel.",
        variadic=True,
    ),
    MoveName.RUN_ON_CPU: MoveSpec(
        runs="the placement of kernels (labels: kernel names)",
        does="the kernels run on the CPU, as OpenMP code.",
        variadic=True,
    ),
    MoveName.RUN_ON_GPU: MoveSpec(
        runs="the placement of kernels (labels: kernel names)",
        does="the kernels run on the GPU. Every other kernel keeps its device.",
        variadic=True,
    ),
    MoveName.RUN_ON_CPU_PERSISTENT: MoveSpec(
        runs="MegakernelLoops over kernels (labels: kernel names, consecutive in one region)",
        does="the longest chain of doalls and loops in a kernel runs as one persistent kernel on the CPU.",
        variadic=True,
    ),
    MoveName.RUN_ON_GPU_PERSISTENT: MoveSpec(
        runs="MegakernelLoops over kernels (labels: kernel names, consecutive in one region)",
        does="as run-on-cpu-persistent, on the GPU.",
        variadic=True,
    ),
    RELAYOUT: MoveSpec(
        args=("operation",),
        runs="relayout's apply_requests (operation: one layout operation of the bench's requests on an array argument)",
        does="the program works on the argument as the operation lays it out.",
    ),
    COMPLEX_TO_REAL: MoveSpec(
        runs="relayout's split_complex, on every complex array",
        does="complex data is stored as real and imaginary arrays, and a complex product runs as real products.",
    ),
    LIFT_TRANSIENT: MoveSpec(
        shape=(nodes.MapEntry,),
        args=("container",),
        runs="lift_one of LiftTransients (container: the temporary of the doall's body)",
        does="a temporary the doall's body allocates moves out to the program, one slab per iteration.",
        plan=lambda rows, move, context: plan_lift_transient(rows[0], move.container),
        candidates=lift_rows,
        probed=False,
    ),
    PRIVATIZE_TRANSIENT: MoveSpec(
        args=("container",),
        runs="privatize_transient of PrivatizeTransients (container: the program's temporary)",
        does="the inverse of lift-transient: the temporary moves into the one doall body that uses it.",
    ),
    SET_LIFETIME: MoveSpec(
        args=("container", "lifetime"),
        runs="set_lifetime (container; lifetime: scope, program or persistent)",
        does="the temporary is allocated per scope, once per call, or once across calls.",
    ),
    MoveName.ROLLBACK: MoveSpec(
        runs="the session's history (the last 8 changes)",
        does="back to the program before the last move or default stage.",
    ),
    MoveName.STAGE_LOADS_SHARED: MoveSpec(
        shape=(nodes.MapEntry,),
        args=("block",),
        runs="StageLoadsThroughSharedMemory (block: the thread block)",
        does="a GPU kernel runs one thread block per tile, staging reused tiles in shared memory.",
        plan=lambda rows, move, context: plan_stage_loads_shared(rows[0], move.tile_sizes),
        candidates=lambda sdfg: ((Row(e, st),) for st, e in map_rows(sdfg) if is_kernel(st, e)),
    ),
    MoveName.COPY_TO_TMA: MoveSpec(
        shape=(nodes.MapEntry,),
        runs="CopyLibraryNode implementation MemoryEngineBulk",
        does="staged tile copies go through the TMA unit.",
        plan=on_rows(plan_copy_to_tma),
        candidates=lambda sdfg: (
            (Row(e, st),) for st, e in map_rows(sdfg) if is_kernel(st, e) and kernel_copies(st, e)
        ),
    ),
    MoveName.SET_PIPELINE_DEPTH: MoveSpec(
        shape=(LoopRegion,),
        args=("depth?",),
        runs="LoopRegion.pipeline_depth, lowered by LowerMultipleBuffering (depth: the stages)",
        does="a kernel loop's staged loads run as a pipeline of depth stages.",
        plan=lambda rows, move, context: plan_set_pipeline_depth(rows[0], move.depth),
        candidates=lambda sdfg: (
            row
            for row in for_rows(sdfg)
            if in_gpu_kernel(row[0].loop()) and find_staged_buffers(row[0].loop(), row[0].obj.sdfg)[0]
        ),
    ),
    MoveName.SKEW_WAVEFRONT: MoveSpec(
        shape=(LoopRegion,),
        args=("tile_sizes?",),
        runs="WavefrontSkew (tile_sizes, optional: the extents along the loop and along the diagonal)",
        does="a wavefront nest becomes a sequential loop over diagonals, each run as a doall.",
        plan=lambda rows, move, context: plan_skew_wavefront(rows[0], move.tile_sizes, context.target),
        candidates=for_rows,
    ),
    MoveName.FOR_TO_DOALL: MoveSpec(
        shape=(LoopRegion,),
        args=("force?",),
        runs="LoopToMap (force, optional)",
        does="for i: B becomes doall i: B where DaCe proves independence (force vouches for the arrays).",
        plan=lambda rows, move, context: plan_for_to_doall(rows[0], move.force),
        candidates=for_rows,
    ),
    MoveName.SET_SCHEDULE_CPU: MoveSpec(
        shape=(nodes.MapEntry,),
        args=("scope", "schedule", "chunk?", "threads?"),
        runs="the map's OpenMP schedule (schedule, chunk and threads; in a CPU kernel only)",
        does="an outermost doall of a kernel runs under the schedule, chunk and team size.",
        plan=lambda rows, move, context: plan_set_schedule_cpu(
            rows[0], move.schedule, move.chunk, move.threads, context.in_persistent
        ),
        candidates=lambda sdfg: ((Row(e, st),) for st, e in map_rows(sdfg) if not in_doall(e, st)),
        probed=False,
    ),
    MoveName.SET_SCHEDULE_GPU: MoveSpec(
        shape=(nodes.MapEntry,),
        args=("scope", "block?", "schedule?", "chunk?"),
        runs="the kernel's thread block (gpu_block_size), or the schedule of a doall inside it (in a GPU kernel only)",
        does="block sets the threads of one block, and a doall inside it takes sequential, static, dynamic or guided.",
        candidates=lambda sdfg: ((Row(e, st),) for st, e in map_rows(sdfg) if gpu_role(st, e) is not None),
        probed=False,
    ),
}
#: The kinds :func:`legal_moves` lists after the others, in this order. ``split-doall`` it lists first.
LISTED_LAST = (
    LIFT_TRANSIENT,
    MoveName.FOR_TO_DOALL,
    MoveName.EARLY_EXIT,
    MoveName.EXIT_ON_CONVERGENCE,
    MoveName.SET_SCHEDULE_CPU,
    MoveName.SET_SCHEDULE_GPU,
)
#: Every move kind, in the order :func:`legal_moves` lists their matches.
LISTED = OrderedSet([MoveName.SPLIT_DOALL, *(kind for kind in SPECS if kind not in LISTED_LAST), *LISTED_LAST])


def move_kinds() -> list[MoveKind]:
    """Every move kind, in :data:`SPECS` order."""
    return [
        MoveKind(
            kind=kind,
            rows=tuple(ROW_KEYWORDS[t] for t in spec.shape) + (("...",) if spec.variadic else ()),
            runs=spec.runs,
            does=spec.does,
            args=spec.args,
            category=category_of(kind),
            device=MOVES[kind].device or "both",
            reach=MOVES[kind].reach,
            legality=MOVES[kind].legality,
            inverse=INVERSE.get(kind),
        )
        for kind, spec in SPECS.items()
    ]


def shape_refusal(kind: str, rows: Sequence[Row]) -> Refused | None:
    """Why ``rows`` cannot make a move of ``kind``: a row of the wrong kind. ``None`` when every row fits."""
    shape = SPECS[kind].shape
    for row, wanted in zip(rows, shape):
        if not isinstance(row.obj, wanted):
            expected = ", ".join(ROW_KEYWORDS[t] for t in shape)
            return Refused(
                f"{kind} takes ({expected}); {tree_label(row.obj)!r} is a {type(row.obj).__name__}.",
                Refusal.WRONG_ROW_KIND,
            )
    return None


def plan_move(move: Move, rows: Sequence[Row], context: PlanContext = PlanContext()) -> Rewrite | Refused:
    """``move`` made of ``rows``, or why it is refused. Nothing is mutated. The labels of ``move`` are not read, and a
    sized kind takes its sizes as ``tile_sizes`` (:func:`chosen_sizes`)."""
    plan = SPECS[move.kind].plan
    assert plan is not None, f"the session applies {move.kind} itself"
    return shape_refusal(move.kind, rows) or plan(rows, move, context)


def legal_moves(
    sdfg: dace.SDFG, kind: str | None = None, target: Device = Device.CPU
) -> list[tuple[str, tuple[str, ...]]]:
    """``(kind, labels)`` of every legal move right now, of ``kind`` or of every kind.

    :raises ValueError: ``kind`` is not a move kind.
    """
    found: OrderedSet[tuple[str, tuple[str, ...]]] = OrderedSet([])
    for name in list(LISTED) if kind is None else [check_kind(kind)]:
        spec = SPECS[name]
        if spec.candidates is None:
            continue
        for rows in spec.candidates(sdfg):
            labels = tuple(tree_label(obj) for obj, scope in rows)
            if not spec.probed:
                found.add((name, labels))
                continue
            try:
                sizes, implementation = probe_sizes(name, rows), probe_implementation(name, rows)
                move = Move(kind=name, labels=labels, tile_sizes=sizes, implementation=implementation)
                probe = plan_move(move, rows, PlanContext(target=target))
            except CRASHES as err:  # a check that raises on one candidate hides only that candidate
                print(f"tactics: {name} {list(labels)} is not listed: {type(err).__name__}: {err}", file=sys.stderr)
                continue
            if isinstance(probe, Rewrite):
                found.add((name, labels))
    return list(found)
