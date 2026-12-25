# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage 2: fusion, fission and interchange moves on the tree rows labels name, judged and applied by DaCe's own
transformations, and the symbolic work and depth of a scope."""

from __future__ import annotations

import copy
import sys
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from itertools import chain
from math import prod
from pathlib import Path
from typing import Any, TypedDict, cast

import dace
import sympy
from dace import dtypes, subsets, symbolic_facts
from dace.data import Scalar
from dace.libraries.standard.nodes.copy import CopyLibraryNode
from dace.libraries.standard.nodes.copy.common import memory_engine_bulk_reason
from dace.libraries.standard.nodes.external_call import external_calls
from dace.sdfg import nodes
from dace.sdfg.graph import MultiConnectorEdge, SubgraphView
from dace.sdfg.performance_evaluation import work_depth
from dace.sdfg.propagation import propagate_memlets_sdfg, propagate_memlets_state
from dace.sdfg.scope import is_devicelevel_gpu
from dace.sdfg.state import (
    BreakBlock,
    ConditionalBlock,
    ContinueBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    ReturnBlock,
    SDFGState,
)
from dace.sdfg.utils import prune_stale_symbol_mappings, set_nested_sdfg_parent_references, weakly_connected_component
from dace.subsets import Range
from dace.transformation.dataflow import PruneConnectors
from dace.transformation.dataflow.map_collapse import MapCollapse
from dace.transformation.dataflow.map_expansion import MapExpansion
from dace.transformation.dataflow.map_fission import MapFission
from dace.transformation.dataflow.map_for_loop import MapToForLoop
from dace.transformation.dataflow.map_fusion_horizontal import MapFusionHorizontal
from dace.transformation.dataflow.map_fusion_vertical import MapFusionVertical
from dace.transformation.dataflow.map_interchange import MapInterchange
from dace.transformation.dataflow.map_unroll import MapUnroll
from dace.transformation.dataflow.otf_map_fusion import OTFMapFusion
from dace.transformation.dataflow.tiling import MapTiling
from dace.transformation.dataflow.trivial_map_elimination import TrivialMapElimination
from dace.transformation.helpers import nest_state_subgraph
from dace.transformation.interstate import InlineSDFG, MapLoopInterchange, SubgraphFission
from dace.transformation.interstate.loop_fusion import LoopFusion
from dace.transformation.interstate.loop_tiling import LoopTiling
from dace.transformation.interstate.loop_to_map import LoopToMap
from dace.transformation.interstate.loop_unroll import LoopUnroll
from dace.transformation.interstate.move_loop_into_map import MoveLoopIntoMap, analyze_lanes, single_map_body
from dace.transformation.interstate.move_loop_invariant_if_up import MoveLoopInvariantIfUp, match_loop
from dace.transformation.interstate.state_fusion import StateFusion
from dace.transformation.pass_pipeline import Pipeline
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.canonicalize.guards import hoist_candidates, hoist_map_invariant_guards
from dace.transformation.passes.canonicalize.untile_loops import (
    MapTilePair,
    UntileLoops,
    eliminate_pinned_maps,
    enclosing_loop_variables,
    exact_bounds,
    map_tile_pairs,
    untile_map_pair,
)
from dace.transformation.passes.config_propagation import ConfigPropagation, check_specializable, specialize_variant
from dace.transformation.passes.cpu_specialization.interchange_loops_into_lane_maps import lane_axis_of
from dace.transformation.passes.dead_dataflow_elimination import DeadDataflowElimination
from dace.transformation.passes.drop_implied_guards import ImpliedGuard, drop_implied_guard, implied_guards
from dace.transformation.passes.gpu_specialization.block_tile_kernels import is_kernel
from dace.transformation.passes.gpu_specialization.stage_thread_block_data import StageLoadsThroughSharedMemory
from dace.transformation.passes.loop_fission import LoopFission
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
from dace.transformation.transformation import PatternTransformation
from ordered_set import OrderedSet

from tactics.answer_models import DEFAULT_ISA, PROBE_PIPELINE_DEPTH, PROBE_UNROLL, Legality, MoveKind
from tactics.ir.comm import comm_class
from tactics.ir.extract import detach, detached_twin, extract_cfg_nest, extract_map_nest, find_state_of_node, state_twin
from tactics.ir.introspect import Row
from tactics.ir.loops import at_full_count
from tactics.ir.names import in_order, inside_map, is_call, top_level_map_entries
from tactics.records import CRASHES, Refusal, Refused
from tactics.stages.categories import INVERSE, MOVES, MoveName, category_of
from tactics.stages.convergence import ExitOnConvergence
from tactics.stages.early_exit import Unreadable, add_exit, has_exit, loop_exit_refusal, parse_condition
from tactics.stages.expand import expand_library, expansion, set_implementation
from tactics.stages.layout import COMPLEX_TO_REAL, RELAYOUT
from tactics.stages.lib_motion import (
    LIB_AFTER,
    LIB_BEFORE,
    LIB_INTO,
    SPLIT_BLOCKING,
    effect_of,
    library_call_row,
    movable_rows,
    plan_lib_motion,
    plan_split_blocking,
    split_at,
    split_blocking_refusal,
    split_refusal,
)
from tactics.stages.loop_interchange import interchange_refusal, swap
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


@dataclass(frozen=True, slots=True)
class Rewrite:
    """A legal move. ``commit`` applies it and ``name`` is the transformation that runs. For a kind that is checked or
    assumed by its arguments, ``legality`` is what this one is, and ``unproven`` says why it is assumed."""

    name: str
    commit: Callable[[], object]
    legality: Legality | None = None
    unproven: str = ""


#: The move kind that turns a library call into maps, which the session then canonicalizes.
INLINE_LIBRARY = MoveName.INLINE_LIBRARY
#: The move kind that picks a library call's implementation. It takes ``implementation``.
SET_IMPLEMENTATION = MoveName.SET_LIBRARY_IMPLEMENTATION
#: The move kind, on no row, that specializes the program for argument values. It takes ``config_values``.
PROPAGATE_CONFIG = MoveName.PROPAGATE_CONFIG
#: The move kind, on no row, that fixes one argument or free symbol to one value and keeps no body for any other. It
#: is assumed and takes ``symbol`` and ``value``.
SPECIALIZE_SYMBOL = MoveName.SPECIALIZE_SYMBOL
#: The move kind that leaves a sequential loop once ``condition`` holds. It is assumed.
EARLY_EXIT = MoveName.EARLY_EXIT
#: The move kind that leaves a sequential loop once what it carries stops changing. Checked or assumed.
EXIT_ON_CONVERGENCE = MoveName.EXIT_ON_CONVERGENCE
#: The move kind, on no row, that narrows read-only integer index arrays and keeps the original body for when a first-call
#: range check finds a value that does not fit. It takes ``containers`` and ``dtype``.
COMPRESS_INDICES = MoveName.COMPRESS_INDICES
#: The move kind, on no row, that narrows the same arrays with no check and no other body, on the agent's word that every
#: value fits. It takes ``containers``, ``dtype`` and ``because``.
COMPRESS_INDICES_ASSUMED = MoveName.COMPRESS_INDICES_ASSUMED
#: The move, on no row, that fixes the program's floating-point mode. It takes ``fp_mode``.
SET_FP_MODE = MoveName.SET_FP_MODE
#: The move that runs consecutive rows of kernel ``scope`` (for loops, states, doalls for their states) as one
#: persistent kernel. It takes one row or more.
PERSISTENT_KERNEL = MoveName.PERSISTENT_KERNEL
#: The moves of the scopes phase that place kernels, named by their labels: on the CPU or the GPU, and the persistent
#: forms, which run the kernels named (consecutive ones merged into one) as one persistent kernel there.
RUN_ON_CPU = MoveName.RUN_ON_CPU
RUN_ON_GPU = MoveName.RUN_ON_GPU
RUN_ON_CPU_PERSISTENT = MoveName.RUN_ON_CPU_PERSISTENT
RUN_ON_GPU_PERSISTENT = MoveName.RUN_ON_GPU_PERSISTENT
RUN_ON_KINDS = frozenset({RUN_ON_CPU, RUN_ON_GPU, RUN_ON_CPU_PERSISTENT, RUN_ON_GPU_PERSISTENT})
#: The move, on no row, that stores one internal array in another floating-point type. It takes ``container`` and
#: ``dtype``.
CHANGE_PRECISION = MoveName.CHANGE_PRECISION
#: The move kind, on no row, that takes the last change back. The session keeps the programs it returns to.
ROLLBACK = MoveName.ROLLBACK
#: The move kind that turns a sequential loop into a doall. It takes ``force``.
FOR_TO_DOALL = MoveName.FOR_TO_DOALL
#: What a forced ``for-to-doall`` answers as the transformation that ran.
FORCED_LOOP_TO_MAP = "LoopToMap, forced: the compiler did not prove the iterations independent"
#: The move kind that sets the OpenMP schedule of a doall inside a kernel placed on the CPU.
SET_SCHEDULE_CPU = MoveName.SET_SCHEDULE_CPU
#: The schedules ``set-schedule-cpu`` takes, by the name the agent sends.
CPU_SCHEDULES = {
    "default": dtypes.OMPScheduleType.Default,
    "static": dtypes.OMPScheduleType.Static,
    "dynamic": dtypes.OMPScheduleType.Dynamic,
    "guided": dtypes.OMPScheduleType.Guided,
}
#: The move kind that sets the thread block of a GPU kernel, or how the block's threads share a doall inside it.
SET_SCHEDULE_GPU = MoveName.SET_SCHEDULE_GPU
#: The move kind that copies a staged kernel's tiles with the TMA unit.
COPY_TO_TMA = MoveName.COPY_TO_TMA
#: The move kind that pipelines a kernel loop's staged loads over ``depth`` buffers.
SET_PIPELINE_DEPTH = MoveName.SET_PIPELINE_DEPTH
#: The schedules ``set-schedule-gpu`` takes on a doall inside a kernel, as DaCe schedules. ``guided`` is the dynamic
#: queue with batches that halve (the map's ``omp_schedule``).
GPU_INNER_SCHEDULES = {
    "sequential": dtypes.ScheduleType.Sequential,
    "static": dtypes.ScheduleType.GPU_ThreadBlock,
    "dynamic": dtypes.ScheduleType.GPU_ThreadBlock_Dynamic,
    "guided": dtypes.ScheduleType.GPU_ThreadBlock_Dynamic,
}
#: The schedules of ``set-schedule-gpu`` that run a shared queue and take a ``chunk``.
GPU_QUEUE_SCHEDULES = ("dynamic", "guided")
#: The most threads a block has on every GPU Tactics targets.
MAX_BLOCK_THREADS = 1024
#: Dimensions of a GPU thread block: a shorter block reads as CUDA reads dim3, the missing sizes 1.
MAX_BLOCK_DIMS = 3
#: The move kinds that work only inside a kernel (a scope): a schedule belongs to the device it is placed on.
SCOPE_KINDS = frozenset({SET_SCHEDULE_CPU, SET_SCHEDULE_GPU})
#: The move kind that skews a loop nest into a wavefront: a sequential diagonal loop over a doall per diagonal.
SKEW_WAVEFRONT = MoveName.SKEW_WAVEFRONT
#: The move kind that runs the loop-invariant statements of a for loop or a doall once, before it.
HOIST_INVARIANT_CODE = MoveName.HOIST_INVARIANT_CODE
#: The move kind that moves a for loop's or a doall's invariant guard above it: ``if c`` then runs once.
HOIST_INVARIANT_GUARD = MoveName.HOIST_INVARIANT_GUARD
#: The move kind that drops a doall's ``count != 0`` guard its own flag already implies (Fortran's early exit).
DROP_IMPLIED_GUARD = MoveName.DROP_IMPLIED_GUARD
#: The move kind that moves an if into the for loop or doalls it guards, the inverse of :data:`HOIST_INVARIANT_GUARD`.
SINK_INVARIANT_GUARD = MoveName.SINK_INVARIANT_GUARD
#: The move kind that moves the statements computing one temporary into the for loop or doall that reads it, the
#: inverse of :data:`HOIST_INVARIANT_CODE`. It takes ``container``.
SINK_INVARIANT_CODE = MoveName.SINK_INVARIANT_CODE
#: Cuts a doall's range in two at ``at``, the parts in two states in order.
SPLIT_DOALL = MoveName.SPLIT_DOALL

#: A row a move takes as either a for loop or a doall.
LOOP_ROW = (LoopRegion, nodes.MapEntry)
#: A row of a persistent run: a for loop, a state, or a doall standing for its state.
RUN_ROW = (LoopRegion, SDFGState, nodes.MapEntry)
#: Where a call moves to: a block, or a doall whose state splits next to it.
ANCHOR_ROW = (ControlFlowBlock, nodes.MapEntry)

#: Every move kind, with the tree rows it takes in order.
MOVE_SHAPES: dict[str, tuple[type | tuple[type, ...], ...]] = {
    "for-fusion": (LoopRegion, LoopRegion),
    "for-fission": (LoopRegion,),
    "doall-fusion": (nodes.MapEntry, nodes.MapEntry),
    "doall-fission": (nodes.MapEntry,),
    SPLIT_DOALL: (nodes.MapEntry,),
    "subgraph-fission": (nodes.MapEntry, ControlFlowBlock),
    "interchange-for-doall": (LoopRegion, nodes.MapEntry),
    "interchange-doall-for": (nodes.MapEntry, LoopRegion),
    "interchange-doall-doall": (nodes.MapEntry, nodes.MapEntry),
    "interchange-for-for": (LoopRegion, LoopRegion),
    INLINE_LIBRARY: (nodes.LibraryNode,),
    SET_IMPLEMENTATION: (nodes.LibraryNode,),
    "tile-doall": (nodes.MapEntry,),
    "untile-doall": (nodes.MapEntry, nodes.MapEntry),
    "flatten-doalls": (nodes.MapEntry, nodes.MapEntry),
    "unflatten-doall": (nodes.MapEntry,),
    "doall-to-for": (nodes.MapEntry,),
    "snapshot-reads": (nodes.MapEntry,),
    "tile-for": (LoopRegion,),
    "untile-for": (LoopRegion,),
    "unroll-for": (LoopRegion,),
    "unroll-doall": (nodes.MapEntry,),
    HOIST_INVARIANT_CODE: (LOOP_ROW,),
    SINK_INVARIANT_CODE: (LOOP_ROW,),
    HOIST_INVARIANT_GUARD: (LOOP_ROW,),
    DROP_IMPLIED_GUARD: (nodes.MapEntry,),
    SINK_INVARIANT_GUARD: (ConditionalBlock,),
    VECTORIZE_DOALL: (nodes.MapEntry,),
    LIB_BEFORE: (nodes.CodeNode, ANCHOR_ROW),
    LIB_AFTER: (nodes.CodeNode, ANCHOR_ROW),
    LIB_INTO: (nodes.CodeNode, SDFGState),
    SPLIT_BLOCKING: (nodes.CodeNode,),
    PROPAGATE_CONFIG: (),
    SPECIALIZE_SYMBOL: (),
    EARLY_EXIT: (LoopRegion,),
    EXIT_ON_CONVERGENCE: (LoopRegion,),
    COMPRESS_INDICES: (),
    COMPRESS_INDICES_ASSUMED: (),
    SET_FP_MODE: (),
    CHANGE_PRECISION: (),
    PERSISTENT_KERNEL: (RUN_ROW,),
    RUN_ON_CPU: (),
    RUN_ON_GPU: (),
    RUN_ON_CPU_PERSISTENT: (),
    RUN_ON_GPU_PERSISTENT: (),
    RELAYOUT: (),
    COMPLEX_TO_REAL: (),
    LIFT_TRANSIENT: (nodes.MapEntry,),
    PRIVATIZE_TRANSIENT: (),
    SET_LIFETIME: (),
    ROLLBACK: (),
    "stage-loads-shared": (nodes.MapEntry,),
    COPY_TO_TMA: (nodes.MapEntry,),
    SET_PIPELINE_DEPTH: (LoopRegion,),
    SKEW_WAVEFRONT: (LoopRegion,),
    FOR_TO_DOALL: (LoopRegion,),
    SET_SCHEDULE_CPU: (nodes.MapEntry,),
    SET_SCHEDULE_GPU: (nodes.MapEntry,),
}

#: The move kinds that rewrite a GPU kernel's offloaded body, inside a scope placed on the GPU.
DEVICE_KINDS = frozenset({"stage-loads-shared", COPY_TO_TMA, SET_PIPELINE_DEPTH})


#: The move kinds listed with probe sizes: one positive size per dimension of the kernel, in its order (for
#: ``stage-loads-shared``, the thread block: one size per dimension, at most three).
SIZED = frozenset({"tile-doall", "tile-for", "stage-loads-shared"})
#: The size a sized move is checked at when it is listed. The agent passes its own to apply it.
PROBE_TILE = 32
#: The smallest tile size: 1 leaves a dimension untiled.
MIN_TILE_SIZE = 1
#: The smallest size that tiles a dimension, stages a pipeline, or expands a doall: below it nothing is tiled.
MIN_TILING_SIZE = 2
#: The smallest OpenMP chunk: one iteration a round.
MIN_CHUNK_SIZE = 1
#: The smallest OpenMP team: one thread.
MIN_TEAM_SIZE = 1
#: The smallest chunk a queued GPU schedule takes in one round: 0 takes a whole range.
MIN_QUEUE_CHUNK = 0
#: How many tile extents ``skew-wavefront`` takes: along the skewed loop, and along the diagonal.
SKEW_TILE_DIMS = 2
#: The move kinds whose sizes are vector lanes (``lanes``), and those whose sizes are a GPU thread block (``block``).
#: every other sized kind takes ``tile_sizes``. One argument name, one meaning.
LANED = frozenset({VECTORIZE_DOALL})
BLOCKED = frozenset({"stage-loads-shared", SET_SCHEDULE_GPU})


def sizes_for(
    kind: str, tile_sizes: Sequence[int] = (), lanes: Sequence[int] = (), block: Sequence[int] = ()
) -> tuple[str, tuple[int, ...] | Refused]:
    """The sizes argument ``kind`` takes and the sizes it was given: ``(name, sizes)``, or ``(name, Refused)`` when
    another sizes argument carries sizes."""
    wanted = size_argument(kind)
    given = {"tile_sizes": tuple(tile_sizes), "lanes": tuple(lanes), "block": tuple(block)}
    wrong = [name for name, sizes in given.items() if sizes and name != wanted]
    if wrong:
        return wanted, Refused(f"{kind} takes its sizes as {wanted}, not {', '.join(wrong)}.", Refusal.ARGUMENT)
    return wanted, given[wanted]


def size_argument(kind: str) -> str:
    """The name of the sizes argument ``kind`` takes: ``lanes``, ``block`` or ``tile_sizes``."""
    return "lanes" if kind in LANED else "block" if kind in BLOCKED else "tile_sizes"


class SizeArguments(TypedDict, total=False):
    """The one sizes keyword argument a move takes (:func:`size_argument`), for ``apply_move(**...)``."""

    tile_sizes: tuple[int, ...]
    lanes: tuple[int, ...]
    block: tuple[int, ...]


def size_arguments(kind: str, sizes: Sequence[int]) -> SizeArguments:
    """``sizes`` as the keyword argument ``kind`` takes."""
    if kind in LANED:
        return {"lanes": tuple(sizes)}
    if kind in BLOCKED:
        return {"block": tuple(sizes)}
    return {"tile_sizes": tuple(sizes)}


def chosen_sizes(
    kind: str, tile_sizes: Sequence[int], lanes: Sequence[int], block: Sequence[int]
) -> tuple[int, ...] | Refused:
    """The sizes ``kind`` was given, from the one argument it takes. Refused when another one carries sizes."""
    kind_name, sizes = sizes_for(kind, tile_sizes, lanes, block)
    return sizes


#: Move kinds renamed since runs were journaled: old name -> current one.
RENAMED_KINDS = {
    "collapse-doalls": "flatten-doalls",
    "expand-doall": "unflatten-doall",
    "expand-library": "inline-library",
    "auto-vectorize-scope": "vectorize-doall",
    "hoist-invariant-for": "hoist-invariant-code",
    "hoist-invariant-doall": "hoist-invariant-code",
}


def journaled_arguments(arguments: dict[str, Any]) -> dict[str, Any]:
    """A journaled move's arguments in today's names: a renamed kind, and sizes under the argument the kind takes."""
    kind = arguments.get("kind")
    if not isinstance(kind, str):
        return arguments
    current = RENAMED_KINDS.get(kind, kind)
    upgraded = {**arguments, "kind": current}
    wanted = size_argument(current)
    if wanted != "tile_sizes" and upgraded.get("tile_sizes"):
        upgraded[wanted] = upgraded.pop("tile_sizes")
    return upgraded


#: The move kinds that take ``max_iterations``: the largest trip count the agent accepts to unroll.
UNROLLS = frozenset({"unroll-for", "unroll-doall"})

#: Kind -> the ``apply_move`` arguments it takes besides its labels, in the names ``apply_move`` validates (sizes by
#: :func:`size_argument`). ``?`` marks one the kind may leave out. A test keeps the keys those of :data:`MOVE_SHAPES`
#: and every name a parameter of ``Session.apply_move``.
MOVE_ARGS: dict[str, tuple[str, ...]] = {
    **dict.fromkeys(MOVE_SHAPES, ()),
    **{kind: (size_argument(kind),) for kind in ("tile-doall", "tile-for", "stage-loads-shared", SKEW_WAVEFRONT)},
    **dict.fromkeys(UNROLLS, ("max_iterations?",)),
    VECTORIZE_DOALL: ("lanes", "isa?"),
    SET_IMPLEMENTATION: ("implementation",),
    PROPAGATE_CONFIG: ("config_values",),
    SPECIALIZE_SYMBOL: ("symbol", "value"),
    EARLY_EXIT: ("condition",),
    EXIT_ON_CONVERGENCE: ("containers?", "tolerance?", "every?"),
    COMPRESS_INDICES: ("containers", "dtype"),
    COMPRESS_INDICES_ASSUMED: ("containers", "dtype"),
    CHANGE_PRECISION: ("container", "dtype"),
    SET_FP_MODE: ("scope", "fp_mode"),
    RELAYOUT: ("operation",),
    FOR_TO_DOALL: ("force?",),
    SINK_INVARIANT_CODE: ("container",),
    LIFT_TRANSIENT: ("container",),
    PRIVATIZE_TRANSIENT: ("container",),
    SET_LIFETIME: ("container", "lifetime"),
    SPLIT_DOALL: ("at",),
    SET_PIPELINE_DEPTH: ("depth?",),
    PERSISTENT_KERNEL: ("scope",),
    SET_SCHEDULE_CPU: ("scope", "schedule", "chunk?", "threads?"),
    SET_SCHEDULE_GPU: ("scope", "block?", "schedule?", "chunk?"),
}


def probe_sizes(kind: str, rows: Sequence[Row]) -> tuple[int, ...]:
    """The tile sizes :func:`legal_moves` checks a sized move with: :data:`PROBE_TILE` in every dimension. The lanes
    ``vectorize-doall`` is listed with."""
    if kind == VECTORIZE_DOALL:
        return (DEFAULT_LANES,)
    if kind not in SIZED:
        return ()
    head = rows[0][0]
    dims = len(head.map.params) if isinstance(head, nodes.MapEntry) else 1
    return (PROBE_TILE,) * (min(dims, MAX_BLOCK_DIMS) if kind == "stage-loads-shared" else dims)


def probe_implementation(kind: str, rows: Sequence[Row]) -> str | None:
    """The implementation :func:`legal_moves` checks :data:`SET_IMPLEMENTATION` with: any the node has. The session
    lists one move per implementation it may take."""
    if kind != SET_IMPLEMENTATION:
        return None
    return next(iter(cast(nodes.LibraryNode, rows[0][0]).implementations), None)


STATE_BARRIER = Refused(
    "nests are in different states, a control-flow dependency map fusion never crosses; fuse the loops around "
    "them, or define one scope over their blocks.",
    Refusal.WRONG_ROW_KIND,
)
LOOP_FISSION_REFUSED = Refused(
    "blocked by LoopFission: the loop body has no two independent statement groups.", Refusal.DEPENDENCE
)
MAP_FISSION_REFUSED = Refused(
    "blocked by MapFission: the map body is not one nested SDFG with independent output groups.", Refusal.DEPENDENCE
)
MAP_INTERCHANGE_REFUSED = Refused(
    "blocked by MapInterchange: the inner range reads the outer parameter, or the outer map holds more than the "
    "inner map.",
    Refusal.DEPENDENCE,
)
LOOP_INTO_MAP_REFUSED = Refused(
    "blocked by MoveLoopIntoMap: the loop bounds are not analyzable, the body is more than one state around the map, "
    "or a dependence would cross map iterations once the map is outer.",
    Refusal.DEPENDENCE,
)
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
SUBGRAPH_FISSION_REFUSED = Refused(
    "blocked by SubgraphFission: the body branches, the edge after the cut assigns or branches, or MapFission "
    "refuses (a half holds a conditional, or an interstate assignment reads a map parameter).",
    Refusal.DEPENDENCE,
)

MAP_IF_REFUSED = "blocked by hoist_map_invariant_guards: {map} holds no if that reads neither its parameters nor what its body writes."


def tree_label(obj: Any) -> str:
    """The label a tree row prints for ``obj``."""
    return str(obj.map.label if isinstance(obj, (nodes.MapEntry, nodes.MapExit)) else obj.label)


def check_kind(kind: str) -> str:
    if kind not in MOVE_SHAPES:
        # not the whole table: it names kinds this run may not offer (GPU moves on a CPU run); list_move_kinds does
        raise ValueError(f"unknown move kind {kind!r}; list_move_kinds names the kinds this run offers")
    return kind


def pattern(
    xform: type[PatternTransformation], sdfg: dace.SDFG, where: dict[str, Any], **options: Any
) -> Rewrite | None:
    """The move ``xform`` makes at ``where`` when its own check accepts it."""
    if not xform.can_be_applied_to(sdfg, **options, **where):
        return None
    return Rewrite(xform.__name__, lambda: xform.apply_to(sdfg, annotate=False, save=False, **options, **where))


def region_rewrite(name: str, sdfg: dace.SDFG, rewrite: Callable[[], object]) -> Rewrite:
    """A control-flow rewrite, followed by restoring the parent links and region ids it leaves stale."""

    def commit() -> None:
        rewrite()
        root = sdfg.root_sdfg
        set_nested_sdfg_parent_references(root)
        root.reset_cfg_list()

    return Rewrite(name, commit)


def node_state(row: Row) -> SDFGState:
    state = row[1]
    if state is None:
        raise TypeError(f"{tree_label(row[0])!r} is a control-flow block, not a node of a state")
    return state


def map_body(state: SDFGState, entry: nodes.MapEntry) -> nodes.NestedSDFG | None:
    """The nested SDFG that is the whole body of the map at ``entry``, if it is one."""
    targets = OrderedSet(edge.dst for edge in state.out_edges(entry))
    body = next(iter(targets))
    return body if len(targets) == 1 and isinstance(body, nodes.NestedSDFG) else None


def loop_maps(loop: LoopRegion) -> list[nodes.MapEntry]:
    """The outermost maps of the states directly inside ``loop``."""
    return [n for block in loop.nodes() if isinstance(block, SDFGState) for n in top_level_map_entries(block)]


def intermediates(state: SDFGState, producer: nodes.MapEntry, consumer: nodes.MapEntry) -> list[nodes.AccessNode]:
    """The access nodes the ``producer`` map writes and the ``consumer`` map reads. An edge with an empty memlet only
    orders the two maps and reads nothing."""
    written = OrderedSet(e.dst for e in state.out_edges(state.exit_node(producer)) if not e.data.is_empty())
    return [
        a
        for a in written
        if isinstance(a, nodes.AccessNode)
        and any(e.dst is consumer and not e.data.is_empty() for e in state.out_edges(a))
    ]


#: LoopFusion without its guard against serializing a parallel loop, for loops whose parallelism is in maps inside.
#: DaCe 1.2.0 dropped ``dont_mix_known_parallel`` with its known-parallel caches, so fusing both ways is the only form.
UNGUARDED_LOOP_FUSION = {"defer_doall": False}


def body_states(loop: LoopRegion) -> list[SDFGState]:
    return [block for block in loop.all_control_flow_blocks() if isinstance(block, SDFGState)]


def keeps_a_doall(loop: LoopRegion) -> bool:
    """Whether a map runs inside ``loop``'s body: fused and sequential, the loop keeps that map's parallelism."""
    return any(top_level_map_entries(state) for state in body_states(loop))


def fuse_body_states(loop: LoopRegion) -> int:
    """Merge consecutive states directly in ``loop`` while ``StateFusion`` allows, so the maps the two bodies brought
    meet in one state, where ``doall-fusion`` takes them. How many merges."""
    merged = 0
    while True:
        pair = next(
            (
                (edge.src, edge.dst)
                for edge in loop.edges()
                if isinstance(edge.src, SDFGState)
                and isinstance(edge.dst, SDFGState)
                and StateFusion.can_be_applied_to(loop.sdfg, first_state=edge.src, second_state=edge.dst)
            ),
            None,
        )
        if pair is None:
            return merged
        StateFusion.apply_to(loop.sdfg, first_state=pair[0], second_state=pair[1], verify=False)
        merged += 1


def plan_loop_fusion(first: Row, second: Row) -> Rewrite | str:
    """The two loops become one, then the states of the merged body become one where ``StateFusion`` allows. Loops
    that each hold a map fuse even when LoopFusion would rather leave one to ``LoopToMap``: sequential, the loop keeps
    the maps' parallelism (``doall-to-for`` makes such loops on purpose)."""
    loop_a, loop_b = first[0], second[0]
    if loop_a.parent_graph is not loop_b.parent_graph:
        return Refused(
            "loops are in different control-flow regions; fuse the enclosing loops first.", Refusal.WRONG_ROW_KIND
        )
    out = loop_a.parent_graph.out_edges(loop_a)
    if len(out) != 1 or out[0].dst is not loop_b:
        return Refused(
            "loops are not adjacent: exactly one sequencing edge must lead from the first to the second.",
            Refusal.WRONG_ROW_KIND,
        )
    sdfg, where = loop_a.sdfg, {"first": loop_a, "second": loop_b}
    move = pattern(LoopFusion, sdfg, where)
    if move is None and keeps_a_doall(loop_a) and keeps_a_doall(loop_b):
        move = pattern(LoopFusion, sdfg, where, options=UNGUARDED_LOOP_FUSION)
    if move is None:
        return Refused(
            "blocked by LoopFusion: different iteration ranges, or a loop-carried dependency between the two.",
            Refusal.DEPENDENCE,
        )
    fused = move
    return region_rewrite(fused.name, sdfg, lambda: (fused.commit(), fuse_body_states(loop_a)))


def vertical_refusal(state: SDFGState, producer: nodes.MapEntry, arr: nodes.AccessNode) -> str:
    """Why ``MapFusionVertical`` likely refused to fuse through ``arr``, from the shape DaCe's checks reject."""
    if any(isinstance(e.src, nodes.AccessNode) and e.src.data == arr.data for e in state.in_edges(producer)):
        return (
            f"the first map also reads '{arr.data}' (a recurrence); DaCe fuses through a container only when the "
            "first map reads and writes the same elements of it"
        )
    if not state.sdfg.arrays[arr.data].transient:
        return f"'{arr.data}' is also a program output, which the fused map would have to write as well"
    return (
        f"the second map reads elements of '{arr.data}' that another iteration of the first map writes, or the two "
        "map ranges differ"
    )


def read_anywhere(sdfg: dace.SDFG, name: str) -> bool:
    """Whether any state of ``sdfg`` reads container ``name``, or an interstate edge names it."""
    if any(st.out_degree(n) > 0 for st in sdfg.states() for n in st.data_nodes() if n.data == name):
        return True
    return any(name in edge.data.free_symbols for edge in sdfg.all_interstate_edges())


def dropping_dead_writes(move: Rewrite, sdfg: dace.SDFG, name: str) -> Rewrite:
    """``move``, then DaCe's dead-dataflow elimination when the fusion left the intermediate ``name`` a transient no
    one reads: the fused map would otherwise still store the whole array (its last reader fused into the same map)."""

    def commit() -> None:
        move.commit()
        desc = sdfg.arrays.get(name)
        if desc is not None and desc.transient and not read_anywhere(sdfg, name):
            Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})

    return Rewrite(move.name, commit)


def plan_map_fusion(first: Row, second: Row) -> Rewrite | str:
    """Vertical through the data linking the maps in either data-flow order (in place when the first map updates
    it), else on the fly (the second map recomputes what it reads of the first), else horizontal when no data links
    the maps."""
    state = node_state(first)
    if node_state(second) is not state:
        return STATE_BARRIER
    sdfg, a, b = state.sdfg, first[0], second[0]
    reasons: list[str] = []
    for producer, consumer in ((a, b), (b, a)):
        for arr in intermediates(state, producer, consumer):
            where = {"first_map_exit": state.exit_node(producer), "array": arr, "second_map_entry": consumer}
            move = pattern(MapFusionVertical, sdfg, where) or pattern(
                OTFMapFusion, sdfg, where, options={"recompute_windows": True}
            )
            if move is not None:
                return dropping_dead_writes(move, sdfg, arr.data)
            reasons.append(
                f"blocked by MapFusionVertical and OTFMapFusion on '{arr.data}': {vertical_refusal(state, producer, arr)}"
            )
    if reasons:
        return Refused("; ".join(reasons) + ".", Refusal.DEPENDENCE)
    if state.entry_node(a) is not state.entry_node(b):
        return Refused("maps are in different scopes with no shared data; not a fusion pair.", Refusal.WRONG_ROW_KIND)
    move = pattern(MapFusionHorizontal, sdfg, {"first_parallel_map_entry": a, "second_parallel_map_entry": b})
    if move is not None:
        return move
    if a.map.range != b.map.range:
        return Refused(
            f"different map ranges {a.map.range} and {b.map.range}; horizontal fusion needs one range.",
            Refusal.DEPENDENCE,
        )
    return Refused(
        "blocked by MapFusionHorizontal: not both parallel-compatible, or a data dependency links them.",
        Refusal.DEPENDENCE,
    )


def statement_groups(state: SDFGState) -> list[list[nodes.Node]]:
    """The independent computations of a map body's state: its code nodes, joined through the locals (transients)
    they exchange, with those locals. A statement lowered to a chain of tasklets is one group."""
    leader: dict[nodes.Node, nodes.Node] = {
        n: n
        for n in state.nodes()
        if isinstance(n, nodes.CodeNode) or (isinstance(n, nodes.AccessNode) and n.desc(state.sdfg).transient)
    }

    def root(node: nodes.Node) -> nodes.Node:
        while leader[node] is not node:
            node = leader[node]
        return node

    for edge in state.edges():
        if edge.src in leader and edge.dst in leader:
            leader[root(edge.dst)] = root(edge.src)
    groups: dict[nodes.Node, list[nodes.Node]] = {}
    for node in leader:
        groups.setdefault(root(node), []).append(node)
    return [group for group in groups.values() if any(isinstance(n, nodes.CodeNode) for n in group)]


def computations(body: dace.SDFG) -> int:
    """The computations of a map body MapFission gives a map each: its control-flow regions, and the statement
    groups of its states."""
    return sum(1 if not isinstance(block, SDFGState) else len(statement_groups(block)) for block in body.nodes())


def shared_load(state: SDFGState, node: nodes.Node) -> bool:
    """Whether ``node`` is a load ``__out = __in`` into a transient scalar more than one statement reads: the one read
    per element DaCe's ``MergeDuplicateReads`` makes of a fused body's repeated reads."""
    if not isinstance(node, nodes.Tasklet) or len(node.in_connectors) != 1 or len(node.out_connectors) != 1:
        return False
    ((inp,), (out,)) = (list(node.in_connectors), list(node.out_connectors))
    if node.code.as_string.strip() != f"{out} = {inp}" or state.in_degree(node) != 1 or state.out_degree(node) != 1:
        return False
    scalar = state.out_edges(node)[0].dst
    if not isinstance(scalar, nodes.AccessNode) or state.in_degree(scalar) != 1:
        return False
    desc = scalar.desc(state.sdfg)
    readers = state.out_edges(scalar)
    return (
        isinstance(desc, Scalar)
        and desc.transient
        and len(readers) > 1
        and all(isinstance(e.dst, nodes.CodeNode) and not e.data.is_empty() for e in readers)
    )


def split_shared_loads(state: SDFGState) -> None:
    """Every reader of a :func:`shared_load` in ``state`` but the first gets a load of its own, so each statement keeps
    the element it reads and MapFission splits per statement without turning a load into an array of its own."""
    body = state.sdfg
    for load in [n for n in state.nodes() if shared_load(state, n)]:
        (source,) = state.in_edges(load)
        (stored,) = state.out_edges(load)
        scalar = cast(nodes.AccessNode, stored.dst)
        for reader in list(state.out_edges(scalar))[1:]:
            name = body.add_scalar(scalar.data, scalar.desc(body).dtype, transient=True, find_new_name=True)[0]
            clone = copy.deepcopy(load)
            state.add_node(clone)
            state.add_edge(source.src, source.src_conn, clone, source.dst_conn, copy.deepcopy(source.data))
            access = state.add_access(name)
            state.add_edge(clone, stored.src_conn, access, None, dace.Memlet(data=name, subset="0"))
            state.add_edge(access, None, reader.dst, reader.dst_conn, dace.Memlet(data=name, subset="0"))
            state.remove_edge(reader)


def group_statements(body: dace.SDFG) -> None:
    """Nest every statement group of more than one code node, so MapFission splits per statement, since splitting per
    tasklet would turn its locals into arrays."""
    for state in body.states():
        for group in statement_groups(state):
            if sum(isinstance(n, nodes.CodeNode) for n in group) > 1:
                nest_state_subgraph(body, state, SubgraphView(state, group))


def nests_scalar_output(body: dace.SDFG) -> bool:
    """Whether :func:`group_statements` would nest a group writing a scalar the map passes out: MapFission gives
    ``body`` an array for that scalar and leaves the new nest's connector a scalar, which memlet propagation refuses."""
    for state in body.states():
        for group in statement_groups(state):
            if sum(isinstance(n, nodes.CodeNode) for n in group) < 2:
                continue
            for node in group:
                for edge in state.out_edges(node):
                    written = edge.dst.desc(body) if isinstance(edge.dst, nodes.AccessNode) else None
                    if written is not None and isinstance(written, Scalar) and not written.transient:
                        return True
    return False


def derives_from_params(body: nodes.NestedSDFG, entry: nodes.MapEntry) -> bool:
    """Whether ``body`` binds a symbol of its own to an expression of the map's parameters (OTF fusion's ``_i0: i -
    1``). MapFission rebinds only a parameter passed under its own name, so the binding would outlive the map defining
    it."""
    params = set(entry.map.params)
    return any(
        name not in params and params & {str(s) for s in dace.symbolic.pystr_to_symbolic(str(value)).free_symbols}
        for name, value in body.symbol_mapping.items()
    )


def copies_own_constant(body: dace.SDFG) -> bool:
    """Whether a state of ``body`` copies out of a constant of ``body`` itself: MapFission moves the constant out of the
    map but not the copy, which runs once outside every new map, with the map's parameter in its memlet unbound."""
    return any(
        isinstance(edge.src, nodes.AccessNode)
        and isinstance(edge.dst, nodes.AccessNode)
        and edge.src.data in body.constants_prop
        for state in body.states()
        for edge in state.edges()
    )


def is_run_of_nests(state: SDFGState, entry: nodes.MapEntry) -> bool:
    """Whether the flat body of ``entry`` is two or more nests and no statement of its own."""
    nests = [node for node in state.scope_children()[entry] if isinstance(node, (nodes.CodeNode, nodes.MapEntry))]
    return len(nests) > 1 and all(
        isinstance(node, nodes.MapEntry)
        or (
            isinstance(node, nodes.NestedSDFG)
            and any(isinstance(inner, nodes.MapEntry) for inner, _ in node.sdfg.all_nodes_recursive())
        )
        for node in nests
    )


def plan_map_fission(row: Row) -> Rewrite | str:
    """Split a map by its independent output groups: a nested-SDFG body by ``MapFission``'s nested pattern, a flat
    body writing two or more outputs by its component pattern (not per tasklet, which would turn locals into
    arrays). A flat body of several nests splits per nest: a temporary one nest hands the next gets an element per
    iteration."""
    state, entry = node_state(row), row[0]
    body = map_body(state, entry)
    if body is not None and computations(body.sdfg) < 2:
        return Refused("the map body is one computation; there is nothing to split.", Refusal.WRONG_ROW_KIND)
    if body is not None:
        where = {"map_entry": entry, "nested_sdfg": body}
        nested = pattern(MapFission, state.sdfg, where, expr_index=1)
        if nested is None or derives_from_params(body, entry) or nests_scalar_output(body.sdfg):
            return MAP_FISSION_REFUSED
        if copies_own_constant(body.sdfg):
            return Refused(
                "blocked by MapFission: the map body copies out of a constant of its own, a copy MapFission would "
                "leave outside every new map.",
                Refusal.DEPENDENCE,
            )
        nested_body = body.sdfg

        def split() -> None:
            for nested_state in nested_body.states():
                split_shared_loads(nested_state)
            group_statements(nested_body)
            nested.commit()

        return Rewrite(nested.name, split)
    if is_run_of_nests(state, entry):
        return pattern(MapFission, state.sdfg, {"map_entry": entry}, expr_index=0) or MAP_FISSION_REFUSED
    outputs = OrderedSet(e.data.data for e in state.in_edges(state.exit_node(entry)) if not e.data.is_empty())
    if len(outputs) < 2:
        return MAP_FISSION_REFUSED
    # the commit groups the statements first, so MapFission is checked on a trial copy grouped the same way
    trial_state, trial_entry = map_if_trial(entry, state)
    group_flat_statements(trial_state, trial_entry)
    if pattern(MapFission, trial_state.sdfg, {"map_entry": trial_entry}, expr_index=0) is None:
        return MAP_FISSION_REFUSED

    def split_flat() -> None:
        group_flat_statements(state, entry)
        flat = pattern(MapFission, state.sdfg, {"map_entry": entry}, expr_index=0)
        if flat is None:
            raise RuntimeError(f"MapFission refused {entry.map.label} after grouping, which its trial copy accepted")
        flat.commit()

    return Rewrite(MapFission.__name__, split_flat)


def group_flat_statements(state: SDFGState, entry: nodes.MapEntry) -> None:
    """Nest each independent statement group of ``entry``'s flat body that holds several statements, so MapFission
    splits by computation, never per tasklet."""
    split_shared_loads(state)
    scopes = state.scope_dict()
    for group in statement_groups(state):
        if sum(isinstance(n, nodes.CodeNode) for n in group) > 1 and all(scopes[n] is entry for n in group):
            nest_state_subgraph(state.sdfg, state, SubgraphView(state, group))


def split_point(entry: nodes.MapEntry, state: SDFGState, at: Mapping[str, str] | None) -> tuple[int, Any] | str:
    """The dimension of ``entry`` that ``at`` names and the expression it splits at, or why ``at`` is no split."""
    label = entry.map.label
    if not at or len(at) != 1:
        return Refused(f'pass at, one parameter of {label} and where to split it, e.g. {{"i": "2"}}.', Refusal.ARGUMENT)
    ((param, text),) = at.items()
    if param not in entry.map.params:
        return Refused(f"{param} is not a parameter of {label}; it has {entry.map.params}.", Refusal.ARGUMENT)
    try:
        point = dace.symbolic.pystr_to_symbolic(str(text))
    except (TypeError, SyntaxError, ValueError, sympy.SympifyError) as err:
        return Refused(f"at[{param!r}] = {text!r} is no expression: {err}.", Refusal.ARGUMENT)
    defined = set(state.symbols_defined_at(entry)) | set(state.sdfg.symbols)
    unknown = sorted(str(s) for s in point.free_symbols if str(s) not in defined)
    if unknown:
        return Refused(f"at[{param!r}] = {text!r} names {unknown}, which are not defined at {label}.", Refusal.ARGUMENT)
    dim = entry.map.params.index(param)
    if dace.symbolic.equal(entry.map.range[dim][2], 1) is not True:
        return Refused(
            f"{label} steps {param} by {entry.map.range[dim][2]}; split-doall takes step 1.", Refusal.ARGUMENT
        )
    return dim, point


def plan_split_doall(row: Row, at: Mapping[str, str] | None = None) -> Rewrite | str:
    """``doall i in [lo, hi]`` -> ``doall i in [lo, at)`` and, beside it in the same state, ``doall i in [at, hi]``.
    The iterations are independent, so any cut of the range is the same computation. ``at`` is clamped to the range,
    so one part may be empty. A communication row moved next to one part (``lib-after``, ``lib-before``) splits the
    state between them."""
    state, entry = node_state(row), cast(nodes.MapEntry, row[0])
    if state.entry_node(entry) is not None:
        return Refused(
            f"{entry.map.label} is nested in a doall; split-doall takes a top-level doall.", Refusal.WRONG_ROW_KIND
        )
    found = split_point(entry, state, at)
    if isinstance(found, str):
        return found
    dim, point = found

    def commit() -> None:
        lo, hi, step = entry.map.range[dim]
        first_hi, second_lo = cut_bounds(lo, hi, point, state.sdfg.facts())
        copied = copy_scope(state, entry)
        entry.map.range[dim] = (lo, first_hi, step)
        copied.map.range[dim] = (second_lo, hi, step)
        set_nested_sdfg_parent_references(state.sdfg)
        propagate_memlets_state(state.sdfg, state)

    return Rewrite(SPLIT_DOALL, commit)


def cut_bounds(lo: Any, hi: Any, point: Any, facts: symbolic_facts.Facts) -> tuple[Any, Any]:
    """The last iteration of ``[lo, point)`` and the first of ``[point, hi]``, clamped to ``[lo, hi]`` (``Min``,
    ``Max``) only where ``facts`` do not prove the clamp changes nothing. Either way an empty range splits into two
    empty parts, and any other into a partition of it."""

    def proven(expr: Any) -> bool:
        relation = dace.symbolic.predicate_relation(dace.symbolic.Predicate.NONNEGATIVE, expr)
        return symbolic_facts.prove(relation, facts) is dace.symbolic.Truth.TRUE

    if proven(point - (hi + 1)):  # at or past the end: all of it stays
        return hi, hi + 1
    if proven(lo - point):  # at or before the start: all of it follows
        return lo - 1, lo
    first_hi = point - 1 if proven(hi - (point - 1)) else sympy.Min(point - 1, hi)
    second_lo = point if proven(point - lo) else sympy.Max(point, lo)
    return first_hi, second_lo


def copy_scope(state: SDFGState, entry: nodes.MapEntry) -> nodes.MapEntry:
    """A copy of the doall at ``entry`` in ``state``, reading and writing the same access nodes. Returns its entry."""
    exit_node = state.exit_node(entry)
    scope = state.scope_subgraph(entry, include_entry=True, include_exit=True)
    inner = list(scope.nodes())
    # one deepcopy of all of them, so the entry and exit copies share one map
    clones = dict(zip(inner, copy.deepcopy(inner, {id(state.sdfg): state.sdfg, id(state): state}), strict=True))
    for clone in clones.values():
        state.add_node(clone)
    for edge in scope.edges():
        state.add_edge(clones[edge.src], edge.src_conn, clones[edge.dst], edge.dst_conn, copy.deepcopy(edge.data))
    for edge in state.in_edges(entry):
        state.add_edge(edge.src, edge.src_conn, clones[entry], edge.dst_conn, copy.deepcopy(edge.data))
    for edge in state.out_edges(exit_node):
        state.add_edge(clones[exit_node], edge.src_conn, edge.dst, edge.dst_conn, copy.deepcopy(edge.data))
    return cast(nodes.MapEntry, clones[entry])


def plan_loop_fission(row: Row) -> Rewrite | str:
    loop = row[0]
    if not LoopFission.can_fission(loop):
        return LOOP_FISSION_REFUSED
    return region_rewrite("LoopFission", loop.sdfg, lambda: LoopFission.fission(loop))


def plan_subgraph_fission(entry_row: Row, cut_row: Row) -> Rewrite | str:
    """``map i: A; B`` -> ``map i: A; map i: B``, cut after the block ``cut`` of the map's body."""
    state, entry, cut = node_state(entry_row), entry_row[0], cut_row[0]
    body = map_body(state, entry)
    if body is None or cut.parent_graph is not body.sdfg:
        return Refused(
            f"{cut.label} is not a top-level block of the body of {entry.map.label}.", Refusal.WRONG_ROW_KIND
        )
    if not body.sdfg.out_edges(cut):
        return Refused(
            f"{cut.label} is the last block of the body of {entry.map.label}; name a block before the last.",
            Refusal.WRONG_ROW_KIND,
        )
    where = {"map_entry": entry, "nested_sdfg": body}
    return pattern(SubgraphFission, state.sdfg, where, options={"cut": cut.label}) or SUBGRAPH_FISSION_REFUSED


def scope_copies(state: SDFGState, entry: nodes.MapEntry) -> list[str]:
    """The arrays of access nodes inside ``entry``'s scope that no inner map reads or writes: a copy beside the map."""
    children = state.scope_children()[entry]
    inner = [n for n in children if isinstance(n, nodes.MapEntry)]
    ends = set(inner) | {state.exit_node(m) for m in inner}
    return [
        n.data
        for n in children
        if isinstance(n, nodes.AccessNode) and not any(e.src in ends or e.dst in ends for e in state.all_edges(n))
    ]


def pin_single_step(entry: nodes.MapEntry) -> None:
    """Pin every dimension of ``entry`` to the single value its range takes (its bound): a range of one iteration
    reads ``begin`` whatever its step, so ``(begin, end, step)`` becomes ``begin:begin`` and the elimination below,
    which only sees dimensions whose bounds meet, removes the map. Only called when every dimension holds exactly
    one iteration."""
    entry.map.range = Range(
        [
            (begin, begin, 1, tile)
            for (begin, end, step), tile in zip(entry.map.range.ranges, entry.map.range.tile_sizes, strict=True)
        ]
    )


def flatten_map_body(state: SDFGState, entry: nodes.MapEntry) -> list[nodes.MapEntry]:
    """Inline the nested SDFG that is the body of ``entry`` and drop the one-iteration dimensions of its maps (a map
    left with none goes). The maps now directly inside ``entry``."""
    body = map_body(state, entry)
    assert body is not None, "the caller checked the body"
    InlineSDFG.apply_to(state.sdfg, nested_sdfg=body, verify=False)
    root = state.sdfg.root_sdfg
    set_nested_sdfg_parent_references(root)
    root.reset_cfg_list()
    for inner in [n for n in state.scope_children()[entry] if isinstance(n, nodes.MapEntry)]:
        if all(size == 1 for size in inner.map.range.size()):
            # a stepped range holds one iteration without meeting bounds: pin it to its single value first
            pin_single_step(inner)
        if inner.map.range.num_elements_exact() == 1 or TrivialMapElimination.can_be_applied_to(
            state.sdfg, map_entry=inner
        ):
            TrivialMapElimination.apply_to(state.sdfg, map_entry=inner, verify=False)
    return [n for n in state.scope_children()[entry] if isinstance(n, nodes.MapEntry)]


def body_swap_blocker(state: SDFGState, entry: nodes.MapEntry) -> str | None:
    """Why the map directly inside the body of ``entry`` cannot be swapped with it, or ``None``. This inlines the body
    in ``state``, so it runs on a detached twin."""
    body = map_body(state, entry)
    if body is None or not InlineSDFG.can_be_applied_to(state.sdfg, nested_sdfg=body):
        return Refused(f"blocked by InlineSDFG: the body of {entry.map.label} cannot be inlined.", Refusal.DEPENDENCE)
    inner = flatten_map_body(state, entry)
    beside = (nodes.MapEntry, nodes.MapExit, nodes.AccessNode)
    holds = [n for n in state.scope_children()[entry] if not isinstance(n, beside)]
    if len(inner) != 1 or holds or scope_copies(state, entry):
        return Refused(
            f"the body of {entry.map.label} holds more than one map or a computation or copy beside it; "
            "doall-fission or subgraph-fission it first.",
            Refusal.WRONG_ROW_KIND,
        )
    where = {"outer_map_entry": entry, "inner_map_entry": inner[0]}
    return None if pattern(MapInterchange, state.sdfg, where) else MAP_INTERCHANGE_REFUSED


def plan_body_map_map(state: SDFGState, outer: nodes.MapEntry, inner_row: Row) -> Rewrite | str:
    """``map j: {nested SDFG: map k}`` -> ``map k: map j``: the body is inlined first (and its one-iteration maps
    dropped), so the maps are directly nested. Legality is read on a copy."""
    inner, inner_state = inner_row[0], node_state(inner_row)
    body = map_body(state, outer)
    if body is None or inner_state.sdfg is not body.sdfg or len(body.sdfg.nodes()) != 1:
        return Refused(
            f"{inner.map.label} is not directly inside {outer.map.label}, nor the one map in its body; name a map, "
            "then the map directly inside it.",
            Refusal.WRONG_ROW_KIND,
        )
    twin_sdfg, twin_state, twin_entry = detached_twin(state.sdfg, state, outer)
    reason = body_swap_blocker(twin_state, twin_entry)
    if reason is not None:
        return reason

    def commit() -> None:
        (flat,) = flatten_map_body(state, outer)
        MapInterchange.apply_to(state.sdfg, outer_map_entry=outer, inner_map_entry=flat, verify=False)
        root = state.sdfg.root_sdfg
        set_nested_sdfg_parent_references(root)
        root.reset_cfg_list()

    return Rewrite("MapInterchange", commit)


def plan_map_map(outer_row: Row, inner_row: Row) -> Rewrite | str:
    outer, inner, state = outer_row[0], inner_row[0], node_state(outer_row)
    if node_state(inner_row) is not state:
        return plan_body_map_map(state, outer, inner_row)
    if state.entry_node(inner) is not outer:
        return Refused(
            f"{inner.map.label} is not directly inside {outer.map.label}; name a map, then the map directly inside it.",
            Refusal.WRONG_ROW_KIND,
        )
    if any(begin == end for begin, end, step in inner.map.range):
        return plan_trimmed_map_map(state, outer, inner)
    where = {"outer_map_entry": outer, "inner_map_entry": inner}
    return pattern(MapInterchange, state.sdfg, where) or MAP_INTERCHANGE_REFUSED


def plan_trimmed_map_map(state: SDFGState, outer: nodes.MapEntry, inner: nodes.MapEntry) -> Rewrite | str:
    """``map j: map k, jj in j:j`` -> ``map k: map j``: the inner map's one-iteration dimensions (the one-column map a
    fission leaves, whose range reads ``j``) are dropped first, since ``MapInterchange`` refuses a range that reads
    the outer parameter. Legality is read on a copy."""
    twin, twin_state, twin_outer = detached_twin(state.sdfg, state, outer)
    twin_inner = twin_state.node(state.node_id(inner))
    assert isinstance(twin_inner, nodes.MapEntry), "a deep copy keeps node ids"
    TrivialMapElimination.apply_to(twin, map_entry=twin_inner, verify=False)
    if twin_inner not in twin_state.nodes():
        return Refused(
            f"{inner.map.label} has one iteration only; there is nothing to swap with {outer.map.label}.",
            Refusal.WRONG_ROW_KIND,
        )
    where = {"outer_map_entry": twin_outer, "inner_map_entry": twin_inner}
    if pattern(MapInterchange, twin, where) is None:
        return MAP_INTERCHANGE_REFUSED

    def commit() -> None:
        TrivialMapElimination.apply_to(state.sdfg, map_entry=inner, verify=False)
        MapInterchange.apply_to(state.sdfg, outer_map_entry=outer, inner_map_entry=inner, verify=False)

    return Rewrite("MapInterchange", commit)


#: MoveLoopIntoMap's control-flow body: the maps of the loop's body, behind ifs or in several states, share one axis.
LANE_BODY = {"cfg_body": True, "lane_axis": True}


def loop_map_refusal(loop: LoopRegion, inside: list[nodes.MapEntry]) -> str:
    if inside_map(loop.sdfg):
        return Refused(
            f"{loop.label} is inside a doall; move the loop of the outermost doall's body instead.",
            Refusal.WRONG_ROW_KIND,
        )
    if len(inside) > 1:
        if lane_axis_of(loop) is None:
            return Refused(
                f"the doalls inside {loop.label} share no axis; doall-fusion or doall-fission them first.",
                Refusal.WRONG_ROW_KIND,
            )
        lanes = analyze_lanes(loop, loop.sdfg, True)
        if lanes.refusal is not None:
            return Refused(f"blocked by MoveLoopIntoMap: {lanes.refusal}", Refusal.DEPENDENCE)
    return LOOP_INTO_MAP_REFUSED


def plan_loop_loop(outer_row: Row, inner_row: Row) -> Rewrite | str:
    """``for i: for j: B`` -> ``for j: for i: B`` (:mod:`tactics.stages.loop_interchange`)."""
    outer, inner = cast(LoopRegion, outer_row[0]), cast(LoopRegion, inner_row[0])
    refused = interchange_refusal(outer, inner)
    if refused is not None:
        return refused

    def rewrite() -> None:
        if not swap(outer, inner):
            raise RuntimeError(f"{outer.label} and {inner.label} did not swap, which planning showed they do")
        propagate_memlets_sdfg(outer.sdfg.root_sdfg)

    return region_rewrite("interchange-for-for", outer.sdfg, rewrite)


def plan_loop_map(loop_row: Row, map_row: Row) -> Rewrite | str:
    """``for t: doall i: B`` -> ``doall i: for t: B``. A body of several maps over one shared axis, in several states
    or behind ifs, takes the same move (the lane analysis of ``MoveLoopIntoMap``): ``doall i: for t: {A; B; ...}``.
    ``map_row`` names one of the maps."""
    loop, entry = loop_row[0], map_row[0]
    inside = loop_maps(loop)
    if entry not in inside:
        return Refused(f"{entry.map.label} is not a doall directly inside {loop.label}.", Refusal.WRONG_ROW_KIND)
    # MoveLoopIntoMap passes a nest only the SDFG's symbols and data, and raises on an outer loop's iterator
    read = {str(s) for s in loop.free_symbols} - set(loop.sdfg.symbols)
    if read & enclosing_loop_variables(loop):
        return Refused(
            f"blocked by MoveLoopIntoMap: {loop.label} reads the iterator of a loop around it; untile-for it first.",
            Refusal.DEPENDENCE,
        )
    sdfg = loop.sdfg
    move = pattern(MoveLoopIntoMap, sdfg, {"loop": loop}, options=LANE_BODY)
    if move is None:
        return loop_map_refusal(loop, inside)
    if single_map_body(loop) is not None:
        return move
    return region_rewrite(move.name, sdfg, lambda: (move.commit(), propagate_memlets_sdfg(sdfg)))


def plan_map_loop(entry_row: Row, loop_row: Row) -> Rewrite | str:
    """``map i: for t: B`` -> ``for t: map i: B``, when the loop is the whole body of the map."""
    state, entry, loop = node_state(entry_row), entry_row[0], loop_row[0]
    body = map_body(state, entry)
    if body is None or body.sdfg.nodes() != [loop]:
        return Refused(
            f"the body of {entry.map.label} is not exactly the loop {loop.label}; subgraph-fission the map around the "
            "loop first, so the loop is the whole body of a map of its own.",
            Refusal.WRONG_ROW_KIND,
        )
    if state.entry_node(entry) is not None:
        return plan_nested_map_loop(state, entry)
    xform = map_loop_interchange(state, entry, body)
    reason = xform.refusal(state)
    if reason is not None:
        return Refused(f"blocked by MapLoopInterchange: {reason}.", Refusal.DEPENDENCE)
    return Rewrite("MapLoopInterchange", lambda: xform.apply(state, state.sdfg))


def map_loop_interchange(state: SDFGState, entry: nodes.MapEntry, body: nodes.NestedSDFG) -> MapLoopInterchange:
    xform = MapLoopInterchange()
    match = {MapLoopInterchange.map_entry: state.node_id(entry), MapLoopInterchange.nested_sdfg: state.node_id(body)}
    xform.setup_match(state.sdfg, state.parent_graph.cfg_id, state.block_id, match, 0)
    return xform


def nest_map(state: SDFGState, entry: nodes.MapEntry) -> tuple[SDFGState, nodes.MapEntry, nodes.NestedSDFG]:
    """Wrap the map at ``entry`` (inside another map) and its body in a nested SDFG of its own, whose one state holds
    the map and its access nodes alone. That state, the map and its body there."""
    nest = nest_state_subgraph(state.sdfg, state, state.scope_subgraph(entry))
    root = state.sdfg.root_sdfg
    set_nested_sdfg_parent_references(root)
    root.reset_cfg_list()
    (inner,) = nest.sdfg.states()
    (inner_entry,) = top_level_map_entries(inner)
    inner_body = map_body(inner, inner_entry)
    assert inner_body is not None, "nesting keeps the map's body"
    return inner, inner_entry, inner_body


def plan_nested_map_loop(state: SDFGState, entry: nodes.MapEntry) -> Rewrite | str:
    """``map i0: map i: for t: B`` -> ``map i0: for t: map i: B`` (the point map of a tile): ``MapLoopInterchange``
    splits the state around the map it moves, which a map inside another map cannot be, so the inner map is nested
    first. Legality is read on a copy."""
    twin, twin_state, twin_entry = detached_twin(state.sdfg, state, entry)
    twin_inner, twin_inner_entry, twin_body = nest_map(twin_state, twin_entry)
    reason = map_loop_interchange(twin_inner, twin_inner_entry, twin_body).refusal(twin_inner)
    if reason is not None:
        return Refused(f"blocked by MapLoopInterchange: {reason}.", Refusal.DEPENDENCE)

    def commit() -> None:
        inner, inner_entry, body = nest_map(state, entry)
        map_loop_interchange(inner, inner_entry, body).apply(inner, inner.sdfg)

    return Rewrite("MapLoopInterchange", commit)


def plan_sink_invariant_guard(cond_row: Row) -> Rewrite | str:
    """``if c: for i: B`` -> ``for i: if c: B``, for the one loop the branch ends in. ``if c: doall i: B`` ->
    ``doall i: if c: B``, for every doall of the branch's one state."""
    cond = cast(ConditionalBlock, cond_row[0])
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


def plan_hoist_invariant_guard(row: Row) -> Rewrite | str:
    """The invariant guard of the for loop or doall ``row`` names moves above it."""
    if isinstance(row[0], LoopRegion):
        return plan_loop_if(row)
    return plan_map_if(row)


def guards_of(entry: nodes.MapEntry, state: SDFGState) -> list[ImpliedGuard]:
    """The conjuncts of ``entry``'s guards that a flag of the same guard implies (DaCe's ``implied_guards``)."""
    return [guard for guard in implied_guards(state.sdfg) if guard.guarded is entry]


def plan_drop_implied_guard(row: Row) -> Rewrite | str:
    """``doall i: if count != 0 and flag[i]: S`` -> ``doall i: if flag[i]: S``, where the doall that counted ``count``
    added at least 1 wherever ``flag`` holds: the count conjunct never changes the outcome."""
    entry, state = cast(tuple[nodes.MapEntry, SDFGState], row)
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


def plan_loop_if(loop_row: Row) -> Rewrite | str:
    """``for i: if c: B`` -> ``if c: for i: B``, for a loop-invariant guard."""
    loop = loop_row[0]
    if match_loop(loop.sdfg, loop) is None:
        return IF_OUT_OF_LOOP_REFUSED
    return region_rewrite("MoveLoopInvariantIfUp", loop.sdfg, lambda: MoveLoopInvariantIfUp.hoist(loop))


def plan_inline_library(row: Row) -> Rewrite | str:
    node, state = cast(nodes.LibraryNode, row[0]), node_state(row)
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


def plan_set_implementation(row: Row, implementation: str | None = None) -> Rewrite | str:
    node = cast(nodes.LibraryNode, row[0])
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


def plan_tile_doall(row: Row, tile_sizes: Sequence[int] = ()) -> Rewrite | str:
    entry, state = cast(nodes.MapEntry, row[0]), node_state(row)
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


def plan_auto_vectorize(row: Row, tile_sizes: Sequence[int], isa: str) -> Rewrite | str:
    """Vectorize the top-level doall ``row`` for ``isa`` with ``tile_sizes`` lanes (:class:`VectorizeMap`), tried on a
    copy of the program first, so a refusal is an answer and changes nothing."""
    entry, state = cast(nodes.MapEntry, row[0]), node_state(row)
    config = vectorize_config(isa, tile_sizes)
    if isinstance(config, str):
        return config
    refused = vectorize_refusal(state, entry, config)
    if refused is not None:
        return refused
    return region_rewrite(
        "VectorizeMap", state.sdfg, lambda: VectorizeMap(config, state, entry).apply_pass(state.sdfg, {})
    )


def plan_stage_loads_shared(row: Row, tile_sizes: Sequence[int] = ()) -> Rewrite | str:
    """A GPU kernel stages the tiles of the arrays its threads reuse through shared memory, one thread block of
    ``tile_sizes`` threads per tile."""
    entry, state = cast(nodes.MapEntry, row[0]), node_state(row)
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


def plan_copy_to_tma(row: Row) -> Rewrite | str:
    """A staged GPU kernel copies its tiles between global and shared memory with the TMA unit (``MemoryEngineBulk``),
    every copy the unit takes. The others keep their block-collective copy."""
    entry, state = cast(nodes.MapEntry, row[0]), node_state(row)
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


def plan_set_pipeline_depth(row: Row, depth: int = PROBE_PIPELINE_DEPTH) -> Rewrite | str:
    """A kernel loop whose iterations first copy a tile into a buffer runs as a pipeline of ``depth`` stages: the
    buffer gets ``depth`` slots, and the copies of later iterations run while an earlier tile is read. Code generation
    lowers it (DaCe's ``LowerMultipleBuffering``). The move sets the loop's ``pipeline_depth``."""
    loop = cast(LoopRegion, row[0])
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


def plan_snapshot_reads(row: Row) -> Rewrite | str:
    """A doall that reads a slice of an array another doall of its state writes copies the slice first, so the two
    stop touching one array and ``doall-fusion`` can merge them."""
    entry, state = cast(nodes.MapEntry, row[0]), node_state(row)
    if state.entry_node(entry) is not None:
        return Refused(
            f"{entry.map.label} is inside another doall; only an outermost doall snapshots its reads.",
            Refusal.WRONG_ROW_KIND,
        )
    if not snapshot_applies(state, entry):
        return SNAPSHOT_REFUSED
    return Rewrite("SnapshotReads", lambda: snapshot(state, entry))


def tile_pair(outer: nodes.MapEntry, inner: nodes.MapEntry, state: SDFGState) -> MapTilePair | None:
    return next((pair for pair in map_tile_pairs(state) if pair.outer is outer and pair.inner is inner), None)


def plan_untile_doall(outer_row: Row, inner_row: Row) -> Rewrite | str:
    outer, inner, state = cast(nodes.MapEntry, outer_row[0]), cast(nodes.MapEntry, inner_row[0]), node_state(outer_row)
    pair = tile_pair(outer, inner, state) if node_state(inner_row) is state else None
    if pair is None:
        return Refused(
            f"{outer.map.label} is not a tile doall whose points are {inner.map.label}: name the doall stepping over "
            "tiles, then the doall over one tile's points.",
            Refusal.WRONG_ROW_KIND,
        )

    def commit() -> None:
        # one tile dimension per pair: repeat until no tile kernel of these points is left
        current: MapTilePair | None = pair
        while current is not None:
            untile_map_pair(state.sdfg, state, current)
            eliminate_pinned_maps(state.sdfg, state, {current.outer})
            current = next((p for p in map_tile_pairs(state) if p.inner is inner), None)
        propagate_memlets_sdfg(state.sdfg.root_sdfg)

    return Rewrite("untile_map_pair", commit)


def handed_out(state: SDFGState, node: nodes.Node) -> list[MultiConnectorEdge[dace.Memlet]]:
    """The edges out of ``node`` that carry data: an empty memlet only orders."""
    return [edge for edge in state.out_edges(node) if not edge.data.is_empty()]


def forwarded_outputs(state: SDFGState, outer: nodes.MapEntry, inner: nodes.MapEntry) -> list[nodes.AccessNode]:
    """The access nodes between the exits of two nested doalls that only hand on what the inner one wrote, each with one
    edge to the outer exit, then the nodes of the same arrays with none: a zero fill beside the sum it starts."""
    inner_exit, outer_exit = state.exit_node(inner), state.exit_node(outer)
    written = [
        node
        for node in OrderedSet(edge.dst for edge in state.out_edges(inner_exit))
        if isinstance(node, nodes.AccessNode)
        and all(edge.src is inner_exit for edge in state.in_edges(node))
        and all(edge.dst is outer_exit for edge in state.out_edges(node))
        and all(
            edge.data.data == node.data and edge.data.other_subset is None
            for edge in [*state.in_edges(node), *handed_out(state, node)]
        )
    ]
    handing = [node for node in written if len(handed_out(state, node)) == 1]
    arrays = {node.data for node in handing}
    if len(arrays) < len(handing):  # bypass_outputs could not tell which outer edge a fill of the array belongs to
        return []
    return handing + [node for node in written if not handed_out(state, node) and node.data in arrays]


def bypass_outputs(state: SDFGState, between: list[nodes.AccessNode], outer_exit: nodes.MapExit) -> None:
    """Hand each write of the inner doall into the nodes ``between`` (:func:`forwarded_outputs`) straight to
    ``outer_exit``. The iterations write what they wrote, so no new pair of them conflicts."""
    handed_on = {node.data: edge for node in between for edge in handed_out(state, node)}
    outside = {
        name: list(state.out_edges_by_connector(outer_exit, edge.dst_conn.replace("IN_", "OUT_", 1)))
        for name, edge in handed_on.items()
    }
    for node in between:
        for write in state.in_edges(node):
            name = outer_exit.next_connector()
            outer_exit.add_in_connector(f"IN_{name}")
            outer_exit.add_out_connector(f"OUT_{name}")
            state.add_edge(write.src, write.src_conn, outer_exit, f"IN_{name}", write.data)
            for edge in outside[node.data]:
                memlet = copy.deepcopy(edge.data)
                memlet.wcr = write.data.wcr
                state.add_edge(outer_exit, f"OUT_{name}", edge.dst, edge.dst_conn, memlet)
    for edge in [*handed_on.values(), *chain.from_iterable(outside.values())]:
        state.remove_edge_and_connectors(edge)
    state.remove_nodes_from(between)


def is_perfect_but_for(state: SDFGState, outer: nodes.MapEntry, inner: nodes.MapEntry, between: list[Any]) -> bool:
    """Whether MapCollapse takes the pair once the nodes ``between`` their exits are bypassed."""
    inner_exit, outer_exit = state.exit_node(inner), state.exit_node(outer)
    ranges_read = {str(symbol) for symbol in inner.map.range.free_symbols}
    return (
        inner.map.schedule == outer.map.schedule
        and not ranges_read & set(outer.map.params)
        and all(conn.startswith("IN_") for conn in inner.in_connectors)
        and all(edge.dst is inner for edge in state.out_edges(outer))
        and all(edge.src is outer for edge in state.in_edges(inner))
        and all(edge.dst is outer_exit or edge.dst in between for edge in state.out_edges(inner_exit))
        and all(edge.src is inner_exit or edge.src in between for edge in state.in_edges(outer_exit))
    )


def plan_flatten_body(state: SDFGState, outer: nodes.MapEntry) -> Rewrite | str:
    """``doall i: {nested SDFG: doall j: B}`` becomes ``doall (i, j): B``: the body is inlined first. Legality is read
    on a copy."""

    def flattened(state: SDFGState, entry: nodes.MapEntry) -> Rewrite | str:
        """Inline the body of ``entry`` in ``state`` and plan the two doalls, now directly nested."""
        body = map_body(state, entry)
        if body is None or not InlineSDFG.can_be_applied_to(state.sdfg, nested_sdfg=body):
            return Refused(
                f"blocked by InlineSDFG: the body of {entry.map.label} cannot be inlined.", Refusal.DEPENDENCE
            )
        inside = flatten_map_body(state, entry)
        if len(inside) != 1:
            return Refused(f"the body of {entry.map.label} is not one doall.", Refusal.WRONG_ROW_KIND)
        return plan_flatten_doalls((entry, state), (inside[0], state))

    _, twin_state, twin_entry = detached_twin(state.sdfg, state, outer)
    tried = flattened(twin_state, twin_entry)
    if not isinstance(tried, Rewrite):
        return tried

    def commit() -> None:
        planned = flattened(state, outer)
        if not isinstance(planned, Rewrite):
            raise RuntimeError(f"{outer.map.label} did not flatten, which its copy did: {planned}")
        planned.commit()

    return Rewrite("InlineSDFG, MapCollapse", commit)


def plan_flatten_doalls(outer_row: Row, inner_row: Row) -> Rewrite | str:
    outer, inner, state = outer_row[0], inner_row[0], node_state(outer_row)
    body, inner_state = map_body(state, outer), node_state(inner_row)
    if body is not None and inner_state.sdfg is body.sdfg and body.sdfg.nodes() == [inner_state]:
        return plan_flatten_body(state, outer)
    if inner_state is not state or state.entry_node(inner) is not outer:
        return Refused(
            f"{inner.map.label} is not directly inside {outer.map.label}; name a doall, then the one inside it.",
            Refusal.WRONG_ROW_KIND,
        )
    where = {"outer_map_entry": outer, "inner_map_entry": inner}
    between = forwarded_outputs(state, outer, inner)
    if between and is_perfect_but_for(state, outer, inner, between):

        def commit() -> None:
            bypass_outputs(state, between, state.exit_node(outer))
            MapCollapse.apply_to(state.sdfg, annotate=False, save=False, **where)
            propagate_memlets_sdfg(state.sdfg.root_sdfg)

        return Rewrite("MapCollapse", commit)
    return pattern(MapCollapse, state.sdfg, where) or Refused(
        "blocked by MapCollapse: the outer doall holds more than the inner one, or the inner range reads the outer "
        "parameter.",
        Refusal.DEPENDENCE,
    )


def plan_unflatten_doall(row: Row) -> Rewrite | str:
    entry, state = cast(nodes.MapEntry, row[0]), node_state(row)
    if len(entry.map.params) < MIN_TILING_SIZE:
        return Refused(f"{entry.map.label} has one dimension; there is nothing to expand.", Refusal.WRONG_ROW_KIND)
    # every nested kernel keeps the kernel's own schedule: MapExpansion's default runs the inner ones sequentially
    options = {"inner_schedule": entry.map.schedule}
    return pattern(MapExpansion, state.sdfg, {"map_entry": entry}, options=options) or (
        f"blocked by MapExpansion: {entry.map.label} cannot be split into nested kernels."
    )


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


def plan_doall_to_for(row: Row) -> Rewrite | str:
    """``doall k: doall j: B`` becomes ``for k: doall j: B``: the outer doall runs in order and the inner doalls stay
    parallel, so its body can fuse with a sequential loop over the same range (``for-fusion``)."""
    entry, state = cast(nodes.MapEntry, row[0]), node_state(row)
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


def plan_tile_for(row: Row, tile_sizes: Sequence[int] = ()) -> Rewrite | str:
    loop = cast(LoopRegion, row[0])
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


def plan_untile_for(row: Row) -> Rewrite | str:
    loop = cast(LoopRegion, row[0])
    if UntileLoops().match_tile_pair(loop) is None:
        return Refused(
            f"{loop.label} is not a loop over tiles holding the loop over one tile's points.", Refusal.WRONG_ROW_KIND
        )

    def commit() -> object:
        if not UntileLoops().untile_loop(loop, loop.sdfg):
            return Refused(
                f"{loop.label} no longer untiles; the program changed since the move was listed.",
                Refusal.UNKNOWN_LABEL,
            )
        propagate_memlets_sdfg(loop.sdfg.root_sdfg)
        root = loop.sdfg.root_sdfg
        set_nested_sdfg_parent_references(root)
        root.reset_cfg_list()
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
    start, end = loop_analysis.get_init_assignment(loop), loop_analysis.get_loop_end(loop)
    stride = loop_analysis.get_loop_stride(loop)
    if start is None or end is None or stride is None:
        return None
    diff, step = constant(cast(sympy.Expr, end) - start, loop.sdfg), constant(stride, loop.sdfg)
    if diff is None or not step:
        return None
    return len(range(0, diff + (1 if step > 0 else -1), step))


def unroll_refusal(label: str, trips: int | None, max_iterations: int) -> str | None:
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


def plan_unroll_for(row: Row, max_iterations: int = PROBE_UNROLL) -> Rewrite | str:
    loop = cast(LoopRegion, row[0])
    reason = unroll_refusal(loop.label, loop_trips(loop), max_iterations)
    if reason is not None:
        return reason
    move = pattern(LoopUnroll, loop.sdfg, {"loop": loop})
    if move is None:
        return Refused(
            f"blocked by LoopUnroll: {loop.label} holds a break or continue, or is not a counted loop.",
            Refusal.DEPENDENCE,
        )
    return region_rewrite(move.name, loop.sdfg, move.commit)


def plan_unroll_doall(row: Row, max_iterations: int = PROBE_UNROLL) -> Rewrite | str:
    entry, state = cast(nodes.MapEntry, row[0]), node_state(row)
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
    return pattern(MapUnroll, state.sdfg, {"map_entry": entry}) or (
        f"blocked by MapUnroll: {entry.map.label} is a GPU doall."
    )


def plan_early_exit(row: Row, condition: str | None = None) -> Rewrite | str:
    """``for i: B`` becomes ``for i: B; if condition: break`` (:mod:`tactics.stages.early_exit`)."""
    loop = cast(LoopRegion, row[0])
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


def plan_exit_on_convergence(row: Row, containers: Sequence[str], tolerance: float | None, every: int) -> Rewrite | str:
    """``for i: B`` leaves once an iteration changes nothing it watches (:mod:`tactics.stages.convergence`)."""
    loop = cast(LoopRegion, row[0])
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
    program: dace.SDFG, config_values: Mapping[str, Sequence[int | float]], output_dir: Path
) -> Rewrite | str:
    """A new program: ``if (args == one of the value tuples) <program specialized for it> else <program>``. The
    variants are written to ``output_dir`` when the move is committed. ConfigPropagation leaves ``program`` as it is."""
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


def specialized_program(program: dace.SDFG, symbol: str | None, value: int | float | None) -> dace.SDFG | str:
    """A copy of ``program`` with ``symbol`` fixed to ``value`` and the branches that decides dropped, or why not:
    ``program`` stays as it is."""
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
    return fixed


def state_of_map(sdfg: dace.SDFG, label: str) -> SDFGState:
    """The state holding the map labeled ``label``, anywhere in ``sdfg``."""
    for node, graph in sdfg.all_nodes_recursive():
        if isinstance(node, nodes.MapEntry) and node.map.label == label and isinstance(graph, SDFGState):
            return graph
    raise KeyError(label)


def guarded_doalls(sdfg: dace.SDFG) -> Iterator[tuple[Row, ...]]:
    """The doalls whose nested-SDFG body holds a conditional as one of its top-level blocks."""
    for state, entry in map_rows(sdfg):
        body = map_body(state, entry)
        if body is not None and any(isinstance(block, ConditionalBlock) for block in body.sdfg.nodes()):
            yield ((entry, state),)


def map_if_trial(entry: nodes.MapEntry, state: SDFGState) -> tuple[SDFGState, nodes.MapEntry]:
    """The state and map to try a rewrite of ``entry`` on: a copy of the state alone when it is a state of the program
    itself, else a copy of the whole program, since an enclosing scope can decide it."""
    if state.sdfg is state.sdfg.root_sdfg:
        twin_state, copies = state_twin(state)
        return twin_state, cast(nodes.MapEntry, copies[entry])
    trial = copy.deepcopy(state.sdfg.root_sdfg)
    trial_state = state_of_map(trial, entry.map.label)
    (trial_entry,) = [
        n for n in trial_state.nodes() if isinstance(n, nodes.MapEntry) and n.map.label == entry.map.label
    ]
    return trial_state, trial_entry


def plan_map_if(row: Row) -> Rewrite | str:
    entry, state = cast(nodes.MapEntry, row[0]), node_state(row)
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


def plan_lib_move(row: Row, target: Row, place: str) -> Rewrite | str:
    if isinstance(target[0], nodes.MapEntry):
        return plan_lib_move_at_doall(row, target, place)
    plan = plan_lib_motion(row, target, place)
    if isinstance(plan, str):
        return plan
    return region_rewrite(f"lib-{place}", node_state(row).sdfg, plan)


def resolve_call(root: dace.SDFG, call: nodes.Node) -> Row | None:
    """The row of ``root`` holding what ``call`` holds: its label under its own type. ``None`` when it is gone or
    ambiguous."""
    found = [(n, s) for n, s in root.all_nodes_recursive() if n.label == call.label and isinstance(n, type(call))]
    return cast(Row, found[0]) if len(found) == 1 else None


def apply_lib_move_at_doall(
    home: SDFGState, entry: nodes.MapEntry, call_row: Row, after: bool, place: str
) -> Callable[[], object] | str:
    """Split ``home`` at ``entry`` and move ``call_row`` next to the split: the move's commit, or why it is refused.
    Probe and commit share it: both split first, since the move is only legal on the split state."""
    block = split_at(home, entry, after)
    root = home.sdfg.root_sdfg
    set_nested_sdfg_parent_references(root)
    root.reset_cfg_list()
    call, state = call_row[0], node_state(call_row)
    if state is home and call not in home.nodes():  # the split took the call along into the first part
        (state,) = home.parent_graph.predecessors(home)
    return plan_lib_motion((call, state), (block, None), place)


def stale_row(label: str) -> Refused:
    """The row ``label`` is gone or ambiguous: the program changed since the move was listed."""
    return Refused(f"{label} is gone; the program changed since the move was listed.", Refusal.UNKNOWN_LABEL)


def plan_lib_move_at_doall(row: Row, target: Row, place: str) -> Rewrite | str:
    """The call ``row`` into a state of its own just before or after (``place``) the doall ``target``: the doall's
    state splits there first (``lib_motion.split_at``), then the call moves as to a block. Tried on a copy, so a
    refused move leaves the state whole."""
    entry, home = cast(nodes.MapEntry, target[0]), node_state(target)
    if home.entry_node(entry) is not None:
        return Refused(f"{entry.map.label} is nested in a doall; name a top-level doall.", Refusal.WRONG_ROW_KIND)
    after = place == "after"
    why = split_refusal(home, entry, after)
    if why is not None:
        return why
    call = row[0]
    trial = copy.deepcopy(home.sdfg.root_sdfg)
    trial_home = state_of_map(trial, entry.map.label)
    (trial_entry,) = [n for n in trial_home.nodes() if isinstance(n, nodes.MapEntry) and n.map.label == entry.map.label]
    trial_row = resolve_call(trial, call)
    if trial_row is None:
        return stale_row(call.label)
    problem = apply_lib_move_at_doall(trial_home, trial_entry, trial_row, after, place)
    if isinstance(problem, str):
        return problem

    def commit() -> object:
        # the program may have changed since the probe, so the trial is redone on the program as it is now: a
        # refusal is returned and leaves the program as it was
        verify = copy.deepcopy(home.sdfg.root_sdfg)
        try:
            verify_home = state_of_map(verify, entry.map.label)
        except KeyError:
            return stale_row(entry.map.label)
        found = [n for n in verify_home.nodes() if isinstance(n, nodes.MapEntry) and n.map.label == entry.map.label]
        if len(found) != 1:
            return stale_row(entry.map.label)
        verify_row = resolve_call(verify, call)
        if verify_row is None:
            return stale_row(call.label)
        problem = apply_lib_move_at_doall(verify_home, found[0], verify_row, after, place)
        if isinstance(problem, str):
            return problem
        done = apply_lib_move_at_doall(home, entry, row, after, place)
        if isinstance(done, str):
            return done
        done()
        root = home.sdfg.root_sdfg
        set_nested_sdfg_parent_references(root)
        root.reset_cfg_list()
        return None

    return Rewrite(f"lib-{place}", commit)


def plan_split_blocking_move(row: Row) -> Rewrite | str:
    plan = plan_split_blocking(row)
    if isinstance(plan, str):
        return plan
    return region_rewrite(SPLIT_BLOCKING, node_state(row).sdfg, plan)


def blocking_rows(sdfg: dace.SDFG) -> Iterator[tuple[Row]]:
    """Every top-level blocking communication row that has a start-and-wait form."""
    for state in sdfg.states():
        for node in state.nodes():
            if is_call(state, node) and split_blocking_refusal(state, node) is None:
                yield ((node, state),)


def plan_skew_wavefront(row: Row, tile_sizes: Sequence[int] = (), target: str = "cpu") -> Rewrite | str:
    """Skew the nest of loop ``row`` so each diagonal runs as a doall (DaCe's :class:`WavefrontSkew`, which derives
    the skew from the dependences), tiled along the diagonal where it can. ``tile_sizes``, two extents, replace the
    tiling's defaults."""
    loop = cast(LoopRegion, row[0])
    if tile_sizes and (len(tile_sizes) != SKEW_TILE_DIMS or min(tile_sizes) < MIN_TILE_SIZE):
        return Refused(
            f"{SKEW_WAVEFRONT} takes tile_sizes as {SKEW_TILE_DIMS} positive extents (along {loop.label}, then along "
            "the diagonal), or none for DaCe's defaults.",
            Refusal.ARGUMENT,
        )
    skew = WavefrontSkew(target=target)
    if tile_sizes:
        if target == "gpu":
            skew.gpu_tile_i, skew.gpu_tile_j = tile_sizes
        else:
            skew.tile_i, skew.tile_j = tile_sizes
    sdfg = loop.sdfg
    plan = skew.plan_or_reason(loop, sdfg, occurrence_index(sdfg))
    if isinstance(plan, str):
        return Refused(f"blocked by WavefrontSkew: {loop.label}: {plan}.", Refusal.DEPENDENCE)
    return region_rewrite("WavefrontSkew", sdfg, lambda: skew.commit(plan, sdfg))


def early_exits(loop: LoopRegion) -> list[str]:
    """The blocks that end an iteration of ``loop`` early: its own break and continue (not those of a loop inside
    it), and a return anywhere in it."""
    found: list[str] = []
    pending: list[ControlFlowRegion] = [loop]
    while pending:
        region = pending.pop()
        for block in region.nodes():
            if isinstance(block, (BreakBlock, ContinueBlock, ReturnBlock)):
                found.append(type(block).__name__)
            elif isinstance(block, ConditionalBlock):
                pending.extend(branch for condition, branch in block.branches)
            elif isinstance(block, LoopRegion):
                found += [
                    type(inner).__name__
                    for inner in block.all_control_flow_blocks(recursive=True)
                    if isinstance(inner, ReturnBlock)
                ]
            elif isinstance(block, ControlFlowRegion):
                pending.append(block)
    return found


def ordered_side_effect_in(region: ControlFlowRegion) -> str | None:
    """The label of a node in ``region`` with a side effect, which must keep its order (a communication call), or
    ``None``."""
    for node, parent in region.all_nodes_recursive():
        if isinstance(node, nodes.CodeNode) and isinstance(parent, SDFGState):
            if node.has_side_effects(parent.sdfg):
                return str(node.label)
    return None


def plan_for_to_doall(row: Row, force: bool = False) -> Rewrite | str:
    """The sequential loop ``row`` becomes a doall where DaCe's :class:`LoopToMap` proves its iterations independent.
    With ``force`` the agent vouches for the containers: conflicts between iterations on them are waived, and every
    other condition still holds (bounds, ordered side effects, symbols one iteration hands to the next)."""
    loop = cast(LoopRegion, row[0])
    lift = LoopToMap()
    lift.loop = loop
    lift.keep_small_loops_sequential = False  # the agent asked for this loop
    name = "LoopToMap"
    if not lift.probe():
        refusal = lift.last_refusal
        why = "it gave no reason" if refusal is None else refusal.message
        if not force:
            return Refused(f"blocked by LoopToMap: {loop.label}: {why}.", Refusal.DEPENDENCE)
        exits = early_exits(loop)
        if exits:
            # permissive mode would map a body that leaves the loop early, which a map cannot
            return Refused(
                f"{loop.label} holds a {exits[0]}, which leaves the loop early; force does not waive that.",
                Refusal.WRONG_ROW_KIND,
            )
        ordered = ordered_side_effect_in(loop)
        if ordered is not None:
            # canonicalization orders such calls through data, a conflict that permissive mode would waive
            return Refused(
                f"{loop.label} holds {ordered}, whose side effect is ordered across iterations; force does not "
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


def in_parallel_doall(state: SDFGState, entry: nodes.MapEntry) -> bool:
    """Whether ``entry`` runs inside another doall, of its state or around the nested SDFG that holds it."""
    if state.entry_node(entry) is not None:
        return True
    sdfg = state.sdfg
    while sdfg.parent_nsdfg_node is not None:
        parent = cast(SDFGState, sdfg.parent)
        if parent.entry_node(sdfg.parent_nsdfg_node) is not None:
            return True
        sdfg = parent.sdfg
    return False


def schedule_text(entry: nodes.MapEntry) -> str:
    """The OpenMP schedule of ``entry`` as ``set-schedule-cpu`` takes it: ``dynamic,16 threads=8``."""
    found = entry.map.omp_schedule
    text = next((name for name, value in CPU_SCHEDULES.items() if value == found), None)
    if text is None:
        return Refused(
            f"{entry.map.label} has schedule {found}, which set-schedule-cpu does not take; "
            f"it takes {list(CPU_SCHEDULES)}.",
            Refusal.ARGUMENT,
        )
    if str(entry.map.omp_chunk_size) != "0":
        text += f",{entry.map.omp_chunk_size}"
    if entry.map.omp_num_threads > 0:
        text += f" threads={entry.map.omp_num_threads}"
    return text


def plan_set_schedule_cpu(
    row: Row, schedule: str | None, chunk: int | None, threads: int | None, in_persistent: bool = False
) -> Rewrite | str:
    """The OpenMP schedule of the outermost doall ``row``, its chunk and its team size (``None``: no clause).
    ``in_persistent``: the doall runs inside a persistent kernel's team, which sets the team size."""
    entry, state = cast(tuple[nodes.MapEntry, SDFGState], row)
    label = entry.map.label
    if in_parallel_doall(state, entry):
        return Refused(
            f"{label} runs inside another doall, whose threads each run it in order, so a schedule changes nothing; "
            "set the schedule of the outermost doall.",
            Refusal.WRONG_ROW_KIND,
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
    if threads is not None and in_persistent:
        return Refused(
            f"{label} runs inside a persistent kernel, whose team runs every doall of it; threads changes nothing there. "
            "Leave threads out.",
            Refusal.ARGUMENT,
        )

    def commit() -> None:
        entry.map.omp_schedule = CPU_SCHEDULES[schedule]
        entry.map.omp_chunk_size = 0 if chunk is None else chunk
        entry.map.omp_num_threads = 0 if threads is None else threads

    return Rewrite("OpenMP schedule", commit)


@dataclass(frozen=True, slots=True)
class GpuChoice:
    """What ``set-schedule-gpu`` chose for one doall: the thread block of a kernel doall, or the schedule of a doall
    inside one. The session keeps it per kernel and sets it after every placement, which resets both."""

    block: tuple[int, ...] = ()
    schedule: str = "sequential"
    #: For a queue schedule, how many round widths a block or warp takes from a range at once. 0 takes all of it.
    chunk: int = 0

    def text(self) -> str:
        if self.block:
            return f"block={list(self.block)}"
        return f"{self.schedule}, chunk={self.chunk}" if self.chunk else self.schedule


def gpu_role(state: SDFGState, entry: nodes.MapEntry) -> str | None:
    """``kernel`` for an outermost doall of a GPU kernel's body, ``inner`` for a doall directly inside one, else
    ``None``: deeper doalls run in order on each thread."""
    if in_parallel_doall(state, entry):
        outer = state.entry_node(entry)
        if isinstance(outer, nodes.MapEntry) and not in_parallel_doall(state, outer):
            return "inner"
        return None
    return "kernel"


def plan_set_schedule_gpu(
    row: Row, block: Sequence[int], schedule: str | None, chosen: Mapping[str, GpuChoice], chunk: int | None = None
) -> GpuChoice | str:
    """The choice ``set-schedule-gpu`` makes for the doall ``row`` of a GPU kernel's body, given what the kernel's
    other doalls hold (``chosen``, by label), or why it is refused. DaCe's GPU code generator takes a kernel's thread
    block either from the kernel doall or from the doalls its threads share, never both. A dynamic doall's block size
    comes from DaCe's configuration (``compiler.cuda.dynamic_map_block_size``), and static and dynamic doalls cannot
    share a kernel."""
    entry, state = cast(tuple[nodes.MapEntry, SDFGState], row)
    label, role = entry.map.label, gpu_role(state, entry)
    if role is None:
        return Refused(
            f"{label} runs inside a doall inside the kernel, in order on each thread; set-schedule-gpu takes the kernel "
            "doall or a doall directly inside it.",
            Refusal.WRONG_ROW_KIND,
        )
    if role == "kernel":
        if chunk is not None:
            return Refused(
                f"{entry.map.label} is the kernel doall: chunk goes with a queue schedule.", Refusal.ARGUMENT
            )
        return kernel_doall_choice(entry, state, block, schedule, chosen)
    return inner_doall_choice(entry, state, block, schedule, chosen, chunk)


def kernel_doall_choice(
    entry: nodes.MapEntry,
    state: SDFGState,
    block: Sequence[int],
    schedule: str | None,
    chosen: Mapping[str, GpuChoice],
) -> GpuChoice | str:
    """:func:`plan_set_schedule_gpu` on a kernel doall: a thread block, unless a doall inside it shares the threads."""
    label = entry.map.label
    inner = [
        other.map.label
        for other in state.scope_children()[entry]
        if isinstance(other, nodes.MapEntry) and chosen.get(other.map.label, GpuChoice()).schedule != "sequential"
    ]
    if schedule is not None:
        return Refused(
            f"{label} is the kernel doall: it takes block, the threads of one block; schedule goes "
            "on a doall inside it.",
            Refusal.ARGUMENT,
        )
    last = int(dace.Config.get("compiler", "cuda", "block_size_lastdim_limit"))
    if (
        not 1 <= len(block) <= MAX_BLOCK_DIMS
        or any(size < MIN_TILE_SIZE for size in block)
        or prod(block) > MAX_BLOCK_THREADS
        or (len(block) == MAX_BLOCK_DIMS and block[2] > last)
    ):
        return Refused(
            f"block takes one to three positive sizes of at most {MAX_BLOCK_THREADS} threads in all, the third of "
            f"at most {last}; not {list(block)}.",
            Refusal.ARGUMENT,
        )
    if inner:
        return Refused(
            f"{', '.join(inner)} in {label} share the block's threads, so their schedule fixes the block; set them "
            "to sequential first.",
            Refusal.ARGUMENT,
        )
    # Pad shorter block specs with 1s to match CUDA dim3 semantics.
    rank = min(len(entry.map.params), MAX_BLOCK_DIMS)
    if len(block) > rank:
        return Refused(
            f"block takes one size per dimension of {label}, at most {rank}; not {list(block)}.",
            Refusal.ARGUMENT,
        )
    return GpuChoice(block=(*block, *(1,) * (rank - len(block))))


def sibling_clash(
    entry: nodes.MapEntry, state: SDFGState, schedule: str, chosen: Mapping[str, GpuChoice]
) -> str | None:
    """Why ``schedule`` on ``entry`` clashes with a sibling doall in the same kernel doall: static and dynamic doalls
    cannot share a kernel. ``None`` when every sibling shares it the same way."""
    kernel = cast(nodes.MapEntry, state.entry_node(entry))
    siblings = {
        other.map.label: chosen.get(other.map.label, GpuChoice()).schedule
        for other in state.scope_children()[kernel]
        if isinstance(other, nodes.MapEntry) and other is not entry
    }
    kind = GPU_INNER_SCHEDULES[schedule]
    clash = [name for name, held in siblings.items() if held != "sequential" and GPU_INNER_SCHEDULES[held] is not kind]
    if not clash:
        return None
    return (
        f"{', '.join(clash)} in the same kernel is shared another way; static and dynamic doalls cannot share a kernel."
    )


def static_extent_refusal(entry: nodes.MapEntry) -> str | None:
    """Why a static inner doall ``entry`` cannot give each thread of the block one iteration: its extent is unbounded
    or above :data:`MAX_BLOCK_THREADS`. ``None`` when it fits."""
    # bounded the way DaCe sizes a thread block: min(N, (i + 1) * 32) - i * 32 is 32, its last block guarded
    extent = prod(dace.symbolic.overapproximate(size) for size in entry.map.range.size())
    if dace.symbolic.issymbolic(extent) or int(extent) > MAX_BLOCK_THREADS:
        return (
            f"a static doall gives each thread of the block one iteration, so its extent ({extent}) must be "
            f"bounded by a constant of at most {MAX_BLOCK_THREADS}; tile it first, or take dynamic."
        )
    return None


def inner_doall_choice(
    entry: nodes.MapEntry,
    state: SDFGState,
    block: Sequence[int],
    schedule: str | None,
    chosen: Mapping[str, GpuChoice],
    chunk: int | None,
) -> GpuChoice | str:
    """:func:`plan_set_schedule_gpu` on a doall directly inside the kernel doall: how its threads share it."""
    label = entry.map.label
    kernel = cast(nodes.MapEntry, state.entry_node(entry))
    if block:
        return Refused(f"{label} is inside the kernel doall {kernel.map.label}; block goes on that.", Refusal.ARGUMENT)
    if schedule not in GPU_INNER_SCHEDULES:
        return Refused(
            f"set-schedule-gpu takes schedule, one of {list(GPU_INNER_SCHEDULES)}, on {label}; not {schedule!r}.",
            Refusal.ARGUMENT,
        )
    if chunk is not None and (schedule not in GPU_QUEUE_SCHEDULES or chunk < MIN_QUEUE_CHUNK):
        return Refused(
            f"chunk is a number of round widths, at least 0, and goes with {' or '.join(GPU_QUEUE_SCHEDULES)}; not "
            f"chunk={chunk} with {schedule}.",
            Refusal.ARGUMENT,
        )
    if schedule == "sequential":
        return GpuChoice()
    if chosen.get(kernel.map.label, GpuChoice()).block:
        return Refused(
            f"the kernel doall {kernel.map.label} has a block of its own; set-schedule-gpu takes the block from one "
            "place only. Roll that move back first.",
            Refusal.ARGUMENT,
        )
    clash = sibling_clash(entry, state, schedule, chosen)
    if clash is not None:
        return Refused(clash, Refusal.ARGUMENT)
    if schedule in GPU_QUEUE_SCHEDULES and len(entry.map.params) != 1:
        return Refused(f"a {schedule} doall has one dimension; {label} has {len(entry.map.params)}.", Refusal.ARGUMENT)
    if schedule == "static":
        refused = static_extent_refusal(entry)
        if refused is not None:
            return Refused(refused, Refusal.ARGUMENT)
    return GpuChoice(schedule=schedule, chunk=chunk or 0)


def set_gpu_choices(sdfg: dace.SDFG, choices: Mapping[str, Mapping[str, GpuChoice]]) -> None:
    """Set the choices of ``set-schedule-gpu`` on the placed GPU kernels of ``sdfg``, by kernel name and doall label.
    A label a later move retired is skipped."""
    for ext in external_calls(sdfg):
        held = choices.get(ext.name)
        if not held or ext.schedule not in dtypes.GPU_SCHEDULES or ext.standalone_sdfg is None:
            continue
        for node, owner in ext.standalone_sdfg.all_nodes_recursive():
            if isinstance(node, nodes.MapEntry) and node.map.label in held:
                choice = held[node.map.label]
                if choice.block:
                    node.map.gpu_block_size = list(choice.block)
                elif choice.schedule != "sequential":
                    node.map.schedule = GPU_INNER_SCHEDULES[choice.schedule]
                    if choice.schedule in GPU_QUEUE_SCHEDULES:
                        guided = choice.schedule == "guided"
                        node.map.omp_schedule = (
                            dtypes.OMPScheduleType.Guided if guided else dtypes.OMPScheduleType.Default
                        )
                        node.map.omp_chunk_size = choice.chunk


def plan_hoist_invariant_code(row: Row) -> Rewrite | str:
    """LoopInvariantCodeMotion on the one for loop or doall ``row`` names."""
    if isinstance(row[0], LoopRegion):
        return plan_hoist_invariant_for(row)
    return plan_hoist_invariant_doall(row)


def plan_sink_invariant_code(row: Row, container: str | None) -> Rewrite | str:
    """The statements before the for loop or doall ``row`` names that compute ``container`` move into it."""
    obj = row[0]
    if container is None:
        return Refused(
            f"{SINK_INVARIANT_CODE} takes container=, the temporary whose statements sink; list_moves names them.",
            Refusal.ARGUMENT,
        )
    sdfg = obj.sdfg if isinstance(obj, LoopRegion) else node_state(row).sdfg
    desc = sdfg.arrays.get(container)
    if desc is None or not desc.transient:
        what = "no container" if desc is None else "an argument, not a temporary"
        return Refused(f"{container} is {what} of {sdfg.label}; only a temporary sinks.", Refusal.ARGUMENT)
    if isinstance(obj, LoopRegion):
        loop = obj
        planned = plan_sink_loop(loop, container)
        rewrite = region_rewrite("sink_into_loop", sdfg, lambda: sink_into_loop(loop, container))
    else:
        entry, state = cast(nodes.MapEntry, obj), node_state(row)
        planned = plan_sink_map(state, entry, container)
        rewrite = region_rewrite("sink_into_map", sdfg, lambda: sink_into_map(state, entry, container))
    if isinstance(planned, str):
        return Refused(planned, Refusal.DEPENDENCE)
    return rewrite


def sinkable_containers(row: Row) -> list[str]:
    """The temporaries whose statements can sink into the for loop or doall ``row`` names, sorted."""
    obj = row[0]
    if isinstance(obj, LoopRegion):
        source = predecessor_state(obj)
        if source is None:
            return []
        names = {n.data for n in source.data_nodes() if source.in_degree(n) > 0}
        return [name for name in sorted(names) if isinstance(plan_sink_loop(obj, name), SinkPlan)]
    entry, state = cast(nodes.MapEntry, obj), node_state(row)
    names = {e.data.data for e in state.in_edges(entry) if e.data.data is not None}
    return [name for name in sorted(names) if isinstance(plan_sink_map(state, entry, name), SinkPlan)]


def plan_lift_transient(row: Row, container: str | None) -> Rewrite | str:
    """``lift_one`` of dace-extended's LiftTransients on ``container`` of the doall ``row``'s body."""
    refused = plan_lift(row, container)
    if refused is not None:
        return refused
    assert container is not None, "plan_lift requires one"
    entry, state = cast(nodes.MapEntry, row[0]), node_state(row)
    return Rewrite("LiftTransients", lambda: lift(state, entry, container))


def plan_hoist_invariant_for(row: Row) -> Rewrite | str:
    loop = cast(LoopRegion, row[0])
    if not loop_has_invariant_code(loop):
        return Refused(
            f"nothing in {loop.label} is loop-invariant: every statement reads what an iteration changes.",
            Refusal.DEPENDENCE,
        )
    return region_rewrite("LoopInvariantCodeMotion", loop.sdfg, lambda: hoist_loop_region(loop))


def plan_hoist_invariant_doall(row: Row) -> Rewrite | str:
    entry, state = cast(nodes.MapEntry, row[0]), node_state(row)
    # the map whose scope decides invariance: a hoist leaves the whole perfect nest or stays, as in canonical form
    root = LoopInvariantCodeMotion().variant_root(state, entry)
    if not map_has_invariant_code(state, entry, root):
        return Refused(
            f"nothing in {entry.map.label} is invariant: every statement reads what an iteration changes.",
            Refusal.DEPENDENCE,
        )
    return Rewrite("LoopInvariantCodeMotion", lambda: hoist_map_scope(state, entry, root))


PLANNERS: dict[str, Callable[..., Rewrite | str]] = {
    "for-fusion": plan_loop_fusion,
    "for-fission": plan_loop_fission,
    "doall-fusion": plan_map_fusion,
    "doall-fission": plan_map_fission,
    "subgraph-fission": plan_subgraph_fission,
    "interchange-for-doall": plan_loop_map,
    "interchange-doall-for": plan_map_loop,
    "interchange-doall-doall": plan_map_map,
    "interchange-for-for": plan_loop_loop,
    INLINE_LIBRARY: plan_inline_library,
    SET_IMPLEMENTATION: plan_set_implementation,
    "tile-doall": plan_tile_doall,
    "untile-doall": plan_untile_doall,
    "flatten-doalls": plan_flatten_doalls,
    "unflatten-doall": plan_unflatten_doall,
    "doall-to-for": plan_doall_to_for,
    "snapshot-reads": plan_snapshot_reads,
    "tile-for": plan_tile_for,
    "untile-for": plan_untile_for,
    "unroll-for": plan_unroll_for,
    "unroll-doall": plan_unroll_doall,
    HOIST_INVARIANT_CODE: plan_hoist_invariant_code,
    HOIST_INVARIANT_GUARD: plan_hoist_invariant_guard,
    DROP_IMPLIED_GUARD: plan_drop_implied_guard,
    SINK_INVARIANT_GUARD: plan_sink_invariant_guard,
    LIB_BEFORE: lambda row, target: plan_lib_move(row, target, "before"),
    LIB_AFTER: lambda row, target: plan_lib_move(row, target, "after"),
    LIB_INTO: lambda row, target: plan_lib_move(row, target, "into"),
    SPLIT_BLOCKING: lambda row: plan_split_blocking_move(row),
    "stage-loads-shared": plan_stage_loads_shared,
    COPY_TO_TMA: plan_copy_to_tma,
    SET_PIPELINE_DEPTH: plan_set_pipeline_depth,
}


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
#: The kinds that take one row or more, each of their shape's one row kind.
VARIADIC = frozenset({PERSISTENT_KERNEL, *RUN_ON_KINDS})

#: Kind -> (transformation, what it does). A test keeps the keys those of :data:`MOVE_SHAPES`.
MOVE_TEXT: dict[str, tuple[str, str]] = {
    "for-fusion": ("LoopFusion", "two adjacent loops over the same range become one loop."),
    "for-fission": ("LoopFission", "a loop of independent statement groups becomes one loop per group."),
    "doall-fusion": (
        "MapFusionVertical / OTFMapFusion / MapFusionHorizontal",
        "two doalls of one state become one: a producer with its consumer (recomputed there if need be), or an independent pair.",
    ),
    "doall-fission": (
        "MapFission",
        (
            "a doall becomes one doall per independent group of outputs. Fuse back the pieces that share data "
            "(doall-fusion)."
        ),
    ),
    SPLIT_DOALL: (
        "split-doall",
        "one parameter's range is cut at a point, and the two parts sit side by side in the same state.",
    ),
    "subgraph-fission": (
        "SubgraphFission",
        "a doall whose body holds several states becomes two doalls, cut after the named state.",
    ),
    "interchange-for-doall": (
        "MoveLoopIntoMap",
        "for t: doall i: B becomes doall i: for t: B (the doall goes outside).",
    ),
    "interchange-doall-for": (
        "MapLoopInterchange",
        "doall i: for t: B becomes for t: doall i: B. The loop must be the whole body of the doall.",
    ),
    "interchange-doall-doall": (
        "MapInterchange",
        "a doall trades places with the doall directly inside it.",
    ),
    "interchange-for-for": (
        "the header swap of MinimizeAccessStrides, judged by the exact dependences of WavefrontSkew",
        "for i: for j: B becomes for j: for i: B. The inner loop must be the whole body of the outer one.",
    ),
    INLINE_LIBRARY: (
        "LibraryNode.expand (pure, else specialize), then canonicalization",
        "a library call becomes the plain doalls and statements that compute it.",
    ),
    SET_IMPLEMENTATION: (
        "LibraryNode.implementation (implementation, one list_moves offers)",
        "a library call is built through the named implementation.",
    ),
    "tile-doall": (
        "MapTiling (tile_sizes, one per dimension)",
        "doall i: B becomes tile doalls over tiles of tile_sizes.",
    ),
    "untile-doall": (
        "UntileLoops (map tile pairs)",
        "the inverse of tile-doall: a doall over tiles and the one over a tile's points become one.",
    ),
    "flatten-doalls": ("MapCollapse", "doall i: doall j: B becomes doall (i, j): B, one parallel space."),
    "unflatten-doall": ("MapExpansion", "the inverse of flatten-doalls: doall (i, j): B becomes doall i: doall j: B."),
    "doall-to-for": (
        "MapToForLoop",
        "the outer doall runs in order and the doalls inside stay parallel.",
    ),
    FOR_TO_DOALL: (
        "LoopToMap (force, optional)",
        "for i: B becomes doall i: B where DaCe proves independence (force vouches for the arrays).",
    ),
    SET_SCHEDULE_CPU: (
        "the map's OpenMP schedule (schedule, chunk and threads; in a CPU kernel only)",
        "an outermost doall of a kernel runs under the schedule, chunk and team size.",
    ),
    SET_SCHEDULE_GPU: (
        "the kernel's thread block (gpu_block_size), or the schedule of a doall inside it (in a GPU kernel only)",
        "block sets the threads of one block, and a doall inside it takes sequential, static, dynamic or guided.",
    ),
    "snapshot-reads": (
        "a doall of its own that copies each slice (SnapshotReads)",
        "a doall that reads a slice another doall writes copies the slice first.",
    ),
    SKEW_WAVEFRONT: (
        "WavefrontSkew (tile_sizes, optional: the extents along the loop and along the diagonal)",
        "a wavefront nest becomes a sequential loop over diagonals, each run as a doall.",
    ),
    "tile-for": (
        "LoopTiling (tile_sizes, one size)",
        "for i: B becomes a loop over tiles of the given size and a loop over one tile's points.",
    ),
    "untile-for": (
        "UntileLoops",
        "the inverse of tile-for: a loop over tiles and the one over a tile's points become one.",
    ),
    "unroll-for": (
        "LoopUnroll (max_iterations, the largest trip count you accept)",
        "a constant-trip loop becomes one copy of its body per iteration.",
    ),
    "unroll-doall": (
        "MapUnroll (max_iterations, the largest trip count you accept)",
        "a constant-range doall becomes one copy of its body per iteration.",
    ),
    HOIST_INVARIANT_GUARD: (
        (
            "MoveLoopInvariantIfUp on a for loop; hoist_map_invariant_guards on a doall (tried on a copy; lifts "
            "this doall's if only)"
        ),
        "for i: if c: B becomes if c: for i: B, and doall i: if c: B becomes if c: doall i: B.",
    ),
    DROP_IMPLIED_GUARD: (
        "drop_implied_guard of DaCe's DropImpliedGuards, on this doall's guards only",
        "doall i: if count != 0 and flag[i]: S becomes doall i: if flag[i]: S.",
    ),
    SINK_INVARIANT_GUARD: (
        (
            "MoveIfIntoLoop on a branch that ends in one for loop; push_if_into_maps on a branch that is one state of "
            "doalls"
        ),
        "the inverse of hoist-invariant-guard: the test runs every iteration.",
    ),
    SINK_INVARIANT_CODE: (
        "sink_into_loop or sink_into_map (container, the temporary to sink)",
        "the statements of one temporary move into the loop or doall that reads it, which can open a fusion.",
    ),
    HOIST_INVARIANT_CODE: (
        "LoopInvariantCodeMotion on this for loop or doall",
        "statements that use nothing the iterations change run once, before the loop or doall.",
    ),
    LIB_BEFORE: (
        "a state of its own, checked against the read and write sets of every block it crosses",
        "a library call leaves its state for a new state just before the named block.",
    ),
    LIB_AFTER: (
        "a state of its own, checked against the read and write sets of every block it crosses",
        "as lib-before, into a new state just after the named block.",
    ),
    SPLIT_BLOCKING: (
        "Isend / Irecv / nonblocking collective, and Wait",
        "a blocking communication row becomes the start operation and a Wait after it.",
    ),
    LIB_INTO: (
        "the named state, ordered there by its access nodes and empty edges",
        "a library call joins an existing state beside it, where it can fuse with what is there.",
    ),
    ROLLBACK: (
        "the session's history (the last 8 changes)",
        "back to the program before the last move or default stage.",
    ),
    PROPAGATE_CONFIG: (
        (
            "ConfigPropagation (config_values: for each scalar argument or free symbol, the list of values you expect "
            "at run time)"
        ),
        "the program gets one body specialized for each combination of the listed values, and keeps the original for any other.",
    ),
    EARLY_EXIT: (
        (
            "a break at the end of the loop's body (condition: a test over scalars, symbols and array elements such "
            "as err < bound or changed[0] == 0; because: why the skipped iterations change nothing beyond the "
            "tolerance)"
        ),
        (
            "for i: B becomes for i: B, if condition: break. A reduction the condition needs (nothing changed) must "
            "already be a scalar of the program: the move builds none."
        ),
    ),
    EXIT_ON_CONVERGENCE: (
        (
            "ExitOnConvergence (containers: the arrays watched, none given: all the loop carries. tolerance: the "
            "largest change of an element that counts as none. every: compare in each every-th iteration. because: "
            "needed when not proven)"
        ),
        (
            "the loop breaks after an iteration that changed nothing watched. Proven without a tolerance when all it "
            "carries is watched and the body reads no counter."
        ),
    ),
    SPECIALIZE_SYMBOL: (
        "specialize_variant (symbol: a scalar argument or free symbol; value: the one value it has on every call)",
        "the program is built for one value of the symbol and has no body for any other.",
    ),
    COMPRESS_INDICES: (
        ("compress_index_arrays (containers: read-only integer index arrays; dtype: uint8, uint16, int8 or int16)"),
        "index arrays are read narrowed when a range check on the first call finds that every value fits, else as they were.",
    ),
    COMPRESS_INDICES_ASSUMED: (
        (
            "narrow_index_arrays (containers: read-only integer index arrays; dtype: uint8, uint16, int8 or int16; "
            "because: why every value fits)"
        ),
        "the index arrays are read narrowed, with no check and no other body.",
    ),
    VECTORIZE_DOALL: (
        "VectorizeMap (lanes: per vectorized dimension, innermost last; isa)",
        "the innermost doalls run as vector code of the given lanes, for the given isa.",
    ),
    SET_FP_MODE: (
        "the compiler's floating-point flags of one kernel (scope; fp_mode: strict-ieee, contract-fma, fast-math)",
        "the kernel is built in that mode only.",
    ),
    PERSISTENT_KERNEL: (
        "MegakernelLoops (consecutive rows inside scope, the kernel)",
        "consecutive rows of one kernel run as one persistent kernel.",
    ),
    RUN_ON_CPU: (
        "the placement of kernels (labels: kernel names)",
        "the kernels run on the CPU, as OpenMP code.",
    ),
    RUN_ON_GPU: (
        "the placement of kernels (labels: kernel names)",
        "the kernels run on the GPU. Every other kernel keeps its device.",
    ),
    RUN_ON_CPU_PERSISTENT: (
        "MegakernelLoops over kernels (labels: kernel names, consecutive in one region)",
        "the longest chain of doalls and loops in a kernel runs as one persistent kernel on the CPU.",
    ),
    RUN_ON_GPU_PERSISTENT: (
        "MegakernelLoops over kernels (labels: kernel names, consecutive in one region)",
        "as run-on-cpu-persistent, on the GPU.",
    ),
    CHANGE_PRECISION: (
        "a new element type of one array (container; dtype: float64, float32, float16): an internal one, or an argument",
        "the array is stored, read and written in dtype.",
    ),
    LIFT_TRANSIENT: (
        "lift_one of LiftTransients (container: the temporary of the doall's body)",
        "a temporary the doall's body allocates moves out to the program, one slab per iteration.",
    ),
    PRIVATIZE_TRANSIENT: (
        "privatize_transient of PrivatizeTransients (container: the program's temporary)",
        "the inverse of lift-transient: the temporary moves into the one doall body that uses it.",
    ),
    SET_LIFETIME: (
        "set_lifetime (container; lifetime: scope, program or persistent)",
        "the temporary is allocated per scope, once per call, or once across calls.",
    ),
    COMPLEX_TO_REAL: (
        "relayout's split_complex, on every complex array",
        "complex data is stored as real and imaginary arrays, and a complex product runs as real products.",
    ),
    RELAYOUT: (
        "relayout's apply_requests (operation: one layout operation of the bench's requests on an array argument)",
        "the program works on the argument as the operation lays it out.",
    ),
    SET_PIPELINE_DEPTH: (
        "LoopRegion.pipeline_depth, lowered by LowerMultipleBuffering (depth: the stages)",
        "a kernel loop's staged loads run as a pipeline of depth stages.",
    ),
    COPY_TO_TMA: ("CopyLibraryNode implementation MemoryEngineBulk", "staged tile copies go through the TMA unit."),
    "stage-loads-shared": (
        "StageLoadsThroughSharedMemory (block: the thread block)",
        "a GPU kernel runs one thread block per tile, staging reused tiles in shared memory.",
    ),
}


def move_kinds() -> list[MoveKind]:
    """Every move kind, in :data:`MOVE_SHAPES` order."""
    return [
        MoveKind(
            kind=kind,
            rows=tuple(ROW_KEYWORDS[t] for t in shape) + (("...",) if kind in VARIADIC else ()),
            runs=MOVE_TEXT[kind][0],
            does=MOVE_TEXT[kind][1],
            args=MOVE_ARGS[kind],
            category=category_of(kind),
            device=MOVES[kind].device,
            reach=MOVES[kind].reach,
            legality=MOVES[kind].legality,
            inverse=INVERSE.get(kind),
        )
        for kind, shape in MOVE_SHAPES.items()
    ]


def shape_refusal(kind: str, rows: Sequence[Row]) -> str | None:
    """Why ``rows`` cannot make a move of ``kind``: a row of the wrong kind. ``None`` when every row fits."""
    for (obj, row_state), wanted in zip(rows, MOVE_SHAPES[kind]):
        if not isinstance(obj, wanted):
            expected = ", ".join(ROW_KEYWORDS[t] for t in MOVE_SHAPES[kind])
            return Refused(
                f"{kind} takes ({expected}); {tree_label(obj)!r} is a {type(obj).__name__}.", Refusal.WRONG_ROW_KIND
            )
    return None


def dispatch_shaped_move(
    kind: str,
    rows: Sequence[Row],
    tile_sizes: Sequence[int],
    implementation: str | None,
    max_iterations: int,
    isa: str,
    target: str,
    force: bool,
    schedule: str | None,
    chunk: int | None,
    threads: int | None,
    container: str | None,
    depth: int,
    at: Mapping[str, str] | None,
    in_persistent: bool,
    condition: str | None,
    containers: Sequence[str],
    tolerance: float | None,
    every: int,
) -> Rewrite | str:
    """The move ``kind`` makes of shape-checked ``rows``. ``plan_move`` judges the shapes first."""
    if kind == VECTORIZE_DOALL:
        return plan_auto_vectorize(rows[0], tile_sizes=tile_sizes, isa=isa)
    if kind == SKEW_WAVEFRONT:
        return plan_skew_wavefront(rows[0], tile_sizes=tile_sizes, target=target)
    if kind == FOR_TO_DOALL:
        return plan_for_to_doall(rows[0], force=force)
    if kind == SINK_INVARIANT_CODE:
        return plan_sink_invariant_code(rows[0], container=container)
    if kind == LIFT_TRANSIENT:
        return plan_lift_transient(rows[0], container=container)
    if kind == SET_PIPELINE_DEPTH:
        return plan_set_pipeline_depth(rows[0], depth=depth)
    if kind == SPLIT_DOALL:
        return plan_split_doall(rows[0], at=at)
    if kind == EARLY_EXIT:
        return plan_early_exit(rows[0], condition=condition)
    if kind == EXIT_ON_CONVERGENCE:
        return plan_exit_on_convergence(rows[0], containers, tolerance, every)
    if kind == SET_SCHEDULE_CPU:
        return plan_set_schedule_cpu(
            rows[0], schedule=schedule, chunk=chunk, threads=threads, in_persistent=in_persistent
        )
    if kind in SIZED:
        return PLANNERS[kind](*rows, tile_sizes=tile_sizes)
    if kind == SET_IMPLEMENTATION:
        return PLANNERS[kind](*rows, implementation=implementation)
    if kind in UNROLLS:
        return PLANNERS[kind](*rows, max_iterations=max_iterations)
    return PLANNERS[kind](*rows)


def plan_move(
    kind: str,
    rows: Sequence[Row],
    tile_sizes: Sequence[int] = (),
    implementation: str | None = None,
    max_iterations: int = PROBE_UNROLL,
    config_values: Mapping[str, Sequence[int | float]] | None = None,
    program: dace.SDFG | None = None,
    output_dir: Path | None = None,
    isa: str = DEFAULT_ISA,
    target: str = "cpu",
    force: bool = False,
    schedule: str | None = None,
    chunk: int | None = None,
    threads: int | None = None,
    container: str | None = None,
    depth: int = PROBE_PIPELINE_DEPTH,
    at: Mapping[str, str] | None = None,
    in_persistent: bool = False,
    symbol: str | None = None,
    value: int | float | None = None,
    condition: str | None = None,
    containers: Sequence[str] = (),
    tolerance: float | None = None,
    every: int = 1,
) -> Rewrite | str:
    """The move ``kind`` makes of ``rows``, or why it is illegal or not implemented. Nothing is mutated.
    ``tile_sizes`` goes to the :data:`SIZED` kinds and :data:`SKEW_WAVEFRONT`, ``implementation`` to
    :data:`SET_IMPLEMENTATION`, ``max_iterations`` to the :data:`UNROLLS` kinds. :data:`PROPAGATE_CONFIG`, on no row,
    takes ``config_values`` for ``program`` and writes its variants to ``output_dir``. ``target`` (``cpu`` or ``gpu``)
    is the device the wavefront's tiles are for, ``force`` goes to :data:`FOR_TO_DOALL`, and ``schedule``, ``chunk``
    and ``threads`` go to :data:`SET_SCHEDULE_CPU` (with ``in_persistent``), ``depth`` to :data:`SET_PIPELINE_DEPTH`,
    ``at`` to
    :data:`SPLIT_DOALL`. :data:`SPECIALIZE_SYMBOL`, on no row, takes ``symbol`` and ``value`` for ``program``. ``condition`` goes to :data:`EARLY_EXIT`,
    ``containers``, ``tolerance`` and ``every`` to :data:`EXIT_ON_CONVERGENCE`."""
    if kind == PROPAGATE_CONFIG:
        assert program is not None and output_dir is not None, "propagate-config is planned on a program"
        return plan_propagate_config(program, config_values or {}, output_dir)
    if kind == SPECIALIZE_SYMBOL:
        assert program is not None, "specialize-symbol is planned on a program"
        fixed = specialized_program(program, symbol, value)
        return fixed if isinstance(fixed, str) else Rewrite("specialize_variant", lambda: fixed)
    refused = shape_refusal(kind, rows)
    if refused is not None:
        return refused
    return dispatch_shaped_move(
        kind,
        rows,
        tile_sizes,
        implementation,
        max_iterations,
        isa,
        target,
        force,
        schedule,
        chunk,
        threads,
        container,
        depth,
        at,
        in_persistent,
        condition,
        containers,
        tolerance,
        every,
    )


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
            yield ((entry, state),)


def doall_rows(sdfg: dace.SDFG) -> Iterator[tuple[Row, ...]]:
    return (((entry, state),) for state, entry in map_rows(sdfg))


def top_doalls_where(sdfg: dace.SDFG, pred: Callable[[SDFGState, nodes.MapEntry], bool]) -> Iterator[tuple[Row, ...]]:
    """Every top-level doall of ``sdfg`` that ``pred`` takes, as one-row candidates."""
    return (
        ((entry, state),) for state, entry in map_rows(sdfg) if state.entry_node(entry) is None and pred(state, entry)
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
    return (((loop, None),) for loop in every_region_block(sdfg, LoopRegion))


def starts_at(inner: LoopRegion, var: str) -> bool:
    """Whether ``inner`` starts at loop variable ``var``, as the loop over one tile's points does."""
    start = loop_analysis.get_init_assignment(inner)
    return start is not None and var in {str(s) for s in start.free_symbols}


def tile_loops(sdfg: dace.SDFG) -> Iterator[tuple[Row, ...]]:
    """Loops that step over tiles (a stride other than 1) and hold a loop starting at their variable: the only ones
    untile-for can collapse. The untiling itself, tried on a copy, decides."""
    for loop in every_region_block(sdfg, LoopRegion):
        stride = loop_analysis.get_loop_stride(loop)
        if stride is None or stride == 1 or not loop.loop_variable:
            continue
        if any(isinstance(b, LoopRegion) and starts_at(b, loop.loop_variable) for b in loop.nodes()):
            yield ((loop, None),)


def tile_pair_rows(sdfg: dace.SDFG) -> Iterator[tuple[Row, ...]]:
    for owner in sdfg.all_sdfgs_recursive():
        for state in owner.states():
            yield from (((pair.outer, state), (pair.inner, state)) for pair in map_tile_pairs(state))


def library_rows(sdfg: dace.SDFG) -> Iterator[tuple[Row, ...]]:
    for owner in sdfg.all_sdfgs_recursive():
        for state in owner.states():
            yield from (((n, state),) for n in state.nodes() if isinstance(n, nodes.LibraryNode))


def loop_pairs(sdfg: dace.SDFG) -> Iterator[tuple[Row, ...]]:
    for loop in every_region_block(sdfg, LoopRegion):
        out = loop.parent_graph.out_edges(loop)
        if len(out) == 1 and isinstance(out[0].dst, LoopRegion):
            yield (loop, None), (out[0].dst, None)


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
                        yield (a, state), (b, state)


def body_cuts(sdfg: dace.SDFG) -> Iterator[tuple[Row, ...]]:
    for state, entry in map_rows(sdfg):
        body = map_body(state, entry)
        if body is not None:
            yield from (((entry, state), (block, None)) for block in in_order(body.sdfg)[:-1])


def map_loop_pairs(sdfg: dace.SDFG) -> Iterator[tuple[Row, ...]]:
    for state, entry in map_rows(sdfg):
        body = map_body(state, entry)
        if body is not None and isinstance(loop := body.sdfg.nodes()[0], LoopRegion):
            yield (entry, state), (loop, None)


def loop_map_pairs(sdfg: dace.SDFG) -> Iterator[tuple[Row, ...]]:
    for loop in every_region_block(sdfg, LoopRegion):
        inside = loop_maps(loop)
        lanes = len(inside) > 1 and lane_axis_of(loop) is not None and not inside_map(loop.sdfg)
        if len(inside) == 1 or lanes:
            yield (loop, None), (inside[0], find_state_of_node(loop.sdfg, inside[0]))


def nested_map_pairs(sdfg: dace.SDFG) -> Iterator[tuple[Row, ...]]:
    for owner in sdfg.all_sdfgs_recursive():
        for state in owner.states():
            pairs = OrderedSet(
                (e.src, e.dst)
                for e in state.edges()
                if isinstance(e.src, nodes.MapEntry) and isinstance(e.dst, nodes.MapEntry)
            )
            yield from (((outer, state), (inner, state)) for outer, inner in pairs)


def body_map_pairs(sdfg: dace.SDFG) -> Iterator[tuple[Row, ...]]:
    """A map whose body is a nested SDFG of one state holding exactly one map, with that map."""
    for state, entry in map_rows(sdfg):
        body = map_body(state, entry)
        if body is None or len(body.sdfg.nodes()) != 1:
            continue
        inner_state = body.sdfg.nodes()[0]
        if isinstance(inner_state, SDFGState) and len(inside := list(top_level_map_entries(inner_state))) == 1:
            yield (entry, state), (inside[0], inner_state)


def perfect_loop_pairs(sdfg: dace.SDFG) -> Iterator[tuple[Row, ...]]:
    """Every loop that holds one other loop alone, with that loop."""
    for outer in every_region_block(sdfg, LoopRegion):
        inside = outer.nodes()
        if len(inside) == 1 and isinstance(inside[0], LoopRegion):
            yield (outer, None), (inside[0], None)


def interchange_map_pairs(sdfg: dace.SDFG) -> Iterator[tuple[Row, ...]]:
    yield from nested_map_pairs(sdfg)
    yield from body_map_pairs(sdfg)


def loop_guards(sdfg: dace.SDFG) -> Iterator[tuple[Row, ...]]:
    """The ifs whose first branch ends in one for loop, or is one state of doalls."""
    for cond in every_region_block(sdfg, ConditionalBlock):
        sinks = cond.branches[0][1].sink_nodes() if cond.branches else []
        if len(sinks) == 1 and isinstance(sinks[0], LoopRegion) or match_if_over_maps(cond) is not None:
            yield ((cond, None),)


def guarded_loops(sdfg: dace.SDFG) -> Iterator[tuple[Row, ...]]:
    """The for loops that hold a conditional as one of their top-level blocks."""
    for loop in every_region_block(sdfg, LoopRegion):
        if any(isinstance(block, ConditionalBlock) for block in loop.nodes()):
            yield ((loop, None),)


CANDIDATES: dict[str, Callable[[dace.SDFG], Iterator[tuple[Row, ...]]]] = {
    SPLIT_DOALL: doalls_beside_an_exchange,
    "for-fusion": loop_pairs,
    "for-fission": for_rows,
    "doall-fusion": map_pairs,
    "doall-fission": doall_rows,
    "subgraph-fission": body_cuts,
    "interchange-for-doall": loop_map_pairs,
    "interchange-doall-for": map_loop_pairs,
    "interchange-doall-doall": interchange_map_pairs,
    "interchange-for-for": perfect_loop_pairs,
    INLINE_LIBRARY: library_rows,
    SET_IMPLEMENTATION: library_rows,
    "tile-doall": doall_rows,
    "untile-doall": tile_pair_rows,
    "flatten-doalls": interchange_map_pairs,
    "unflatten-doall": lambda sdfg: top_doalls_where(sdfg, has_many_params),
    "doall-to-for": lambda sdfg: top_doalls_where(sdfg, has_one_param),
    "snapshot-reads": lambda sdfg: top_doalls_where(sdfg, reads_another_doalls_write),
    "tile-for": for_rows,
    "untile-for": tile_loops,
    "unroll-for": for_rows,
    "unroll-doall": lambda sdfg: top_doalls_where(sdfg, every_top_doall),
    HOIST_INVARIANT_CODE: lambda sdfg: chain(for_rows(sdfg), doall_rows(sdfg)),
    SINK_INVARIANT_CODE: lambda sdfg: (
        rows for rows in chain(for_rows(sdfg), doall_rows(sdfg)) if sinkable_containers(rows[0])
    ),
    HOIST_INVARIANT_GUARD: lambda sdfg: chain(guarded_loops(sdfg), guarded_doalls(sdfg)),
    DROP_IMPLIED_GUARD: lambda sdfg: (
        ((guard.guarded, guard.state),)
        for owner in sdfg.all_sdfgs_recursive()
        for guard in {id(g.guarded): g for g in implied_guards(owner)}.values()
    ),
    SINK_INVARIANT_GUARD: loop_guards,
    VECTORIZE_DOALL: lambda sdfg: top_doalls_where(sdfg, fits_probe_lanes),
    LIB_BEFORE: movable_rows,
    LIB_AFTER: movable_rows,
    LIB_INTO: lambda sdfg: movable_rows(sdfg, states_only=True),
    SPLIT_BLOCKING: lambda sdfg: blocking_rows(sdfg),
    PROPAGATE_CONFIG: lambda sdfg: iter([()] if configurable(sdfg) else []),
    SPECIALIZE_SYMBOL: lambda sdfg: iter([()] if configurable(sdfg) else []),
    "stage-loads-shared": lambda sdfg: (((e, st),) for st, e in map_rows(sdfg) if is_kernel(st, e)),
    COPY_TO_TMA: lambda sdfg: (((e, st),) for st, e in map_rows(sdfg) if is_kernel(st, e) and kernel_copies(st, e)),
    SET_PIPELINE_DEPTH: lambda sdfg: (
        row for row in for_rows(sdfg) if in_gpu_kernel(row[0][0]) and find_staged_buffers(row[0][0], row[0][0].sdfg)[0]
    ),
    SKEW_WAVEFRONT: for_rows,
    LIFT_TRANSIENT: lift_rows,
    FOR_TO_DOALL: for_rows,
    EARLY_EXIT: lambda sdfg: (
        ((loop, None),) for loop in every_region_block(sdfg, LoopRegion) if loop_exit_refusal(loop) is None
    ),
    EXIT_ON_CONVERGENCE: lambda sdfg: (
        ((loop, None),)
        for loop in every_region_block(sdfg, LoopRegion)
        if convergence_exit(loop).loop_refusal() is None
    ),
    SET_SCHEDULE_CPU: lambda sdfg: (((e, st),) for st, e in map_rows(sdfg) if not in_parallel_doall(st, e)),
    SET_SCHEDULE_GPU: lambda sdfg: (((e, st),) for st, e in map_rows(sdfg) if gpu_role(st, e) is not None),
}


def legal_moves(sdfg: dace.SDFG, kind: str | None = None, target: str = "cpu") -> list[tuple[str, tuple[str, ...]]]:
    """``(kind, labels)`` of every legal move right now, of ``kind`` or of every kind.

    :raises ValueError: ``kind`` is not a move kind.
    """
    kinds = list(CANDIDATES) if kind is None else [check_kind(kind)]
    found: OrderedSet[tuple[str, tuple[str, ...]]] = OrderedSet([])
    for name in kinds:
        if name not in CANDIDATES:
            continue
        for rows in CANDIDATES[name](sdfg):
            labels = tuple(tree_label(obj) for obj, scope in rows)
            if name in (
                PROPAGATE_CONFIG,
                SPECIALIZE_SYMBOL,
                EARLY_EXIT,
                EXIT_ON_CONVERGENCE,
                VECTORIZE_DOALL,
                SET_SCHEDULE_CPU,
                SET_SCHEDULE_GPU,
                SINK_INVARIANT_CODE,
                LIFT_TRANSIENT,
                SPLIT_DOALL,
            ):  # no values to probe with, or too costly, or probed by its candidates: judged when applied
                found.add((name, labels))
                continue
            try:
                probe = plan_move(name, rows, probe_sizes(name, rows), probe_implementation(name, rows), target=target)
            except CRASHES as err:  # a check that raises on one candidate hides only that candidate
                print(f"tactics: {name} {list(labels)} is not listed: {type(err).__name__}: {err}", file=sys.stderr)
                continue
            if isinstance(probe, Rewrite):
                found.add((name, labels))
    return list(found)


@dataclass(frozen=True, slots=True)
class ScopeMetrics:
    """Symbolic cost of one scope: its work and its depth."""

    work: sympy.Expr
    depth: sympy.Expr

    def suffix(self) -> str:
        return f"work={self.work} depth={self.depth}"


def sdfg_metrics(scope: dace.SDFG) -> ScopeMetrics:
    """Work and depth of a standalone SDFG, by DaCe's work-depth analysis."""
    # analyze_sdfg is unannotated and returns (work, depth) when not asked for average parallelism
    work, depth = cast(
        tuple[sympy.Expr, sympy.Expr],
        work_depth.analyze_sdfg(at_full_count(scope), {}, work_depth.get_tasklet_work_depth, [], False),
    )
    return ScopeMetrics(work, depth)


def scope_metrics(sdfg: dace.SDFG, node: nodes.MapEntry | LoopRegion) -> ScopeMetrics:
    """:func:`sdfg_metrics` of a top-level map of a state, or of a loop block of ``sdfg`` itself, analyzed on a
    detached copy so ``sdfg`` is never mutated."""
    if isinstance(node, nodes.MapEntry):
        state = find_state_of_node(sdfg, node)
        if state.entry_node(node) is not None:
            raise TypeError(f"map {node} is nested in another map; metrics are per top-level map")
        twin_sdfg, twin_state, twin = detached_twin(sdfg, state, node)
        return sdfg_metrics(extract_map_nest(twin_sdfg, twin).standalone_sdfg)
    if isinstance(node, LoopRegion) and node.parent_graph is sdfg:
        twin_sdfg = detach(sdfg)
        twin_loop = twin_sdfg.nodes()[sdfg.nodes().index(node)]
        assert isinstance(twin_loop, LoopRegion), "a deep copy keeps block order"
        return sdfg_metrics(extract_cfg_nest(twin_sdfg, twin_loop).standalone_sdfg)
    raise TypeError(f"{node} is neither a top-level map of a state nor a loop at the top of the SDFG")
