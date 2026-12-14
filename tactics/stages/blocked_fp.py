# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The blocked-FP composition: relayout's blocked tiling joined with FP-Arena's blocked storage lowering as one
request. Tactics owns the join -- the pointwise map preparation, the per-argument digit cuts, the record pass that
forms the canonical values/scales pair, and the binding of the actual pair the split produces -- so neither
extension depends on the other.

The literal handoff sequence forms the pair through relayout's zip/unzip record path: each tiled working argument
becomes one transient values source and one scalar scale source over the grid the tiling actually produced; the
two fuse into one ephemeral ``ContainerArray[data.Structure]`` record, and the structure-member split returns the
independent SoA pair of actual names. The pair's block grid and packed shapes are derived from the descriptors the
split actually produced, then verified structurally against the tiling's own grid and the request's tile; the
actual shapes -- whatever spelling relayout returned, composed symbolic lanes kept whole -- are what the binding
hands FP-Arena's lowering, whose structural symbolic normalization accepts the canonical equivalent.
"""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import dace
from dace.transformation.dataflow import (
    MapCollapse,
    MapFusionVertical,
    OTFMapFusion,
    PruneConnectors,
    RedundantArray,
    RedundantSecondArray,
    TrivialMapElimination,
)
from dace.transformation.interstate import LoopToMap
from relayout.ops import ArraySpec, Block, Permute, run
from relayout.passes.sdfg.relayout_array import relayout_array
from relayout.passes.sdfg.unzip_array import unzip_array
from relayout.passes.sdfg.zip_arrays import zip_arrays

if TYPE_CHECKING:
    from fp_arena.transformations.blocked_storage import BlockedBinding, BlockedLoweringResult

__all__ = ["BlockedArraySpec", "lower_blocked_fp"]


#: The tile every argument takes unless the request names one: X, Y, Z, the final contiguous axis first.
BLOCKED_TILE: tuple[int, int, int] = (64, 1, 1)

#: The signed integer storage a blocked values pair takes: the only one FP-Arena lowers.
BLOCKED_DATA_DTYPE = "int8"

#: The element type a blocked scale takes unless the request names one.
BLOCKED_SCALE_DTYPE = "float64"

#: The element type a blocked compute argument takes unless the request names one.
BLOCKED_COMPUTE_DTYPE = "float64"

#: The policy a blocked pair fits its scales by unless the request names one.
BLOCKED_SCALE_POLICY = "linear"

#: The element types a blocked scale or compute argument takes, as dace has them.
BLOCKED_FLOAT_TYPES = {"float32": dace.float32, "float64": dace.float64}

#: The policies a blocked pair fits its scales by.
BLOCKED_SCALE_POLICIES = ("linear", "power_of_two")

#: One tile axis's coarse and fine digit names, keyed by the axis letter.
BLOCKED_DIGITS = {"x": ("xb", "xi"), "y": ("yb", "yi"), "z": ("zb", "zi")}

#: The tile axes each rank cuts its logical dimensions by, outermost first.
BLOCKED_AXES = {1: ("x",), 2: ("y", "x"), 3: ("z", "y", "x")}

#: The tile axis letters in the order the request's tile names them: X, Y, Z.
BLOCKED_AXIS_ORDER = ("x", "y", "z")

#: The internal names every lowered argument introduces: its values, its scales, and the record carrying them.
BLOCKED_INTERNAL_SUFFIXES = ("values", "scales", "blocked")


@dataclass(frozen=True, slots=True)
class BlockedArraySpec:
    """One program argument the request lowers into blocked storage: the handoff §4 request record, validated by
    :func:`lower_blocked_fp` before anything is rewritten."""

    array: str
    tile: tuple[int, int, int] = BLOCKED_TILE  # X, Y, Z: the final contiguous axis first
    data_dtype: str = BLOCKED_DATA_DTYPE
    scale_dtype: str = BLOCKED_SCALE_DTYPE
    compute_dtype: str = BLOCKED_COMPUTE_DTYPE
    scale_policy: str = BLOCKED_SCALE_POLICY


@dataclass(frozen=True, slots=True)
class BlockedPlan:
    """One validated argument's tiling plan: the digit operations, the logical extents, and the per-dimension
    tile widths the ceiling verification compares the actual block grid against."""

    array: str
    rank: int
    tile: tuple[int, int, int]
    shape: tuple[str, ...]  # the logical extents, as strings
    factors: tuple[int, ...]  # the tile width each logical dimension is cut by
    operations: tuple[Block | Permute, ...]


def prepare_pointwise(sdfg: dace.SDFG) -> None:
    """The Heat3D experiment sequence: the pointwise map form whose slice copies, trivial maps and redundant
    arrays are gone, so blocked lowering sees one map per update reading and writing the interfaces directly."""
    sdfg.simplify()
    sdfg.apply_transformations_repeated(LoopToMap)
    sdfg.simplify()
    sdfg.apply_transformations_repeated(MapCollapse)
    sdfg.apply_transformations_repeated(LoopToMap)
    sdfg.apply_transformations_repeated(TrivialMapElimination)
    sdfg.apply_transformations_repeated(OTFMapFusion)
    sdfg.apply_transformations_repeated(MapFusionVertical)
    sdfg.apply_transformations_repeated(PruneConnectors)
    sdfg.simplify()
    sdfg.apply_transformations_repeated(RedundantArray)
    sdfg.apply_transformations_repeated(RedundantSecondArray)


def memlet_range(edge: Any, shape: Sequence[object]) -> tuple[tuple[object, object, object], ...] | None:
    """The range one non-empty access ``edge`` spans, as range triples; an unbounded memlet spans the whole
    container, and a subset of another rank proves nothing (``None``)."""
    subset = edge.data.subset
    ranges = tuple((0, extent, 1) for extent in shape) if subset is None else tuple(subset.ranges)
    return ranges if len(ranges) == len(shape) else None


def tasklet_endpoint(state: dace.SDFGState, edge: Any, reading: bool) -> dace.nodes.Tasklet | None:
    """The tasklet at the far end of ``edge``'s memlet path in ``state``, through any scope entries or exits
    on the path, or ``None`` when that end is no tasklet or the path DaCe traces is one of several: every
    scope hop must be the only edge on its connector or the endpoint proves nothing."""
    try:
        path = state.memlet_path(edge)
    except ValueError:  # DaCe raises it for a path it cannot trace (no connector, a cycle): no provable endpoint
        return None
    for hop in path:
        if reading and isinstance(hop.dst, dace.nodes.EntryNode):
            if hop.dst_conn is None or not hop.dst_conn.startswith("IN_"):
                return None
            if len(list(state.out_edges_by_connector(hop.dst, "OUT_" + hop.dst_conn[3:]))) != 1:
                return None
        if not reading and isinstance(hop.src, dace.nodes.ExitNode):
            if hop.src_conn is None or not hop.src_conn.startswith("OUT_"):
                return None
            if len(list(state.in_edges_by_connector(hop.src, "IN_" + hop.src_conn[4:]))) != 1:
                return None
    endpoint = path[-1].dst if reading else path[0].src
    return endpoint if isinstance(endpoint, dace.nodes.Tasklet) else None


def int_bound(value: object) -> int | None:
    """The integer a range bound spells, or ``None`` when the bound is symbolic: only integer bounds prove."""
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return None


def bound_misses(write: tuple[object, object, object], position: int, read_bound: int) -> bool:
    """Whether one write range misses the read bound at ``position`` (0 start, 1 stop) by integer bounds."""
    if int_bound(write[2]) != 1:
        return False
    bound = int_bound(write[position])
    if bound is None:
        return False
    return bound > read_bound if position == 0 else bound < read_bound


def misses_every_write(
    writes: Sequence[tuple[tuple[object, object, object], ...]], read: tuple[tuple[object, object, object], ...]
) -> bool:
    """Whether some cell of the ``read`` range is provably in no ``writes`` range: a dimension in which every
    write starts strictly after the read or stops strictly before it, by integer bounds alone. Symbolic
    bounds prove nothing here and miss nothing, and a provably empty read (``A[0:-1]``, range ``(0, -2, 1)``)
    contains no cell to miss."""
    if not writes:
        return False
    for start, stop, step in read:
        start_int, stop_int, step_int = int_bound(start), int_bound(stop), int_bound(step)
        if start_int is None or stop_int is None or step_int is None or step_int == 0:
            continue
        if (step_int > 0 and start_int > stop_int) or (step_int < 0 and start_int < stop_int):
            return False
    for dim, (start, stop, step) in enumerate(read):
        if int_bound(step) != 1:
            continue
        for read_bound, position in ((int_bound(start), 0), (int_bound(stop), 1)):
            if read_bound is not None and all(bound_misses(write[dim], position, read_bound) for write in writes):
                return True
    return False


def nested_touches_name(program: dace.SDFG, name: str) -> bool:
    """Whether a nested graph of ``program`` accesses ``name`` itself: the outer memlet subsets alone then
    do not bound what the nested graph reads or writes, so no proof below reaches inside it."""
    return any(
        graph is not program and any(node.data == name for state in graph.states() for node in state.data_nodes())
        for graph in program.all_sdfgs_recursive()
    )


def needs_initial_values(program: dace.SDFG, name: str) -> bool:
    """Whether the initial values of ``name`` are semantically needed, by a proof that assumes no ordering:
    there is a read but no write at all; or some read cell lies in no write range of the whole program
    (Heat3D's boundary, which its interior update never writes); or every write is produced by a tasklet
    that also consumes ``name`` through a real memlet path, so the first writer to run reads the initial
    values before it writes. Everything else -- a separate tasklet writing before another reads, however
    ordered, a view of ``name``, a nested graph touching ``name``, an ambiguous memlet path -- is refused:
    the scale fitted from the initial values would then be fitted from values no read uses."""
    descriptor = program.arrays.get(name)
    if descriptor is None or isinstance(descriptor, dace.data.View) or nested_touches_name(program, name):
        return False
    shape = tuple(descriptor.shape)
    reads = writes = viewed = False
    tasklet_writes = True
    unknown_write = False
    read_ranges: list[tuple[tuple[object, object, object], ...]] = []
    write_ranges: list[tuple[tuple[object, object, object], ...]] = []
    consumers: set[int] = set()
    producers: set[int] = set()
    for state in program.states():
        for node in state.data_nodes():
            if isinstance(program.arrays.get(node.data), dace.data.View) and node.data != name:
                neighbours = [edge.src for edge in state.in_edges(node)] + [edge.dst for edge in state.out_edges(node)]
                viewed = viewed or any(
                    isinstance(other, dace.nodes.AccessNode) and other.data == name for other in neighbours
                )
            if node.data != name:
                continue
            if node.has_reads(state):
                reads = True
                for edge in state.out_edges(node):
                    if edge.data.is_empty():
                        continue
                    found = memlet_range(edge, shape)
                    if found is not None:
                        read_ranges.append(found)
                    endpoint = tasklet_endpoint(state, edge, reading=True)
                    if endpoint is not None:
                        consumers.add(id(endpoint))
            if node.has_writes(state):
                writes = True
                for edge in state.in_edges(node):
                    if edge.data.is_empty():
                        continue
                    found = memlet_range(edge, shape)
                    if found is None:
                        unknown_write = True
                    else:
                        write_ranges.append(found)
                    endpoint = tasklet_endpoint(state, edge, reading=False)
                    if endpoint is None:
                        tasklet_writes = False
                    else:
                        producers.add(id(endpoint))
    if viewed or not reads:
        return False
    if not writes:
        return True
    if tasklet_writes and producers and producers <= consumers:
        return True
    return not unknown_write and any(misses_every_write(write_ranges, read) for read in read_ranges)


def checked_plan(name: str, spec: BlockedArraySpec, program: dace.SDFG) -> BlockedPlan:
    """The tiling plan for one request, validated against the program it names.

    :raises ValueError: ``name`` is no ordinary array argument of ``program``, is transient, or disagrees with the
        requested compute dtype, or the request's tile, dtypes or policy are not one blocked storage takes, or
        the argument's internal names are taken.
    """
    if spec.data_dtype != BLOCKED_DATA_DTYPE:
        raise ValueError(f"blocked storage takes {BLOCKED_DATA_DTYPE!r} values; not {spec.data_dtype!r}")
    if spec.scale_dtype not in BLOCKED_FLOAT_TYPES or spec.compute_dtype not in BLOCKED_FLOAT_TYPES:
        raise ValueError(
            f"blocked storage takes scale and compute arguments of {sorted(BLOCKED_FLOAT_TYPES)};"
            f" not {spec.scale_dtype!r} and {spec.compute_dtype!r}"
        )
    if spec.scale_policy not in BLOCKED_SCALE_POLICIES:
        raise ValueError(f"blocked storage fits its scales by {BLOCKED_SCALE_POLICIES}; not {spec.scale_policy!r}")
    descriptor = program.arrays.get(name)
    if not isinstance(descriptor, dace.data.Array):
        raise ValueError(f"{name!r} is no ordinary array argument of the program")
    if descriptor.transient:
        raise ValueError(f"{name!r} is transient; blocked storage takes a non-transient argument")
    if descriptor.dtype != BLOCKED_FLOAT_TYPES[spec.compute_dtype]:
        raise ValueError(
            f"{name!r} has dtype {descriptor.dtype!r}, not the requested compute_dtype {spec.compute_dtype!r}"
        )
    rank = len(descriptor.shape)
    if rank not in BLOCKED_AXES:
        raise ValueError(f"blocked storage takes one to three dimensions; {name!r} has {rank}")
    if not spec.tile[0] >= spec.tile[1] >= spec.tile[2] > 0:
        raise ValueError(f"blocked tiles take X >= Y >= Z > 0; not {spec.tile}")
    if any(width != 1 for width in spec.tile[rank:]):
        raise ValueError(f"{name!r} has rank {rank}; the tile's outer widths {spec.tile[rank:]} must be 1")
    introduced = tuple(f"{name}_{suffix}" for suffix in BLOCKED_INTERNAL_SUFFIXES)
    taken = sorted(set(introduced) & (set(program.arrays) | {name}))
    if taken:
        raise ValueError(f"{name!r} already has an array named {taken[0]!r} among its own internal names")
    shape = tuple(str(extent) for extent in descriptor.shape)
    factors = tuple(reversed(spec.tile))[3 - rank :]
    axes = BLOCKED_AXES[rank]
    operations: list[Block | Permute] = []
    for dim, axis in enumerate(axes):
        coarse, fine = BLOCKED_DIGITS[axis]
        operations.append(Block(name, f"i{dim}", str(spec.tile[BLOCKED_AXIS_ORDER.index(axis)]), (coarse, fine)))
    order = tuple(BLOCKED_DIGITS[axis][0] for axis in axes) + tuple(BLOCKED_DIGITS[axis][1] for axis in axes)
    operations.append(Permute(name, order))
    return BlockedPlan(
        array=name,
        rank=rank,
        tile=spec.tile,
        shape=shape,
        factors=factors,
        operations=tuple(operations),
    )


def tile_working(sdfg: dace.SDFG, plan: BlockedPlan) -> tuple[object, ...]:
    """Lay one argument out as its plan's digit order says, converting nothing: the working argument keeps the
    program's precision and no native conversion state is added. The block grid the tiling produced -- relayout's
    own ceiling forms, whatever spelling it returned -- is returned for the caller's structural verification."""
    state = run(plan.operations, [ArraySpec(plan.array, plan.rank)], (), "blocked_fp")
    layout = state.layout(plan.array, list(plan.shape))
    relayout_array(sdfg, plan.array, layout, convert=False)
    return tuple(sdfg.arrays[plan.array].shape[: plan.rank])


def make_transient_values(sdfg: dace.SDFG, plan: BlockedPlan) -> str:
    """The tiled working argument becomes the transient values source of its record, uniquely named so the
    logical source FP-Arena recreates never collides with it.

    :raises ValueError: the values name is already taken in ``sdfg``.
    """
    values = f"{plan.array}_values"
    descriptor = copy.deepcopy(sdfg.arrays[plan.array])
    descriptor.transient = True
    if values in sdfg.arrays:
        raise ValueError(f"{values!r} names an existing array; the request's internal names must stay fresh")
    sdfg.add_datadesc(values, descriptor, find_new_name=False)
    for state in sdfg.states():
        for node in state.data_nodes():
            if node.data == plan.array:
                node.data = values
        for edge in state.edges():
            if isinstance(edge.data, dace.Memlet) and edge.data.data == plan.array:
                edge.data.data = values
    sdfg.remove_data(plan.array, validate=False)
    return values


def declare_scale_source(sdfg: dace.SDFG, plan: BlockedPlan, values: str, scale_dtype: dace.types.typeclass) -> str:
    """One native scalar array over the outer block grid the values source actually got: the record's scalar
    member source, which receives no numerical operation from tactics.

    :raises ValueError: the scales name is already taken in ``sdfg``.
    """
    scales = f"{plan.array}_scales"
    if scales in sdfg.arrays:
        raise ValueError(f"{scales!r} names an existing array; the request's internal names must stay fresh")
    grid = tuple(sdfg.arrays[values].shape[: plan.rank])
    sdfg.add_array(scales, grid, scale_dtype, transient=True)
    return scales


def form_record(sdfg: dace.SDFG, plan: BlockedPlan, values: str, scales: str) -> str:
    """The values and scale sources fuse into one ephemeral block record of the argument's logical rank: a
    transient ``ContainerArray[data.Structure]`` whose array member is the values pair and whose scalar member
    is the scale store.

    :raises ValueError: the record name is already taken in ``sdfg``.
    """
    record = f"{plan.array}_blocked"
    if record in sdfg.arrays:
        raise ValueError(f"{record!r} names an existing array; the request's internal names must stay fresh")
    zip_arrays(sdfg, (values, scales), record, outer_rank=plan.rank)
    return record


def split_record(sdfg: dace.SDFG, plan: BlockedPlan, record: str, values: str, scales: str) -> tuple[str, str]:
    """The record splits back into the independent SoA pair of actual names: the values member keeps the outer
    grid and the tile suffix, the scale member keeps the grid alone. Composed symbolic lanes survive whole --
    the comma-aware subscript parser keeps a lane spelled as a call (``CMod(i, 4)``, ``__int_floor(i, 4)``)
    in one piece -- and the names the split returns are the actual ones the binding takes.

    :raises relayout.passes.sdfg.common.LayoutError: the split refuses a record whose member the structure
        does not declare.
    """
    actual = unzip_array(sdfg, record, [values, scales])
    return (str(actual[0]), str(actual[1]))


def verify_split(
    sdfg: dace.SDFG,
    plan: BlockedPlan,
    extents: Sequence[object],
    values: str,
    scales: str,
    record: str,
) -> None:
    """The split's actual pair against the tiling's own grid and the request's tile: the values member keeps
    the grid the tiling produced and packs exactly the requested tile, the scale member covers that grid
    alone, and the ephemeral record this operation formed survives nowhere -- not in the program, nor in a
    nested SDFG the split generated. A record the program already had is not this operation's to remove and
    is left to the lowering to accept or refuse with its own public error. The comparison is structural --
    the actual shapes and the tiled forms come from the same relayout machinery, so equal spellings prove
    the record round trip preserved the geometry; the canonical ceiling against the request is FP-Arena's
    normalization.

    :raises AssertionError: the split's actual geometry deviates from the tiled one, or this operation's
        record survives the split.
    """
    actual_values = sdfg.arrays[values]
    actual_scales = sdfg.arrays[scales]
    assert len(actual_values.shape) == 2 * plan.rank, f"{values!r} is not a packed grid-plus-tile pair"
    assert tuple(actual_values.shape[: plan.rank]) == tuple(extents), (
        f"{values!r} does not keep the grid the tiling produced"
    )
    assert tuple(actual_scales.shape) == tuple(extents), f"{scales!r} does not cover exactly the tiled grid"
    assert tuple(actual_values.shape[plan.rank :]) == plan.factors, f"{values!r} does not pack the requested tile"
    assert all(record not in graph.arrays for graph in sdfg.all_sdfgs_recursive()), (
        f"the record {record!r} survives the split"
    )


def binding_for(
    plan: BlockedPlan,
    spec: BlockedArraySpec,
    original: dace.data.Data,
    values: str,
    scales: str,
    grid: Sequence[object],
) -> BlockedBinding:
    """The in-memory binding record one argument hands FP-Arena's lowering: the working pair the split actually
    produced, the source it restores, and the geometry and policy the request named."""
    from fp_arena import BlockedBinding  # the checkout group fparena

    return BlockedBinding(
        values=values,
        scales=scales,
        source=plan.array,
        original_descriptor=original,
        logical_shape=plan.shape,
        block_grid=tuple(str(extent) for extent in grid),
        tile=plan.tile,
        data_dtype=spec.data_dtype,
        scale_dtype=spec.scale_dtype,
        compute_dtype=spec.compute_dtype,
        scale_policy=spec.scale_policy,
    )


def lower_blocked_fp(
    program: dace.SDFG,
    arrays: Mapping[str, BlockedArraySpec],
    *,
    preserve_interface: bool = True,
) -> BlockedLoweringResult:
    """A deep copy of ``program`` with every ``arrays`` argument lowered into FP-Arena's blocked storage: the
    pointwise map form, relayout's blocked tiling, the record pass that forms the canonical values/scales pair,
    and the checked encode and decode codecs FP-Arena's lowering inserts. The caller's program is never touched;
    every pair keeps the scale fitted from its argument's initial values throughout, so every named argument's
    initial values must be provably needed (see :func:`needs_initial_values`): a write-only argument, or one whose
    reads all follow writes by tasklets that never read it, would be fitted from values no read uses, and is refused
    before anything is rewritten. An empty request follows FP-Arena's public refusal; it never returns an
    unprepared native graph.

    :raises ValueError: ``arrays`` names no such argument, a transient or a source whose dtype disagrees with its
        requested compute dtype, an argument whose initial values no read provably needs, or a request's tile,
        dtypes or policy are not one blocked storage takes, or the request's internal names -- values, scales or record, including
        cross-source aliases -- collide; or ``preserve_interface`` is false, whose caller-supplied SoA interface
        is not implemented.
    """
    if not preserve_interface:
        raise ValueError("caller-supplied SoA interfaces are not implemented; use preserve_interface=True")
    mismatched = sorted(name for name, spec in arrays.items() if spec.array != name)
    if mismatched:
        raise ValueError(f"every request must name the argument it is keyed by; not {mismatched}")
    introduced = {f"{name}_{suffix}" for name in arrays for suffix in BLOCKED_INTERNAL_SUFFIXES}
    collisions = sorted(introduced & set(arrays))
    if collisions or len(introduced) != len(BLOCKED_INTERNAL_SUFFIXES) * len(arrays):
        raise ValueError(
            f"the request's internal names -- {sorted(introduced)} -- must stay distinct from its sources "
            f"and from each other; not {collisions}"
        )
    plans = {name: checked_plan(name, arrays[name], program) for name in arrays}
    originals = {name: copy.deepcopy(program.arrays[name]) for name in arrays}
    work = copy.deepcopy(program)
    prepare_pointwise(work)
    # The scale fitted at the entry comes from the initial values, so refuse -- on the prepared copy, where the
    # pointwise maps the lowering sees have taken shape -- every argument whose initial values are not provably
    # needed: fitting from values no read uses would silently fix the wrong scale.
    for name in plans:
        if not needs_initial_values(work, name):
            raise ValueError(
                f"blocked storage fits {name!r}'s scales from its initial values, but no read of {name!r} provably"
                " needs those values; name an argument that is never written, is read in cells no write touches,"
                " or is only written by tasklets that read it"
            )
    extents = {name: tile_working(work, plan) for name, plan in plans.items()}
    bindings: dict[str, BlockedBinding] = {}
    for name, plan in plans.items():
        scale_type = BLOCKED_FLOAT_TYPES[arrays[name].scale_dtype]
        values = make_transient_values(work, plan)
        scales = declare_scale_source(work, plan, values, scale_type)
        record = form_record(work, plan, values, scales)
        actual_values, actual_scales = split_record(work, plan, record, values, scales)
        verify_split(work, plan, extents[name], actual_values, actual_scales, record)
        grid = tuple(work.arrays[actual_scales].shape)
        bindings[actual_values] = binding_for(plan, arrays[name], originals[name], actual_values, actual_scales, grid)
    from fp_arena import lower_blocked_storage  # the checkout group fparena

    return lower_blocked_storage(work, bindings)
