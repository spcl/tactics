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
from typing import TYPE_CHECKING

import dace
from dace.sdfg.state import reaches_entry_unwritten
from dace.transformation.dataflow import (
    MapCollapse,
    MapFusion,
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
    sdfg.apply_transformations_repeated(MapFusion)
    sdfg.apply_transformations_repeated(PruneConnectors)
    sdfg.simplify()
    sdfg.apply_transformations_repeated(RedundantArray)
    sdfg.apply_transformations_repeated(RedundantSecondArray)


def state_adjacency(state: dace.SDFGState) -> dict[int, set[int]]:
    """The state's node graph by node id, plus a memory step through each transient container: a scope that
    writes a transient and a scope that reads it back are sequential in the state, though no edge joins them."""
    adjacency: dict[int, set[int]] = {}
    for edge in state.edges():
        adjacency.setdefault(id(edge.src), set()).add(id(edge.dst))
    transients: dict[str, list[dace.nodes.AccessNode]] = {}
    for node in state.data_nodes():
        descriptor = state.sdfg.arrays.get(node.data)
        if descriptor is not None and descriptor.transient:
            transients.setdefault(node.data, []).append(node)
    for group in transients.values():
        writers = [node for node in group if node.has_writes(state)]
        readers = [node for node in group if node.has_reads(state)]
        for writer in writers:
            for reader in readers:
                adjacency.setdefault(id(writer), set()).add(id(reader))
    return adjacency


def reachable(adjacency: Mapping[int, set[int]], source: object, targets: set[int]) -> bool:
    """Whether ``targets`` is reachable from ``source`` in ``adjacency``, following node ids."""
    seen: set[int] = set()
    stack = [id(source)]
    while stack:
        current = stack.pop()
        if current in targets:
            return True
        if current in seen:
            continue
        seen.add(current)
        stack.extend(adjacency.get(current, ()))
    return False


def scope_entry(node: object, scopes: Mapping[object, object]) -> object:
    """The map entry governing ``node``: a map entry governs itself, every other scoped node its entry."""
    if isinstance(node, dace.nodes.MapEntry):
        return node
    return scopes.get(node)


def read_before_write(state: dace.SDFGState, name: str, reads: Sequence[object], writes: Sequence[object]) -> bool:
    """Whether some read of ``name`` in ``state`` runs before some write of it: the read's consumer reaches the
    write's producer in the state graph, or both sit in one map scope, whose iterations read before they write.
    A read and a write no ordering joins are ambiguous and count for nothing."""
    scopes = state.scope_dict()
    adjacency = state_adjacency(state)
    for read in reads:
        consumers = [edge.dst for edge in state.out_edges(read) if not edge.data.is_empty()]
        for write in writes:
            producer_nodes = [edge.src for edge in state.in_edges(write) if not edge.data.is_empty()]
            producers = {id(node) for node in producer_nodes}
            for consumer in consumers:
                entry = scope_entry(consumer, scopes)
                if entry is not None and any(entry is scope_entry(node, scopes) for node in producer_nodes):
                    return True
                if reachable(adjacency, consumer, producers):
                    return True
    return False


def initial_read_in_state(state: dace.SDFGState, name: str) -> bool:
    """Whether a read of ``name`` in ``state`` consumes the values the state was entered with: there is no
    write in the state, or a read runs before a write inside it (see :func:`read_before_write`)."""
    reads = [node for node in state.data_nodes() if node.data == name and node.has_reads(state)]
    if not reads:
        return False
    writes = [node for node in state.data_nodes() if node.data == name and node.has_writes(state)]
    return not writes or read_before_write(state, name, reads, writes)


def int_bound(value: object) -> int | None:
    """The integer a range bound spells, or ``None`` when the bound is symbolic: only integer bounds prove."""
    try:
        return int(str(value))
    except (TypeError, ValueError):
        return None


def access_ranges(
    state: dace.SDFGState, name: str, shape: Sequence[object], reading: bool
) -> list[tuple[tuple[object, object, object], ...]]:
    """The container ranges a state's reads (``reading``) or writes of ``name`` span, as range triples; an
    unbounded memlet spans the whole container."""
    found: list[tuple[tuple[object, object, object], ...]] = []
    for node in state.data_nodes():
        if node.data != name:
            continue
        edges = state.out_edges(node) if reading else state.in_edges(node)
        for edge in edges:
            if edge.data.is_empty():
                continue
            subset = edge.data.subset
            ranges = tuple((0, extent, 1) for extent in shape) if subset is None else tuple(subset.ranges)
            if len(ranges) == len(shape):
                found.append(ranges)
    return found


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
    bounds prove nothing here and miss nothing."""
    if not writes:
        return False
    for dim, (start, stop, step) in enumerate(read):
        if int_bound(step) != 1:
            continue
        for read_bound, position in ((int_bound(start), 0), (int_bound(stop), 1)):
            if read_bound is not None and all(bound_misses(write[dim], position, read_bound) for write in writes):
                return True
    return False


def needs_initial_values(program: dace.SDFG, name: str) -> bool:
    """Whether the initial values of ``name`` are semantically needed: some read of it runs before any write
    of it on a path from the program entry that DaCe can prove unwritten, or in the very first state that
    touches it as a read-before-write in one map (the Heat3D loop state), or reads a cell no earlier write
    writes (Heat3D's interior update leaves the boundary a later read in the same state consumes), or there
    is no write of it at all. A full write in an earlier state, a write-only argument, and every ordering the
    control flow leaves ambiguous -- a loop body read after a write outside the single-predecessor path, a
    branch join -- do not count: the scale fitted from the initial values would then be fitted from values
    no read uses."""
    descriptor = program.arrays.get(name)
    shape = tuple(descriptor.shape) if descriptor is not None else ()
    states = [state for state in program.states() if state.sdfg is program]
    read_states: list[tuple[int, dace.SDFGState]] = []
    write_states: list[int] = []
    earlier_writes: list[list[tuple[tuple[object, object, object], ...]]] = []
    written: list[tuple[tuple[object, object, object], ...]] = []
    for index, state in enumerate(states):
        earlier_writes.append(list(written))
        reads, writes = False, False
        for node in state.data_nodes():
            if node.data == name:
                reads = reads or node.has_reads(state)
                writes = writes or node.has_writes(state)
        if reads:
            read_states.append((index, state))
        if writes:
            write_states.append(index)
            written.extend(access_ranges(state, name, shape, reading=False))
    if not read_states:
        return False
    if not write_states:
        return True
    first_touch = min([index for index, _ in read_states] + write_states)
    for index, state in read_states:
        prior = earlier_writes[index] + access_ranges(state, name, shape, reading=False)
        if any(misses_every_write(prior, read) for read in access_ranges(state, name, shape, reading=True)):
            return True
        if not initial_read_in_state(state, name):
            continue
        if reaches_entry_unwritten(state, name):
            return True
        if index == first_touch and index in write_states:
            return True
    return False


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
    every pair keeps the scale fitted from its argument's initial values throughout, so every named argument must
    be read before it is written (or never written): a write-only argument, or one a full write overwrites before
    any read, would be fitted from values no read uses, and is refused before anything is rewritten. An empty
    request follows FP-Arena's public refusal; it never returns an unprepared native graph.

    :raises ValueError: ``arrays`` names no such argument, a transient or a source whose dtype disagrees with its
        requested compute dtype, an argument no read reaches before a write, or a request's tile, dtypes or policy
        are not one blocked storage takes, or the request's internal names -- values, scales or record, including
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
    # The scale the lowering fits at the entry is fitted from the initial values, so refuse -- on the prepared
    # copy, where the pointwise maps the lowering sees have taken shape -- every argument no read reaches its
    # initial values before a write: fitting from those values would silently fix the wrong scale.
    for name in plans:
        if not needs_initial_values(work, name):
            raise ValueError(
                f"blocked storage fits {name!r}'s scales from its initial values, but no read of {name!r} reaches"
                " those values before a write; name an argument that is read before it is written, or is never written"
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
