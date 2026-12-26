# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The blocked-FP composition's structural contract: the public request, the graph it returns, and the refusals
that leave the caller unchanged. Black-box, from ``tactics.stages.blocked_fp``'s public entry point only."""

from __future__ import annotations

import json

import dace
import numpy as np
import pytest
from fp_arena import (
    BlockedLoweringError,
    check_blocked_status,
    rescale_blocked_array,
)
from fp_arena.blocked import BlockedFormat, quantize_with_scale
from fp_arena.blocked import decode as reference_decode
from fp_arena.blocked import encode as reference_encode
from fp_arena.blocked import rescale as reference_rescale
from fp_arena.corpus.heat3d import heat3d_kernel
from relayout.passes.sdfg.zip_arrays import zip_arrays

from tactics.stages.blocked_fp import BlockedArraySpec, lower_blocked_fp

N = dace.symbol("N")
GRID = 5
TSTEPS = 2
TILE = (4, 2, 2)


def specifications(policy: str) -> dict[str, BlockedArraySpec]:
    """Both Heat3D interfaces as one request of the policy the case runs."""
    return {
        name: BlockedArraySpec(name, tile=TILE, scale_policy=policy, compute_dtype="float64") for name in ("A", "B")
    }


def native() -> dace.SDFG:
    """The Heat3D kernel in its simplified native form, named for the case it serves."""
    sdfg = heat3d_kernel.to_sdfg(simplify=True)
    sdfg.name = "blocked_fp_structure"
    return sdfg


def snapshot(sdfg: dace.SDFG) -> str:
    """The serialized SDFG, sorted so equal graphs compare equal however they were built."""
    return json.dumps(sdfg.to_json(), sort_keys=True)


def point_program(factor: float = 2.0) -> tuple[dace.SDFG, str]:
    """One rank-one pointwise map over a logical argument: the smallest program the composition tiles."""
    sdfg = dace.SDFG("blocked_fp_point")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", (N,), dace.float64)
    state = sdfg.add_state("scale")
    entry, exit_node = state.add_map("points", {"i": "0:N"})
    tasklet = state.add_tasklet("arithmetic", {"value"}, {"result"}, f"result = value * {factor}")
    entry.add_in_connector("IN_A")
    entry.add_out_connector("OUT_A")
    exit_node.add_in_connector("IN_A")
    exit_node.add_out_connector("OUT_A")
    state.add_edge(state.add_read("A"), None, entry, "IN_A", dace.Memlet("A[0:N]"))
    state.add_edge(entry, "OUT_A", tasklet, "value", dace.Memlet("A[i]"))
    state.add_edge(tasklet, "result", exit_node, "IN_A", dace.Memlet("A[i]"))
    state.add_edge(exit_node, "OUT_A", state.add_write("A"), None, dace.Memlet("A[0:N]"))
    return sdfg, "A"


def copy_program() -> dace.SDFG:
    """A direct copy between two interface arguments, a pattern that survives preparation. A write-reduce store
    is not a case here: preparation's job is to leave no WCR store, so it eliminates one before the lowering ever sees
    it."""
    sdfg = dace.SDFG("blocked_fp_copy")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("A", (N,), dace.float64)
    sdfg.add_array("B", (N,), dace.float64)
    state = sdfg.add_state("copy")
    state.add_edge(state.add_read("A"), None, state.add_write("B"), None, dace.Memlet("A[0:N]"))
    return sdfg


def rank_one_request(name: str) -> dict[str, BlockedArraySpec]:
    """One rank-one argument as a request, the tile spelled (X, 1, 1)."""
    return {name: BlockedArraySpec(name, tile=(4, 1, 1), compute_dtype="float64")}


def transfer(state: dace.SDFGState, source: str, destination: str, code: str, label: str) -> None:
    """One pointwise map in ``state`` copying ``source`` to ``destination`` point by point over eight lanes."""
    entry, exit_node = state.add_map(f"map_{label}", {"i": "0:8"})
    entry.add_in_connector(f"IN_{source}")
    entry.add_out_connector(f"OUT_{source}")
    exit_node.add_in_connector(f"IN_{destination}")
    exit_node.add_out_connector(f"OUT_{destination}")
    tasklet = state.add_tasklet(f"task_{label}", {"value"}, {"result"}, code)
    state.add_edge(state.add_read(source), None, entry, f"IN_{source}", dace.Memlet(f"{source}[0:8]"))
    state.add_edge(entry, f"OUT_{source}", tasklet, "value", dace.Memlet(f"{source}[i]"))
    state.add_edge(tasklet, "result", exit_node, f"IN_{destination}", dace.Memlet(f"{destination}[i]"))
    state.add_edge(
        exit_node, f"OUT_{destination}", state.add_write(destination), None, dace.Memlet(f"{destination}[0:8]")
    )


def write_only_program() -> dace.SDFG:
    """A rank-one argument that is only written (``A[i] = B[i]``) and never read."""
    sdfg = dace.SDFG("blocked_fp_write_only")
    sdfg.add_array("A", (8,), dace.float64)
    sdfg.add_array("B", (8,), dace.float64)
    transfer(sdfg.add_state("write"), "B", "A", "result = value", "write")
    return sdfg


def overwritten_program() -> dace.SDFG:
    """A rank-one argument fully overwritten in state 1 (``A[i] = B[i]``) and read only afterwards, in state 2."""
    sdfg = dace.SDFG("blocked_fp_overwritten")
    for name in ("A", "B", "C"):
        sdfg.add_array(name, (8,), dace.float64)
    first = sdfg.add_state("overwrite")
    transfer(first, "B", "A", "result = value", "overwrite")
    transfer(sdfg.add_state_after(first, "read"), "A", "C", "result = value * 2.0", "read")
    return sdfg


def ordered_program() -> dace.SDFG:
    """A rank-one argument written by one tasklet in a map and read by a second tasklet an explicit ordering
    edge runs after it (``A[i] = B[i] + 1`` then ``C[i] = A[i] * 2`` in the same map iteration)."""
    sdfg = dace.SDFG("blocked_fp_ordered")
    for name in ("A", "B", "C"):
        sdfg.add_array(name, (8,), dace.float64)
    state = sdfg.add_state("one")
    entry, exit_node = state.add_map("ordered", {"i": "0:8"})
    first = state.add_tasklet("first", {"b"}, {"a"}, "a = b + 1.0")
    second = state.add_tasklet("second", {"a_in"}, {"c"}, "c = a_in * 2.0")
    for scope, connectors in (
        (entry, ("IN_B", "OUT_B", "IN_A", "OUT_A")),
        (exit_node, ("IN_A", "OUT_A", "IN_C", "OUT_C")),
    ):
        for connector in connectors:
            if connector.startswith("IN"):
                scope.add_in_connector(connector)
            else:
                scope.add_out_connector(connector)
    state.add_edge(state.add_read("B"), None, entry, "IN_B", dace.Memlet("B[0:8]"))
    state.add_edge(entry, "OUT_B", first, "b", dace.Memlet("B[i]"))
    state.add_edge(first, "a", exit_node, "IN_A", dace.Memlet("A[i]"))
    state.add_edge(exit_node, "OUT_A", state.add_write("A"), None, dace.Memlet("A[0:8]"))
    state.add_edge(first, None, second, None, dace.Memlet())
    state.add_edge(state.add_read("A"), None, entry, "IN_A", dace.Memlet("A[0:8]"))
    state.add_edge(entry, "OUT_A", second, "a_in", dace.Memlet("A[i]"))
    state.add_edge(second, "c", exit_node, "IN_C", dace.Memlet("C[i]"))
    state.add_edge(exit_node, "OUT_C", state.add_write("C"), None, dace.Memlet("C[0:8]"))
    return sdfg


def index_order_program() -> dace.SDFG:
    """A rank-one argument read and written in place in the state inserted first, but fully overwritten in
    the entry state inserted second, which runs first (``states()`` order is not execution order)."""
    sdfg = dace.SDFG("blocked_fp_index_order")
    for name in ("A", "C"):
        sdfg.add_array(name, (8,), dace.float64)
    read_state = sdfg.add_state("read_state")
    write_state = sdfg.add_state("write_state")
    transfer(read_state, "A", "A", "result = value * 2.0", "read")
    transfer(write_state, "C", "A", "result = value + 1.0", "write")
    sdfg.add_edge(write_state, read_state, dace.InterstateEdge())
    sdfg.start_block = sdfg.node_id(write_state)
    return sdfg


def empty_read_program() -> dace.SDFG:
    """A rank-one argument written on ``A[4:8]`` and read only through the empty range ``A[0:-1]``, which
    consumes no element (``C[0] = A[0:-1] * 2`` beside ``A[4:8] = B[4:8] + 1`` in one state)."""
    sdfg = dace.SDFG("blocked_fp_empty_read")
    for name in ("A", "B", "C"):
        sdfg.add_array(name, (8,), dace.float64)
    state = sdfg.add_state("one")
    entry, exit_node = state.add_map("write", {"i": "4:8"})
    entry.add_in_connector("IN_B")
    entry.add_out_connector("OUT_B")
    exit_node.add_in_connector("IN_A")
    exit_node.add_out_connector("OUT_A")
    writer = state.add_tasklet("write_task", {"b"}, {"a"}, "a = b + 1.0")
    state.add_edge(state.add_read("B"), None, entry, "IN_B", dace.Memlet("B[4:8]"))
    state.add_edge(entry, "OUT_B", writer, "b", dace.Memlet("B[i]"))
    state.add_edge(writer, "a", exit_node, "IN_A", dace.Memlet("A[i]"))
    state.add_edge(exit_node, "OUT_A", state.add_write("A"), None, dace.Memlet("A[4:8]"))
    reader = state.add_tasklet("read_task", {"a_in"}, {"c"}, "c = a_in * 2.0")
    state.add_edge(state.add_read("A"), None, reader, "a_in", dace.Memlet("A[0:-1]"))
    state.add_edge(reader, "c", state.add_write("C"), None, dace.Memlet("C[0]"))
    return sdfg


def transient_program() -> dace.SDFG:
    """A transient rank-one argument read and written in one pointwise map: no native argument to preserve."""
    sdfg = dace.SDFG("blocked_fp_transient")
    sdfg.add_array("tmp", (8,), dace.float64, transient=True)
    transfer(sdfg.add_state("scale"), "tmp", "tmp", "result = value * 2.0", "scale")
    return sdfg


def integer_program() -> dace.SDFG:
    """An integer rank-one argument read and written in one pointwise map."""
    sdfg = dace.SDFG("blocked_fp_integer")
    sdfg.add_array("A", (8,), dace.int64)
    transfer(sdfg.add_state("scale"), "A", "A", "result = value * 2", "scale")
    return sdfg


def read_only_program() -> dace.SDFG:
    """A rank-one argument that is only read (``C[i] = A[i] * 2``) and never written."""
    sdfg = dace.SDFG("blocked_fp_read_only")
    sdfg.add_array("A", (8,), dace.float64)
    sdfg.add_array("C", (8,), dace.float64)
    transfer(sdfg.add_state("copy"), "A", "C", "result = value * 2.0", "copy")
    return sdfg


def unrelated_record_program() -> dace.SDFG:
    """The pointwise program over ``A`` beside a record transient the caller already had: two transient sources
    ``X`` and ``Y`` zipped into the record ``unrelated`` and read back into ``C``, in their own states."""
    sdfg, _ = point_program()
    sdfg.add_array("C", (8,), dace.float64)
    sdfg.add_array("X", (8,), dace.float64, transient=True)
    sdfg.add_array("Y", (8,), dace.float64, transient=True)
    init = sdfg.add_state_after(sdfg.start_state, "init")
    transfer(init, "C", "X", "result = value", "init_x")
    transfer(init, "C", "Y", "result = value", "init_y")
    fill = sdfg.add_state_after(init, "fill")
    entry, exit_node = fill.add_map("fillmap", {"i": "0:8"})
    for scope, connectors in (
        (entry, ("IN_X", "OUT_X", "IN_Y", "OUT_Y")),
        (exit_node, ("IN_X", "OUT_X", "IN_Y", "OUT_Y", "IN_C", "OUT_C")),
    ):
        for connector in connectors:
            if connector.startswith("IN"):
                scope.add_in_connector(connector)
            else:
                scope.add_out_connector(connector)
    tasklet = fill.add_tasklet(
        "filltask",
        {"xv_in": None, "yv_in": None},
        {"xv": None, "yv": None, "c": None},
        "xv = xv_in + 1.0\nyv = yv_in + 2.0\nc = xv_in + yv_in",
    )
    fill.add_edge(fill.add_read("X"), None, entry, "IN_X", dace.Memlet("X[0:8]"))
    fill.add_edge(entry, "OUT_X", tasklet, "xv_in", dace.Memlet("X[i]"))
    fill.add_edge(fill.add_read("Y"), None, entry, "IN_Y", dace.Memlet("Y[0:8]"))
    fill.add_edge(entry, "OUT_Y", tasklet, "yv_in", dace.Memlet("Y[i]"))
    fill.add_edge(tasklet, "xv", exit_node, "IN_X", dace.Memlet("X[i]"))
    fill.add_edge(tasklet, "yv", exit_node, "IN_Y", dace.Memlet("Y[i]"))
    fill.add_edge(tasklet, "c", exit_node, "IN_C", dace.Memlet("C[i]"))
    fill.add_edge(exit_node, "OUT_X", fill.add_write("X"), None, dace.Memlet("X[0:8]"))
    fill.add_edge(exit_node, "OUT_Y", fill.add_write("Y"), None, dace.Memlet("Y[0:8]"))
    fill.add_edge(exit_node, "OUT_C", fill.add_write("C"), None, dace.Memlet("C[0:8]"))
    zip_arrays(sdfg, ("X", "Y"), "unrelated", outer_rank=1)
    return sdfg


def test_lowering_leaves_the_caller_unchanged() -> None:
    """The composition works on a deep copy: the caller's serialized graph never changes, and the result is a
    different, valid SDFG than the one it was given."""
    program = native()
    before = snapshot(program)
    result = lower_blocked_fp(program, specifications("linear"))
    assert snapshot(program) == before
    assert result.sdfg is not program
    result.sdfg.validate()


def test_lowering_keeps_fp64_interfaces_and_blocked_storage() -> None:
    """The lowered graph holds blocked values, scales and statuses, keeps native interfaces, and has no record.
    Its values-to-scales binding stays in the returned lowering result and does not enter SDFG serialization."""
    result = lower_blocked_fp(native(), specifications("linear"))
    lowered = result.sdfg
    arrays = result.arrays
    assert set(arrays) == {"A", "B"}
    assert len({binding.values for binding in arrays.values()}) == 2
    assert len({binding.scales for binding in arrays.values()}) == 2
    for source, binding in arrays.items():
        assert lowered.arrays[binding.values].dtype == dace.int8
        assert lowered.arrays[binding.scales].dtype == dace.float64
        assert lowered.arrays[binding.status].dtype == dace.int32
        assert not lowered.arrays[binding.status].transient
        assert lowered.arrays[source].dtype == dace.float64
        assert binding.metadata["tile"] == list(TILE)
        assert binding.metadata["rank"] == 3
        assert binding.metadata["source"] == source
    assert not any(
        isinstance(descriptor, dace.data.ContainerArray | dace.data.Structure) for descriptor in lowered.arrays.values()
    )
    restored = dace.SDFG.from_json(json.loads(json.dumps(lowered.to_json())))
    restored.validate()


def outer_map(state: dace.SDFGState, node: dace.nodes.Node) -> dace.nodes.MapEntry:
    """The outermost map entry around ``node``."""
    scopes = state.scope_dict()
    entry = scopes[node]
    while scopes[entry] is not None:
        entry = scopes[entry]
    return entry


def test_lowering_places_paired_codecs_around_arithmetic() -> None:
    """Every blocked read reaches arithmetic through a decode of the int8 payload and its scale in the arithmetic's
    own map scope. Every blocked store owns whole tiles: under one map over tiles it decodes the old tile, takes the
    new lanes, fits one scale and encodes every lane, and only that fit writes a scale. Generated C++ resolves the
    codecs without any record reaching it."""
    result = lower_blocked_fp(native(), specifications("linear"))
    lowered = result.sdfg
    values_names = {binding.values for binding in result.arrays.values()}
    scale_of = {binding.values: binding.scales for binding in result.arrays.values()}
    steps = ("tile_maximum_init", "tile_decode", "lane_store", "tile_fit", "tile_encode")
    store_labels = {f"{values}_{step}": (values, step) for values in values_names for step in steps}
    decoders = 0
    arithmetic = 0
    stored: list[str] = []
    for state in lowered.states():
        tasklets = [node for node in state.nodes() if isinstance(node, dace.nodes.Tasklet)]
        stores = {store_labels[node.label]: node for node in tasklets if node.label in store_labels}
        reads = [
            node
            for node in tasklets
            if node.label not in store_labels and "fp_arena::blocked::decode<double>" in node.code.as_string
        ]
        native_tasklets = [
            node for node in tasklets if node.label not in store_labels and "fp_arena::" not in node.code.as_string
        ]
        if not native_tasklets:
            continue
        scopes = state.scope_dict()
        for tasklet in native_tasklets:
            arithmetic += 1
            assert all(dtype == dace.float64 for dtype in tasklet.in_connectors.values())
            assert all(dtype == dace.float64 for dtype in tasklet.out_connectors.values())
            assert all(edge.data.data not in values_names for edge in state.in_edges(tasklet))
            assert all(state.memlet_path(edge)[-1].dst_conn != "codec_data" for edge in state.out_edges(tasklet))
        for codec in reads:
            decoders += 1
            assert codec.in_connectors["_data"] == dace.int8
            assert codec.in_connectors["_scale"] == dace.float64
            assert codec.out_connectors["_decoded"] == dace.float64
            data_edge = next(iter(state.in_edges_by_connector(codec, "_data")))
            scale_edge = next(iter(state.in_edges_by_connector(codec, "_scale")))
            assert data_edge.data.data in values_names
            assert scale_edge.data.data == scale_of[data_edge.data.data]
            assert len(data_edge.data.subset) == 6
            assert len(scale_edge.data.subset) == 3
            assert any(scopes[codec] is scopes[tasklet] for tasklet in native_tasklets)
        written = sorted({values for values, _ in stores})
        for values in written:
            stored.append(values)
            tile = {step: stores[values, step] for step in steps}
            assert len({outer_map(state, node) for node in tile.values()}) == 1, "one map over tiles holds the store"
            assert any(scopes[tile["lane_store"]] is scopes[tasklet] for tasklet in native_tasklets)
            old = next(iter(state.in_edges_by_connector(tile["tile_encode"], "codec_old_data")))
            new = next(iter(state.out_edges_by_connector(tile["tile_encode"], "codec_data")))
            assert old.data.data == values and state.memlet_path(new)[-1].dst.data == values
            fitted = next(iter(state.out_edges_by_connector(tile["tile_fit"], "codec_new_scale")))
            assert state.memlet_path(fitted)[-1].dst.data == scale_of[values]
            assert len(fitted.data.subset) == 3
        fits = {stores[values, "tile_fit"] for values in written}
        for node in state.data_nodes():
            if node.data in scale_of.values():
                for edge in state.in_edges(node):
                    assert state.memlet_path(edge)[0].src in fits, "only a tile's fit writes its scale"
    assert decoders >= 2
    assert sorted(stored) == sorted(values_names)
    assert arithmetic >= 2
    generated = "\n".join(code.clean_code for code in lowered.generate_code())
    assert "fp_arena::blocked::decode<double>" in generated
    assert "fp_arena::blocked::encode_value<double>" in generated
    assert "fp_arena::blocked::fit_scale<double" in generated
    assert "relayout_zip_" not in generated


@pytest.mark.parametrize(
    "case",
    [
        {"missing": BlockedArraySpec("missing", tile=TILE, compute_dtype="float64")},
        {"A": BlockedArraySpec("A", tile=(2, 4, 2), compute_dtype="float64")},
        {"A": BlockedArraySpec("A", tile=(0, 1, 1), compute_dtype="float64")},
        {"A": BlockedArraySpec("A", tile=(4, 2, 2), scale_policy="cubic", compute_dtype="float64")},
        {"A": BlockedArraySpec("A", tile=(4, 2, 2), data_dtype="float32", compute_dtype="float64")},
        {"A": BlockedArraySpec("B", tile=TILE, compute_dtype="float64")},
    ],
)
def test_invalid_requests_are_refused_without_mutation(case: dict[str, BlockedArraySpec]) -> None:
    """A request that names no argument, or asks for a tile, policy, dtype or key it cannot take, is refused
    before anything is rewritten: the caller's serialized graph never changes."""
    program = native()
    before = snapshot(program)
    with pytest.raises(ValueError):
        lower_blocked_fp(program, case)
    assert snapshot(program) == before


def test_caller_supplied_interfaces_are_refused_without_mutation() -> None:
    """The initial required mode preserves the interface; a caller-supplied SoA interface is refused before
    anything is rewritten."""
    program = native()
    before = snapshot(program)
    with pytest.raises(ValueError):
        lower_blocked_fp(program, specifications("linear"), preserve_interface=False)
    assert snapshot(program) == before


# Reproducer: a write-only source was lowered with scales fitted from its never-read initial buffer, silently
# quantizing every written value from garbage (blocked-fp review).
def test_write_only_source_is_refused_without_mutation() -> None:
    """A source that is never read has no initial values for its scales to fit: refused before anything is
    rewritten, and the caller's serialized graph never changes."""
    program = write_only_program()
    before = snapshot(program)
    with pytest.raises(ValueError, match="initial values"):
        lower_blocked_fp(program, rank_one_request("A"))
    assert snapshot(program) == before


# Reproducer: a source fully overwritten in state 1 and read in state 2 was lowered with scales fitted from the
# overwritten initial buffer (blocked-fp review).
def test_fully_overwritten_source_is_refused_without_mutation() -> None:
    """A read that reaches ``A`` only after a full overwrite in an earlier state never sees its initial values:
    refused before anything is rewritten, and the caller's serialized graph never changes."""
    program = overwritten_program()
    before = snapshot(program)
    with pytest.raises(ValueError, match="initial values"):
        lower_blocked_fp(program, rank_one_request("A"))
    assert snapshot(program) == before


# Reproducer: a same-map tasklet writing A before a second, ordered tasklet reads it was accepted and lowered
# to wrong values, the scale fitted from initial values no read uses (blocked-fp initial-values review).
def test_same_map_ordered_write_then_read_is_refused_without_mutation() -> None:
    """A write by one tasklet and a read by a different tasklet ordered after it in the same map never consume
    ``A``'s initial values: refused before anything is rewritten, and the caller's serialized graph never changes."""
    program = ordered_program()
    before = snapshot(program)
    with pytest.raises(ValueError, match="initial values"):
        lower_blocked_fp(program, rank_one_request("A"))
    assert snapshot(program) == before


# Reproducer: states() insertion order was taken as execution order, accepting an in-place read that always
# follows a full write in the entry state inserted second (blocked-fp initial-values review).
def test_index_order_write_then_read_is_refused_without_mutation() -> None:
    """A read that reaches ``A`` only after a full overwrite in the entry state never sees its initial values,
    whatever ``states()`` order says: refused before anything is rewritten, and the caller's serialized graph
    never changes."""
    program = index_order_program()
    before = snapshot(program)
    with pytest.raises(ValueError, match="initial values"):
        lower_blocked_fp(program, rank_one_request("A"))
    assert snapshot(program) == before


# Reproducer: an empty read range A[0:-1] (DaCe (0, -2, 1)) proved a clause-2 miss although it reads no cell,
# leaving refusal to a later record LayoutError (blocked-fp initial-values review).
def test_empty_read_is_refused_without_mutation() -> None:
    """A read of the empty range ``A[0:-1]`` consumes no initial value, however the writes are placed:
    refused at the initial-values guard, before anything is rewritten, and the caller's serialized graph
    never changes."""
    program = empty_read_program()
    before = snapshot(program)
    with pytest.raises(ValueError, match="initial values"):
        lower_blocked_fp(program, rank_one_request("A"))
    assert snapshot(program) == before


# Reproducer: a transient source passed the plan checks and died later with a raw KeyError once preparation
# removed the descriptor (blocked-fp review).
def test_transient_source_is_refused_without_mutation() -> None:
    """A transient named as a source is no native argument whose interface the lowering preserves: refused with a
    clear error before anything is rewritten, and the caller's serialized graph never changes."""
    program = transient_program()
    before = snapshot(program)
    with pytest.raises(ValueError, match="transient"):
        lower_blocked_fp(program, rank_one_request("tmp"))
    assert snapshot(program) == before


# Reproducer: an integer source with a float compute dtype was refused only deep inside FP-Arena's lowering, after
# the tiling and record rewriting had run (blocked-fp review).
def test_integer_source_mismatched_to_compute_dtype_is_refused_without_mutation() -> None:
    """A source whose dtype disagrees with the requested compute dtype is refused up front, before any
    transformation, and the caller's serialized graph never changes."""
    program = integer_program()
    before = snapshot(program)
    with pytest.raises(ValueError, match="compute_dtype"):
        lower_blocked_fp(program, rank_one_request("A"))
    assert snapshot(program) == before


# Reproducer: verify_split rejected every ContainerArray in the program, so an unrelated record transient the
# caller already had aborted lowering with AssertionError though the split removed only its own record
# (blocked-fp review).
def test_unrelated_record_transient_survives_lowering() -> None:
    """A record transient the program already had is not this operation's to remove: lowering ``A`` succeeds, the
    unrelated record is still there afterwards, this operation's own record is gone, and the caller's serialized
    graph never changes."""
    program = unrelated_record_program()
    assert isinstance(program.arrays["unrelated"], dace.data.ContainerArray)
    before = snapshot(program)
    result = lower_blocked_fp(program, rank_one_request("A"))
    assert snapshot(program) == before
    assert set(result.arrays) == {"A"}
    assert isinstance(result.sdfg.arrays["unrelated"], dace.data.ContainerArray)
    assert "A_blocked" not in result.sdfg.arrays
    result.sdfg.validate()


# Reproducer: the write-only refusal must not refuse an ordinary argument that is read and never written
# (blocked-fp review).
def test_read_only_source_lowers() -> None:
    """A source with reads and no writes at all keeps its initial values for scale fitting: it lowers, the
    caller's serialized graph never changes, and the result validates."""
    program = read_only_program()
    before = snapshot(program)
    result = lower_blocked_fp(program, rank_one_request("A"))
    assert snapshot(program) == before
    assert set(result.arrays) == {"A"}
    result.sdfg.validate()


def test_in_place_tasklet_source_lowers() -> None:
    """A source whose only writer is the tasklet that reads it keeps its initial values until that tasklet
    runs, so its scale fits the values its reader consumes: it lowers, the caller's serialized graph never
    changes, and the result validates."""
    program, name = point_program()
    before = snapshot(program)
    result = lower_blocked_fp(program, rank_one_request(name))
    assert snapshot(program) == before
    assert set(result.arrays) == {name}
    result.sdfg.validate()


def test_a_direct_copy_reads_the_stored_values() -> None:
    """A direct copy of a blocked argument into another one decodes each cell: the copy holds the values that the
    storage keeps of the input, and the caller's serialized graph never changes. relayout makes the copy a
    pointwise map since 0.7.0; before, this program was refused."""
    program = copy_program()
    before = snapshot(program)
    request = rank_one_request("A")
    result = lower_blocked_fp(program, request)
    assert snapshot(program) == before

    initial = np.random.default_rng(0).normal(0.0, 10.0, GRID)
    fmt = BlockedFormat(tile=request["A"].tile)
    tile = request["A"].tile[0]
    status = np.full(((GRID + tile - 1) // tile, tile), -1, dtype=np.int32)
    source, copied = initial.copy(), np.zeros(GRID)
    result.sdfg(A=source, B=copied, N=GRID, **{result.arrays["A"].status: status})
    check_blocked_status({result.arrays["A"].status: status})
    np.testing.assert_array_equal(copied, reference_decode(reference_encode(initial, fmt)))
    np.testing.assert_array_equal(source, initial)


def test_pointwise_store_refits_a_tile_that_outgrows_its_first_scale() -> None:
    """A store whose values the scales fitted at the entry cannot hold refits each tile and stores them: exactly the
    NumPy reference of a fresh encode of the computed values."""
    program, name = point_program(factor=4.0)
    request = rank_one_request(name)
    result = lower_blocked_fp(program, request)

    initial = np.arange(1, GRID + 1, dtype=np.float64)
    fmt = BlockedFormat(tile=request[name].tile)
    encoded = reference_encode(initial, fmt)
    computed = reference_decode(encoded) * 4.0
    with pytest.raises(ValueError, match="does not fit"):
        quantize_with_scale(computed, encoded.scales, fmt)
    tile = request[name].tile[0]
    status = np.full(((GRID + tile - 1) // tile, tile), -1, dtype=np.int32)
    actual = initial.copy()
    result.sdfg(A=actual, N=GRID, **{result.arrays[name].status: status})
    check_blocked_status({result.arrays[name].status: status})
    np.testing.assert_array_equal(actual, reference_decode(reference_encode(computed, fmt)))


# Reproducer: GLM 5.3 prospective review (whole-array rescale handoff had no integrated tactics execution).
def test_explicit_whole_array_rescale_refits_and_refuses_missing_scales() -> None:
    """An explicit refit composes with the lowered interfaces; an illegal proposed-scale request is atomic."""
    program, name = point_program(factor=0.5)
    request = rank_one_request(name)
    result = lower_blocked_fp(program, request)
    lowered = result.sdfg
    lowered_array = result.arrays[name]
    before = snapshot(lowered)
    refit = rescale_blocked_array(lowered, lowered_array)
    assert snapshot(lowered) == before

    initial = np.arange(GRID, dtype=np.float64) / (2 * GRID)
    fmt = BlockedFormat(tile=request[name].tile)
    encoded = reference_encode(initial, fmt)
    computed = reference_decode(encoded) * 0.5
    expected = reference_decode(reference_rescale(reference_encode(computed, fmt)))
    tile = request[name].tile[0]
    status_shape = ((GRID + tile - 1) // tile, tile)
    status = np.full(status_shape, -1, dtype=np.int32)
    refit_status = np.full(status_shape, -1, dtype=np.int32)
    actual = initial.copy()
    refit.sdfg(A=actual, N=GRID, **{lowered_array.status: status, refit.status: refit_status})
    check_blocked_status({lowered_array.status: status, refit.status: refit_status})
    np.testing.assert_array_equal(actual, expected)

    with pytest.raises(BlockedLoweringError, match="proposed scale descriptor is missing"):
        rescale_blocked_array(lowered, lowered_array, new_scales="missing")
    assert snapshot(lowered) == before
