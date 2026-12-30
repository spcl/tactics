# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Programs that a checked move once changed the result of, or once broke, each with what the move has to do: refuse
and leave the program alone, or keep every value."""

from __future__ import annotations

from collections.abc import Callable

import dace
import numpy as np
import pytest
from dace import nodes
from dace.libraries.standard.nodes.sync import Sync, SyncScope
from dace.memlet import Memlet
from dace.sdfg.state import LoopRegion
from dace.transformation.interstate.move_if_into_map import single_body_nsdfg
from helpers import one_map

from tactics.answer_models import Move
from tactics.ir.introspect import Row
from tactics.records import Refusal, Refused
from tactics.stages.canonicalize import Targets, canonicalize
from tactics.stages.compress_indices import compress_index_arrays, compression_refusal, narrow_index_arrays
from tactics.stages.moves import legal_moves, plan_move
from tactics.stages.rewrite import Rewrite, region_rewrite
from tactics.stages.schedule import check_happens_before
from tactics.stages.sinking import sink_into_loop, sink_into_map

N = 4


def statement(
    state: dace.SDFGState, code: str, output: str, read: nodes.AccessNode | None = None, at: str = "0"
) -> nodes.Tasklet:
    """``output = code`` in ``state``, where ``code`` names what it reads of ``read`` (its element ``at``) ``x``."""
    task = state.add_tasklet(f"set_{output.partition('[')[0]}", {"x"} if read else {}, {"y"}, f"y = {code}")
    if read is not None:
        state.add_edge(read, None, task, "x", Memlet(f"{read.data}[{at}]"))
    state.add_edge(task, "y", state.add_write(output.partition("[")[0]), None, Memlet(output))
    return task


def counted(sdfg: dace.SDFG, var: str, stop: str, start: str = "0", step: int = 1) -> LoopRegion:
    """The loop ``for var in range(start, stop, step)``, in no graph yet."""
    return LoopRegion(f"for_{var}", f"{var} < {stop}", var, f"{var} = {start}", f"{var} = {var} + {step}", sdfg=sdfg)


def loop_read_after(where: str) -> tuple[dace.SDFG, LoopRegion]:
    """``for i in range(4): a[i] = 1`` and then ``b[0] = i``, read by a statement or on the edge out of the loop."""
    sdfg = dace.SDFG("loop_read_after")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [1], dace.int64)
    loop = counted(sdfg, "i", str(N))
    sdfg.add_node(loop, is_start_block=True)
    statement(loop.add_state(is_start_block=True), "1.0", "a[i]")
    after = sdfg.add_state()
    if where == "edge":
        sdfg.add_symbol("j", dace.int64)
    sdfg.add_edge(loop, after, dace.InterstateEdge(assignments={"j": "i"} if where == "edge" else {}))
    statement(after, "j" if where == "edge" else "i", "b[0]")
    return sdfg, loop


@pytest.mark.parametrize("where", ["statement", "edge"])
def test_a_loop_whose_variable_is_read_after_it_does_not_unroll(where: str) -> None:
    """Reproducer (never remove): unroll-for left the variable undefined, and the program lost its arguments."""
    sdfg, loop = loop_read_after(where)

    refused = plan_move(Move(kind="unroll-for", labels=()), [Row(loop)])

    assert isinstance(refused, Refused) and refused.refusal is Refusal.DEPENDENCE, refused
    assert "reads i after" in refused


@pytest.mark.parametrize(
    ("schedule", "ranges", "why"),
    [
        (dace.ScheduleType.CPU_Multicore, "k:k+4", "symbol with no value"),
        (dace.ScheduleType.CPU_Persistent, "0:4", "thread team"),
        (dace.ScheduleType.GPU_Device, "0:4", "GPU doall"),
    ],
)
def test_a_doall_that_does_not_unroll_says_its_own_reason(schedule: dace.ScheduleType, ranges: str, why: str) -> None:
    """Reproducer (never remove): every refusal of MapUnroll was reported as a GPU doall."""
    sdfg = dace.SDFG("unroll_reasons")
    sdfg.add_symbol("k", dace.int64)
    sdfg.add_array("a", [100], dace.float64)
    state = sdfg.add_state()
    _, entry, _ = state.add_mapped_tasklet(
        "fill", {"i": ranges}, {}, "y = 1.0", {"y": Memlet("a[i]")}, external_edges=True, schedule=schedule
    )

    refused = plan_move(Move(kind="unroll-doall", labels=()), [Row(entry, state)])

    assert isinstance(refused, Refused) and refused.refusal is Refusal.WRONG_ROW_KIND
    assert why in refused


def before_a_doall(reads: str = "0", params: str = "i") -> tuple[dace.SDFG, dace.SDFGState, nodes.MapEntry]:
    """``t = A[reads]`` in a state of its own, then ``doall params: B[params] = t``."""
    sdfg = dace.SDFG("before_a_doall")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    sdfg.add_transient("t", [1], dace.float64)
    if reads.isidentifier():
        sdfg.add_symbol(reads, dace.int64)
    source = sdfg.add_state(is_start_block=True)
    statement(source, "x", "t[0]", source.add_read("A"), reads)
    state = sdfg.add_state_after(source)
    _, entry, _ = state.add_mapped_tasklet(
        "spread",
        {params: f"0:{N}"},
        {"x": Memlet("t[0]")},
        "y = x",
        {"y": Memlet(f"B[{params}]")},
        external_edges=True,
    )
    return sdfg, state, entry


def test_a_statement_does_not_sink_past_a_write_beside_the_doall() -> None:
    """Reproducer (never remove): only the doall's own writes were compared with what the statement reads, so ``t =
    A[0]`` sank past ``A[0] = 50``."""
    sdfg, state, entry = before_a_doall()
    write = statement(state, "50.0", "A[0]")
    state.add_nedge(next(n for n in state.successors(write)), entry, Memlet())

    refused = sink_into_map(state, entry, "t")

    assert refused is not None and "writes A" in refused
    a, b = np.ones(N), np.zeros(N)
    sdfg(A=a, B=b)
    assert b.tolist() == [1.0] * N


def test_a_statement_that_reads_a_symbol_named_like_the_doalls_parameter_does_not_sink() -> None:
    """Reproducer (never remove): inside the doall ``A[i]`` read the element of the iteration."""
    sdfg, state, entry = before_a_doall(reads="i")

    refused = sink_into_map(state, entry, "t")

    assert refused is not None and "another value inside" in refused


def test_a_statement_that_reads_a_symbol_the_doalls_body_maps_to_another_value_does_not_sink() -> None:
    """Reproducer (never remove): inside the body's nested SDFG ``k`` was the iteration, and ``A[k]`` its element."""
    sdfg, state, entry = before_a_doall(reads="k")
    body = single_body_nsdfg(state, entry)
    body.sdfg.replace("i", "k")
    body.symbol_mapping = {"k": "i"}

    refused = sink_into_map(state, entry, "t")

    assert refused is not None and "another value inside" in refused


def test_a_sunk_statement_still_reads_its_input_after_the_write_in_its_own_state() -> None:
    """Reproducer (never remove): the doall read the input through a new access node, which nothing ordered after the
    write of it."""
    sdfg = dace.SDFG("written_beside")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    sdfg.add_transient("t", [1], dace.float64)
    state = sdfg.add_state()
    written = state.add_access("A")
    state.add_edge(state.add_tasklet("first", {}, {"y"}, "y = 7.0"), "y", written, None, Memlet("A[0]"))
    read = next(n for n in state.successors(statement(state, "x", "t[0]", written)))
    _, entry, _ = state.add_mapped_tasklet(
        "spread",
        {"i": f"0:{N}"},
        {"x": Memlet("t[0]")},
        "y = x",
        {"y": Memlet("B[i]")},
        input_nodes={"t": read},
        external_edges=True,
    )

    assert sink_into_map(state, entry, "t") is None
    sdfg.validate()

    assert entry in state.successors(written)
    a, b = np.zeros(N), np.zeros(N)
    sdfg(A=a, B=b)
    assert b.tolist() == [7.0] * N


def test_a_statement_that_reads_a_symbol_the_loop_assigns_does_not_sink() -> None:
    """Reproducer (never remove): only containers were checked, so ``t = A[k]`` sank into a loop that sets ``k``."""
    sdfg = dace.SDFG("loop_sets_k")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    sdfg.add_transient("t", [1], dace.float64)
    sdfg.add_symbol("k", dace.int64)
    source = sdfg.add_state()
    statement(source, "x", "t[0]", source.add_read("A"), "k")
    sdfg.add_edge(sdfg.add_state(is_start_block=True), source, dace.InterstateEdge(assignments={"k": "0"}))
    loop = counted(sdfg, "i", str(N))
    sdfg.add_node(loop)
    sdfg.add_edge(source, loop, dace.InterstateEdge())
    body = loop.add_state(is_start_block=True)
    statement(body, "x", "B[i]", body.add_read("t"))
    loop.add_edge(body, loop.add_state(), dace.InterstateEdge(assignments={"k": "i"}))

    refused = sink_into_loop(loop, "t")

    assert refused is not None and "assigns k" in refused
    b = np.zeros(N)
    sdfg(A=np.arange(1.0, N + 1), B=b)
    assert b.tolist() == [1.0] * N


def kernel_then_copy(nested: bool, one_state: bool, waits: bool = False) -> dace.SDFG:
    """A GPU kernel on stream 1 writes ``g``, flat or in a nested SDFG the host runs, then ``g`` is copied to the
    host."""
    sdfg = dace.SDFG("kernel_then_copy")
    sdfg.add_array("g", [N], dace.float64, storage=dace.StorageType.GPU_Global)
    sdfg.add_array("h", [N], dace.float64)

    def kernel(owner: dace.SDFG) -> tuple[dace.SDFGState, nodes.AccessNode]:
        state = owner.add_state()
        name = next(iter(owner.arrays))
        _, entry, exit_node = state.add_mapped_tasklet(
            "fill",
            {"i": f"0:{N}"},
            {},
            "y = 1.0",
            {"y": Memlet(f"{name}[i]")},
            external_edges=True,
            schedule=dace.ScheduleType.GPU_Device,
        )
        entry.gpu_stream_id = 1
        if waits:
            wait = Sync("wait", scope=SyncScope.DEVICE)
            state.add_node(wait)
            state.add_nedge(next(iter(state.successors(exit_node))), wait, Memlet())
        return state, next(iter(state.successors(exit_node)))

    if nested:
        inner = dace.SDFG("inner")
        inner.add_array("ig", [N], dace.float64, storage=dace.StorageType.GPU_Global)
        kernel(inner)
        state = sdfg.add_state()
        written = state.add_access("g")
        state.add_edge(state.add_nested_sdfg(inner, {}, {"ig"}), "ig", written, None, Memlet(f"g[0:{N}]"))
    else:
        state, written = kernel(sdfg)
    if not one_state:
        state = sdfg.add_state_after(state)
        written = state.add_access("g")
    host = state.add_write("h")
    state.add_nedge(written, host, Memlet(f"g[0:{N}]"))
    for wait in [node for node in state.nodes() if isinstance(node, Sync)]:
        state.add_nedge(wait, host, Memlet())
    return sdfg


@pytest.mark.parametrize("one_state", [True, False])
@pytest.mark.parametrize("nested", [True, False])
def test_a_copy_that_races_with_a_kernel_is_found_at_any_depth(nested: bool, one_state: bool) -> None:
    """Reproducer (never remove): the work of a nested SDFG was never compared with that of the program around it."""
    assert check_happens_before(kernel_then_copy(nested, one_state))
    assert not check_happens_before(kernel_then_copy(nested, one_state, waits=True))


def nested_reader(code: str) -> dace.SDFG:
    """``out[i] = code`` over ``x = w[i]``, both int64, in canonical form."""
    sdfg = dace.SDFG("wide_arithmetic")
    sdfg.add_array("w", [N], dace.int64)
    sdfg.add_array("out", [N], dace.int64)
    loop = counted(sdfg, "i", str(N))
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state(is_start_block=True)
    statement(state, code, "out[i]", state.add_read("w"), "i")
    canonicalize(sdfg, Targets())
    return sdfg


Narrow = Callable[[dace.SDFG, list[str], dace.dtypes.typeclass], int]


@pytest.mark.parametrize("code", ["x * 100000", "x * x"])
@pytest.mark.parametrize("narrow", [compress_index_arrays, narrow_index_arrays])
def test_a_narrowed_array_is_computed_with_at_its_own_type(narrow: Narrow, code: str) -> None:
    """Reproducer (never remove): C computed with the uint16 values as int, which overflowed where int64 did not."""
    sdfg = nested_reader(code)
    assert compression_refusal(sdfg, ["w"], "uint16") is None
    assert narrow(sdfg, ["w"], dace.uint16) == 1
    sdfg.validate()
    w, out = np.array([60000, 1, 2, 3], dtype=np.int64), np.zeros(N, dtype=np.int64)

    sdfg(w=w, out=out)

    assert out.tolist() == [eval(code, {"x": int(x)}) for x in w]


def interstate_reader(kind: str) -> dace.SDFG:
    """``out[0] = w[0] * 100000``, computed on an edge, as a branch condition, in the range of a doall, or by a statement whose
    connector declares its type."""
    sdfg = dace.SDFG(f"wide_{kind}")
    sdfg.add_array("w", [N], dace.int64)
    sdfg.add_array("out", [1], dace.int64)
    sdfg.add_symbol("k", dace.int64)
    first, state = sdfg.add_state(is_start_block=True), sdfg.add_state()
    if kind == "assignment":
        sdfg.add_edge(first, state, dace.InterstateEdge(assignments={"k": "w[0] * 100000"}))
        statement(state, "k", "out[0]")
    elif kind == "condition":
        sdfg.add_edge(first, state, dace.InterstateEdge(condition="w[0] * 40000 > 0", assignments={"k": "w[0]"}))
        sdfg.add_edge(first, sdfg.add_state(), dace.InterstateEdge(condition="not (w[0] * 40000 > 0)"))
        statement(state, "k * 100000", "out[0]")
    elif kind == "connector":
        sdfg.add_edge(first, state, dace.InterstateEdge())
        statement(state, "x * 100000", "out[0]", state.add_read("w")).in_connectors["x"] = dace.int64
    else:
        sdfg.add_edge(first, state, dace.InterstateEdge())
        entry, exit_node = state.add_map("last", {"i": "r * 100000:r * 100000 + 1"})
        entry.add_in_connector("r")
        state.add_edge(state.add_read("w"), None, entry, "r", Memlet("w[0]"))
        task = state.add_tasklet("set", {}, {"y"}, "y = i")
        state.add_nedge(entry, task, Memlet())
        state.add_memlet_path(task, exit_node, state.add_write("out"), src_conn="y", memlet=Memlet("out[0]"))
    return sdfg


@pytest.mark.parametrize("kind", ["assignment", "condition", "connector"])
def test_edges_conditions_and_typed_connectors_compute_with_a_narrowed_array_at_its_own_type(kind: str) -> None:
    """Reproducer (never remove): edges and conditions read the narrow values with the same overflow, and a connector
    declared int64 read four elements as one."""
    sdfg = interstate_reader(kind)
    assert compression_refusal(sdfg, ["w"], "uint16") is None
    assert narrow_index_arrays(sdfg, ["w"], dace.uint16) == 1
    out = np.zeros(1, dtype=np.int64)

    sdfg(w=np.array([60000, 1, 2, 3], dtype=np.int64), out=out)

    assert out.tolist() == [6000000000]


def test_an_array_whose_reader_takes_no_cast_is_refused_by_name() -> None:
    """Reproducer (never remove): a C++ statement would compute with the narrow type."""
    sdfg = nested_reader("x * x")
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, nodes.Tasklet):
            node.code = dace.properties.CodeBlock("y = x * x;", dace.Language.CPP)

    refused = compression_refusal(sdfg, ["w"], "uint16")

    assert refused is not None and "takes no cast" in refused
    with pytest.raises(TypeError, match="takes no cast"):
        narrow_index_arrays(sdfg, ["w"], dace.uint16)


@pytest.mark.parametrize("dtype", [dace.uint32, dace.uint64, dace.int32])
def test_the_range_check_accepts_unsigned_values_that_fit_a_signed_type(dtype: dace.dtypes.typeclass) -> None:
    """Reproducer (never remove): C compared an unsigned value with -128 as unsigned, so the narrowed body never ran.
    The values of the second call do not fit, which tells the two bodies apart."""
    sdfg = dace.SDFG(f"unsigned_{dtype.to_string()}")
    sdfg.add_array("w", [N], dtype)
    sdfg.add_array("out", [N], dace.float64)
    sdfg.add_state().add_mapped_tasklet(
        "copy", {"i": f"0:{N}"}, {"x": Memlet("w[i]")}, "y = x", {"y": Memlet("out[i]")}, external_edges=True
    )
    assert compress_index_arrays(sdfg, ["w"], dace.int8) == 1
    program, out = sdfg.compile(), np.zeros(N)

    program(w=np.array([1, 2, 3, 4], dtype=dtype.type), out=out)
    assert out.tolist() == [1.0, 2.0, 3.0, 4.0]

    program(w=np.array([256, 257, 258, 259], dtype=dtype.type), out=out)
    assert out.tolist() == [0.0, 1.0, 2.0, 3.0]


@pytest.mark.parametrize("at", ["2.5", "2.0", "(M + 1)/2", "M*0.5", "M/k", "M > 2", "True"])
def test_a_split_point_that_is_no_integer_expression_is_refused(at: str) -> None:
    """Reproducer (never remove): the split was applied, and the program did not compile or the move raised."""
    sdfg = dace.SDFG("split_points")
    for name in ("M", "k"):
        sdfg.add_symbol(name, dace.int64)
    sdfg.add_array("a", ["M"], dace.float64)
    state = sdfg.add_state()
    _, entry, _ = state.add_mapped_tasklet(
        "fill", {"i": "0:M"}, {}, "y = 1.0", {"y": Memlet("a[i]")}, external_edges=True
    )

    refused = plan_move(Move(kind="split-doall", labels=(), at={"i": at}), [Row(entry, state)])

    assert isinstance(refused, Refused) and refused.refusal is Refusal.ARGUMENT, refused
    assert "at['i']" in refused
    assert isinstance(
        plan_move(Move(kind="split-doall", labels=(), at={"i": "(M + 1)//2"}), [Row(entry, state)]), Rewrite
    )


def test_a_tile_loop_whose_point_loop_starts_at_zero_is_listed() -> None:
    """Reproducer (never remove): untile-for was listed only when the inner loop started at the tile's variable."""
    sdfg = dace.SDFG("tiles_from_zero")
    sdfg.add_array("a", [16], dace.float64)
    tiles, points = counted(sdfg, "i", "16", step=4), counted(sdfg, "ii", "4")
    sdfg.add_node(tiles, is_start_block=True)
    tiles.add_node(points, is_start_block=True)
    statement(points.add_state(is_start_block=True), "1.0", "a[i + ii]")

    assert ("untile-for", ("for_i",)) in legal_moves(sdfg, "untile-for")


def test_a_loop_whose_variable_is_read_after_it_does_not_move_into_its_doall() -> None:
    """Reproducer (never remove): interchange-for-doall took the variable into the doall's body, and the read after
    the loop had no symbol left."""
    sdfg = dace.SDFG("time_read_after")
    sdfg.add_array("a", [N], dace.float64)
    sdfg.add_array("b", [1], dace.int64)
    loop = counted(sdfg, "t", str(N))
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state(is_start_block=True)
    _, entry, _ = state.add_mapped_tasklet(
        "step", {"i": f"0:{N}"}, {"x": Memlet("a[i]")}, "y = x + 1", {"y": Memlet("a[i]")}, external_edges=True
    )
    rows = [Row(loop), Row(entry, state)]
    assert isinstance(plan_move(Move(kind="interchange-for-doall", labels=()), rows), Rewrite)
    after = sdfg.add_state()
    sdfg.add_edge(loop, after, dace.InterstateEdge())
    statement(after, "t", "b[0]")

    refused = plan_move(Move(kind="interchange-for-doall", labels=()), rows)

    assert isinstance(refused, Refused) and "reads t after" in refused


@pytest.mark.parametrize("name", ["i", "ii"])
def test_a_tiled_loop_whose_variable_is_read_after_it_does_not_untile(name: str) -> None:
    """Reproducer (never remove): untile-for dropped both variables, and the read after the loop had no symbol left."""
    sdfg = dace.SDFG("tiles_read_after")
    sdfg.add_array("a", [16], dace.float64)
    sdfg.add_array("b", [1], dace.int64)
    tiles, points = counted(sdfg, "i", "16", step=4), counted(sdfg, "ii", "i + 4", start="i")
    sdfg.add_node(tiles, is_start_block=True)
    tiles.add_node(points, is_start_block=True)
    statement(points.add_state(is_start_block=True), "1.0", "a[ii]")
    assert isinstance(plan_move(Move(kind="untile-for", labels=()), [Row(tiles)]), Rewrite)
    after = sdfg.add_state()
    sdfg.add_edge(tiles, after, dace.InterstateEdge())
    statement(after, name, "b[0]")

    refused = plan_move(Move(kind="untile-for", labels=()), [Row(tiles)])

    assert isinstance(refused, Refused) and f"reads {name} after" in refused


def test_an_array_that_bounds_a_doall_is_refused_by_the_doall() -> None:
    """Reproducer (never remove): the range computed ``r * 100000`` with the narrow type."""
    refused = compression_refusal(interstate_reader("range"), ["w"], "uint16")

    assert refused is not None and "last" in refused and "takes no cast" in refused


def test_a_region_rewrite_that_did_nothing_never_counts_as_applied() -> None:
    sdfg = one_map()[0]
    refusal = Refused("stale", Refusal.UNKNOWN_LABEL)

    assert region_rewrite("refused", sdfg, lambda: refusal).commit() is refusal
    # a DaCe pass answers None or 0 for a change it did not count
    assert [region_rewrite("done", sdfg, lambda: done).commit() for done in (None, 0, True)] == [None] * 3
    for failed in (False, "a plain reason"):
        with pytest.raises(RuntimeError, match="changed nothing"):
            region_rewrite("failed", sdfg, lambda: failed).commit()
