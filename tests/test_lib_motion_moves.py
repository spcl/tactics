# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations take sizes (dace.float64[N, 2]), which are not classes.
# pyright: reportGeneralTypeIssues=false
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""``lib-before`` / ``lib-after`` / ``lib-into``: a library call whose memlets are its whole effect (a ``lib_copy``
above all, which every copy between two arrays becomes), or a host ``Sync``, moves into a state of its own before or
after a block of an enclosing region, or joins a state there, judged by the read and write sets of what it crosses."""

import pathlib
import re
from pathlib import Path

import dace
import networkx as nx
import numpy as np
from dace import dtypes
from dace.frontend.python.parser import DaceProgram
from dace.libraries.standard.nodes.code import CodeLibraryNode
from dace.libraries.standard.nodes.copy import CopyLibraryNode
from dace.libraries.standard.nodes.sync import Sync, SyncScope
from dace.sdfg import nodes
from dace.sdfg.nodes import MapEntry
from dace.sdfg.state import LoopRegion, SDFGState
from helpers import canonical_session_of, one_map, structure, summing_doall

from tactics.answer_models import Move
from tactics.ir.comm import Place
from tactics.ir.introspect import Row
from tactics.ir.names import is_copy, is_copy_tasklet
from tactics.records import MoveStatus, Refusal, Refused
from tactics.session import Session
from tactics.stages.canonicalize import explicit_copies, structural_cleanup
from tactics.stages.fusion import plan_split_doall
from tactics.stages.lib_motion import block_extents, plan_lib_move_at_doall, split_at, split_part
from tactics.stages.moves import plan_move
from tactics.stages.rewrite import Rewrite

N = dace.symbol("N", dtype=dace.int64)
K = dace.symbol("K", dtype=dace.int64)
SIZE = 8
TRIPS = 40


@dace.program
def snapshot_loop(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]) -> None:
    for k in range(TRIPS):
        b[:] = a
        for i in dace.map[0:N]:
            c[i] = c[i] + b[i] * k


@dace.program
def snapshot_sized_loop(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]) -> None:
    for k in range(K):
        b[:] = a
        for i in dace.map[0:N]:
            c[i] = c[i] + b[i] * k


@dace.program
def snapshot_of_a_changing_array(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]) -> None:
    for k in range(TRIPS):
        b[:] = a
        for i in dace.map[0:N]:
            c[i] = c[i] + b[i] * k
        for i in dace.map[0:N]:
            a[i] = c[i] * 0.5


@dace.program
def element_snapshot_loop(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]) -> None:
    for k in range(TRIPS):
        b[0] = a[0]
        for i in dace.map[0:N]:
            c[i] = c[i] + b[0] * k


@dace.program
def copy_between_loops(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N], d: dace.float64[N]) -> None:
    for i in range(1, N):
        a[i] = np.sin(a[i - 1]) + c[i]
    d[:] = c
    for i in range(1, N):
        b[i] = np.sin(b[i - 1]) + a[i]


@dace.program
def copy_of_the_first_loop(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N], d: dace.float64[N]) -> None:
    for i in range(1, N):
        a[i] = np.sin(a[i - 1]) + c[i]
    d[:] = a
    for i in range(1, N):
        b[i] = np.sin(b[i - 1]) + d[i]


@dace.program
def guarded_copy(a: dace.float64[N], b: dace.float64[N], c: dace.float64[1]) -> None:
    if c[0] > 0.0:
        b[:] = a


@dace.program
def copied_chain(a: dace.float64[N], u: dace.float64[N], c: dace.float64[N]) -> None:
    t = np.empty_like(a)
    for i in dace.map[0:N]:
        t[i] = a[i] + 1.0
    u[:] = t
    for i in dace.map[0:N]:
        c[i] = u[i] * 2.0 + t[i]


@dace.program
def copy_after_a_loop(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N], d: dace.float64[N]) -> None:
    for i in dace.map[0:N]:
        a[i] = c[i] * 2.0
    for i in range(1, N):
        b[i] = np.sin(b[i - 1]) + c[i]
    d[:] = a


@dace.program
def copy_beside_doalls(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]) -> None:
    for _ in range(TRIPS):
        b[:] = a
        for i in dace.map[1:N]:
            c[i] = a[i - 1] + b[i]
        for i in dace.map[1:N]:
            a[i] = 0.5 * c[i]


def unfused(program: DaceProgram, tmp_path: pathlib.Path) -> Session:
    """A session on ``program`` before canonicalization, whose fusion joins a copy with the doall that reads it."""
    sdfg = program.to_sdfg(simplify=True)
    structural_cleanup(sdfg)
    explicit_copies(sdfg)
    return Session(sdfg, work_dir=str(tmp_path))


def copy_rows(sut: Session) -> list[str]:
    return [label for label, (obj, _) in sut.row_index().items() if is_copy(obj)]


def block_of(sut: Session, kind: type) -> list[str]:
    return [label for label, (obj, state) in sut.row_index().items() if state is None and isinstance(obj, kind)]


def copy_states(sdfg: dace.SDFG) -> list[dace.SDFGState]:
    return [state for state in sdfg.states() for n in state.nodes() if is_copy(n)]


def in_a_loop(block: dace.SDFGState) -> bool:
    parent = block.parent_graph
    while parent is not None and not isinstance(parent, dace.SDFG):
        if isinstance(parent, LoopRegion):
            return True
        parent = parent.parent_graph
    return False


def arrays(seed: int, count: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    return [rng.random(SIZE) for _ in range(count)]


def run(sdfg: dace.SDFG, names: str, values: list[np.ndarray], **symbols: int) -> list[np.ndarray]:
    copies = [v.copy() for v in values]
    sdfg(**dict(zip(names, copies)), N=SIZE, **symbols)
    return copies


def test_a_copy_between_arrays_is_a_lib_copy_row_after_canonicalization(tmp_path: Path) -> None:
    sut = canonical_session_of(copy_between_loops, tmp_path)

    (row,) = copy_rows(sut)

    assert re.fullmatch(r"lib_copy\d+", row), row
    state = sut.row_index()[row][1]
    assert state is not None
    assert f"{row}  LIBNODE Copy [" in sut.view(expand=[state.label])


def test_a_lib_copy_row_is_a_copy_edge_again_once_scopes_are_made_so_no_kernel_copies(tmp_path: Path) -> None:
    sut = unfused(copied_chain, tmp_path)
    assert len(copy_rows(sut)) == 1

    sut.default_scopes()

    assert copy_rows(sut) == []
    kernels = {kernel.name: kernel.depends for kernel in sut.list_kernels()}
    assert len(kernels) == 2 and all("copy" not in name for name in kernels), kernels


def test_a_loop_invariant_copy_hoists_out_of_its_loop_and_runs_once(tmp_path: Path) -> None:
    sut = unfused(snapshot_loop, tmp_path)
    expected = run(sut.sdfg, "abc", arrays(0, 3))
    copy, _ = copy_reading(sut.sdfg, "a")
    (loop,) = block_of(sut, LoopRegion)

    result = sut.apply_move("lib-before", [copy.label, loop])

    assert result.status is MoveStatus.APPLIED, result
    assert not in_a_loop(copy_reading(sut.sdfg, "a")[1])
    for got, want in zip(run(sut.sdfg, "abc", arrays(0, 3)), expected):
        np.testing.assert_allclose(got, want, rtol=1e-14)


def test_a_loop_whose_trip_count_is_not_proven_positive_keeps_its_copy(tmp_path: Path) -> None:
    sut = unfused(snapshot_sized_loop, tmp_path)
    (row,) = copy_rows(sut)
    (loop,) = block_of(sut, LoopRegion)

    result = sut.apply_move("lib-before", [row, loop])

    assert result.status is MoveStatus.ILLEGAL and "not proven to run once" in result.reason, result
    assert in_a_loop(copy_states(sut.sdfg)[0])


def test_a_copy_of_an_array_the_loop_writes_is_not_hoisted(tmp_path: Path) -> None:
    sut = unfused(snapshot_of_a_changing_array, tmp_path)
    (row,) = copy_rows(sut)
    (loop,) = block_of(sut, LoopRegion)

    result = sut.apply_move("lib-before", [row, loop])

    assert result.status is MoveStatus.ILLEGAL and "writes a" in result.reason, result
    assert in_a_loop(copy_states(sut.sdfg)[0])


def test_a_copy_read_in_its_loop_is_not_sunk_after_it(tmp_path: Path) -> None:
    sut = unfused(snapshot_loop, tmp_path)
    (row,) = copy_rows(sut)
    (loop,) = block_of(sut, LoopRegion)

    result = sut.apply_move("lib-after", [row, loop])

    assert result.status is MoveStatus.ILLEGAL and "is read" in result.reason, result


def test_a_copy_between_two_loops_moves_ahead_of_them_and_leaves_them_adjacent(tmp_path: Path) -> None:
    sut = canonical_session_of(copy_between_loops, tmp_path)
    expected = run(sut.sdfg, "abcd", arrays(1, 4))
    (row,) = copy_rows(sut)
    first, _ = block_of(sut, LoopRegion)

    result = sut.apply_move("lib-before", [row, first])

    assert result.status is MoveStatus.APPLIED, result
    loops = [b for b in sut.sdfg.nodes() if isinstance(b, LoopRegion)]
    (between,) = sut.sdfg.out_edges(loops[0])
    assert between.dst is loops[1]
    (state,) = copy_states(sut.sdfg)
    assert sut.sdfg.successors(state) == [loops[0]]
    for got, want in zip(run(sut.sdfg, "abcd", arrays(1, 4)), expected):
        np.testing.assert_allclose(got, want, rtol=1e-14)


def test_a_copy_of_what_a_loop_computes_is_not_moved_ahead_of_that_loop(tmp_path: Path) -> None:
    sut = canonical_session_of(copy_of_the_first_loop, tmp_path)
    (row,) = copy_rows(sut)
    first, second = block_of(sut, LoopRegion)

    ahead = sut.apply_move("lib-before", [row, first])
    behind = sut.apply_move("lib-after", [row, second])

    assert ahead.status is MoveStatus.ILLEGAL and "writes a" in ahead.reason, ahead
    assert behind.status is MoveStatus.ILLEGAL and "reads d" in behind.reason, behind


def test_a_copy_never_moves_into_a_block(tmp_path: Path) -> None:
    sut = canonical_session_of(copy_between_loops, tmp_path)
    (row,) = copy_rows(sut)
    first, _ = block_of(sut, LoopRegion)
    inside = sut.row_index()[first][0].start_block.label

    result = sut.apply_move("lib-after", [row, inside])

    assert result.status is MoveStatus.ILLEGAL and "never into a block" in result.reason, result


def test_a_copy_under_a_condition_does_not_leave_its_branch(tmp_path: Path) -> None:
    sut = canonical_session_of(guarded_copy, tmp_path)
    # the read of the condition's element is a copy too, outside the branch
    branch = [state.label for state in copy_states(sut.sdfg) if state.parent_graph is not sut.sdfg]
    (row,) = [label for label in copy_rows(sut) if (st := sut.row_index()[label][1]) is not None and st.label in branch]
    outer = next(label for label, (obj, st) in sut.row_index().items() if st is None and obj.parent_graph is sut.sdfg)

    result = sut.apply_move("lib-before", [row, outer])

    assert result.status is MoveStatus.ILLEGAL and "under a condition" in result.reason, result


def test_a_call_named_with_its_own_state_is_refused(tmp_path: Path) -> None:
    sut = canonical_session_of(copy_between_loops, tmp_path)
    (row,) = copy_rows(sut)
    holder = sut.row_index()[row][1]
    assert holder is not None
    own = holder.label

    result = sut.apply_move("lib-after", [row, own])

    assert result.status is MoveStatus.ILLEGAL and "already" in result.reason, result


def test_a_call_with_side_effects_never_moves() -> None:
    sdfg = dace.SDFG("opaque")
    first = sdfg.add_state("first", is_start_block=True)
    second = sdfg.add_state_after(first, "second")
    call = CodeLibraryNode([], [], name="opaque")
    second.add_node(call)

    result = plan_move(Move(kind="lib-before", labels=()), [Row(call, second), Row(first)])

    assert isinstance(result, str) and "side effects" in result, result


def test_a_copy_joins_an_earlier_state_and_reads_what_that_state_writes(tmp_path: Path) -> None:
    sut = canonical_session_of(copy_after_a_loop, tmp_path)
    expected = run(sut.sdfg, "abcd", arrays(2, 4))
    (row,) = copy_rows(sut)
    producer = next(s for s in sut.sdfg.nodes() if isinstance(s, dace.SDFGState) and s is not sut.row_index()[row][1])

    result = sut.apply_move("lib-into", [row, producer.label])

    assert result.status is MoveStatus.APPLIED, result
    (state,) = copy_states(sut.sdfg)
    assert state is producer
    (copy_node,) = [n for n in state.nodes() if is_copy(n)]
    (source,) = [e.src for e in state.in_edges(copy_node)]
    assert source.data == "a" and any(not e.data.is_empty() for e in state.in_edges(source))
    for got, want in zip(run(sut.sdfg, "abcd", arrays(2, 4)), expected):
        np.testing.assert_allclose(got, want, rtol=1e-14)


def test_a_call_joins_only_a_state(tmp_path: Path) -> None:
    sut = canonical_session_of(copy_after_a_loop, tmp_path)
    (row,) = copy_rows(sut)
    (loop,) = block_of(sut, LoopRegion)

    result = sut.apply_move("lib-into", [row, loop])

    assert result.status is MoveStatus.ILLEGAL and "is a LoopRegion" in result.reason, result


def copy_then_target(target_writes: int, wcr: bool) -> tuple[dace.SDFG, CopyLibraryNode, dace.SDFGState]:
    """``target`` writes ``x`` ``target_writes`` times (unordered, or once through a ``+`` accumulation), then a state
    copies ``x`` to ``y``."""
    sdfg = dace.SDFG("joined")
    for name in "xy":
        sdfg.add_array(name, [4], dace.float64)
    target = sdfg.add_state("target", is_start_block=True)
    for index in range(target_writes):
        tasklet = target.add_tasklet(f"w{index}", {}, {"out"}, "out = 1.0")
        target.add_edge(
            tasklet, "out", target.add_access("x"), None, dace.Memlet("x[0]", wcr="lambda a, b: a + b" if wcr else None)
        )
    copier = sdfg.add_state_after(target, "copier")
    node = CopyLibraryNode("copy")
    copier.add_node(node)
    copier.add_edge(copier.add_access("x"), None, node, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet("x[0:4]"))
    copier.add_edge(node, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, copier.add_access("y"), None, dace.Memlet("y[0:4]"))
    return sdfg, node, copier


def test_a_call_does_not_join_a_state_that_accumulates_into_what_it_touches() -> None:
    sdfg, node, copier = copy_then_target(1, wcr=True)

    result = plan_move(Move(kind="lib-into", labels=()), [Row(node, copier), Row(sdfg.start_block)])

    assert isinstance(result, str) and "accumulates into x" in result, result


def test_a_call_does_not_join_a_state_with_two_unordered_writes_of_what_it_reads() -> None:
    sdfg, node, copier = copy_then_target(2, wcr=False)

    result = plan_move(Move(kind="lib-into", labels=()), [Row(node, copier), Row(sdfg.start_block)])

    assert isinstance(result, str) and "no order between the writes" in result, result


def device_program(barrier_scope: SyncScope = SyncScope.DEVICE) -> tuple[dace.SDFG, Sync, list[dace.SDFGState]]:
    """``kernel`` (a GPU doall writing device array ``g``), ``host`` (host work on ``z``), ``wait`` (a ``Sync``)."""
    sdfg = dace.SDFG("device")
    sdfg.add_array("g", [4], dace.float64, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_array("z", [4], dace.float64)
    kernel = sdfg.add_state("kernel", is_start_block=True)
    kernel.add_mapped_tasklet(
        "fill",
        {"i": "0:4"},
        {},
        "out = 1.0",
        {"out": dace.Memlet("g[i]")},
        dtypes.ScheduleType.GPU_Device,
        external_edges=True,
    )
    host = sdfg.add_state_after(kernel, "host")
    host.add_mapped_tasklet("bump", {"i": "0:4"}, {}, "out = 2.0", {"out": dace.Memlet("z[i]")}, external_edges=True)
    wait = sdfg.add_state_after(host, "wait")
    barrier = Sync("barrier", scope=barrier_scope)
    wait.add_node(barrier)
    return sdfg, barrier, [kernel, host, wait]


def test_a_host_barrier_moves_ahead_of_host_work_that_touches_no_device_data() -> None:
    sdfg, barrier, (kernel, host, wait) = device_program()

    plan = plan_move(Move(kind="lib-before", labels=()), [Row(barrier, wait), Row(host)])

    assert not isinstance(plan, str), plan
    plan.commit()
    (moved,) = [s for s in sdfg.states() if barrier in s.nodes()]
    assert sdfg.successors(kernel) == [moved] and sdfg.successors(moved) == [host]


def test_a_host_barrier_never_crosses_device_work() -> None:
    sdfg, barrier, (kernel, host, wait) = device_program()

    result = plan_move(Move(kind="lib-before", labels=()), [Row(barrier, wait), Row(kernel)])

    assert isinstance(result, str) and "kernel issues device work" in result, result


def test_a_host_barrier_joins_a_state_after_its_device_work() -> None:
    sdfg, barrier, (kernel, host, wait) = device_program()

    plan = plan_move(Move(kind="lib-into", labels=()), [Row(barrier, wait), Row(kernel)])

    assert not isinstance(plan, str), plan
    plan.commit()
    assert barrier in kernel.nodes()
    (kernel_exit,) = [n for n in kernel.nodes() if isinstance(n, dace.nodes.MapExit)]
    assert kernel_exit in kernel.predecessors(barrier)


def test_a_host_barrier_never_joins_ahead_of_device_work() -> None:
    sdfg, barrier, (kernel, host, wait) = device_program()
    later = sdfg.add_state_after(wait, "later")
    later.add_mapped_tasklet(
        "use",
        {"i": "0:4"},
        {},
        "out = 3.0",
        {"out": dace.Memlet("g[i]")},
        dtypes.ScheduleType.GPU_Device,
        external_edges=True,
    )

    result = plan_move(Move(kind="lib-into", labels=()), [Row(barrier, wait), Row(later)])

    assert isinstance(result, str) and "device work the barrier would come before" in result, result


def test_a_barrier_inside_a_kernel_never_moves() -> None:
    sdfg, barrier, (kernel, host, wait) = device_program(SyncScope.BLOCK)

    result = plan_move(Move(kind="lib-before", labels=()), [Row(barrier, wait), Row(host)])

    assert isinstance(result, str) and "block barrier" in result, result


def copy_reading(sdfg: dace.SDFG, name: str) -> tuple[dace.nodes.Node, dace.SDFGState]:
    """The one copy outside every map that reads ``name``, with its state."""
    (found,) = [
        (n, s)
        for s in sdfg.states()
        for n in s.nodes()
        if is_copy(n) and s.entry_node(n) is None and {e.data.data for e in s.in_edges(n)} == {name}
    ]
    return found


def test_a_one_element_copy_is_a_lib_copy_row_as_its_tasklet(tmp_path: Path) -> None:
    sut = canonical_session_of(element_snapshot_loop, tmp_path)

    rows = copy_rows(sut)

    assert len(rows) == 2 and all(re.fullmatch(r"lib_copy\d+", row) for row in rows), rows
    assert all(is_copy_tasklet(sut.row_index()[row][0]) for row in rows), rows
    holder = sut.row_index()[rows[0]][1]
    assert holder is not None
    tree = sut.view(expand=[holder.label])
    assert all(f"{row}  LIBNODE Copy [tasklet]" in tree for row in rows), tree


def test_a_loop_invariant_one_element_copy_hoists_out_of_its_loop_and_runs_once(tmp_path: Path) -> None:
    sut = canonical_session_of(element_snapshot_loop, tmp_path)
    expected = run(sut.sdfg, "abc", arrays(0, 3))
    copy, _ = copy_reading(sut.sdfg, "a")
    (loop,) = block_of(sut, LoopRegion)

    result = sut.apply_move("lib-before", [copy.label, loop])

    assert result.status is MoveStatus.APPLIED, result
    assert not in_a_loop(copy_reading(sut.sdfg, "a")[1])
    for got, want in zip(run(sut.sdfg, "abc", arrays(0, 3)), expected):
        np.testing.assert_array_equal(got, want)


def test_a_one_element_copy_is_a_copy_edge_again_once_scopes_are_made(tmp_path: Path) -> None:
    sut = canonical_session_of(element_snapshot_loop, tmp_path)

    sut.default_scopes()

    assert copy_rows(sut) == []
    assert all("copy" not in kernel.name for kernel in sut.list_kernels())


def test_a_copy_the_split_takes_along_is_judged_in_its_new_state(tmp_path: Path) -> None:
    # Reproducer (never remove): splitting the state at the doall moved the copy into the first part, and the move then
    # looked it up in the second one, a KeyError.
    sut = canonical_session_of(copy_beside_doalls, tmp_path)
    (row,) = copy_rows(sut)
    doalls = [name for name, (obj, _) in sut.row_index().items() if isinstance(obj, MapEntry)]
    values = arrays(3, 3)
    before = run(sut.sdfg, "abc", values)

    done = sut.apply_move("lib-before", [row, doalls[0]])

    assert done.status is MoveStatus.APPLIED, done
    for got, want in zip(run(sut.sdfg, "abc", values), before, strict=True):
        np.testing.assert_allclose(got, want)


# Reproducer (never remove): lib-into ordered the call after the access it overwrites and not after its readers, so
# the copy into B ran before the doall that reads the old B.
def test_a_call_joining_an_earlier_state_waits_for_the_readers_of_what_it_overwrites() -> None:
    sdfg = dace.SDFG("joined")
    for name in "ABCXT":
        sdfg.add_array(name, [8], dace.float64)
    first = sdfg.add_state("first", is_start_block=True)
    summing_doall(first, "make", {"x": first.add_read("X")}, "T")
    (made,) = [n for n in first.data_nodes() if n.data == "T"]
    reader = summing_doall(first, "read", {"b": first.add_read("B"), "t": made}, "C")
    second = sdfg.add_state_after(first, "second")
    copy = CopyLibraryNode(name="lib_copy0")
    second.add_node(copy)
    second.add_edge(second.add_read("A"), None, copy, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet("A[0:8]"))
    second.add_edge(copy, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, second.add_write("B"), None, dace.Memlet("B[0:8]"))

    plan = plan_move(Move(kind="lib-into", labels=()), [Row(copy, second), Row(first)])
    assert isinstance(plan, Rewrite), plan
    plan.commit()

    sdfg.validate()
    assert nx.has_path(first.nx, first.exit_node(reader), copy)


# Reproducer (never remove): an array a transition reads counted only by its memlets, so a call writing the element
# the transition reads crossed the block.
def test_an_array_a_transition_reads_counts_whole() -> None:
    sdfg = dace.SDFG("branching")
    sdfg.add_array("a", [16], dace.int64)
    sdfg.add_array("b", [16], dace.int64)
    sdfg.add_symbol("k", dace.int64)
    loop = dace.sdfg.state.LoopRegion("loop", "i < 2", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    start = loop.add_state("start", is_start_block=True)
    use = loop.add_state("use")
    loop.add_edge(start, use, dace.InterstateEdge(assignments={"k": "a[0]"}))
    use.add_nedge(use.add_read("a"), use.add_write("b"), dace.Memlet("a[5:10] -> [0:5]"))

    assert block_extents(loop, {"a"}, writes=False) == {"a": None}


WIDTH = 8


def ghost_call() -> tuple[dace.SDFG, SDFGState, nodes.Tasklet, nodes.MapEntry]:
    """One map with a call row retired before the probe: the trial holds no such node."""
    sdfg, state, entry = one_map()
    ghost = state.add_tasklet("ghost", {"_cpy_in"}, {"_cpy_out"}, "_cpy_out = _cpy_in")
    state.remove_node(ghost)
    return sdfg, state, ghost, entry


# Reproducer (item 2): the exact-type match lost the trial row, and `StopIteration` escaped `CRASHES`.
def test_a_lost_call_row_is_refused_not_lost() -> None:
    _, state, ghost, entry = ghost_call()
    row = Row(ghost, state)

    result = plan_lib_move_at_doall(row, Row(entry, state), Place.AFTER)

    assert isinstance(result, Refused)
    assert result.refusal is Refusal.UNKNOWN_LABEL


def duplicated_calls() -> tuple[dace.SDFG, SDFGState, nodes.Tasklet, nodes.Tasklet, nodes.MapEntry]:
    """One map with two isolated tasklets sharing one label: the trial holds the label twice."""
    sdfg, state, entry = one_map()
    first = state.add_tasklet("dup", {"_cpy_in"}, {"_cpy_out"}, "_cpy_out = _cpy_in")
    second = state.add_tasklet("dup", {"_cpy_in"}, {"_cpy_out"}, "_cpy_out = _cpy_in")
    return sdfg, state, first, second, entry


# Reproducer (item 2, second half): with the label twice in the trial the probe silently took the first twin.
def test_a_duplicated_call_label_is_refused() -> None:
    _, state, first, _, entry = duplicated_calls()
    row = Row(first, state)

    result = plan_lib_move_at_doall(row, Row(entry, state), Place.AFTER)

    assert isinstance(result, Refused)
    assert result.refusal is Refusal.UNKNOWN_LABEL


def chained_maps(count: int = 20) -> tuple[dace.SDFG, SDFGState, nodes.MapEntry]:
    """A linear chain of ``count`` tasklets feeding one final map: splitting at the map moves every node."""
    sdfg = dace.SDFG("chain")
    sdfg.add_array("A", [count + 1], dace.float64)
    sdfg.add_array("B", [1], dace.float64)
    state = sdfg.add_state("s")
    prev: nodes.Node = state.add_read("A")
    for k in range(count):
        task = state.add_tasklet(f"t{k}", {"a"}, {"b"}, "b = a + 1.0")
        state.add_edge(prev, None, task, "a", dace.Memlet(f"A[{k}]"))
        prev = state.add_write("A")
        state.add_edge(task, "b", prev, None, dace.Memlet(f"A[{k + 1}]"))
    _, entry, _ = state.add_mapped_tasklet(
        "last",
        {"i": "0:1"},
        {"a": dace.Memlet(f"A[{count}]")},
        "b = a + 1.0",
        {"b": dace.Memlet("B[0]")},
        external_edges=True,
    )
    state.add_edge(prev, None, entry, state.in_edges(entry)[0].dst_conn, dace.Memlet(f"A[{count}]"))
    return sdfg, state, entry


# Reproducer (item 3): `split_part` returned a plain `set`, iterated to rebuild the state, so the journal order
# wandered from run to run.
def test_split_rebuilds_the_head_state_in_node_order() -> None:
    _, state, entry = chained_maps()
    before = list(state.nodes())
    first = split_part(state, entry, True)

    assert len(first) > 20
    head = split_at(state, entry, True)

    # the moved nodes keep the state's own order; the cut's access-node twins come after them
    kept = [n for n in before if n in first]
    placed = list(head.nodes())
    assert placed[: len(kept)] == kept
    assert all(isinstance(n, nodes.AccessNode) for n in placed[len(kept) :])


def copy_setup() -> tuple[dace.SDFG, SDFGState, nodes.Tasklet, nodes.MapEntry]:
    """One map with a one-element copy after it: `lib-after` splits the state at the map for the copy."""
    sdfg = dace.SDFG("stale")
    sdfg.add_array("A", [WIDTH], dace.float64)
    sdfg.add_array("T", [WIDTH], dace.float64)
    sdfg.add_array("B", [WIDTH], dace.float64)
    state = sdfg.add_state("s")
    entry, exit = state.add_map("m", {"i": f"0:{WIDTH}"})
    entry.add_in_connector("IN_A")
    entry.add_out_connector("OUT_A")
    exit.add_in_connector("IN_T")
    exit.add_out_connector("OUT_T")
    inner = state.add_tasklet("mt", {"a"}, {"b"}, "b = a + 1.0")
    state.add_edge(state.add_read("A"), None, entry, "IN_A", dace.Memlet(f"A[0:{WIDTH}]"))
    state.add_edge(entry, "OUT_A", inner, "a", dace.Memlet("A[i]"))
    state.add_edge(inner, "b", exit, "IN_T", dace.Memlet("T[i]"))
    state.add_edge(exit, "OUT_T", state.add_write("T"), None, dace.Memlet(f"T[0:{WIDTH}]"))
    call = state.add_tasklet("cp", {"_cpy_in"}, {"_cpy_out"}, "_cpy_out = _cpy_in")
    state.add_edge(state.add_read("T"), None, call, "_cpy_in", dace.Memlet(f"T[0:{WIDTH}]"))
    state.add_edge(call, "_cpy_out", state.add_write("B"), None, dace.Memlet(f"B[0:{WIDTH}]"))
    return sdfg, state, call, entry


# Reproducer (item 4): the commit split the real program before re-verifying the move, then `assert`ed; a
# `lib-after` planned before an intervening `split-doall` crashed on a half-split program.
def test_a_stale_lib_after_is_refused_and_changes_nothing() -> None:
    sdfg, state, call, entry = copy_setup()
    row = Row(call, state)
    plan = plan_lib_move_at_doall(row, Row(entry, state), Place.AFTER)
    assert isinstance(plan, Rewrite)
    split = plan_split_doall(Row(entry, state), {"i": "2"})
    assert isinstance(split, Rewrite)
    split.commit()

    before = structure(sdfg)
    result = plan.commit()

    assert isinstance(result, Refused)
    assert result.refusal is Refusal.UNKNOWN_LABEL
    assert structure(sdfg) == before


# Reproducer (never remove): a refused set_scope or place turned the lib_copy rows back into copy edges and retired
# their labels, without a journal entry (review of 2026-12-28).
def test_a_refused_set_scope_keeps_the_lib_copy_rows(tmp_path: Path) -> None:
    sut = unfused(copied_chain, tmp_path)
    before = structure(sut.sdfg), copy_rows(sut)

    result = sut.set_scope(["map9"])

    assert result.status is MoveStatus.NOT_FOUND
    assert (structure(sut.sdfg), copy_rows(sut)) == before
