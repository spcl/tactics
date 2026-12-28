# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""Reproducers for the review fixes in the move planners of ``tactics/stages/``. Each test pins
one defect the review found; none runs its program, each only plans and inspects structure."""

import dace
import pytest
import sympy
from dace.libraries.comm.nodes import Isend, Send
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion, SDFGState
from dace.transformation.helpers import nest_state_subgraph
from dace.transformation.passes.canonicalize.untile_loops import UntileLoops

from tactics.ir.comm import Place
from tactics.ir.introspect import Row
from tactics.records import Refusal, Refused
from tactics.stages.fusion import plan_map_fission, plan_split_doall
from tactics.stages.gpu_schedule import GpuChoice, kernel_doall_choice
from tactics.stages.interchange import flatten_map_body
from tactics.stages.lib_motion import plan_lib_move_at_doall, split_at, split_part, started
from tactics.stages.moves import constant, plan_tile_doall, plan_tile_for, plan_untile_for, schedule_text
from tactics.stages.rewrite import Rewrite, map_body, region_rewrite

N = 8


def one_map() -> tuple[dace.SDFG, SDFGState, nodes.MapEntry]:
    """One state with one map reading ``A`` and writing ``B``."""
    sdfg = dace.SDFG("one_map")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    state = sdfg.add_state("s")
    entry, exit = state.add_map("m", {"i": f"0:{N}"})
    entry.add_in_connector("IN_A")
    entry.add_out_connector("OUT_A")
    exit.add_in_connector("IN_B")
    exit.add_out_connector("OUT_B")
    task = state.add_tasklet("t", {"a"}, {"b"}, "b = a + 1.0")
    state.add_edge(state.add_read("A"), None, entry, "IN_A", dace.Memlet(f"A[0:{N}]"))
    state.add_edge(entry, "OUT_A", task, "a", dace.Memlet("A[i]"))
    state.add_edge(task, "b", exit, "IN_B", dace.Memlet("B[i]"))
    state.add_edge(exit, "OUT_B", state.add_write("B"), None, dace.Memlet(f"B[0:{N}]"))
    return sdfg, state, entry


def structure(sdfg: dace.SDFG) -> list[tuple[str, str, str]]:
    """Every node of ``sdfg`` by state, kind and label: the shape a commit must leave unchanged on refusal."""
    return sorted((s.label, type(n).__name__, str(n.label)) for s in sdfg.states() for n in s.nodes())


# Reproducer (item 1): an over-long `block` was silently accepted on low-rank kernels
# (`*(1,) * negative` is `()`), so the kernel ran with a block wider than itself.
def test_an_over_long_block_is_refused_on_a_low_rank_kernel() -> None:
    _, state, entry = one_map()

    result = kernel_doall_choice(entry, state, (4, 4), None, {})

    assert isinstance(result, Refused)
    assert result.refusal is Refusal.ARGUMENT


def test_a_short_block_pads_with_ones() -> None:
    _, state, entry = one_map()

    assert kernel_doall_choice(entry, state, (4,), None, {}) == GpuChoice(block=(4,))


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
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("T", [N], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    state = sdfg.add_state("s")
    entry, exit = state.add_map("m", {"i": f"0:{N}"})
    entry.add_in_connector("IN_A")
    entry.add_out_connector("OUT_A")
    exit.add_in_connector("IN_T")
    exit.add_out_connector("OUT_T")
    inner = state.add_tasklet("mt", {"a"}, {"b"}, "b = a + 1.0")
    state.add_edge(state.add_read("A"), None, entry, "IN_A", dace.Memlet(f"A[0:{N}]"))
    state.add_edge(entry, "OUT_A", inner, "a", dace.Memlet("A[i]"))
    state.add_edge(inner, "b", exit, "IN_T", dace.Memlet("T[i]"))
    state.add_edge(exit, "OUT_T", state.add_write("T"), None, dace.Memlet(f"T[0:{N}]"))
    call = state.add_tasklet("cp", {"_cpy_in"}, {"_cpy_out"}, "_cpy_out = _cpy_in")
    state.add_edge(state.add_read("T"), None, call, "_cpy_in", dace.Memlet(f"T[0:{N}]"))
    state.add_edge(call, "_cpy_out", state.add_write("B"), None, dace.Memlet(f"B[0:{N}]"))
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


def test_tile_sizes_must_name_every_dimension() -> None:
    _, state, entry = one_map()
    row = Row(entry, state)

    refused = plan_tile_doall(row, (4, 4))

    assert isinstance(refused, Refused)
    assert refused.refusal is Refusal.ARGUMENT
    assert isinstance(plan_tile_doall(row, (4,)), Rewrite)


def test_schedule_text_names_the_openmp_schedule() -> None:
    _, _, entry = one_map()

    assert schedule_text(entry) == "default"


# Reproducer (item 23): `schedule_text` raised `StopIteration` on a schedule outside `CPU_SCHEDULES`.
def test_schedule_text_refuses_an_unknown_schedule() -> None:
    _, _, entry = one_map()
    setattr(entry.map, "_omp_schedule", "bogus")  # bypasses the property guard, as stale state can

    with pytest.raises(ValueError, match="has schedule bogus, which set-schedule-cpu does not take; it takes"):
        schedule_text(entry)


# Reproducer (item 12): `started` was not idempotent: starting an already-started row hit the `Send`/`Recv`
# assert instead of returning the start.
def test_started_returns_an_already_started_row() -> None:
    sdfg = dace.SDFG("send")
    sdfg.add_array("A", [N], dace.float64)
    state = sdfg.add_state("s")
    send = Send("snd")
    state.add_node(send)
    state.add_edge(state.add_read("A"), None, send, "_buffer", dace.Memlet(f"A[0:{N}]"))

    start = started(state, send)

    assert isinstance(start, Isend)
    settled = structure(sdfg)
    assert started(state, start) is start
    assert structure(sdfg) == settled


# Reproducer (item 14): `constant` only caught `TypeError`, so an unevaluable constant escaped as `ValueError`.
def test_constant_returns_none_for_an_unevaluable_expression() -> None:
    assert constant(float("nan"), dace.SDFG("constants")) is None


def test_constant_evaluates_known_values() -> None:
    sdfg = dace.SDFG("constants")

    assert constant(sympy.sympify("2 + 2"), sdfg) == 4


def test_fission_splits_a_map_with_two_outputs() -> None:
    sdfg = dace.SDFG("two_out")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    sdfg.add_array("C", [N], dace.float64)
    sdfg.add_array("D", [N], dace.float64)
    state = sdfg.add_state("s")
    entry, exit = state.add_map("m", {"i": f"0:{N}"})
    entry.add_in_connector("IN_A")
    entry.add_out_connector("OUT_A")
    entry.add_in_connector("IN_B")
    entry.add_out_connector("OUT_B")
    exit.add_in_connector("IN_C")
    exit.add_out_connector("OUT_C")
    exit.add_in_connector("IN_D")
    exit.add_out_connector("OUT_D")
    first = state.add_tasklet("t1", {"a"}, {"c"}, "c = a + 1.0")
    second = state.add_tasklet("t2", {"b"}, {"d"}, "d = b + 2.0")
    state.add_edge(state.add_read("A"), None, entry, "IN_A", dace.Memlet(f"A[0:{N}]"))
    state.add_edge(state.add_read("B"), None, entry, "IN_B", dace.Memlet(f"B[0:{N}]"))
    state.add_edge(entry, "OUT_A", first, "a", dace.Memlet("A[i]"))
    state.add_edge(entry, "OUT_B", second, "b", dace.Memlet("B[i]"))
    state.add_edge(first, "c", exit, "IN_C", dace.Memlet("C[i]"))
    state.add_edge(second, "d", exit, "IN_D", dace.Memlet("D[i]"))
    state.add_edge(exit, "OUT_C", state.add_write("C"), None, dace.Memlet(f"C[0:{N}]"))
    state.add_edge(exit, "OUT_D", state.add_write("D"), None, dace.Memlet(f"D[0:{N}]"))

    assert isinstance(plan_map_fission(Row(entry, state)), Rewrite)


def nested_maps() -> tuple[dace.SDFG, SDFGState, nodes.MapEntry]:
    """An outer map with a directly nested inner map: the inner reads `A` and writes `B` through a tasklet."""
    sdfg = dace.SDFG("nested")
    sdfg.add_array("A", [N, N], dace.float64)
    sdfg.add_array("B", [N, N], dace.float64)
    state = sdfg.add_state("s")
    outer, outer_exit = state.add_map("m", {"i": f"0:{N}"})
    outer.add_in_connector("IN_A")
    outer.add_out_connector("OUT_A")
    outer_exit.add_in_connector("IN_B")
    outer_exit.add_out_connector("OUT_B")
    inner, inner_exit = state.add_map("k", {"j": f"0:{N}"})
    inner.add_in_connector("IN_A")
    inner.add_out_connector("OUT_A")
    inner_exit.add_in_connector("IN_B")
    inner_exit.add_out_connector("OUT_B")
    task = state.add_tasklet("t", {"a"}, {"b"}, "b = a + 1.0")
    inner_write = state.add_write("B")
    state.add_edge(state.add_read("A"), None, outer, "IN_A", dace.Memlet(f"A[0:{N}, 0:{N}]"))
    state.add_edge(outer, "OUT_A", inner, "IN_A", dace.Memlet(f"A[i, 0:{N}]"))
    state.add_edge(inner, "OUT_A", task, "a", dace.Memlet("A[i, j]"))
    state.add_edge(task, "b", inner_exit, "IN_B", dace.Memlet("B[i, j]"))
    state.add_edge(inner_exit, "OUT_B", inner_write, None, dace.Memlet(f"B[0:{N}, 0:{N}]"))
    state.add_edge(inner_write, None, outer_exit, "IN_B", dace.Memlet(f"B[0:{N}, 0:{N}]"))
    state.add_edge(outer_exit, "OUT_B", state.add_write("B"), None, dace.Memlet(f"B[0:{N}, 0:{N}]"))
    nest_state_subgraph(sdfg, state, state.scope_subgraph(inner))
    return sdfg, state, outer


# Reproducer (item 10): `flatten_map_body` only dropped a map whose bounds met, ignoring the step: a stepped
# one-iteration map survived inlining.
def test_flatten_drops_a_stepped_one_iteration_map() -> None:
    sdfg, state, outer = nested_maps()
    body = map_body(state, outer)
    assert body is not None
    (inner_state,) = [b for b in body.sdfg.nodes() if isinstance(b, SDFGState)]
    (stepped,) = [n for n in inner_state.nodes() if isinstance(n, nodes.MapEntry)]
    stepped.map.range = dace.subsets.Range([(0, N - 1, N)])
    assert [str(size) for size in stepped.map.range.size()] == ["1"]

    assert flatten_map_body(state, outer) == []

    sdfg.validate()


def test_flatten_keeps_a_map_with_work_to_do() -> None:
    sdfg, state, outer = nested_maps()

    assert [n.map.label for n in flatten_map_body(state, outer)] == ["k"]

    sdfg.validate()


@dace.program
def counted(A: dace.float64[N]) -> None:
    for i in range(N):
        A[i] += 1.0


def tile_loop_setup() -> tuple[dace.SDFG, Row]:
    """A `for` loop over `counted`, used both to pin the tile-size refusal and to tile once for untile tests."""
    sdfg = counted.to_sdfg(simplify=True)
    (loop,) = [b for b in sdfg.nodes() if isinstance(b, LoopRegion)]
    row = Row(loop)
    return sdfg, row


def test_a_loop_tile_size_must_tile() -> None:
    _, row = tile_loop_setup()

    refused = plan_tile_for(row, ())

    assert isinstance(refused, Refused)
    assert refused.refusal is Refusal.ARGUMENT


def tiled_loop() -> tuple[dace.SDFG, Row, Rewrite]:
    """The tile loop of `counted` tiled once, with its `untile-for` plan: the commit path under test."""
    sdfg, _ = tile_loop_setup()
    (loop,) = [b for b in sdfg.nodes() if isinstance(b, LoopRegion)]
    tiled = plan_tile_for(Row(loop), (4,))
    assert isinstance(tiled, Rewrite)
    tiled.commit()
    probed = [
        (row, plan)
        for region in sdfg.all_control_flow_regions(recursive=True)
        if isinstance(region, LoopRegion)
        for row in [Row(region)]
        for plan in [plan_untile_for(row)]
    ]
    (row, plan) = next((row, plan) for row, plan in probed if isinstance(plan, Rewrite))
    return sdfg, row, plan


# Reproducer (item 6): `plan_untile_for` probed on a parentless copy, then the commit raised when the program
# refused; the refusal is now an answer, and the program is untouched.
def test_an_untile_refused_in_place_is_a_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    sdfg, _, plan = tiled_loop()
    before = structure(sdfg)

    def refused_in_place(self: UntileLoops, loop: object, sdfg: dace.SDFG) -> bool:
        return False

    monkeypatch.setattr(UntileLoops, "untile_loop", refused_in_place)
    result = plan.commit()

    assert isinstance(result, Refused)
    assert structure(sdfg) == before


def test_a_region_rewrite_that_did_nothing_never_counts_as_applied() -> None:
    sdfg = one_map()[0]
    refusal = Refused("stale", Refusal.UNKNOWN_LABEL)

    assert region_rewrite("refused", sdfg, lambda: refusal).commit() is refusal
    # a DaCe pass answers None or 0 for a change it did not count
    assert [region_rewrite("done", sdfg, lambda: done).commit() for done in (None, 0, True)] == [None] * 3
    for failed in (False, "a plain reason"):
        with pytest.raises(RuntimeError, match="changed nothing"):
            region_rewrite("failed", sdfg, lambda: failed).commit()
