# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""The stage 2 fission moves (:mod:`tactics.stages.fusion`): ``for-fission`` and ``doall-fission`` applied until
nothing splits, and the agent's flow of fission then fusion. Value-preservation (bit-exact vs the un-fissioned
reference) is the invariant on every case.
"""

import dace
import numpy as np
import pytest
from dace import SDFG
from dace.frontend.python.parser import DaceProgram
from dace.sdfg.state import LoopRegion
from dace.transformation.helpers import nest_state_subgraph
from helpers import apply_move, fission_to_fixpoint, fusion_moves, random_vectors, run

from tactics.ir.introspect import Row
from tactics.ir.names import normalize_labels
from tactics.stages.fusion import plan_map_fission
from tactics.stages.moves import legal_moves
from tactics.stages.rewrite import Rewrite

N = dace.symbol("N")
f64 = dace.float64


def nloops(sdfg: SDFG) -> int:
    return sum(1 for c in sdfg.all_control_flow_regions(recursive=True) if isinstance(c, LoopRegion))


@dace.program
def two_independent_recurrences(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]) -> None:
    for i in range(1, N):
        b[i] = b[i - 1] + a[i]
        c[i] = c[i - 1] + a[i]


@dace.program
def three_independent_statements(
    a: dace.float64[N], b: dace.float64[N], c: dace.float64[N], d: dace.float64[N]
) -> None:
    for i in range(1, N):
        b[i] = b[i - 1] + a[i]
        c[i] = c[i - 1] * a[i]
        d[i] = d[i - 1] - a[i]


@dace.program
def conditional_body(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]) -> None:
    for i in range(1, N):
        if a[i] > 0.5:
            b[i] = b[i - 1] + a[i]
            c[i] = c[i - 1] + a[i]
        else:
            b[i] = b[i - 1]
            c[i] = c[i - 1]


@dace.program
def guard_reads_recurrence(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]) -> None:
    for i in range(1, N):
        if b[i - 1] > 0.5:
            b[i] = b[i - 1] + a[i]
            c[i] = c[i - 1] + a[i]
        else:
            b[i] = b[i - 1]
            c[i] = c[i - 1]


def test_fission_splits_independent_recurrences_value_preserving() -> None:
    inputs = random_vectors(names=("a", "b", "c"))
    ref = run(two_independent_recurrences.to_sdfg(simplify=True), inputs, 48)
    sdfg = two_independent_recurrences.to_sdfg(simplify=True)
    before = nloops(sdfg)
    applied = fission_to_fixpoint(sdfg)
    got = run(sdfg, inputs, 48)
    assert applied >= 1 and nloops(sdfg) > before  # the loop split into independent statements
    for k in inputs:
        np.testing.assert_array_equal(got[k], ref[k], err_msg=k)


@pytest.mark.parametrize(
    "prog,names,splits",
    [
        (two_independent_recurrences, ("a", "b", "c"), True),
        (three_independent_statements, ("a", "b", "c", "d"), True),
        # each part keeps its own copy of the if/else: the guard reads only ``a``, which neither part writes
        (conditional_body, ("a", "b", "c"), True),
        # the guard reads ``b``, which one part writes: a copy of the loop would test the other part's ``b``
        (guard_reads_recurrence, ("a", "b", "c"), False),
    ],
)
def test_fission_is_value_preserving(prog: DaceProgram, names: tuple[str, ...], splits: bool) -> None:
    inputs = random_vectors(names=names)
    ref = run(prog.to_sdfg(simplify=True), inputs, 48)
    sdfg = prog.to_sdfg(simplify=True)
    assert (fission_to_fixpoint(sdfg) > 0) == splits, f"{prog.name}: split {'nothing' if splits else 'unexpectedly'}"
    got = run(sdfg, inputs, 48)
    for k in inputs:
        np.testing.assert_array_equal(got[k], ref[k], err_msg=f"{prog.name}: fission changed the value")


def test_fission_then_fuse_roundtrip_value_preserving() -> None:
    # the agent's stage 2 flow: split what splits, then fuse back up -- must land on the same
    # value as the original program whatever granularity it settles on.
    inputs = random_vectors(names=("a", "b", "c", "d"))
    ref = run(three_independent_statements.to_sdfg(simplify=True), inputs, 48)
    sdfg = three_independent_statements.to_sdfg(simplify=True)
    assert fission_to_fixpoint(sdfg) > 0
    while moves := fusion_moves(sdfg):
        apply_move(sdfg, moves[0])
    got = run(sdfg, inputs, 48)
    for k in inputs:
        np.testing.assert_array_equal(got[k], ref[k], err_msg=k)


def map_with_nested_body() -> tuple[SDFG, dace.nodes.MapEntry]:
    """A map whose sole body child is a NestedSDFG holding two independent output groups -- MapFission's
    map-with-nested-SDFG pattern, the shape the ``doall-fission`` move takes."""
    sdfg = dace.SDFG("map_with_nested_body")
    sdfg.add_array("a", [N], f64)
    sdfg.add_array("b", [N], f64)
    sdfg.add_array("c", [N], f64)
    state = sdfg.add_state()

    rnode = state.add_read("a")
    me, mx = state.add_map("outer", dict(i="0:N"))
    t1 = state.add_tasklet("one", {"x"}, {"y"}, "y = x + 1.0")
    t2 = state.add_tasklet("two", {"x"}, {"y"}, "y = x * 2.0")
    state.add_memlet_path(rnode, me, t1, memlet=dace.Memlet(data="a", subset="i"), dst_conn="x")
    state.add_memlet_path(t1, mx, state.add_write("b"), memlet=dace.Memlet(data="b", subset="i"), src_conn="y")
    state.add_memlet_path(rnode, me, t2, memlet=dace.Memlet(data="a", subset="i"), dst_conn="x")
    state.add_memlet_path(t2, mx, state.add_write("c"), memlet=dace.Memlet(data="c", subset="i"), src_conn="y")
    sdfg.validate()

    nest_state_subgraph(sdfg, state, state.scope_subgraph(me, include_entry=False, include_exit=False))
    sdfg.validate()
    return sdfg, me


def test_map_fission_is_listed_for_a_nested_sdfg_body_and_applies() -> None:
    # The move must match MapFission's map-with-nested-SDFG pattern (expr_index=1). Matched against the default
    # map-with-subgraph pattern instead, the lone NestedSDFG body reads as a single component and no move is listed.
    sdfg, me = map_with_nested_body()
    normalize_labels(sdfg)
    moves = legal_moves(sdfg, "doall-fission")

    assert moves == [("doall-fission", (me.map.label,))]
    assert apply_move(sdfg, moves[0]) == "MapFission"
    sdfg.validate()


def test_map_fission_preserves_values() -> None:
    inputs = random_vectors(names=("a", "b", "c"))
    sdfg, _ = map_with_nested_body()
    ref = run(map_with_nested_body()[0], inputs, 48)

    assert fission_to_fixpoint(sdfg) >= 1
    got = run(sdfg, inputs, 48)
    for k in inputs:
        np.testing.assert_array_equal(got[k], ref[k], err_msg="map fission changed the value")


def test_map_fission_no_moves_without_independent_groups() -> None:
    # The listing must stay honest in the other direction: a single-statement body has nothing to split.
    @dace.program
    def one_statement_map(a: dace.float64[N], b: dace.float64[N]) -> None:
        for i in dace.map[0:N]:
            b[i] = a[i] + 1.0

    assert legal_moves(one_statement_map.to_sdfg(simplify=True), "doall-fission") == []


def flat_map_two_outputs_one_computation() -> SDFG:
    """A flat map body writing two outputs from one shared temporary, as ICON VT's ``z_w_concorr`` update does:
    ``t = 2 a[i]; b[i] = t; c[i] = c[i] - t``."""
    sdfg = dace.SDFG("flat_two_outputs_one_computation")
    for name in ("a", "b", "c"):
        sdfg.add_array(name, [N], f64)
    sdfg.add_scalar("t", f64, transient=True)
    state = sdfg.add_state()
    me, mx = state.add_map("outer", dict(i="0:N"))
    make = state.add_tasklet("make", {"x"}, {"y"}, "y = 2.0 * x")
    keep = state.add_tasklet("keep", {"x"}, {"y"}, "y = x")
    sub = state.add_tasklet("sub", {"x", "v"}, {"y"}, "y = v - x")
    t = state.add_access("t")
    state.add_memlet_path(state.add_read("a"), me, make, memlet=dace.Memlet("a[i]"), dst_conn="x")
    state.add_edge(make, "y", t, None, dace.Memlet("t[0]"))
    state.add_edge(t, None, keep, "x", dace.Memlet("t[0]"))
    state.add_edge(t, None, sub, "x", dace.Memlet("t[0]"))
    state.add_memlet_path(state.add_read("c"), me, sub, memlet=dace.Memlet("c[i]"), dst_conn="v")
    state.add_memlet_path(keep, mx, state.add_write("b"), memlet=dace.Memlet("b[i]"), src_conn="y")
    state.add_memlet_path(sub, mx, state.add_write("c"), memlet=dace.Memlet("c[i]"), src_conn="y")
    sdfg.validate()
    return sdfg


# Reproducer (never remove): doall-fission was listed on a flat body whose two outputs share one computation, and
# raised "can_be_applied failed" at commit, after grouping the statements had nested the body (ICON VT doall531)
def test_doall_fission_is_not_listed_when_the_outputs_share_one_computation() -> None:
    sdfg = flat_map_two_outputs_one_computation()
    normalize_labels(sdfg)

    assert legal_moves(sdfg, "doall-fission") == []


def test_fission_no_op_on_single_statement() -> None:

    @dace.program
    def one_statement(a: dace.float64[N], b: dace.float64[N]) -> None:
        for i in range(1, N):
            b[i] = b[i - 1] + a[i]

    inputs = random_vectors(names=("a", "b"))
    ref = run(one_statement.to_sdfg(simplify=True), inputs, 48)
    sdfg = one_statement.to_sdfg(simplify=True)
    assert fission_to_fixpoint(sdfg) == 0  # nothing independent to split
    got = run(sdfg, inputs, 48)
    for k in inputs:
        np.testing.assert_array_equal(got[k], ref[k], err_msg=k)


WIDTH = 8


def test_fission_splits_a_map_with_two_outputs() -> None:
    sdfg = dace.SDFG("two_out")
    sdfg.add_array("A", [WIDTH], dace.float64)
    sdfg.add_array("B", [WIDTH], dace.float64)
    sdfg.add_array("C", [WIDTH], dace.float64)
    sdfg.add_array("D", [WIDTH], dace.float64)
    state = sdfg.add_state("s")
    entry, exit = state.add_map("m", {"i": f"0:{WIDTH}"})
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
    state.add_edge(state.add_read("A"), None, entry, "IN_A", dace.Memlet(f"A[0:{WIDTH}]"))
    state.add_edge(state.add_read("B"), None, entry, "IN_B", dace.Memlet(f"B[0:{WIDTH}]"))
    state.add_edge(entry, "OUT_A", first, "a", dace.Memlet("A[i]"))
    state.add_edge(entry, "OUT_B", second, "b", dace.Memlet("B[i]"))
    state.add_edge(first, "c", exit, "IN_C", dace.Memlet("C[i]"))
    state.add_edge(second, "d", exit, "IN_D", dace.Memlet("D[i]"))
    state.add_edge(exit, "OUT_C", state.add_write("C"), None, dace.Memlet(f"C[0:{WIDTH}]"))
    state.add_edge(exit, "OUT_D", state.add_write("D"), None, dace.Memlet(f"D[0:{WIDTH}]"))

    assert isinstance(plan_map_fission(Row(entry, state)), Rewrite)
