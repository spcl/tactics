# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""interchange-for-doall builds a nest inside a map; its outer memlets must name what one iteration touches, not the
whole array (#24): fusions and DaCe's schedule inference read them."""

import dace
import numpy as np
from dace.sdfg import nodes
from dace.sdfg.state import SDFGState
from dace.transformation.helpers import nest_state_subgraph
from helpers import canonicalize_unfused

from tactics.records import MoveStatus
from tactics.session import Session
from tactics.stages.canonicalize import Targets
from tactics.stages.interchange import flatten_map_body
from tactics.stages.rewrite import map_body

N = dace.symbol("N")
#: Rows and columns of the test arrays.
SIZE = 16


@dace.program
def row_recurrence(p0: dace.float64[N], p: dace.float64[N, N]) -> None:
    for i in range(N):
        p[i, 0] = p0[i]
    for j in range(1, N):
        for i in range(N):
            p[i, j] = 0.5 * p[i, j - 1] + 1.0


def nest_memlets(sdfg: dace.SDFG) -> list[tuple[str, str]]:
    """``(parameter of the enclosing map, subset of p)`` on every edge into or out of a nest that sits in a map."""
    found = []
    for state in sdfg.states():
        for node in state.nodes():
            entry = state.entry_node(node) if isinstance(node, dace.nodes.NestedSDFG) else None
            if entry is not None:
                edges = [*state.in_edges(node), *state.out_edges(node)]
                found += [(entry.map.params[0], str(e.data.subset)) for e in edges if e.data.data == "p"]
    return found


def assert_per_iteration(memlets: list[tuple[str, str]]) -> None:
    assert memlets
    assert all(subset.startswith(f"{param}, ") for param, subset in memlets), memlets


def test_the_nest_an_interchange_builds_gets_per_iteration_memlets() -> None:
    s = Session(row_recurrence.to_sdfg(simplify=True), targets=Targets(gpu=False), sizes={"N": SIZE})
    canonicalize_unfused(s)
    (move,) = s.list_moves("interchange-for-doall")
    assert s.apply_move(move.kind, move.labels).status is MoveStatus.APPLIED
    assert_per_iteration(nest_memlets(s.sdfg))
    s.finish_moves()
    assert_per_iteration(nest_memlets(s.sdfg))

    rng = np.random.default_rng(0)
    p0 = rng.random(SIZE)
    p = np.zeros((SIZE, SIZE))
    s.sdfg(p0=p0, p=p, N=SIZE)
    expected = np.zeros((SIZE, SIZE))
    expected[:, 0] = p0
    for j in range(1, SIZE):
        expected[:, j] = 0.5 * expected[:, j - 1] + 1.0
    assert np.allclose(p, expected)


WIDTH = 8


def nested_maps() -> tuple[dace.SDFG, SDFGState, nodes.MapEntry]:
    """An outer map with a directly nested inner map: the inner reads `A` and writes `B` through a tasklet."""
    sdfg = dace.SDFG("nested")
    sdfg.add_array("A", [WIDTH, WIDTH], dace.float64)
    sdfg.add_array("B", [WIDTH, WIDTH], dace.float64)
    state = sdfg.add_state("s")
    outer, outer_exit = state.add_map("m", {"i": f"0:{WIDTH}"})
    outer.add_in_connector("IN_A")
    outer.add_out_connector("OUT_A")
    outer_exit.add_in_connector("IN_B")
    outer_exit.add_out_connector("OUT_B")
    inner, inner_exit = state.add_map("k", {"j": f"0:{WIDTH}"})
    inner.add_in_connector("IN_A")
    inner.add_out_connector("OUT_A")
    inner_exit.add_in_connector("IN_B")
    inner_exit.add_out_connector("OUT_B")
    task = state.add_tasklet("t", {"a"}, {"b"}, "b = a + 1.0")
    inner_write = state.add_write("B")
    state.add_edge(state.add_read("A"), None, outer, "IN_A", dace.Memlet(f"A[0:{WIDTH}, 0:{WIDTH}]"))
    state.add_edge(outer, "OUT_A", inner, "IN_A", dace.Memlet(f"A[i, 0:{WIDTH}]"))
    state.add_edge(inner, "OUT_A", task, "a", dace.Memlet("A[i, j]"))
    state.add_edge(task, "b", inner_exit, "IN_B", dace.Memlet("B[i, j]"))
    state.add_edge(inner_exit, "OUT_B", inner_write, None, dace.Memlet(f"B[0:{WIDTH}, 0:{WIDTH}]"))
    state.add_edge(inner_write, None, outer_exit, "IN_B", dace.Memlet(f"B[0:{WIDTH}, 0:{WIDTH}]"))
    state.add_edge(outer_exit, "OUT_B", state.add_write("B"), None, dace.Memlet(f"B[0:{WIDTH}, 0:{WIDTH}]"))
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
    stepped.map.range = dace.subsets.Range([(0, WIDTH - 1, WIDTH)])
    assert [str(size) for size in stepped.map.range.size()] == ["1"]

    assert flatten_map_body(state, outer) == []

    sdfg.validate()


def test_flatten_keeps_a_map_with_work_to_do() -> None:
    sdfg, state, outer = nested_maps()

    assert [n.map.label for n in flatten_map_body(state, outer)] == ["k"]

    sdfg.validate()
