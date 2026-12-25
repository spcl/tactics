# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations take sizes (dace.float64[N, 2]), which are not classes.
# pyright: reportGeneralTypeIssues=false
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""Tests for ``push_if_into_maps``: ``if c: map i: B`` becomes ``map i: if c: B`` wherever the conditional sits."""

import copy
from collections.abc import Callable

import dace
import numpy as np
import pytest
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion

from tactics.stages.sinking import push_if_into_maps

N = dace.symbol("N")
K = dace.symbol("K")
SIZE = 8


@dace.program
def map_under_symbol_guard(a: dace.float64[N], b: dace.float64[N]) -> None:
    if K > 0:
        for i in dace.map[0:N]:
            b[i] = a[i] * 2.0 + 1.0


@dace.program
def map_under_data_guard(flag: dace.int32[1], a: dace.float64[N], b: dace.float64[N]) -> None:
    if flag[0] > 0:
        for i in dace.map[0:N]:
            b[i] = a[i] * 2.0 + 1.0


@dace.program
def map_under_guard_in_loop(a: dace.float64[N], b: dace.float64[N]) -> None:
    for t in range(4):
        if K > t:
            for i in dace.map[0:N]:
                b[i] = b[i] + a[i]


@dace.program
def map_under_guard_with_else(a: dace.float64[N], b: dace.float64[N]) -> None:
    if K > 0:
        for i in dace.map[0:N]:
            b[i] = a[i] * 2.0
    else:
        for i in dace.map[0:N]:
            b[i] = a[i] * 3.0


def map_writes_what_its_guard_reads() -> dace.SDFG:
    """``if a[0] > 0: map i: a[i] = 2 * a[i]``, the condition reading the array itself (the frontend would copy
    ``a[0]`` into a scalar first, which the map does not write)."""
    sdfg = dace.SDFG("map_writes_what_its_guard_reads")
    sdfg.add_symbol("N", N.dtype)
    sdfg.add_array("a", [N], dace.float64)
    cond = ConditionalBlock("guard")
    sdfg.add_node(cond, is_start_block=True)
    body = ControlFlowRegion("guard_body", sdfg=sdfg)
    cond.add_branch(CodeBlock("a[0] > 0.0"), body)
    state = body.add_state("double", is_start_block=True)
    state.add_mapped_tasklet(
        "double",
        {"i": "0:N"},
        {"inp": dace.Memlet("a[i]")},
        "out = inp * 2.0",
        {"out": dace.Memlet("a[i]")},
        external_edges=True,
    )
    return sdfg


def conditionals(sdfg: dace.SDFG) -> list[ConditionalBlock]:
    return [node for node, parent in sdfg.all_nodes_recursive() if isinstance(node, ConditionalBlock)]


def guard_inside_map(sdfg: dace.SDFG) -> bool:
    """Whether every conditional of ``sdfg`` sits in the body of a map."""
    return all(cond.sdfg.parent_nsdfg_node is not None for cond in conditionals(sdfg))


def run(sdfg: dace.SDFG, **arguments: np.ndarray | int) -> dict[str, np.ndarray]:
    arrays = {name: value.copy() for name, value in arguments.items() if isinstance(value, np.ndarray)}
    symbols = {name: value for name, value in arguments.items() if not isinstance(value, np.ndarray)}
    sdfg(**arrays, **symbols)
    return arrays


def push_the_one_conditional(sdfg: dace.SDFG) -> bool:
    (cond,) = conditionals(sdfg)
    return push_if_into_maps(cond)


@pytest.mark.parametrize("k", [0, 3])
def test_a_symbol_guard_over_a_top_level_map_moves_into_its_body(k: int) -> None:
    reference = map_under_symbol_guard.to_sdfg(simplify=True)
    sut = copy.deepcopy(reference)
    a, b = np.random.rand(SIZE), np.full(SIZE, -1.0)

    pushed = push_the_one_conditional(sut)

    assert pushed
    sut.validate()
    assert [type(block) for block in sut.nodes()] == [dace.SDFGState]
    assert len(conditionals(sut)) == 1 and guard_inside_map(sut)
    expected, actual = run(reference, a=a, b=b, N=SIZE, K=k), run(sut, a=a, b=b, N=SIZE, K=k)
    np.testing.assert_array_equal(actual["b"], expected["b"])


@pytest.mark.parametrize("flag", [0, 1])
def test_a_guard_that_reads_data_takes_the_data_into_the_map(flag: int) -> None:
    reference = map_under_data_guard.to_sdfg(simplify=True)
    sut = copy.deepcopy(reference)
    a, b = np.random.rand(SIZE), np.full(SIZE, -1.0)
    flags = np.array([flag], dtype=np.int32)

    pushed = push_the_one_conditional(sut)

    assert pushed
    sut.validate()
    assert guard_inside_map(sut)
    expected = run(reference, flag=flags, a=a, b=b, N=SIZE)
    actual = run(sut, flag=flags, a=a, b=b, N=SIZE)
    np.testing.assert_array_equal(actual["b"], expected["b"])


def test_a_guard_in_a_loop_body_that_reads_the_loop_variable_moves_into_the_map() -> None:
    reference = map_under_guard_in_loop.to_sdfg(simplify=True)
    sut = copy.deepcopy(reference)
    a, b = np.random.rand(SIZE), np.zeros(SIZE)

    pushed = push_the_one_conditional(sut)

    assert pushed
    sut.validate()
    (loop,) = [b for b in sut.all_control_flow_blocks() if isinstance(b, LoopRegion)]
    assert not any(isinstance(block, ConditionalBlock) for block in loop.nodes())
    assert guard_inside_map(sut)
    expected, actual = run(reference, a=a, b=b, N=SIZE, K=2), run(sut, a=a, b=b, N=SIZE, K=2)
    np.testing.assert_allclose(actual["b"], expected["b"], rtol=1e-15)


@pytest.mark.parametrize(
    "build", [map_writes_what_its_guard_reads, lambda: map_under_guard_with_else.to_sdfg(simplify=True)]
)
def test_a_guard_whose_value_the_map_changes_or_that_has_an_else_stays_outside(build: Callable[[], dace.SDFG]) -> None:
    sut = build()
    before = sut.to_json()

    pushed = push_the_one_conditional(sut)

    assert not pushed
    assert sut.to_json() == before


@pytest.mark.parametrize("flag", [0, 1])
def test_a_map_whose_body_also_reads_the_guard_data_computes_the_same(flag: int) -> None:
    reference = map_under_data_guard.to_sdfg(simplify=True)
    (cond,) = conditionals(reference)
    (state,) = [s for s in cond.branches[0][1].nodes() if not s.is_empty()]
    (entry,) = [n for n in state.nodes() if isinstance(n, nodes.MapEntry)]
    tasklet = next(n for n in state.all_nodes_between(entry, state.exit_node(entry)) if isinstance(n, nodes.Tasklet))
    tasklet.add_in_connector("f")
    state.add_memlet_path(state.add_read("flag"), entry, tasklet, memlet=dace.Memlet("flag[0]"), dst_conn="f")
    sut = copy.deepcopy(reference)
    a, b = np.random.rand(SIZE), np.full(SIZE, -1.0)
    flags = np.array([flag], dtype=np.int32)

    pushed = push_the_one_conditional(sut)

    assert pushed
    sut.validate()
    expected = run(reference, flag=flags, a=a, b=b, N=SIZE)
    actual = run(sut, flag=flags, a=a, b=b, N=SIZE)
    np.testing.assert_array_equal(actual["b"], expected["b"])


def computed_guard() -> dace.SDFG:
    """``doall i: x = marked[i - 1]; if not x: x = marked[i]; if x: doall j: b[i, j] = 2 * a[i, j]``: how the ``or``
    reaches icon_velocity_tendencies."""
    sdfg = dace.SDFG("computed_guard")
    sdfg.add_symbol("N", N.dtype)
    body = dace.SDFG("body")
    for name in ("N", "i"):
        body.add_symbol(name, dace.int64)
    for name in ("first", "second", "near"):
        body.add_symbol(name, dace.bool_)
    for graph in (sdfg, body):
        graph.add_array("marked", [N], dace.bool_)
        graph.add_array("a", [N, N], dace.float64)
        graph.add_array("b", [N, N], dace.float64)
    start, loaded = body.add_state("start", is_start_block=True), body.add_state("loaded")
    otherwise, guard = ConditionalBlock("otherwise"), ConditionalBlock("guard")
    body.add_nodes_from([otherwise, guard])
    body.add_edge(start, loaded, dace.InterstateEdge(assignments={"first": "marked[i - 1]"}))
    body.add_edge(loaded, otherwise, dace.InterstateEdge(assignments={"near": "first"}))
    body.add_edge(otherwise, guard, dace.InterstateEdge())
    branch = ControlFlowRegion("load_second", sdfg=body)
    otherwise.add_branch(CodeBlock("not first"), branch)
    states = [branch.add_state(f"load_{k}", is_start_block=k == 0) for k in range(3)]
    branch.add_edge(states[0], states[1], dace.InterstateEdge(assignments={"second": "marked[i]"}))
    branch.add_edge(states[1], states[2], dace.InterstateEdge(assignments={"near": "second"}))
    work = ControlFlowRegion("work", sdfg=body)
    guard.add_branch(CodeBlock("near"), work)
    work.add_state("double", is_start_block=True).add_mapped_tasklet(
        "double",
        {"j": "0:N"},
        {"x": dace.Memlet("a[i, j]")},
        "y = x * 2.0",
        {"y": dace.Memlet("b[i, j]")},
        external_edges=True,
    )
    state = sdfg.add_state()
    entry, exit_node = state.add_map("rows", {"i": "1:N"})
    nest = state.add_nested_sdfg(body, {"marked", "a"}, {"b"}, {"N": "N", "i": "i"})
    for name in ("marked", "a"):
        whole = dace.Memlet.from_array(name, sdfg.arrays[name])
        state.add_memlet_path(state.add_read(name), entry, nest, dst_conn=name, memlet=whole)
    state.add_memlet_path(
        nest, exit_node, state.add_write("b"), src_conn="b", memlet=dace.Memlet.from_array("b", sdfg.arrays["b"])
    )
    sdfg.validate()
    return sdfg


# Reproducer (never remove): the guard moved in as a symbol the level's body still computed, so the nest never became
# one doall and the kernel ran one GPU thread per level (icon_velocity_tendencies, 50 ms of preset L).
def test_a_guard_the_body_computes_first_moves_with_its_computation() -> None:
    sut = computed_guard()
    guard = next(cond for cond in conditionals(sut) if cond.label == "guard")
    rng = np.random.default_rng(0)
    marked, a = rng.random(SIZE) > 0.6, rng.random((SIZE, SIZE))

    assert push_if_into_maps(guard)

    sut.validate()
    (body,) = [n for state in sut.states() for n in state.nodes() if isinstance(n, nodes.NestedSDFG)]
    assert [type(block) for block in body.sdfg.nodes()] == [dace.SDFGState]
    near = np.concatenate([[False], marked[:-1] | marked[1:]])
    actual = run(sut, marked=marked, a=a, b=np.zeros((SIZE, SIZE)), N=SIZE)
    np.testing.assert_array_equal(actual["b"], np.where(near[:, None], 2.0 * a, 0.0))
