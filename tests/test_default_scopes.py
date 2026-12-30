# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations take sizes (dace.float64[N, 2]), which are not classes.
# pyright: reportGeneralTypeIssues=false
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""Session.default_scopes: which regions of the program become kernels by default, and that the program computes
the same afterwards."""

import dace
import networkx as nx
import numpy as np
from dace.libraries.standard.nodes.external_call import ExternalCall, external_calls
from dace.sdfg.state import ConditionalBlock, LoopRegion
from helpers import assert_same_values, blocks_of, session_and_reference

from tactics.ir.extract import extract_map_nest
from tactics.stages.canonicalize import Targets
from tactics.stages.scopes import replace_nsdfg_with_external

N = dace.symbol("N", dtype=dace.int64)
SIZE = 8


@dace.program
def time_steps(A: dace.float64[N], B: dace.float64[N]) -> None:
    for t in range(3):
        for i in dace.map[1 : N - 1]:
            B[i] = (A[i - 1] + A[i] + A[i + 1]) / 3.0
        for i in dace.map[1 : N - 1]:
            A[i] = B[i] + 1.0


@dace.program
def running_sum(x: dace.float64[N], out: dace.float64[N]) -> None:
    for i in range(1, N):
        out[i] = out[i - 1] + x[i]


@dace.program
def halve_and_count(A: dace.float64[N], s: dace.float64[1]) -> None:
    for t in range(3):
        for i in dace.map[0:N]:
            A[i] = A[i] * 0.5
        s[0] = s[0] + A[0]


@dace.program
def two_loops_of_maps(A: dace.float64[N, N]) -> None:
    for t in range(2):
        for k in range(2):
            for i in dace.map[0:N]:
                A[k, i] = A[k, i] + 1.0


@dace.program
def three_loops_of_maps(A: dace.float64[N, N]) -> None:
    for t in range(2):
        for k in range(2):
            for j in range(2):
                for i in dace.map[0:N]:
                    A[k, i] = A[k, i] + j


@dace.program
def branches(A: dace.float64[N], flag: dace.int64) -> None:
    if flag > 0:
        for i in dace.map[0:N]:
            A[i] = A[i] + 1.0
    else:
        for i in dace.map[0:N]:
            A[i] = A[i] - 1.0


@dace.program
def nested_branches(A: dace.float64[N], flag: dace.int64, inner: dace.int64) -> None:
    if flag > 0:
        for i in dace.map[0:N]:
            A[i] = A[i] + 1.0
        if inner > 0:
            for i in dace.map[0:N]:
                A[i] = A[i] * 2.0
        for i in dace.map[0:N]:
            A[i] = A[i] - 3.0


@dace.program
def long_body(A: dace.float64[N, 4], C: dace.float64[N, 4]) -> None:
    for i in dace.map[0:N]:
        for k in range(4):
            A[i, k] = A[i, k] + 1.0
        for k in range(4):
            C[i, k] = A[i, k] * 2.0


def test_a_loop_of_parallel_maps_keeps_the_loop_and_makes_each_map_a_parallel_kernel() -> None:
    session, reference = session_and_reference(time_steps)

    kernels = session.default_scopes()

    assert len(kernels) == 2 and all(k.parallel for k in kernels)
    assert blocks_of(session.sdfg, LoopRegion) == 1, "the time loop stays in the program"
    rng = np.random.default_rng(0)
    assert_same_values(reference, session.sdfg, {"A": rng.random(SIZE), "B": np.zeros(SIZE)}, rtol=1e-14, N=SIZE)


def test_a_loop_holding_no_parallel_map_is_one_sequential_kernel() -> None:
    session, reference = session_and_reference(running_sum)

    (kernel,) = session.default_scopes()

    assert not kernel.parallel, "placement keeps a sequential kernel on the CPU"
    assert blocks_of(session.sdfg, LoopRegion) == 0, "the loop left the program"
    assert_same_values(
        reference, session.sdfg, {"x": np.arange(SIZE, dtype=np.float64), "out": np.zeros(SIZE)}, rtol=1e-14, N=SIZE
    )


def test_a_loop_mixing_a_map_with_sequential_work_makes_the_map_a_kernel_and_keeps_the_rest_in_the_program() -> None:
    session, reference = session_and_reference(halve_and_count)

    (kernel,) = session.default_scopes()

    assert kernel.parallel, "the map itself is the kernel"
    assert blocks_of(session.sdfg, LoopRegion) == 1, "the loop and its sequential statement stay in the program"
    assert_same_values(
        reference, session.sdfg, {"A": np.linspace(1.0, 2.0, SIZE), "s": np.zeros(1)}, rtol=1e-14, N=SIZE
    )


def test_a_map_inside_two_loops_is_the_kernel_and_both_loops_stay() -> None:
    session, reference = session_and_reference(two_loops_of_maps)

    (kernel,) = session.default_scopes()

    assert kernel.parallel, "the map itself is the kernel"
    assert blocks_of(session.sdfg, LoopRegion) == 2, "both loops stay in the program"
    assert_same_values(
        reference, session.sdfg, {"A": np.random.default_rng(1).random((SIZE, SIZE))}, rtol=1e-14, N=SIZE
    )


def test_a_map_inside_three_loops_is_the_kernel_and_every_loop_stays() -> None:
    session, reference = session_and_reference(three_loops_of_maps)

    (kernel,) = session.default_scopes()

    assert kernel.parallel, "the map itself is the kernel, however deep"
    assert blocks_of(session.sdfg, LoopRegion) == 3, "every loop stays in the program"
    assert_same_values(
        reference, session.sdfg, {"A": np.random.default_rng(2).random((SIZE, SIZE))}, rtol=1e-14, N=SIZE
    )


def test_each_branch_of_a_conditional_is_opened_like_a_loop_body() -> None:
    session, reference = session_and_reference(branches)

    kernels = session.default_scopes()

    assert len(kernels) == 2 and all(k.parallel for k in kernels)
    assert blocks_of(session.sdfg, ConditionalBlock) == 1, "the conditional stays in the program"
    for flag in (1, 0):
        assert_same_values(
            reference, session.sdfg, {"A": np.arange(SIZE, dtype=np.float64)}, rtol=1e-14, N=SIZE, flag=flag
        )


# Reproducer (never remove): config propagation wraps ICON VT in one conditional whose branch nests another, so the
# whole program became one sequential kernel on the CPU and nothing ran on the GPU (M6, GH200, 0.3.0)
def test_a_branch_holding_a_nested_conditional_is_scoped_inside_and_its_maps_stay_parallel_kernels() -> None:
    session, reference = session_and_reference(nested_branches)

    kernels = session.default_scopes()

    assert len(kernels) == 3 and all(k.parallel for k in kernels)
    assert blocks_of(session.sdfg, ConditionalBlock) == 2, "both conditionals stay in the program"
    for flag, inner in ((1, 1), (1, 0), (0, 1)):
        assert_same_values(
            reference,
            session.sdfg,
            {"A": np.arange(SIZE, dtype=np.float64)},
            rtol=1e-14,
            N=SIZE,
            flag=flag,
            inner=inner,
        )


def test_a_map_above_the_statement_limit_is_split_into_kernels_at_a_body_block() -> None:
    session, reference = session_and_reference(long_body, targets=Targets(max_statements=1))

    kernels = session.default_scopes()

    assert len(kernels) == 2 and all(k.parallel for k in kernels)
    calls = [n for n, _ in session.sdfg.all_nodes_recursive() if isinstance(n, ExternalCall)]
    assert len(calls) == 2
    rng = np.random.default_rng(3)
    assert_same_values(
        reference, session.sdfg, {"A": rng.random((SIZE, 4)), "C": np.zeros((SIZE, 4))}, rtol=1e-14, N=SIZE
    )


def test_a_map_within_the_statement_limit_stays_one_kernel() -> None:
    session, _ = session_and_reference(long_body)

    kernels = session.default_scopes()

    assert len(kernels) == 1


def test_a_second_default_scopes_makes_no_kernel_around_a_built_kernel() -> None:
    """A kernel bound to its library expands to a CPP tasklet, which no enclosing kernel can render."""
    session, _ = session_and_reference(time_steps)
    first = session.default_scopes()
    for kernel in external_calls(session.sdfg):
        kernel.lib_path, kernel.symbol, kernel.implementation = "/nowhere/lib.a", kernel.name, "ExternCall"

    assert session.default_scopes() == []
    assert [ext.name for ext in external_calls(session.sdfg)] == [k.name for k in first]
    assert blocks_of(session.sdfg, LoopRegion) == 1


def test_default_scopes_keeps_a_chosen_kernel_inside_a_loop_and_scopes_the_rest() -> None:
    session, _ = session_and_reference(time_steps)
    first = next(label for label, row in session.row_index().items() if isinstance(row[0], dace.nodes.MapEntry))
    chosen = session.set_scope([first]).reason

    others = session.default_scopes()

    assert len(others) == 1 and others[0].name != chosen
    assert sorted(ext.name for ext in external_calls(session.sdfg)) == sorted([chosen, others[0].name])
    assert blocks_of(session.sdfg, LoopRegion) == 1


def fill_then_ordered_write() -> dace.SDFG:
    """A map that fills ``A`` with no input, ordered by an empty edge before a tasklet writing ``b``, as the zero
    fill of a matrix product's output is ordered before the product in ``conv2d_gn_scale_maxpool_clamp``."""
    sdfg = dace.SDFG("fill_then_ordered_write")
    sdfg.add_array("A", [N], dace.float64)
    sdfg.add_array("b", [1], dace.float64)
    state = sdfg.add_state()
    entry, exit_node = state.add_map("fill", dict(i="0:N"))
    zero = state.add_tasklet("zero", {}, {"y"}, "y = 0.0")
    state.add_edge(entry, None, zero, None, dace.Memlet())
    state.add_memlet_path(zero, exit_node, state.add_write("A"), memlet=dace.Memlet("A[i]"), src_conn="y")
    after = state.add_tasklet("after", {}, {"y"}, "y = 1.0")
    state.add_edge(exit_node, None, after, None, dace.Memlet())
    state.add_edge(after, "y", state.add_write("b"), None, dace.Memlet("b[0]"))
    sdfg.validate()
    return sdfg


# Reproducer (never remove): replacing the extracted nest by its kernel removed the nest with its edges, and with
# them the order token the kernel shared, so the zero fill of conv2d_gn_scale_maxpool_clamp's product output ran
# unordered with the product (wrong out)
def test_a_kernel_keeps_the_order_its_map_had_before_a_later_node() -> None:
    sdfg = fill_then_ordered_write()
    state = sdfg.start_state
    (entry,) = [n for n in state.nodes() if isinstance(n, dace.nodes.MapEntry)]
    (after,) = [n for n in state.nodes() if isinstance(n, dace.nodes.Tasklet) and n.label == "after"]

    ext = replace_nsdfg_with_external(extract_map_nest(sdfg, entry, name="fill"), "fill")

    assert nx.has_path(state.nx, ext, after)
