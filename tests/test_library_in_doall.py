# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""A library call inside a doall is offered no device library: each iteration of a parallel doall cannot launch its own
cuBLAS. The same call outside any doall is."""

import dace
import pytest
from dace.sdfg import nodes

from tactics.answer_models import Device
from tactics.stages import expand
from tactics.stages import expand as expand_module
from tactics.stages.canonicalize import Targets
from tactics.stages.expand import device_implementations, implementation_target, implementations, in_doall

N = dace.symbol("N", dtype=dace.int64)
M = dace.symbol("M", dtype=dace.int64)


@dace.program
def rows_times_matrix(A: dace.float64[N, M], B: dace.float64[M, M], C: dace.float64[N, M]) -> None:
    for i in dace.map[0:N]:
        C[i] = A[i] @ B


@dace.program
def matrix_times_matrix(A: dace.float64[N, M], B: dace.float64[M, M], C: dace.float64[N, M]) -> None:
    C[:] = A @ B


def library_call(program: dace.frontend.python.parser.DaceProgram) -> tuple[nodes.LibraryNode, dace.SDFGState]:
    """The program's matrix product, specialized (``MatMul`` to ``Gemm`` or ``Gemv``) as canonicalization does."""
    sdfg = program.to_sdfg(simplify=True)
    (generic, state) = next((n, s) for n, s in sdfg.all_nodes_recursive() if isinstance(n, nodes.LibraryNode))
    generic.expand(state)
    (found,) = [(n, s) for n, s in sdfg.all_nodes_recursive() if isinstance(n, nodes.LibraryNode)]
    return found


@pytest.fixture
def every_library_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    """This host has no GPU library; the offer is a decision about the call's place, not about the host."""
    monkeypatch.setattr(expand, "installed", lambda expansion: True)


def test_a_call_inside_a_doall_is_offered_no_device_library(every_library_installed: None) -> None:
    node, state = library_call(rows_times_matrix)

    inside = in_doall(node, state)

    assert inside, "the call sits in the doall's body"
    assert not any(implementation_target(i) is Device.GPU for i in implementations(node, gpu=True, inside_doall=inside))


def test_a_call_outside_any_doall_is_offered_the_device_library(every_library_installed: None) -> None:
    node, state = library_call(matrix_times_matrix)

    inside = in_doall(node, state)

    assert not inside
    assert any(implementation_target(i) is Device.GPU for i in implementations(node, gpu=True, inside_doall=inside))


@dace.program
def two_mm(
    a: dace.float64[N, N], b: dace.float64[N, N], c: dace.float64[N, N], d: dace.float64[N, N], e: dace.float64[N, N]
) -> None:
    c[:] = a @ b
    e[:] = c @ d


# Reproducer: set_default_implementations zipped the original and twin node order (stages review, expand.py); it now
# asks DaCe's choose_fast_implementation per call, so each call must get the choice made for that call.
def test_set_default_implementations_gives_each_call_the_choice_made_for_it(monkeypatch: pytest.MonkeyPatch) -> None:
    sdfg = two_mm.to_sdfg(simplify=True)
    libs = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.LibraryNode)]
    assert len(libs) == 2, "two calls, so a choice landing on the other call shows"
    assert all(n.implementation is None and n.auto_select_implementation for n in libs)
    libs[0].label, libs[1].label = "mm_first", "mm_second"
    monkeypatch.setattr(expand_module, "choose_fast_implementation", lambda node, state, device: f"impl_{node.label}")

    expand_module.set_default_implementations(sdfg, Targets(gpu=True))

    assert [node.implementation for node in libs] == ["impl_mm_first", "impl_mm_second"]


# Reproducer: device and host implementations were told apart by two hand-rolled rules (stages review, expand.py).
def test_implementation_target_is_the_single_rule_for_devices_and_hosts() -> None:
    assert implementation_target("OpenBLAS") is Device.CPU
    assert implementation_target("pure") is None
    assert implementation_target("MPI") is None
    assert all(implementation_target(name) is Device.GPU for name in device_implementations("Gemm"))
