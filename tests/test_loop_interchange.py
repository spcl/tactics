# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations take sizes (dace.float64[N]), which are not classes.
# pyright: reportGeneralTypeIssues=false
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""``interchange-for-for``: which nests of two sequential loops it swaps, that they keep their results, and which it
refuses."""

import copy
from pathlib import Path

import dace
import numpy as np
import pytest
from dace.frontend.python.parser import DaceProgram
from dace.sdfg.state import LoopRegion
from helpers import assert_same_values

from tactics.records import MoveStatus, Refusal
from tactics.session import Session

N = dace.symbol("N", dtype=dace.int64)
SIZE = 9
KIND = "interchange-for-for"


@dace.program
def carried_by_the_outer(a: dace.float64[N, N]) -> None:
    for i in range(1, N):
        for j in range(N):
            a[i, j] = 0.5 * a[i - 1, j] + a[i, j]


@dace.program
def gauss_seidel(a: dace.float64[N, N]) -> None:
    for i in range(1, N):
        for j in range(1, N):
            a[i, j] = 0.5 * a[i - 1, j] + 0.25 * a[i, j - 1] + a[i, j]


@dace.program
def upper_triangle(a: dace.float64[N, N], b: dace.float64[N, N]) -> None:
    for i in range(1, N):
        for j in range(i, N):
            a[i, j] = 0.5 * a[i - 1, j] + b[j, i]


@dace.program
def two_statements(a: dace.float64[N, N], b: dace.float64[N, N]) -> None:
    for i in range(1, N):
        for j in range(N):
            b[i, j] = 0.5 * a[i - 1, j]
            a[i, j] = b[i, j] + a[i, j]


@dace.program
def anti_diagonal(a: dace.float64[N, N]) -> None:
    for i in range(1, N):
        for j in range(N - 1):
            a[i, j] = 0.5 * a[i - 1, j + 1] + a[i, j]


@dace.program
def indirect(a: dace.float64[N, N], at: dace.int64[N]) -> None:
    for i in range(1, N):
        for j in range(N):
            a[at[i], at[j]] = 0.5 * a[at[i - 1], j]


@dace.program
def lower_triangle(a: dace.float64[N, N]) -> None:
    for i in range(1, N):
        for j in range(i):
            a[i, j] = 0.5 * a[i - 1, j] + a[i, j]


@dace.program
def work_beside_the_inner_loop(a: dace.float64[N, N], b: dace.float64[N]) -> None:
    for i in range(1, N):
        b[i] = 0.5 * b[i - 1]
        for j in range(N):
            a[i, j] = 0.5 * a[i - 1, j] + b[i]


def nest(program: DaceProgram, tmp_path: Path) -> tuple[Session, tuple[str, str], tuple[str, str]]:
    """A session on ``program``, the labels of its two loops, outer first, and their iterators."""
    session = Session(program.to_sdfg(simplify=True), work_dir=str(tmp_path))
    outer = next(block for block in session.sdfg.nodes() if isinstance(block, LoopRegion))
    inner = next(block for block in outer.nodes() if isinstance(block, LoopRegion))
    return session, (outer.label, inner.label), (outer.loop_variable, inner.loop_variable)


def iterators(session: Session) -> tuple[str, str]:
    outer = next(block for block in session.sdfg.nodes() if isinstance(block, LoopRegion))
    inner = next(block for block in outer.nodes() if isinstance(block, LoopRegion))
    return outer.loop_variable, inner.loop_variable


@pytest.mark.parametrize(
    "program",
    [carried_by_the_outer, gauss_seidel, two_statements, upper_triangle],
    ids=lambda program: program.name,
)
def test_a_legal_nest_swaps_its_loops_and_keeps_its_results(program: DaceProgram, tmp_path: Path) -> None:
    sut, labels, (outer, inner) = nest(program, tmp_path)
    before = copy.deepcopy(sut.sdfg)
    before.name = f"{before.name}_before"
    rng = np.random.default_rng(3)
    arrays = {name: rng.random((SIZE, SIZE)) for name in ("a", "b") if name in before.arglist()}

    assert [move.labels for move in sut.list_moves(KIND)] == [labels]
    result = sut.apply_move(KIND, labels)

    assert result.status is MoveStatus.APPLIED, result
    assert iterators(sut) == (inner, outer)
    sut.sdfg.validate()
    assert_same_values(before, sut.sdfg, arrays, N=SIZE)


@pytest.mark.parametrize(
    ("program", "reason"),
    [
        (anti_diagonal, "would make too late"),
        (indirect, "would make too late"),
        (lower_triangle, "no interchanged form"),
    ],
    ids=["a value from a later inner iteration", "indices read from data", "an end that depends on the outer loop"],
)
def test_a_nest_that_must_keep_its_order_or_has_no_other_is_refused_unchanged(
    program: DaceProgram, reason: str, tmp_path: Path
) -> None:
    sut, labels, order = nest(program, tmp_path)

    assert sut.list_moves(KIND) == []
    result = sut.apply_move(KIND, labels)

    assert (result.status, result.refusal) == (MoveStatus.ILLEGAL, Refusal.DEPENDENCE), result
    assert reason in result.reason and iterators(sut) == order


def test_a_loop_with_work_beside_the_inner_loop_is_refused(tmp_path: Path) -> None:
    sut, labels, _ = nest(work_beside_the_inner_loop, tmp_path)

    result = sut.apply_move(KIND, labels)

    assert (result.status, result.refusal) == (MoveStatus.ILLEGAL, Refusal.WRONG_ROW_KIND), result
