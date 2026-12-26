# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""An expanded kernel row of the tree: the work and depth it carries, and how long it stays open."""

import dace
from dace.sdfg import nodes

from tactics.session import Session

N = dace.symbol("N")


@dace.program
def vector_add(A: dace.float64[N], B: dace.float64[N], C: dace.float64[N]) -> None:
    for i in dace.map[0:N]:
        C[i] = A[i] + B[i]


def kernel_state(session: Session) -> str:
    return next(
        label for label, (obj, state) in session.row_index().items() if isinstance(obj, nodes.MapEntry) and state
    )


def kernel_rows(tree: str) -> list[str]:
    """The rows of ``tree`` naming what a kernel reads: a state row carries its reads too, so it is left out."""
    return [line for line in tree.splitlines() if "reads=" in line and not line.lstrip("|`- ").startswith("state")]


def test_an_expanded_kernel_row_carries_its_work_and_depth() -> None:
    session = Session(vector_add.to_sdfg(simplify=True))
    state = session.row_index()[kernel_state(session)][1]
    assert state is not None

    assert session.expand([state.label]) == f"ok: expanded {state.label}"

    (kernel,) = kernel_rows(session.describe(costs=True))
    assert kernel.endswith("  work=N depth=1"), kernel


def test_an_expansion_stays_open_while_its_row_lives_and_passes_to_the_row_that_replaces_it() -> None:
    """The view persists (owner 11-22): a change that retires an expanded row leaves the row made in its place open,
    and the retired label leaves the view with it."""
    session = Session(vector_add.to_sdfg(simplify=True))
    state = session.row_index()[kernel_state(session)][1]
    assert state is not None
    retired = state.label
    session.expand([retired])

    session.bump()
    kept = kernel_rows(session.describe())
    session.bump([retired])

    assert kept, "a change that left the state alone closed it"
    assert retired not in session.expanded, "a retired label stayed in the view"
    assert kernel_rows(session.describe()), "the state made in place of the expanded one closed"
