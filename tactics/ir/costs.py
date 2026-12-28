# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Work and depth of the tree rows, from DaCe's analysis, and their text. Each runs under a time budget."""

from __future__ import annotations

import contextlib
import signal
import threading
from collections.abc import Iterator, Mapping
from typing import cast

import dace
import sympy
from dace.sdfg.graph import NodeNotFoundError
from dace.sdfg.performance_evaluation import work_depth
from sympy.core.function import AppliedUndef

from tactics.ir.loops import at_full_count

#: Work and depth per block and node, keyed as DaCe's work-depth analysis keys them (``helpers.get_uuid``).
WorkDepth = dict[str, tuple[sympy.Expr, sympy.Expr]]
#: Wall-clock seconds DaCe's work-depth pass may take before the tree prints without costs.
WORK_DEPTH_BUDGET_S = 60
#: What the work-depth pass raises on a program it cannot cost, such as SymPy recursion on large nests or an unbounded
#: inner loop.
WORK_DEPTH_FAILURES = (
    RecursionError,
    ValueError,
    TypeError,
    ArithmeticError,
    NodeNotFoundError,
    KeyError,
    AttributeError,
    StopIteration,
)
#: Longest exception message kept as the reason costs were skipped.
SKIP_REASON_CHARS = 160


class WorkDepthTimeout(Exception):
    """The work-depth pass outlasted :data:`WORK_DEPTH_BUDGET_S`."""

    __slots__ = ()


@contextlib.contextmanager
def time_budget(seconds: int) -> Iterator[None]:
    """Raise :class:`WorkDepthTimeout` in the body after ``seconds``. Signals reach only the main thread, so other
    threads run without a limit."""
    if threading.current_thread() is not threading.main_thread():
        yield
        return

    def expire(signum: int, frame: object) -> None:
        raise WorkDepthTimeout

    previous = signal.signal(signal.SIGALRM, expire)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous)


#: What sympy raises on an expression it cannot simplify or evaluate. The cost then prints as it is.
SYMPY_FAILURES = (TypeError, ValueError, AttributeError, NotImplementedError, RecursionError, ZeroDivisionError)

#: Significant digits of a cost evaluated at the session's sizes.
COST_DIGITS = 3


#: Cost terms that read program data: an array element or a member. A sum over them has one term per element.
DATA_TERMS: tuple[type, ...] = (sympy.Indexed, dace.symbolic.Subscript, dace.symbolic.Attr, AppliedUndef)

#: Wall-clock seconds evaluating one cost at the sizes may take before it prints as its formula.
COST_BUDGET_S = 5


def data_sums(cost: sympy.Basic) -> list[sympy.Basic]:
    """The sums and products of ``cost`` that read program data, outermost first. ``xreplace`` then takes an outer
    one whole."""
    return [
        term
        for term in sympy.preorder_traversal(cost)
        if isinstance(term, (sympy.Sum, sympy.Product)) and term.function.atoms(*DATA_TERMS)
    ]


def cost_text(expr: object, facts: dace.symbolic.Facts, sizes: Mapping[str, object]) -> str:
    """Simplify ``expr`` under ``facts`` and evaluate it at ``sizes``. Unknown symbols and data sums
    (:func:`data_sums`) stay symbolic, because expanding them explodes."""
    cost = sympy.sympify(expr)
    with contextlib.suppress(*SYMPY_FAILURES, WorkDepthTimeout), time_budget(COST_BUDGET_S):
        cost = dace.symbolic.simplify(cost, facts)
    values = {sym: sizes[sym.name] for sym in cost.free_symbols if isinstance(sym, sympy.Symbol) and sym.name in sizes}
    if not values:
        return str(cost)
    held = {term: sympy.Dummy(f"data_sum_{index}") for index, term in enumerate(data_sums(cost))}
    try:
        with time_budget(COST_BUDGET_S):
            value = sympy.N(cost.xreplace(held).subs(values).doit(), COST_DIGITS)
            if held:
                return str(value.xreplace({placeholder: term.subs(values) for term, placeholder in held.items()}))
    except (*SYMPY_FAILURES, WorkDepthTimeout):
        return str(cost)
    if value.is_number and value.is_finite and abs(float(value)) < 10**COST_DIGITS and float(value).is_integer():
        return str(int(value))  # a small whole count prints as one, never as 11.0 beside 2
    return str(value)


def guarded_work_depth(sdfg: dace.SDFG) -> tuple[WorkDepth, str | None]:
    """:func:`program_work_depth`, or no costs and the reason when the pass fails or times out. The tree still
    prints."""
    try:
        with time_budget(WORK_DEPTH_BUDGET_S):
            return program_work_depth(sdfg), None
    except WorkDepthTimeout:
        return {}, f"work-depth analysis took over {WORK_DEPTH_BUDGET_S} s"
    except WORK_DEPTH_FAILURES as err:
        return {}, f"work-depth analysis failed: {type(err).__name__}: {str(err)[:SKIP_REASON_CHARS]}"


def program_work_depth(sdfg: dace.SDFG) -> WorkDepth:
    """Work and depth of every loop, state, map and nested SDFG of ``sdfg``, from one pass over a copy."""
    found: WorkDepth = {}
    # analyze_sdfg annotates its map as str -> Expr, but stores (work, depth) pairs
    work_depth.analyze_sdfg(
        at_full_count(sdfg), cast(dict[str, sympy.Expr], found), work_depth.get_tasklet_work_depth, [], False
    )
    return found
