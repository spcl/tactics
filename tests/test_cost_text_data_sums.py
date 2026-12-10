# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests of ``cost_text`` holding sums over the program's data (spcl/tactics#127): the shapes a real cost
can take -- a size named like the summation variable, nested or repeated data sums, a data sum times zero, one inside a
Product over sizes, a symbol named like a placeholder -- must keep their formula instead of expanding one term per
element, which on lavamd at XL OOM-killed the session.

Each names a shape the tests of the fix itself do not carry."""

import dace
import sympy

from tactics.ir import introspect


def facts() -> dace.symbolic.Facts:
    """The facts of an empty SDFG, as the fix's own tests build them."""
    return dace.SDFG("costs").facts()


def report(work: object, sizes: dict[str, int]) -> str:
    """``work`` costed at ``sizes``, the whole adversarial entry point."""
    return introspect.cost_text(work, facts(), sizes)


# Reproducer: a size named like the summation variable had to bind the variable, not the data (spcl/tactics#127)
def test_a_size_named_like_the_summation_variable_substitutes_the_bounds_not_the_variable() -> None:
    """A session whose sizes carry ``i`` -- the same name the data sum's variable uses -- must put the value into the
    bounds and keep the summed symbol, not expand the sum or substitute the variable."""
    i = dace.symbolic.symbol("i")
    n_boxes = dace.symbolic.symbol("n_boxes")
    work = sympy.Sum(sympy.Indexed("A", i), (i, 0, n_boxes - 1))

    text = report(work, {"i": 5, "n_boxes": 1000})

    assert text == "Sum(A[i], (i, 0, 999))", text


# Reproducer: the same data sum twice had to stay one held formula, not two expansions (spcl/tactics#127)
def test_the_same_data_sum_twice_stays_one_held_formula() -> None:
    """A cost that adds the same data sum to itself must keep the formula with a numeric factor, not write the sum
    out twice -- the held placeholder is substituted back once for both occurrences."""
    i, n = dace.symbolic.symbol("i"), dace.symbolic.symbol("N")
    term = sympy.Sum(sympy.Indexed("A", i), (i, 0, n - 1))

    text = report(term + term, {"N": 100})

    assert text == "2.0*Sum(A[i], (i, 0, 99))", text


# Reproducer: a data sum times zero is no data sum at all (spcl/tactics#127)
def test_a_data_sum_times_zero_evaluates_to_zero() -> None:
    """A data sum multiplied by zero carries no data anymore: the cost must evaluate to zero, not keep a formula."""
    i, n = dace.symbolic.symbol("i"), dace.symbolic.symbol("N")

    text = report(0 * sympy.Sum(sympy.Indexed("A", i), (i, 0, n - 1)), {"N": 100})

    assert text == "0", text


# Reproducer: nested data sums had to keep both, the inner never expanded (spcl/tactics#127)
def test_nested_data_sums_keep_their_nesting() -> None:
    """A data sum inside a data sum must keep both formulas nested, as ``xreplace`` takes the outer one whole: the
    inner one never appears in the result to be expanded."""
    i, k, n = dace.symbolic.symbol("i"), dace.symbolic.symbol("k"), dace.symbolic.symbol("N")
    inner = sympy.Sum(sympy.Indexed("A", i) + sympy.Indexed("B", k), (k, 0, n - 1))
    work = sympy.Sum(inner, (i, 0, n - 1))

    text = report(work, {"N": 100})

    assert text == "Sum(A[i] + B[k], (k, 0, 99), (i, 0, 99))", text


# Reproducer: a data sum inside a Product over sizes squares, not expands (spcl/tactics#127)
def test_a_data_sum_inside_a_product_over_sizes_squares() -> None:
    """A Product whose bound reads sizes only, whose function is a data sum, must print the data sum to its power,
    not write one term per element per factor."""
    i, k, n = dace.symbolic.symbol("i"), dace.symbolic.symbol("k"), dace.symbolic.symbol("N")
    work = sympy.Product(sympy.Sum(sympy.Indexed("A", i), (i, 0, n - 1)), (k, 1, 2))

    text = report(work, {"N": 100})

    assert text == "Sum(A[i], (i, 0, 99))**2", text


# Reproducer: a symbol named like a placeholder had to stay distinct from it (spcl/tactics#127)
def test_a_symbol_named_like_a_placeholder_stays_in_the_formula() -> None:
    """A symbol the program really owns, spelled like the placeholder a data sum is held under, must survive beside
    the held sums: the two never merge into one name."""
    i, k, n = dace.symbolic.symbol("i"), dace.symbolic.symbol("k"), dace.symbolic.symbol("N")
    existing = dace.symbolic.symbol("data_sum_1")
    first = sympy.Sum(sympy.Indexed("A", i), (i, 0, n - 1))
    second = sympy.Sum(sympy.Indexed("B", k), (k, 0, n - 1))
    work = first + second + existing

    text = report(work, {"N": 100})

    assert text == "data_sum_1 + Sum(A[i], (i, 0, 99)) + Sum(B[k], (k, 0, 99))", text


# Reproducer: data-dependent bounds keep the sum a formula (spcl/tactics#127)
def test_data_dependent_bounds_keep_the_sum_a_formula() -> None:
    """Bounds that read the program's data themselves are not sizes: no value is put in, and the sum keeps its
    formula instead of being evaluated against data it does not have."""
    i = dace.symbolic.symbol("i")
    work = sympy.Sum(sympy.Indexed("A", i), (i, 0, sympy.Indexed("A", 0) - 1))

    text = report(work, {"N": 100})

    assert text == "Sum(A[i], (i, 0, A[0] - 1))", text


# Reproducer: a size named like the summation variable of a second sum, beside a plain one (spcl/tactics#127)
def test_a_size_named_like_the_second_summation_variable_adds_its_value_beside_the_sum() -> None:
    """A size that shares its name with a data sum's variable must land in the plain terms beside the held sum, as
    the held one never sees the substitution -- the sum keeps its variable."""
    k, p, n_boxes = dace.symbolic.symbol("k"), dace.symbolic.symbol("p"), dace.symbolic.symbol("n_boxes")
    work = 2 * p + sympy.Sum(sympy.Indexed("A", k), (k, 0, n_boxes - 1))

    text = report(work, {"k": 5, "p": 100, "n_boxes": 1000})

    assert text == "Sum(A[k], (k, 0, 999)) + 200.0", text
