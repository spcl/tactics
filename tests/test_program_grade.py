# Copyright 2021 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The whole program graded by HPCAgent-Bench's own ``grade_outputs`` (``Reference.rule``): a result the judge passes
is not marked wrong by Tactics, a wrong one still fails, and the verdict is the bench's on a real kernel."""

import pickle

import numpy as np
from helpers import corpus_kernel
from hpcagent_bench.harness.grading import grade_outputs
from hpcagent_bench.harness.scoring import grade_eps

from tactics.build.grading import ProgramRule
from tactics.server import Setup, bench_data
from tactics.stages.performance import Reference

#: lulesh XL's accumulation length of ``dxx`` (``contracted_extents``, Daint job 5504603).
LULESH_XL_LENGTH = 1_030_301

#: The largest strain rate of lulesh XL, and the error its default left on a few cancelled elements (job 5504603).
LARGEST = 1.3e5
ROUNDING = 5e-10

#: A cancelled strain rate: two values near ``LARGEST`` that nearly cancel.
CANCELLED = 0.1

#: The fp64 band ``kernel_tolerances`` gives lulesh.
RTOL, ATOL = 1e-9, 1e-11

#: Elements of the synthetic output, and how many of them cancel.
ELEMENTS = 10_000
CANCELLED_COUNT = 4

#: A relative error far outside the band: a wrong result, not rounding.
WRONG = 1e-6


def lulesh_rule() -> ProgramRule:
    return ProgramRule(corpus_kernel("lulesh").spec, {"dxx": LULESH_XL_LENGTH}, grade_eps("float64"))


def strain_rates() -> tuple[np.ndarray, np.ndarray]:
    """A ``dxx`` as lulesh's default leaves it: rounding everywhere, ``ROUNDING`` on a few cancelled elements."""
    rng = np.random.default_rng(0)
    want = rng.uniform(-LARGEST, LARGEST, ELEMENTS)
    want[:CANCELLED_COUNT] = CANCELLED
    got = want * (1 + rng.uniform(-1, 1, ELEMENTS) * np.finfo(np.float64).eps)
    got[:CANCELLED_COUNT] += ROUNDING
    return want, got


# Reproducer: lulesh's dxx/dyy/dzz graded WRONG by Tactics' allclose, right by the bench (T49-08, Daint job 5504603)
def test_rounding_on_cancelled_elements_passes_as_the_bench_passes_it() -> None:
    want, got = strain_rates()
    assert not np.allclose(got, want, rtol=RTOL, atol=ATOL), "the old check failed it"

    reference = Reference({"dxx": want}, RTOL, ATOL, rule=lulesh_rule())

    assert reference.graded({"dxx": got}) == ([], "")
    assert Reference({"dxx": want}, RTOL, ATOL).mismatched({"dxx": got}) == ["dxx"], "without a rule: allclose"


def test_a_wrong_output_still_fails_and_says_by_how_much() -> None:
    want, got = strain_rates()
    got[ELEMENTS // 2] *= 1 + WRONG

    wrong, detail = Reference({"dxx": want}, RTOL, ATOL, rule=lulesh_rule()).graded({"dxx": got})

    assert wrong == ["dxx"]
    assert detail.startswith("dxx: ") and len(detail) > len("dxx: "), detail


def test_a_renamed_output_is_graded_under_the_bench_name() -> None:
    want, got = strain_rates()
    rule = ProgramRule(lulesh_rule().spec, {"dxx": LULESH_XL_LENGTH}, grade_eps("float64"), {"__dxx": "dxx"})
    got[0] *= 1 + WRONG

    wrong, detail = Reference({"__dxx": want}, RTOL, ATOL, rule=rule).graded({"__dxx": got})

    assert wrong == ["__dxx"] and detail.startswith("dxx: "), detail


def test_an_integer_output_compares_exactly() -> None:
    """amg_setup's hierarchy counts: an off-by-one count fails whatever the band (W49-04)."""
    spec = corpus_kernel("amg_setup").spec
    rule = ProgramRule(spec, {"level_n": 1}, grade_eps("float64"))
    want = np.array([884736, 49324, 2222, 39] + [0] * 12, dtype=np.int64)
    off = want.copy()
    off[2] += 6

    reference = Reference({"level_n": want}, RTOL, ATOL, rule=rule)

    assert reference.mismatched({"level_n": want.copy()}) == []
    assert reference.mismatched({"level_n": off}) == ["level_n"]


def test_a_reference_with_a_rule_pickles_into_a_spawned_child() -> None:
    """The GPU path sends ``ProgramCall`` (and its reference) to a spawned child."""
    want, got = strain_rates()
    copied = pickle.loads(pickle.dumps(Reference({"dxx": want}, RTOL, ATOL, rule=lulesh_rule())))
    assert copied.rule is not None and copied.graded({"dxx": got}) == ([], "")


def test_the_verdict_is_the_bench_verdict_on_a_real_kernel() -> None:
    """jacobi_2d at S through bench_data: the reference itself passes, a perturbed output fails, as one call of the
    bench's grade_outputs over every output says."""
    _, reference = bench_data(Setup("jacobi_2d", "S", "float64", False))
    assert reference is not None and reference.rule is not None
    rule = reference.rule
    name = next(iter(reference.outputs))
    perturbed = {key: np.array(value, copy=True) for key, value in reference.outputs.items()}
    flat = perturbed[name].reshape(-1)
    flat[np.argmax(np.abs(flat))] *= 1 + WRONG  # the largest element: a boundary zero would not change

    for actual, expected_wrong in ((reference.outputs, []), (perturbed, [name])):
        bench_ok = grade_outputs(
            rule.spec,
            {rule.bench_names.get(k, k): v for k, v in reference.outputs.items()},
            {rule.bench_names.get(k, k): v for k, v in actual.items()},
            reference.rtol,
            reference.atol,
            lengths=rule.lengths,
            eps_acc=rule.eps_acc,
        )[0]
        assert reference.mismatched(dict(actual)) == expected_wrong
        assert bench_ok is (not expected_wrong)
