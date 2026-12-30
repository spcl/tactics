# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Grade kernels against their oracles and whole programs against benchmark references.

HPCAgent-Bench grades. :mod:`tactics.ir.accumulation` gives the accumulation lengths. The bench imports are local so
that ``import tactics`` does not load it."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import numpy as np

from tactics.build.isolation import Result

if TYPE_CHECKING:
    from hpcagent_bench.precision import Precision
    from hpcagent_bench.spec import BenchSpec


BENCH_INSTALL = "Checking and timing kernels needs HPCAgent-Bench: pip install 'dace-tactics[bench]'"


def require_bench() -> None:
    """Stop before the first use of the bench when it is not installed.

    :raises ImportError: The ``bench`` extra is missing."""
    try:
        import hpcagent_bench  # noqa: F401
    except ModuleNotFoundError as missing:
        raise ImportError(BENCH_INSTALL) from missing


@dataclass(frozen=True, slots=True)
class Expected:
    """What a kernel's outputs must reproduce: the oracle's outputs, and the accumulation length of each."""

    outputs: dict[str, np.ndarray]
    lengths: Mapping[str, int] = field(default_factory=dict)


class Grade(Result):
    """One kernel's outputs against :class:`Expected`. ``error`` is the maximum relative error and ``detail`` names the
    failures. ``ungradeable`` means the bench refuses the band, so only the program check applies."""

    ok: bool
    error: float
    detail: str = ""
    ungradeable: str = ""


def output_precision(array: np.ndarray) -> Precision:
    """The bench ``Precision`` of an output, from its float format. Integer and bool outputs take fp64 and compare
    exactly.

    :raises ValueError: The bench has no such float format."""
    from hpcagent_bench.precision import Precision, precision_from_datatype

    kind = array.dtype
    if not np.issubdtype(kind, np.inexact):
        return Precision.FP64
    return precision_from_datatype(np.finfo(kind).dtype.name)


def grade_kernel(expected: Expected, outputs: Mapping[str, np.ndarray]) -> Grade:
    """Grade every output by the bench rule. A missing output fails, and so does an empty comparison.

    :param expected: The oracle's outputs and their accumulation lengths. Without a length the bench uses the size.
    :param outputs: The kernel's outputs, by name."""
    from hpcagent_bench import config
    from hpcagent_bench.frameworks.utilities import compare_arrays
    from hpcagent_bench.precision import UngradeableTolerance, accumulation_eps, tolerance_band
    from hpcagent_bench.strict_small import StrictSmall

    checks = config.current().grading.fp_checks
    gate = StrictSmall.of(checks.enabled, checks.sign_margin, checks.l2_factor)
    relative_atol = "relative_atol" in checks.enabled
    worst, failures, ungradeable = 0.0, [], []
    for name, want in expected.outputs.items():
        if name not in outputs:
            failures.append(f"{name}: missing output")
            worst = math.inf
            continue
        precision = output_precision(want)
        band = tolerance_band(precision)
        try:
            verdict = compare_arrays(
                want,
                outputs[name],
                rtol=band.rtol,
                atol=band.atol,
                accum_length=expected.lengths.get(name),
                eps_precision=accumulation_eps(precision),
                strict_small=gate,
                relative_atol=relative_atol,
            )
        except UngradeableTolerance as err:
            ungradeable.append(f"{name}: {err}")
            continue
        worst = max(worst, float(verdict.error))
        if not verdict.ok:
            failures.append(f"{name}: {verdict.detail}")
    if not any(np.size(want) for want in expected.outputs.values()):
        return Grade(ok=False, error=math.inf, detail="no output element to compare")
    if ungradeable and not failures:
        return Grade(ok=False, error=math.inf, ungradeable="; ".join(ungradeable))
    return Grade(ok=not failures, error=worst, detail="; ".join(failures))


@dataclass(frozen=True, slots=True)
class ProgramRule:
    """How the bench grades a kernel's whole program (``grade_outputs``): its spec, the accumulation length ``l`` and
    ``eps_acc`` of the floor ``eps_acc * sqrt(l) * ||expected||_inf``, and the bench's name of each program output."""

    spec: BenchSpec
    #: Bench output name -> ``l`` (``harness.grading.contracted_extents``).
    lengths: Mapping[str, int]
    eps_acc: float
    #: Program output name -> the bench's, where the generator renamed it (``frac`` -> ``__frac``).
    bench_names: Mapping[str, str] = field(default_factory=dict)


def grade_program(
    rule: ProgramRule,
    expected: Mapping[str, np.ndarray],
    actual: Mapping[str, np.ndarray],
    rtol: float,
    atol: float,
) -> tuple[list[str], str]:
    """The program outputs that the bench fails, with their errors. It grades each output alone.

    :param rule: The kernel's grading rule (:func:`tactics.bench_data.bench_data` builds it).
    :param expected: The reference outputs, by program name.
    :param actual: The program's outputs in their logical shape, by program name.
    :param rtol: The kernel's relative tolerance (``frameworks.test.kernel_tolerances``).
    :param atol: Its absolute tolerance."""
    from hpcagent_bench.harness.grading import grade_outputs

    wrong, details = [], []
    for name, want in expected.items():
        bench = rule.bench_names.get(name, name)
        alone = rule.spec.model_copy(update={"output_args": (bench,)})
        got = {bench: actual[name]} if name in actual else {}
        ok, unused_error, detail = grade_outputs(
            alone, {bench: want}, got, rtol, atol, lengths=rule.lengths, eps_acc=rule.eps_acc
        )
        if not ok:
            wrong.append(name)
            details.append(detail if detail.startswith(f"{bench}:") else f"{bench}: {detail}")
    return wrong, "; ".join(details)
