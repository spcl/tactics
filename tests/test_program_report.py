# Copyright 2021 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A whole-program time taken with no reference says so in its report, so it cannot be read as a pass (#85)."""

import ctypes
import functools
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from tactics.answer_models import Device
from tactics.build.flags import FpMode
from tactics.stages import performance
from tactics.stages.feedback import Evidence
from tactics.stages.kernel import KernelVerdict
from tactics.stages.performance import (
    NO_REFERENCE,
    BuiltProgram,
    ProgramCall,
    ProgramTime,
    Reference,
    kernel_reports,
    run_program,
    timed_report,
)

REFERENCE = Reference({"out": np.zeros(1)}, 1e-8, 1e-8)


def test_a_program_that_ran_with_no_reference_is_marked_unchecked() -> None:
    report = timed_report(ProgramTime(time_us=12.5, mismatched=None), None)
    assert report.correct is None and report.unchecked == NO_REFERENCE and report.time_us == 12.5


def test_a_program_that_matched_its_reference_is_correct_and_not_marked() -> None:
    report = timed_report(ProgramTime(time_us=12.5, mismatched=[]), REFERENCE)
    assert report.correct is True and report.unchecked == ""


def test_a_program_that_differs_from_its_reference_names_the_outputs() -> None:
    report = timed_report(ProgramTime(time_us=12.5, mismatched=["out"]), REFERENCE)
    assert report.correct is False and report.mismatched == ["out"] and report.unchecked == ""


class DoublingProgram:
    """Stands in for a built program that doubles ``A`` in place; records what every call starts from."""

    seen: list[np.ndarray] = []

    def __init__(self, *args: Any) -> None:
        pass

    def init(self, sizes: object) -> None:
        pass

    def program(self, buffers: dict[str, np.ndarray], sizes: object) -> None:
        DoublingProgram.seen.append(buffers["A"].copy())
        buffers["A"] *= 2

    def bind(self, buffers: dict[str, np.ndarray], sizes: object) -> Callable[[], None]:
        return functools.partial(self.program, buffers, sizes)

    def close(self) -> None:
        pass


def test_every_timed_call_of_the_program_starts_from_the_inputs_the_checked_call_saw(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(performance, "BuiltSDFG", DoublingProgram)
    monkeypatch.setattr(ctypes, "CDLL", lambda path: None)
    monkeypatch.setattr(performance, "signature", lambda source, name: "")
    monkeypatch.setattr(performance, "parse_params", lambda sig: [])
    DoublingProgram.seen = []
    inputs = np.arange(4, dtype=np.float64)

    timed = run_program(ProgramCall(BuiltProgram("x.so", "", "p", {"A": inputs.copy()}, {}), 3, None))

    assert timed.time_us > 0 and len(DoublingProgram.seen) == 4
    for start in DoublingProgram.seen:
        np.testing.assert_array_equal(start, inputs)


# Reproducer: error verdicts reported correct=False against the docstring (stages review, performance.py).
def test_an_error_verdict_is_not_reported_as_an_incorrect_kernel() -> None:
    verdict = KernelVerdict(FpMode.STRICT_IEEE, float("inf"), False, float("inf"), "boom")
    (reported,) = kernel_reports([Evidence("extcall_0", verdict, "")], {"extcall_0": Device.CPU})

    assert reported.correct is None and reported.time_us is None
