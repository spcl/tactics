# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A measuring child that dies any way but SIGKILL is the kernel's own failure (spcl/tactics#126): the verdict keeps
the error and asks for a fix, and is never explained away as unchecked."""

from pathlib import Path
from types import SimpleNamespace
from typing import cast

import pytest

from tactics.answer_models import Device
from tactics.build.flags import FpMode
from tactics.build.isolation import Failure
from tactics.stages import kernel as kernel_stage
from tactics.stages.kernel import KernelNumbers, KernelSource, Probe, Workload, measure_kernel

#: Failures a measuring child meets that are not kills: a Python error, a timeout, another signal, a crash.
NON_KILL_FAILURES: tuple[str, ...] = (
    "ZeroDivisionError: division by zero",
    "timeout after 900s (runaway kernel)",
    "crashed (signal 15)",
    "crashed (signal 11)",
)


class FailingForm:
    """A kernel form whose measurement fails with ``error``."""

    __slots__ = ("error",)

    def __init__(self, error: str) -> None:
        self.error = error

    def measure(self, *args: object) -> KernelNumbers | Failure:
        return Failure(error=self.error)


# Reproducer: a timeout, another signal or a Python error in the measurement still asks for a fix (spcl/tactics#126)
@pytest.mark.parametrize("error", NON_KILL_FAILURES)
def test_a_non_kill_failure_in_the_measurement_still_asks_for_a_fix(
    monkeypatch: pytest.MonkeyPatch, error: str
) -> None:
    probe = Probe(Workload({}, {}), Workload({}, {}), {})
    src = cast(KernelSource, SimpleNamespace(device=Device.CPU))
    monkeypatch.setattr(kernel_stage, "kernel_form", lambda device: FailingForm(error))

    verdict = measure_kernel(Path("k.a"), src, probe, 1, FpMode.STRICT_IEEE)

    assert verdict.error == error and not verdict.unchecked
