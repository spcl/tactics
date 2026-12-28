# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Cleanup regressions for tactics/stages/: a timed failure keeps the checked comparison's evidence, a GPU timing
without a comparison downloads nothing, and an empty report says there is nothing to time."""

import signal
from collections.abc import Callable, Mapping
from pathlib import Path

import dace
import numpy as np
import pytest

from tactics.answer_models import Device
from tactics.build.arena import DeviceCall, DeviceResult
from tactics.build.flags import FpMode
from tactics.build.grading import Expected
from tactics.build.isolation import Failure
from tactics.build.toolchain import SymbolValue
from tactics.ir.extract import Boundary
from tactics.stages import kernel as kernel_stage
from tactics.stages.feedback import report
from tactics.stages.kernel import (
    KILLED_REASON,
    KernelForm,
    KernelNumbers,
    KernelSource,
    Probe,
    Workload,
    measure_kernel,
    measure_on_gpu,
)


def make_source(tmp_path: Path) -> KernelSource:
    """A CPU kernel source whose boundary names one array; the tests stub out every build and call."""
    unit = tmp_path / "k.cpp"
    unit.write_text("void k(double *a) { (void)a; }\n")
    boundary = Boundary(
        inputs=["a"],
        outputs=["a"],
        symbols=[],
        nsdfg_node=None,
        state=None,
        standalone_sdfg=dace.SDFG("cleanup_probe"),
    )
    return KernelSource(name="k", unit=unit, abi_order=["a"], boundary=boundary, device=Device.CPU)


def make_probe() -> Probe:
    """A probe checked at smaller sizes than its timed sizes, with an empty oracle the stubbed measures ignore."""
    return Probe(timed=Workload(inputs={}, sizes={}), checked=Workload(inputs={}, sizes={}), oracle={})


def stub_form(
    measure: Callable[
        [Path, KernelSource, dict[str, np.ndarray], Expected | None, Mapping[str, SymbolValue], int],
        KernelNumbers | Failure,
    ],
) -> KernelForm:
    """A kernel form that only measures, with ``measure``."""
    return KernelForm(
        language="c",
        suffix=".c",
        schedule=lambda boundary: boundary.standalone_sdfg,
        build=lambda units, compiler, flags, archive, link, includes: None,
        measure=measure,
        runtime=lambda compiler: [],
    )


# Reproducer: a timeout in the timed phase discarded a successful checked comparison (kernel.py measure_kernel)
def test_timed_failure_keeps_checked_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Expected | None] = []

    def fake_measure(
        shared: Path,
        src: KernelSource,
        inputs: dict[str, np.ndarray],
        expected: Expected | None,
        sizes: Mapping[str, SymbolValue],
        reps: int,
    ) -> KernelNumbers | Failure:
        seen.append(expected)
        if len(seen) == 1:
            return KernelNumbers(md_rel=0.125, within=True, time_us=5.0)
        return Failure(error="timeout after 900s (runaway kernel)")

    monkeypatch.setattr(kernel_stage, "kernel_form", lambda device: stub_form(fake_measure))
    verdict = measure_kernel(tmp_path / "libk.a", make_source(tmp_path), make_probe(), 1, FpMode.STRICT_IEEE)
    assert verdict.error == "timeout after 900s (runaway kernel)"
    assert verdict.md_rel == 0.125
    assert verdict.within
    assert verdict.time_us == float("inf")


# Reproducer: a SIGKILL in the timed phase lost the checked verdict's md_rel/within (kernel.py measure_kernel)
def test_timed_kill_keeps_checked_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Expected | None] = []

    def fake_measure(
        shared: Path,
        src: KernelSource,
        inputs: dict[str, np.ndarray],
        expected: Expected | None,
        sizes: Mapping[str, SymbolValue],
        reps: int,
    ) -> KernelNumbers | Failure:
        seen.append(expected)
        if len(seen) == 1:
            return KernelNumbers(md_rel=0.125, within=True, time_us=5.0)
        return Failure(error="crashed (signal 9)", signal=signal.SIGKILL)

    monkeypatch.setattr(kernel_stage, "kernel_form", lambda device: stub_form(fake_measure))
    verdict = measure_kernel(tmp_path / "libk.a", make_source(tmp_path), make_probe(), 1, FpMode.STRICT_IEEE)
    assert verdict.unchecked == KILLED_REASON
    assert not verdict.error
    assert verdict.md_rel == 0.125
    assert verdict.within


# Reproducer: measure_on_gpu downloaded every output even with nothing to grade (kernel.py measure_on_gpu)
def test_gpu_timing_without_comparison_downloads_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kernel_stage, "raw_signature", lambda text, symbol: "void k(void)")
    captured: list[DeviceCall] = []

    def fake_spawned(
        target: object, payload: DeviceCall, result: object, timeout: float | None = None, gpu: bool = False
    ) -> DeviceResult | Failure:
        captured.append(payload)
        return DeviceResult(time_us=1.0)

    monkeypatch.setattr(kernel_stage, "run_spawned", fake_spawned)
    result = measure_on_gpu(tmp_path / "libk.so", make_source(tmp_path), {"a": np.zeros(4)}, None, {}, 1)
    assert isinstance(result, KernelNumbers)
    assert result.time_us == 1.0
    assert captured[0].output_names == []


def test_gpu_comparison_still_downloads_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kernel_stage, "raw_signature", lambda text, symbol: "void k(void)")
    captured: list[DeviceCall] = []

    def fake_spawned(
        target: object, payload: DeviceCall, result: object, timeout: float | None = None, gpu: bool = False
    ) -> DeviceResult | Failure:
        captured.append(payload)
        np.save(payload.output_files["a"], np.zeros(4), allow_pickle=False)
        return DeviceResult(time_us=1.0)

    monkeypatch.setattr(kernel_stage, "run_spawned", fake_spawned)
    expected = Expected(outputs={"a": np.zeros(4)}, lengths={})
    result = measure_on_gpu(tmp_path / "libk.so", make_source(tmp_path), {"a": np.zeros(4)}, expected, {}, 1)
    assert isinstance(result, KernelNumbers)
    assert captured[0].output_names == ["a"]


# Reproducer: an empty report cried failure instead of saying there is nothing to time (feedback.py no_times_head)
def test_empty_report_names_no_kernels() -> None:
    assert report([]).startswith("no kernels to time")
