# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The performance defaults: a plain ``get_performance`` only checks correctness at the small check sizes, and
timing is asked for explicitly (``fast`` at half the run's preset, ``full`` at it, as ``score`` grades)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import dace
import numpy as np
import pytest
from pydantic import ValidationError

from tactics import server
from tactics.corpus.bench import CorpusKernel
from tactics.server import FAST_REPS, FEEDBACK_CODEGEN, Setup, timed_call
from tactics.session import (
    TIMING_CHECK,
    TIMING_DEFAULT,
    TIMING_FAST,
    TIMING_FULL,
    TIMING_MODES,
    CheckData,
    Session,
    Timing,
)
from tactics.stages.performance import OffloadReport, Performance, ProgramReport, Reference
from tactics.wire import TOOLS, GetPerformance

N = dace.symbol("N", dtype=dace.int64)


@dace.program
def doubled(a: dace.float64[N], b: dace.float64[N]) -> None:
    for i in dace.map[0:N]:
        b[i] = 2.0 * a[i] + 1.0


def test_timing_defaults_to_check_and_spells_all_three_modes() -> None:
    assert TIMING_DEFAULT == TIMING_CHECK == "check"
    assert TIMING_MODES == ("check", "fast", "full")
    assert TIMING_FAST == "fast" and TIMING_FULL == "full"
    assert TOOLS["get_performance"].args is GetPerformance
    assert GetPerformance().timing == "check"


def fake_kernel(parameters: dict[str, dict[str, object]]) -> CorpusKernel:
    """A corpus kernel with a manifest holding ``parameters`` and no constants or knobs."""
    return cast(
        "CorpusKernel",
        SimpleNamespace(spec=SimpleNamespace(init=None, parameters=parameters, config_names=[])),
    )


def half_sizes(parameters: dict[str, dict[str, object]]) -> dict[str, int]:
    return server.half_preset_sizes(fake_kernel(parameters), "L")


# Reproducer: the fast timing had no size scaling of its own (tactics/server.py half_preset_sizes, spcl/tactics#131).
def test_half_preset_sizes_halves_per_dim_down_to_one() -> None:
    assert half_sizes({"L": {"N": 100, "M": 3}}) == {"N": 50, "M": 1}
    assert half_sizes({"L": {"N": 1}}) == {"N": 1}
    assert half_sizes({"L": {"N": "auto", "M": 8}}) == {"M": 4}, "a non-numeric size does not halve"
    assert half_sizes({"L": {}}) == {}, "with no integer size halving is ill-defined"


def untimed_report() -> Performance:
    """A correct report with nothing behind it: the stub's stands for a measured program."""
    return Performance(
        structured=ProgramReport(time_us=10.0, correct=True),
        offloading=OffloadReport(devices={}, transfers=None, transfer_bytes=None),
        kernels=[],
        hints="",
    )


def recording_stub(calls: dict[str, Any]) -> Session:
    """A session recording its measurements; the reports it returns are correct and timed."""

    def performance(*args: Any, **kwargs: Any) -> Any:
        calls["performance"] = (args, kwargs)
        return untimed_report()

    def keep_fastest(report: ProgramReport, timing: Timing = TIMING_FULL) -> None:
        calls["keep_fastest"] = (report, timing)
        return None

    def correctness(*args: Any, **kwargs: Any) -> Any:
        calls["correctness"] = (args, kwargs)
        return untimed_report()

    return cast(
        "Session",
        SimpleNamespace(performance=performance, keep_fastest=keep_fastest, correctness=correctness),
    )


# Reproducer: an unknown timing silently timed the full program (tactics/server.py timed_performance, spcl/tactics#131).
def test_an_unknown_timing_is_refused_not_timed() -> None:
    with pytest.raises(ValidationError):
        GetPerformance.model_validate({"timing": "sideways"})

    calls: dict[str, Any] = {}
    with pytest.raises(ValueError, match="timing takes"):
        timed_call(recording_stub(calls), "get_performance", {"timing": "sideways"}, None)
    assert "keep_fastest" not in calls and "performance" not in calls


# Reproducer: the default get_performance timed the full program instead of checking S (spcl/tactics#131).
def test_a_default_call_checks_the_small_sizes_without_time_or_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, Any] = {}
    inputs = {"a": np.zeros(4)}
    check = CheckData(inputs, None, {"N": 4})
    monkeypatch.setattr(server, "check_data", lambda setup, session: check)

    reply = timed_call(recording_stub(calls), "get_performance", {}, None, setup=Setup("k", "S", "float64", False))

    assert calls["correctness"] == ((inputs, None, {"N": 4}), {})
    assert "keep_fastest" not in calls, "a check carries no time and keeps nothing"
    assert reply.result is None
    assert reply.performance is not None and reply.performance.structured.correct is True


# Reproducer: fast timing measured at the session's sizes (tactics/server.py timed_performance, spcl/tactics#131).
def test_a_fast_call_times_once_at_half_the_sizes_with_its_own_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, Any] = {}
    inputs = {"a": np.zeros(50)}
    half = {"N": 50}
    monkeypatch.setattr(server, "fast_data", lambda setup, session: (inputs, None, half, ""))

    reply = timed_call(
        recording_stub(calls), "get_performance", {"timing": "fast"}, None, setup=Setup("k", "L", "float64", False)
    )

    assert calls["performance"] == ((inputs, None, FAST_REPS, FEEDBACK_CODEGEN), {"sizes": half})
    assert calls["keep_fastest"][1] == TIMING_FAST, "fast times never compare with full ones"
    assert reply.performance is not None and reply.performance.warning == ""


# Reproducer: a fallback to the check sizes read as a fast time (tactics/server.py fast_data, spcl/tactics#131).
def test_a_fast_call_without_a_size_to_halve_warns_that_it_ran_at_the_check_sizes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: dict[str, Any] = {}
    warning = "k names no integer size to halve, so the fast timing runs at the S sizes"
    monkeypatch.setattr(server, "fast_data", lambda setup, session: ({"a": np.zeros(4)}, None, {"N": 4}, warning))

    reply = timed_call(
        recording_stub(calls), "get_performance", {"timing": "fast"}, None, setup=Setup("k", "L", "float64", False)
    )

    assert reply.performance is not None and reply.performance.warning == warning


# Reproducer: the full timing stopped measuring at the session's sizes (tactics/server.py timed_performance,
# spcl/tactics#131). The score grades the full program, so the full timing is what it runs on.
def test_a_full_call_times_the_programs_own_sizes_for_its_own_guard() -> None:
    calls: dict[str, Any] = {}
    inputs = {"a": np.zeros(100)}
    reference = Reference({"b": np.zeros(100)}, 0.0, 0.0)

    reply = timed_call(recording_stub(calls), "get_performance", {"timing": "full"}, (inputs, reference))

    assert calls["performance"] == ((inputs, reference), {"codegen": FEEDBACK_CODEGEN})
    assert "sizes" not in calls["performance"][1], "full measures at the session's own sizes"
    assert calls["keep_fastest"][1] == TIMING_FULL
    assert reply.performance is not None


# Reproducer: fast times compared with full ones, rolling back across timings (spcl/tactics#131).
def test_fast_times_keep_their_own_fastest_version(tmp_path: Path) -> None:
    sut = doubled_session(tmp_path)
    before = sut.describe()

    assert sut.keep_fastest(ProgramReport(time_us=10.0, correct=True), TIMING_FAST) is None
    assert sut.fastest is None and sut.fastest_fast is not None and sut.fastest_fast[0] == 10.0

    move = sut.list_moves("tile-doall")[0]
    sut.apply_move("tile-doall", move.labels, tile_sizes=[8])
    restored = sut.keep_fastest(ProgramReport(time_us=30.0, correct=True), TIMING_FAST)

    assert restored is not None and restored.rolled_back == 1
    assert sut.describe() == before, "a slow fast timing rolls back to the fastest fast one"
    assert sut.fastest is None, "fast times never touch the full version"


def test_a_check_and_a_full_time_leave_the_other_buckets_alone(tmp_path: Path) -> None:
    sut = doubled_session(tmp_path)

    assert sut.keep_fastest(ProgramReport(time_us=10.0, correct=True), TIMING_FAST) is None
    assert sut.keep_fastest(ProgramReport(time_us=1000.0, correct=True), TIMING_FULL) is None
    assert sut.keep_fastest(ProgramReport(time_us=5.0, correct=True), TIMING_CHECK) is None

    assert sut.fastest_fast is not None and sut.fastest_fast[0] == 10.0
    assert sut.fastest is not None and sut.fastest[0] == 1000.0


def doubled_session(tmp_path: Path) -> Session:
    sut = Session(doubled.to_sdfg(simplify=True), work_dir=str(tmp_path), sizes={"N": 8})
    sut.canonicalize()
    return sut


# Reproducer: the default get_performance had no correctness-only path (tactics/session.py correctness,
# spcl/tactics#131).
def test_correctness_reports_right_or_wrong_without_a_time(tmp_path: Path) -> None:
    sut = doubled_session(tmp_path)
    a = np.arange(8, dtype=np.float64)
    right = Reference({"b": 2.0 * a + 1.0}, 0.0, 0.0)

    done = sut.correctness({"a": a, "b": np.zeros(8)}, right, {"N": 8})

    assert done.structured.correct is True
    assert done.structured.time_us is None, "a check says whether the program is right, not how fast it is"
    assert done.kernels == [] and done.hints == ""

    wrong = sut.correctness({"a": a, "b": np.zeros(8)}, Reference({"b": np.zeros(8)}, 0.0, 0.0), {"N": 8})

    assert wrong.structured.correct is False
    assert wrong.structured.mismatched == ["b"] and wrong.structured.time_us is None
