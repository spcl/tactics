# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""The performance defaults: a plain ``get_performance`` only checks correctness at the small check sizes, and
measure is asked for explicitly (``half`` at half the run's preset, ``full`` at it, as ``score`` grades)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import dace
import numpy as np
import pytest
from pydantic import ValidationError

from tactics import server
from tactics.answer_models import OffloadReport, Performance, ProgramReport
from tactics.corpus.bench import corpus_kernel
from tactics.server import FEEDBACK_CODEGEN, HALF_REPS, HalfBundle, Setup, timed_call
from tactics.session import (
    MEASURE_CORRECTNESS,
    MEASURE_DEFAULT,
    MEASURE_FULL,
    MEASURE_HALF,
    MEASURE_MODES,
    CheckData,
    Codegen,
    Session,
    Sweep,
)
from tactics.stages.authored import AuthoredMove
from tactics.stages.canonicalize import Targets
from tactics.stages.performance import Reference
from tactics.wire import TOOLS, GetPerformance, MeasureData

N = dace.symbol("N", dtype=dace.int64)


@dace.program
def doubled(a: dace.float64[N], b: dace.float64[N]) -> None:
    for i in dace.map[0:N]:
        b[i] = 2.0 * a[i] + 1.0


def test_measure_defaults_to_correctness_and_spells_all_three_modes() -> None:
    assert MEASURE_DEFAULT == MEASURE_CORRECTNESS == "correctness"
    assert MEASURE_MODES == ("correctness", "half", "full")
    assert MEASURE_HALF == "half" and MEASURE_FULL == "full"
    assert TOOLS["get_performance"].args is GetPerformance
    assert GetPerformance().measure == "correctness"


def untimed_report() -> Performance:
    """A correct report with nothing behind it: the stub's stands for a measured program."""
    return Performance(
        structured=ProgramReport(time_us=10.0, correct=True),
        offloading=OffloadReport(devices={}, transfers=None, transfer_bytes=None),
        kernels=[],
        hints="",
    )


class RecordingSession(Session):
    """A session recording its measurements in ``calls``; the reports it returns are correct and timed. It builds no
    program, so nothing but the three measuring methods works."""

    def __init__(self, calls: dict[str, Any]) -> None:
        self.calls = calls

    def performance(self, *args: Any, **kwargs: Any) -> Performance:
        self.calls["performance"] = (args, kwargs)
        return untimed_report()

    def keep_fastest(self, report: ProgramReport, measure: MeasureData = MEASURE_FULL) -> None:
        self.calls["keep_fastest"] = (report, measure)

    def correctness(self, *args: Any, **kwargs: Any) -> Performance:
        self.calls["correctness"] = (args, kwargs)
        return untimed_report()


def recording_stub(calls: dict[str, Any]) -> Session:
    return RecordingSession(calls)


# Reproducer: every layer re-checked the measure its own way (tactics/server.py parse_measure).
def test_parse_measure_takes_the_three_spellings_and_defaults_to_correctness() -> None:
    assert server.parse_measure({}) == MEASURE_CORRECTNESS
    assert [server.parse_measure({"measure": mode}) for mode in MEASURE_MODES] == list(MEASURE_MODES)
    with pytest.raises(ValueError, match="measure takes"):
        server.parse_measure({"measure": "Full"})


# Reproducer: only a get_performance at full measure runs on the session-size data (tactics/server.py
# loads_session_data).
def test_only_a_full_measure_loads_the_session_sizes() -> None:
    assert server.loads_session_data("apply_moves", {}, True)
    assert server.loads_session_data("get_performance", {"measure": "full"}, True)
    assert not server.loads_session_data("get_performance", {"measure": "full"}, False)
    assert not server.loads_session_data("get_performance", {"measure": "half"}, True)
    assert not server.loads_session_data("get_performance", {}, True)


# Reproducer: an unknown measure silently timed the full program (tactics/server.py timed_performance,
# spcl/tactics#131).
def test_an_unknown_measure_is_refused_not_timed() -> None:
    with pytest.raises(ValidationError):
        GetPerformance.model_validate({"measure": "sideways"})

    calls: dict[str, Any] = {}
    with pytest.raises(ValueError, match="measure takes"):
        timed_call(recording_stub(calls), "get_performance", {"measure": "sideways"}, None)
    assert "keep_fastest" not in calls and "performance" not in calls


# Reproducer: the default get_performance timed the full program instead of checking S (spcl/tactics#131).
def test_a_default_call_checks_the_small_sizes_without_time_or_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, Any] = {}
    inputs = {"a": np.zeros(4)}
    check = CheckData(inputs, None, {"N": 4})
    monkeypatch.setattr(server, "check_data", lambda setup, session: check)

    reply = timed_call(
        recording_stub(calls),
        "get_performance",
        {},
        None,
        setup=Setup(kernel="k", preset="S", datatype="float64", gpu=False),
    )

    assert calls["correctness"] == ((inputs, None, {"N": 4}), {})
    assert "keep_fastest" not in calls, "a correctness measure carries no time and keeps nothing"
    assert reply.result is None
    assert reply.performance is not None and reply.performance.structured.correct is True


# Reproducer: half measure measured at the session's sizes (tactics/server.py timed_performance, spcl/tactics#131).
def test_a_half_call_times_once_at_half_the_sizes_with_its_own_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, Any] = {}
    inputs = {"a": np.zeros(50)}
    half = {"N": 50}
    monkeypatch.setattr(server, "half_data", lambda setup, session: (inputs, None, half))

    reply = timed_call(
        recording_stub(calls),
        "get_performance",
        {"measure": "half"},
        None,
        setup=Setup(kernel="k", preset="L", datatype="float64", gpu=False),
    )

    assert calls["performance"] == ((inputs, None, HALF_REPS, FEEDBACK_CODEGEN), {"sizes": half})
    assert calls["keep_fastest"][1] == MEASURE_HALF, "half times never compare with full ones"
    assert reply.performance is not None


# Reproducer: a second half call remeasured on fresh data (tactics/server.py timed_performance, spcl/tactics#131).
def test_a_half_call_reuses_its_bundle_instead_of_reloading(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, Any] = {}
    bundle: HalfBundle = ({"a": np.zeros(50)}, None, {"N": 50})

    def no_load(setup: Setup, session: Session) -> HalfBundle:
        raise AssertionError("a cached half bundle is measured on, not reloaded")

    monkeypatch.setattr(server, "half_data", no_load)

    reply = timed_call(
        recording_stub(calls),
        "get_performance",
        {"measure": "half"},
        None,
        setup=Setup(kernel="k", preset="L", datatype="float64", gpu=False),
        half=bundle,
    )

    assert calls["performance"] == ((bundle[0], bundle[1], HALF_REPS, FEEDBACK_CODEGEN), {"sizes": bundle[2]})
    assert reply.performance is not None


# Reproducer: the full measure stopped measuring at the session's sizes (tactics/server.py timed_performance,
# spcl/tactics#131). The score grades the full program, so the full measure is what it runs on.
def test_a_full_call_times_the_programs_own_sizes_for_its_own_guard() -> None:
    calls: dict[str, Any] = {}
    inputs = {"a": np.zeros(100)}
    reference = Reference({"b": np.zeros(100)}, 0.0, 0.0)

    reply = timed_call(recording_stub(calls), "get_performance", {"measure": "full"}, (inputs, reference))

    assert calls["performance"] == ((inputs, reference), {"codegen": FEEDBACK_CODEGEN})
    assert "sizes" not in calls["performance"][1], "full measures at the session's own sizes"
    assert calls["keep_fastest"][1] == MEASURE_FULL
    assert reply.performance is not None


# Reproducer: half times compared with full ones, rolling back across measures (spcl/tactics#131).
def test_half_times_keep_their_own_fastest_version(tmp_path: Path) -> None:
    sut = doubled_session(tmp_path)
    before = sut.describe()

    assert sut.keep_fastest(ProgramReport(time_us=10.0, correct=True), MEASURE_HALF) is None
    assert sut.fastest is None and sut.fastest_half is not None and sut.fastest_half[0] == 10.0

    move = sut.list_moves("tile-doall")[0]
    sut.apply_move("tile-doall", move.labels, tile_sizes=[8])
    restored = sut.keep_fastest(ProgramReport(time_us=30.0, correct=True), MEASURE_HALF)

    assert restored is not None and restored.rolled_back == 1
    assert sut.describe() == before, "a slow half measure rolls back to the fastest half one"
    assert sut.fastest is None, "half times never touch the full version"


# Reproducer: a rollback past the half version orphaned its bucket, neutering the guard (spcl/tactics#131).
def test_a_rollback_past_the_half_version_adopts_what_stands(tmp_path: Path) -> None:
    sut = doubled_session(tmp_path)
    move = sut.list_moves("tile-doall")[0]
    sut.apply_move("tile-doall", move.labels, tile_sizes=[8])
    assert sut.keep_fastest(ProgramReport(time_us=10.0, correct=True), MEASURE_HALF) is None
    sut.undo()

    assert sut.keep_fastest(ProgramReport(time_us=50.0, correct=True), MEASURE_HALF) is None
    assert sut.fastest_half is not None and sut.fastest_half[0] == 50.0
    assert sut.applied == [], "adopting the version that stands changes nothing"


def test_a_correctness_and_a_full_time_leave_the_other_buckets_alone(tmp_path: Path) -> None:
    sut = doubled_session(tmp_path)

    assert sut.keep_fastest(ProgramReport(time_us=10.0, correct=True), MEASURE_HALF) is None
    assert sut.keep_fastest(ProgramReport(time_us=1000.0, correct=True), MEASURE_FULL) is None
    assert sut.keep_fastest(ProgramReport(time_us=5.0, correct=True), MEASURE_CORRECTNESS) is None

    assert sut.fastest_half is not None and sut.fastest_half[0] == 10.0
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
    assert done.structured.time_us is None, "a correctness measure says whether it is right, not how fast"
    assert done.kernels == [] and done.hints == ""

    wrong = sut.correctness({"a": a, "b": np.zeros(8)}, Reference({"b": np.zeros(8)}, 0.0, 0.0), {"N": 8})

    assert wrong.structured.correct is False
    assert wrong.structured.mismatched == ["b"] and wrong.structured.time_us is None


# Reproducer: correctness swept under codegen="sweep" (tactics/session.py correctness, spcl/tactics#131).
def test_correctness_builds_the_first_config_even_under_sweep_codegen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sut = Session(doubled.to_sdfg(simplify=True), work_dir=str(tmp_path), sizes={"N": 8}, codegen=Codegen.SWEEP)
    sut.canonicalize()

    def no_sweep(self: Session, name: str) -> Sweep:
        raise AssertionError("a check builds once, never sweeps")

    monkeypatch.setattr(Session, "sweep", no_sweep)
    a = np.arange(8, dtype=np.float64)
    done = sut.correctness({"a": a, "b": np.zeros(8)}, Reference({"b": 2.0 * a + 1.0}, 0.0, 0.0), {"N": 8})

    assert done.structured.correct is True
    assert done.structured.time_us is None


JACOBI = "scientific_computing/structured_grids/jacobi_2d/jacobi_2d"
NO_SCALE_KERNEL = "scientific_computing/dense_linear_algebra/seissol_batched_gemm/seissol_batched_gemm"


# Reproducer: the half measure had Tactics' own halving, which drifted from the bench's scaling (tactics/server.py
# half_preset_sizes, replaced by the bench's scaled_sizes, roadmap W2).
def test_half_sizes_are_the_benchs_scaled_sizes_and_keep_a_trip_count_at_its_value() -> None:
    from hpcagent_bench.numerical_oracle import scaled_sizes

    kernel = corpus_kernel(JACOBI)
    assert kernel is not None
    half = server.half_sizes(Setup(kernel=JACOBI, preset="L", datatype="float64", gpu=False))

    assert half == scaled_sizes(kernel.spec, "L", server.HALF_FACTOR).sizes
    assert "TSTEPS" not in half, "a declared trip count stays at the rung's value, which the bench guarantees"
    assert half and all(size < kernel.spec.parameters["L"][name] for name, size in half.items())


# Reproducer: halving scaled a kernel the bench never scales (tactics/server.py halving_refusal, spcl/tactics#131).
def test_half_sizes_refuse_with_the_benchs_reason_not_a_fallback() -> None:
    with pytest.raises(ValueError, match=r"seissol_batched_gemm is in NO_SCALE.*measure correctness only"):
        server.half_sizes(Setup(kernel=NO_SCALE_KERNEL, preset="L", datatype="float64", gpu=False))


# Reproducer: the prompts open with measure=half, which 47 kernels refuse, and nothing said so before the call
# (tactics/server.py half_availability, spcl/tactics#135 review).
def test_half_availability_says_available_or_why_refused() -> None:
    assert server.half_availability(Setup(kernel=JACOBI, preset="L", datatype="float64", gpu=False)) == (
        "measure=half: available for this kernel, at half this run's sizes"
    )
    assert server.half_availability(
        Setup(kernel=NO_SCALE_KERNEL, preset="L", datatype="float64", gpu=False)
    ).startswith("measure=half: refused for this kernel (seissol_batched_gemm is in NO_SCALE")


# Reproducer: the first answer of a session never said whether measure=half would be refused for its kernel
# (tactics/server.py timed_call get_cpf, spcl/tactics#135 review).
def test_the_first_answer_states_half_availability(tmp_path: Path) -> None:
    reply = timed_call(
        doubled_session(tmp_path),
        "get_cpf",
        {},
        None,
        setup=Setup(kernel=JACOBI, preset="L", datatype="float64", gpu=False),
    )

    assert isinstance(reply.result, str) and reply.result.endswith(
        "measure=half: available for this kernel, at half this run's sizes"
    )
    refused = timed_call(
        doubled_session(tmp_path),
        "get_cpf",
        {},
        None,
        setup=Setup(kernel=NO_SCALE_KERNEL, preset="L", datatype="float64", gpu=False),
    )

    assert isinstance(refused.result, str) and "measure=half: refused for this kernel (seissol" in refused.result


# Reproducer: a half rollback restored what the full measure then measured (tactics/session.py keep_fastest,
# spcl/tactics#131).
def test_a_half_rollback_restores_the_program_a_full_measure_then_measures(tmp_path: Path) -> None:
    sut = doubled_session(tmp_path)
    before = sut.describe()

    assert sut.keep_fastest(ProgramReport(time_us=10.0, correct=True), MEASURE_HALF) is None
    move = sut.list_moves("tile-doall")[0]
    sut.apply_move("tile-doall", move.labels, tile_sizes=[8])
    assert len(sut.applied) == 1
    restored = sut.keep_fastest(ProgramReport(time_us=30.0, correct=True), MEASURE_HALF)

    assert restored is not None and restored.rolled_back == 1
    assert sut.describe() == before, "the half guard restores the program"
    assert sut.fastest is None, "the half guard never touches the full version"
    assert sut.keep_fastest(ProgramReport(time_us=1000.0, correct=True), MEASURE_FULL) is None
    assert sut.fastest is not None and sut.fastest[0] == 1000.0


def stubbed_half_data(monkeypatch: pytest.MonkeyPatch, check_sizes: dict[str, int] | None) -> tuple[Any, list[Any]]:
    """A session stand-in and the draws :func:`server.half_data` makes on it, with the bench stubbed out."""
    draws: list[Any] = []

    def draw(setup: Setup, sizes: dict[str, int] | None = None) -> tuple[dict[str, np.ndarray], None]:
        draws.append(sizes)
        return {}, None

    monkeypatch.setattr(server, "half_sizes", lambda setup: {"N": 50})
    monkeypatch.setattr(server, "bench_data", draw)
    monkeypatch.setattr(server, "with_closure", lambda setup, session, drawn: drawn)
    monkeypatch.setattr(server, "check_rung_sizes", lambda setup, session: {"N": 4})
    monkeypatch.setattr(server, "keep_check_rung_inputs", lambda setup, session: None)
    session = SimpleNamespace(
        sizes={"N": 100}, sdfg=SimpleNamespace(free_symbols=set()), check_sizes=check_sizes, half_draw=None
    )
    return session, draws


# Reproducer: a first half measure left the session without check sizes, so its kernels were probed uncapped on seeded
# inputs and minife's oracle failed the whole call (tactics/server.py half_data, T50-44).
def test_a_half_bundle_gives_a_session_without_its_data_its_check_sizes(monkeypatch: pytest.MonkeyPatch) -> None:
    session, _ = stubbed_half_data(monkeypatch, None)

    _, _, sizes = server.half_data(
        Setup(kernel="k", preset="L", datatype="float64", gpu=False), cast("Session", session)
    )

    assert sizes == {"N": 50}
    assert session.check_sizes == {"N": 4}, "the first half measure probes its kernels at the check sizes"


def test_a_half_bundle_keeps_check_sizes_the_session_data_set(monkeypatch: pytest.MonkeyPatch) -> None:
    session, _ = stubbed_half_data(monkeypatch, {"N": 4})
    monkeypatch.setattr(server, "check_rung_sizes", lambda setup, session: {"N": 1})

    server.half_data(Setup(kernel="k", preset="L", datatype="float64", gpu=False), cast("Session", session))

    assert session.check_sizes == {"N": 4}


# Reproducer: every program change redrew the half data and ran the bench's reference again, where the check bundle
# draws once per session (tactics/server.py half_data, roadmap W1).
def test_a_half_bundle_draws_the_bench_data_once_per_session(monkeypatch: pytest.MonkeyPatch) -> None:
    session, draws = stubbed_half_data(monkeypatch, {"N": 4})
    setup = Setup(kernel="k", preset="L", datatype="float64", gpu=False)

    server.half_data(setup, cast("Session", session))
    server.half_data(setup, cast("Session", session))

    assert draws == [{"N": 50}], "one draw at the half sizes, reused for the next program"


def counted_listings(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """One entry per call of :meth:`Session.list_moves`, recorded around the real one."""
    calls: list[int] = []
    listing = Session.list_moves

    def counted(self: Session, kind: str | None = None, scope: str | None = None) -> list[Any]:
        calls.append(1)
        return listing(self, kind, scope)

    monkeypatch.setattr(Session, "list_moves", counted)
    return calls


# Reproducer: every get_performance listed every legal move again for its origins, 46 s a call on fv3_dycore
# (tactics/session.py origins, T50-44).
def test_origins_are_listed_once_while_the_program_stands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sut = doubled_session(tmp_path)
    calls = counted_listings(monkeypatch)

    first = sut.origins()
    snapshot = dict(first)
    dropped = next(iter(first))
    del first[dropped]
    first["bogus"] = snapshot[dropped]  # mutate the returned copy, not the memo
    again = sut.origins()

    assert len(calls) == 1
    assert again == snapshot and again is not first, "a copy, so a caller cannot change the kept origins"


def test_origins_are_listed_again_after_a_move(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sut = doubled_session(tmp_path)
    before = sut.origins()
    calls = counted_listings(monkeypatch)

    move = sut.list_moves("tile-doall")[0]
    sut.apply_move("tile-doall", move.labels, tile_sizes=[8])
    calls.clear()
    after = sut.origins()

    assert len(calls) == 1
    assert after.keys() != before.keys(), "the tiled program has rows the first listing never saw"


def test_origins_are_listed_again_after_an_undo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sut = doubled_session(tmp_path)
    before = sut.origins()
    move = sut.list_moves("tile-doall")[0]
    sut.apply_move("tile-doall", move.labels, tile_sizes=[8])
    tiled = sut.origins()
    sut.undo()
    calls = counted_listings(monkeypatch)

    restored = sut.origins()

    assert len(calls) == 1
    assert restored.keys() == before.keys() and restored.keys() != tiled.keys()


def test_origins_are_listed_again_when_state_the_listing_reads_is_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sut = doubled_session(tmp_path)
    sut.origins()
    calls = counted_listings(monkeypatch)

    sut.gpu_choices = dict(sut.gpu_choices)
    sut.origins()
    sut.kernel_modes = frozenset({("extcall_doall0", "strict-ieee")})
    sut.origins()

    assert len(calls) == 2, "a GPU choice or a kernel mode can change which moves are offered"


# Reproducer: list_moves reads targets and distributed, but the origins memo did not, so replacing either left
# stale offered moves in get_performance (tactics/session.py listing_state, spcl/tactics#135 review).
def test_origins_are_listed_again_when_targets_or_distributed_are_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sut = doubled_session(tmp_path)
    sut.origins()
    calls = counted_listings(monkeypatch)

    sut.targets = Targets()
    sut.origins()
    sut.distributed = frozenset({"phantom"})
    sut.origins()

    assert len(calls) == 2, "list_moves reads the target device and the distributed arguments"


# Reproducer: the session aliased the caller's authored catalogue, so deleting an entry from the caller's dict
# silently changed what the session offered (tactics/session.py __init__, spcl/tactics#135 review).
def test_a_session_copies_the_catalogue_it_is_given(tmp_path: Path) -> None:
    caller: dict[str, AuthoredMove] = {}
    sut = Session(doubled.to_sdfg(simplify=True), work_dir=str(tmp_path), sizes={"N": 8}, catalogue=caller)
    caller["expand-doall"] = cast("AuthoredMove", object())
    del caller["expand-doall"]
    caller["expand-doall"] = cast("AuthoredMove", object())

    assert sut.authored is not caller and sut.authored == {}, "the caller's later edits do not reach the session"
