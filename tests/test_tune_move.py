# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``tune_move``: a tiling move tried at several sizes in one call, each measured; the fastest size that beats the
program is kept, and with none the program stays, so the agent never tiles, untiles and tiles again."""

import re
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import dace
import numpy as np
import pytest
from dace.sdfg import nodes
from helpers import canonical_session_of, doubled, three_stages, unfused_session_of

from tactics.answer_models import OffloadReport, Performance, ProgramReport, TunedValue, TunedValueStatus
from tactics.build import isolation
from tactics.build.arena import TIMED_BUDGET_S
from tactics.build.flags import FpMode
from tactics.records import MoveStatus
from tactics.server import TOOL_PHASES, answer, kind_phases
from tactics.session import Session
from tactics.stages.kernel import failed_verdict
from tactics.stages.performance import ProgramTime, Reference
from tactics.tune import (
    TUNE_BUDGET_S,
    TUNE_SLOWER_STOP,
    TUNE_START_MARGIN_S,
    fastest_beating,
    forget_stopped_verdicts,
    size_limit,
    stopped_reason,
    tune_move,
    tuned_value,
)
from tactics.wire import MAX_TUNED_VALUES, UNDO_DEPTH, TuneMove

SIZE = 64


def session(tmp_path: Path) -> Session:
    return canonical_session_of(doubled, tmp_path, {"N": SIZE})


def data() -> tuple[dict[str, np.ndarray], Reference]:
    a = np.arange(1.0, SIZE + 1)
    return {"a": a, "b": np.zeros(SIZE)}, Reference({"b": 2.0 * a + 1.0}, 0.0, 0.0)


def tile_size(sdfg: dace.SDFG) -> int:
    """The step of the program's tiled map, 0 when no map is tiled."""
    steps = [
        int(step)
        for node, _ in sdfg.all_nodes_recursive()
        if isinstance(node, nodes.MapEntry)
        for _, _, step in node.map.range
        if step != 1
    ]
    return max(steps, default=0)


def timed_by_tile_size(monkeypatch: pytest.MonkeyPatch, times_us: dict[int, float]) -> None:
    """Every measurement runs for real, and its time is replaced by ``times_us`` of the tile size the tree shows
    (0: untiled), read from the program's map steps, so which size wins does not depend on this machine."""
    measured = Session.performance

    def performance(self: Session, *args: Any, **kwargs: Any) -> Performance:
        report = measured(self, *args, **kwargs)
        time_us = times_us[tile_size(self.sdfg)]
        return report.model_copy(update={"structured": report.structured.model_copy(update={"time_us": time_us})})

    monkeypatch.setattr(Session, "performance", performance)


def test_without_a_faster_size_every_try_is_measured_and_the_program_stays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sut = session(tmp_path)
    (move,) = sut.list_moves("tile-doall")
    tree, applied = sut.describe(), len(sut.applied)
    timed_by_tile_size(monkeypatch, {0: 10.0, 4: 40.0, 16: 20.0, 64: 10.0})

    result = tune_move(sut, "tile-doall", move.labels, [[4], [16], [64]], *data())

    assert [(v.sizes, v.status, v.correct, v.time_us) for v in result.values] == [
        ((), "now", True, 10.0),
        ((4,), "measured", True, 40.0),
        ((16,), "measured", True, 20.0),
        ((64,), "measured", True, 10.0),
    ]
    assert sut.describe() == tree and len(sut.applied) == applied, "a tie keeps the program"


def test_the_fastest_size_that_beats_the_program_is_kept_and_rollback_takes_it_back(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sut = session(tmp_path)
    (move,) = sut.list_moves("tile-doall")
    tree = sut.describe()
    timed_by_tile_size(monkeypatch, {0: 30.0, 4: 40.0, 16: 10.0, 64: 20.0})

    result = tune_move(sut, "tile-doall", move.labels, [[4], [16], [64]], *data())

    assert [v.status for v in result.values] == ["now", "measured", "kept", "measured"]
    assert tile_size(sut.sdfg) == 16, "the program holds the kept size"
    sut.apply_move("rollback", [])
    assert sut.describe() == tree


def test_only_a_correct_measured_size_faster_than_a_correct_program_wins() -> None:
    now = TunedValue(status=TunedValueStatus.NOW, time_us=10.0, correct=True)

    assert (
        fastest_beating([now, TunedValue(sizes=(8,), status=TunedValueStatus.MEASURED, time_us=5.0, correct=True)]) == 1
    )
    assert (
        fastest_beating([now, TunedValue(sizes=(8,), status=TunedValueStatus.MEASURED, time_us=5.0, correct=False)])
        is None
    )
    assert fastest_beating([now, TunedValue(sizes=(8,), status=TunedValueStatus.ILLEGAL)]) is None
    assert (
        fastest_beating(
            [
                TunedValue(status=TunedValueStatus.NOW, correct=False, time_us=10.0),
                TunedValue(sizes=(8,), status=TunedValueStatus.MEASURED, time_us=5.0, correct=True),
            ]
        )
        is None
    )


def test_a_refused_size_is_reported_and_the_others_still_run(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sut = session(tmp_path)
    (move,) = sut.list_moves("tile-doall")
    timed_by_tile_size(monkeypatch, {0: 10.0, 8: 20.0})

    result = tune_move(sut, "tile-doall", move.labels, [[0], [8]], *data())

    assert [v.status for v in result.values] == ["now", "illegal", "measured"]
    assert result.values[1].reason


def test_another_kind_or_too_many_sizes_is_refused_without_measuring(tmp_path: Path) -> None:
    sut = session(tmp_path)
    (move,) = sut.list_moves("tile-doall")
    many = [[2**k] for k in range(MAX_TUNED_VALUES + 1)]

    other = tune_move(sut, "doall-to-for", move.labels, [[8]], *data())
    too_many = tune_move(sut, "tile-doall", move.labels, many, *data())

    assert [v.status for v in other.values] == ["illegal"] and [v.status for v in too_many.values] == ["illegal"]


def test_lanes_of_vectorize_doall_are_tried_in_the_argument_that_move_takes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sut = session(tmp_path)
    (move,) = sut.list_moves("vectorize-doall")
    timed_by_tile_size(monkeypatch, {0: 10.0, 8: 20.0, 16: 20.0})  # lanes: multiples of 8, which every host ISA takes

    result = tune_move(sut, "vectorize-doall", move.labels, [[8], [16]], *data())

    assert [(v.sizes, v.status) for v in result.values] == [((), "now"), ((8,), "measured"), ((16,), "measured")]
    assert all(v.correct for v in result.values)


def faked_by_tile_size(
    monkeypatch: pytest.MonkeyPatch,
    times_us: dict[int, float],
    runaway: frozenset[int] = frozenset(),
    seconds_each: float = 0.0,
    now_correct: bool = True,
) -> list[float]:
    """``performance`` measured once for real, then answered from ``times_us`` of the tile size the tree shows; a
    size in ``runaway`` comes back as its child cut at the :func:`run_limit` in force, and each measurement moves
    the tune clock by ``seconds_each``. Returns the limit in force at each measurement."""
    measured = Session.performance
    first: list[Performance] = []
    limits: list[float] = []
    clock = [0.0]
    # only tune_move's clock: the one real measurement below runs on the real one
    monkeypatch.setattr("tactics.tune.time", SimpleNamespace(monotonic=lambda: clock[0]))

    def performance(self: Session, *args: Any, **kwargs: Any) -> Performance:
        if not first:
            first.append(measured(self, *args, **kwargs))
        limit = isolation.RUN_LIMIT.get()
        limits.append(limit)
        clock[0] += seconds_each
        size = tile_size(self.sdfg)
        if size in runaway:
            program = ProgramReport(error=f"timeout after {limit:.0f}s (runaway kernel)", timeout_s=limit)
        else:
            correct = now_correct or size != 0
            program = first[0].structured.model_copy(update={"time_us": times_us[size], "correct": correct})
        return first[0].model_copy(update={"structured": program})

    monkeypatch.setattr(Session, "performance", performance)
    return limits


def test_a_size_far_slower_than_the_program_is_stopped_at_its_own_limit_and_the_others_still_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A runaway tile size is stopped once its runtime exceeds TUNE_SLOWER_STOP times the baseline, allowing other
    candidates to still run."""
    sut = session(tmp_path)
    (move,) = sut.list_moves("tile-doall")
    now_us = 2.0e6
    limits = faked_by_tile_size(monkeypatch, {0: now_us, 16: 1.5e6}, runaway=frozenset({4}))

    result = tune_move(sut, "tile-doall", move.labels, [[4], [16]], *data())

    own = TUNE_SLOWER_STOP * now_us / 1e6 + TIMED_BUDGET_S + TUNE_START_MARGIN_S
    assert limits == [isolation.RUN_TIMEOUT_S, own, own], "the program as it stands keeps the full limit"
    assert [v.status for v in result.values] == ["now", "stopped", "kept"]
    assert "over 5x the 2 s of the program as it stands" in result.values[1].reason
    assert isolation.RUN_LIMIT.get() == isolation.RUN_TIMEOUT_S, "the lowered limit ends with the call"


def test_sizes_past_the_call_s_budget_are_skipped_and_named(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sut = session(tmp_path)
    (move,) = sut.list_moves("tile-doall")
    limits = faked_by_tile_size(
        monkeypatch, {0: 200e6, 4: 150e6, 16: 100e6, 64: 50e6}, seconds_each=0.6 * TUNE_BUDGET_S
    )

    result = tune_move(sut, "tile-doall", move.labels, [[4], [16], [64]], *data())

    # a 200 s program: its own limit (1090 s) is past the budget, so what is left of the budget binds. The clock
    # starts after "now"; each size takes 60% of the budget, so after two the third does not start
    assert [v.status for v in result.values] == ["now", "measured", "kept", "skipped"]
    assert "ran out; call it with this size" in result.values[3].reason
    assert limits[2] == pytest.approx(0.4 * TUNE_BUDGET_S), "a size gets no more than what is left of the budget"
    assert tile_size(sut.sdfg) == 16


def test_without_a_correct_program_to_compare_a_size_gets_only_the_budget(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assert size_limit(TunedValue(status=TunedValueStatus.NOW, correct=False, time_us=10.0)) is None
    assert size_limit(TunedValue(status=TunedValueStatus.NOW, correct=True)) is None
    sut = session(tmp_path)
    (move,) = sut.list_moves("tile-doall")
    limits = faked_by_tile_size(monkeypatch, {0: 30.0}, runaway=frozenset({4}), now_correct=False)

    result = tune_move(sut, "tile-doall", move.labels, [[4]], *data())

    assert limits[1] == TUNE_BUDGET_S
    assert result.values[1].status == "stopped"
    assert "tune_move's 600 s for its sizes ran out" in result.values[1].reason


def test_a_kernel_check_the_lowered_limit_cut_is_measured_again_later(tmp_path: Path) -> None:
    sut = session(tmp_path)
    cut = SimpleNamespace(verdict=failed_verdict(FpMode.STRICT_IEEE, "timeout after 100s (runaway kernel)", 100.0))
    hung = SimpleNamespace(verdict=failed_verdict(FpMode.STRICT_IEEE, "timeout after 900s (runaway kernel)", 900.0))
    fine = SimpleNamespace(verdict=failed_verdict(FpMode.STRICT_IEEE, "crashed (signal 9)"))
    remaining = SimpleNamespace(verdict=failed_verdict(FpMode.STRICT_IEEE, "timeout after 75s (runaway kernel)", 75.0))
    sut.builds.update({"a": cut, "b": hung, "c": fine, "d": remaining})  # type: ignore[dict-item]

    forget_stopped_verdicts(sut, 100.0)

    assert cut.verdict is None, "a check the size limit cut is measured again under the full limit"
    assert hung.verdict is not None and fine.verdict is not None, "a run that hung at the full limit stays known"
    assert remaining.verdict is None, "a check cut by the time left of that limit is measured again too"


# Reproducer: every child of every size restarted the size's limit, so their total passed the call budget (#123)
def test_all_size_children_share_one_absolute_tuning_deadline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sut = session(tmp_path)
    (move,) = sut.list_moves("tile-doall")
    clock = [0.0]
    monotonic = SimpleNamespace(monotonic=lambda: clock[0], perf_counter=time.perf_counter)
    monkeypatch.setattr("tactics.tune.time", monotonic)
    monkeypatch.setattr(isolation, "time", monotonic)
    timeouts: list[float] = []
    child_seconds = 0.75 * TUNE_BUDGET_S
    forked_result = isolation.forked_result

    def spend_child_budget(pid: int, r: int, timeout: float) -> bytes | isolation.Failure:
        timeouts.append(timeout)
        answer = forked_result(pid, r, timeout)
        clock[0] += min(child_seconds, timeout)
        return answer

    monkeypatch.setattr(isolation, "forked_result", spend_child_budget)

    def performance(self: Session, *args: Any, **kwargs: Any) -> Performance:
        for _ in range(2):
            child = isolation.run_isolated(lambda: ProgramTime(time_us=0.0, mismatched=None), ProgramTime)
            assert isinstance(child, ProgramTime)
        times_us = {0: 200e6, 4: 100e6, 16: 50e6}
        return Performance(
            structured=ProgramReport(time_us=times_us[tile_size(self.sdfg)], correct=True),
            offloading=OffloadReport(devices={}, transfers=[], transfer_bytes=0),
            kernels=[],
            hints="",
        )

    monkeypatch.setattr(Session, "performance", performance)

    result = tune_move(sut, "tile-doall", move.labels, [[4], [16]], *data())

    assert timeouts[2:] == pytest.approx([TUNE_BUDGET_S, 0.25 * TUNE_BUDGET_S])
    assert clock[0] - 2 * child_seconds == pytest.approx(TUNE_BUDGET_S)
    assert [value.status for value in result.values] == ["now", "kept", "skipped"]


# Reproducer: a later child named the budget left, not the size's original limit, so its stop looked like a failure (#123)
def test_a_child_stopped_by_the_remaining_call_budget_is_not_a_failure() -> None:
    remaining = 0.25 * TUNE_BUDGET_S
    report = ProgramReport(error=f"timeout after {remaining:.0f}s (runaway kernel)", timeout_s=remaining)
    now = TunedValue(status=TunedValueStatus.NOW, time_us=200e6, correct=True)

    value = tuned_value([4], report, TUNE_BUDGET_S, now, budget_bound=True)

    assert value.status == "stopped"
    assert "tune_move's 600 s for its sizes ran out" in value.reason


def tuned_in_server_block(sut: Session, values: list[list[int]]) -> list[str]:
    """``tune_move`` on the one tiling of ``sut``, under the session's atomic block as the server runs it; the
    statuses of the values."""
    (move,) = sut.list_moves("tile-doall")
    with sut.atomic():
        result = tune_move(sut, "tile-doall", move.labels, values, *data())
    return [value.status for value in result.values]


# Reproducer (never remove): a kept tune_move left the label counters at their trial maximum, so a session replaying
# the kept move named its rows differently and a resumed episode lost its labels
def test_a_kept_tune_replays_to_the_same_labels(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sut = session(tmp_path / "live")
    (move,) = sut.list_moves("tile-doall")
    timed_by_tile_size(monkeypatch, {0: 30.0, 4: 40.0, 16: 10.0, 64: 20.0})
    statuses = tuned_in_server_block(sut, [[4], [16], [64]])
    replay = session(tmp_path / "replay")

    replay.apply_move("tile-doall", move.labels, tile_sizes=[16])

    assert statuses == ["now", "measured", "kept", "measured"]
    assert sorted(sut.row_index()) == sorted(replay.row_index())


# Reproducer (never remove): one size whose program failed validation aborted the whole tune and lost every
# measurement
def test_a_size_that_fails_validation_is_reported_and_the_others_still_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sut = session(tmp_path)
    tree = sut.describe()
    timed_by_tile_size(monkeypatch, {0: 10.0, 16: 20.0})
    validate = dace.SDFG.validate

    def refusing_tiles_of_4(sdfg: dace.SDFG, *args: Any, **kwargs: Any) -> None:
        if tile_size(sdfg) == 4:
            raise dace.sdfg.InvalidSDFGError("tiles of 4 break an invariant", sdfg, None)
        validate(sdfg, *args, **kwargs)

    monkeypatch.setattr(dace.SDFG, "validate", refusing_tiles_of_4)
    (move,) = sut.list_moves("tile-doall")

    with sut.atomic():
        result = tune_move(sut, "tile-doall", move.labels, [[4], [16]], *data())

    assert [v.status for v in result.values] == ["now", "illegal", "measured"]
    assert "tiles of 4 break an invariant" in result.values[1].reason
    assert sut.describe() == tree, "the failed size left nothing behind"


# Reproducer (never remove): every tried size pushed a change and trimmed the undo history, taking the agent's oldest
# rollbacks away
def test_tune_move_keeps_the_agents_rollback_history(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sut = session(tmp_path)
    first = sut.describe()
    for _ in range(UNDO_DEPTH):
        *_, innermost = sut.list_moves("tile-doall")
        assert sut.apply_move("tile-doall", innermost.labels, tile_sizes=[2]).status == MoveStatus.APPLIED
    *_, innermost = sut.list_moves("tile-doall")
    same = Performance(
        structured=ProgramReport(time_us=10.0, correct=True),
        offloading=OffloadReport(devices={}, transfers=[], transfer_bytes=0),
        kernels=[],
        hints="",
    )
    monkeypatch.setattr(Session, "performance", lambda self, *args, **kwargs: same)

    with sut.atomic():
        result = tune_move(sut, "tile-doall", innermost.labels, [[4], [16]], *data())
    for _ in range(UNDO_DEPTH):
        sut.apply_move("rollback", [])

    assert "kept" not in [v.status for v in result.values]
    assert sut.describe() == first, "every one of the agent's rollbacks is still there"


def test_a_win_within_the_noise_margin_is_not_kept() -> None:
    now = TunedValue(status=TunedValueStatus.NOW, time_us=100.0, correct=True)

    def tried(time_us: float) -> list[TunedValue]:
        return [now, TunedValue(sizes=(8,), status=TunedValueStatus.MEASURED, time_us=time_us, correct=True)]

    assert fastest_beating(tried(98.0)) is None, "2% is timing noise"
    assert fastest_beating(tried(96.0)) == 1


# Reproducer (never remove): a kept tune answered without the rewritten tree, though its rows carry new labels
def test_a_kept_tune_answers_with_the_rewritten_tree(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sut = session(tmp_path)
    sut.expand(re.findall(r"\b(state\d+)\b", sut.describe()))  # a closed state hides its rows, new labels included
    (move,) = sut.list_moves("tile-doall")
    before = set(sut.row_index())
    timed_by_tile_size(monkeypatch, {0: 30.0, 16: 10.0})
    arguments = {"kind": "tile-doall", "labels": list(move.labels), "values": [[16]]}

    reply = answer(sut, "tune_move", arguments, data())

    assert [v.status for v in reply.result.values] == ["now", "kept"]
    made = set(sut.row_index()) - before
    assert made and all(label in reply.result.tree for label in made)


# Reproducer (never remove): tune_move offered set-schedule-gpu, which no phase of the tool applies.
def test_every_kind_tune_move_offers_is_applied_in_a_phase_of_the_tool() -> None:
    kinds = TuneMove.model_json_schema()["properties"]["kind"]["enum"]

    assert [kind for kind in kinds if kind_phases(kind).isdisjoint(TOOL_PHASES["tune_move"])] == []


# Reproducer: a checkpoint restored a timeout verdict forget_stopped_verdicts had dropped, so the
# next measurement read the timeout instead of re-measuring (tactics/tune.py forget_stopped_verdicts).
def test_forget_clears_timeout_verdicts_in_checkpoints_too() -> None:
    def timed_out() -> Any:
        return SimpleNamespace(verdict=SimpleNamespace(error="timeout after 10s (runaway kernel)", timeout_s=10.0))

    live = {"k": timed_out()}
    kept = {"k": timed_out()}
    session = cast("Session", SimpleNamespace(builds=live, first_builds={}, history=[SimpleNamespace(builds=kept)]))
    forget_stopped_verdicts(session, 10)

    assert live["k"].verdict is None
    assert kept["k"].verdict is None


# Reproducer: stopped_reason asserted on a missing baseline time and crashed tune_move
def test_a_stopped_size_without_a_baseline_time_names_it() -> None:
    now = TunedValue(status=TunedValueStatus.NOW, correct=False)

    reason = stopped_reason(10.0, now, budget_bound=False)

    assert "no baseline time" in reason


# Reproducer: forget_stopped_verdicts prefix-matched "timeout after 10s" past its stamp
def test_forget_matches_the_full_limit_stamp(tmp_path: Path) -> None:
    sut = unfused_session_of(three_stages, tmp_path, {"N": 16})
    proper = SimpleNamespace(verdict=failed_verdict(FpMode.STRICT_IEEE, "timeout after 10s (runaway kernel)", 10.0))
    bare = SimpleNamespace(verdict=failed_verdict(FpMode.STRICT_IEEE, "timeout after 10sextra"))
    other = SimpleNamespace(verdict=failed_verdict(FpMode.STRICT_IEEE, "timeout after 100s (runaway kernel)", 100.0))
    sut.builds.update({"proper": proper, "bare": bare, "other": other})  # type: ignore[dict-item]

    forget_stopped_verdicts(sut, 10.0)

    assert proper.verdict is None
    assert bare.verdict is not None and other.verdict is not None
