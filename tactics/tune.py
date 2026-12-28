# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The ``tune_move`` tool on a :class:`~tactics.session.Session`: one move measured at several sizes, the fastest
kept."""

from __future__ import annotations

import time
from collections.abc import Sequence

import dace
import numpy as np

from tactics.answer_models import ProgramReport, TunedValue, TunedValueStatus, TuneResult
from tactics.build.arena import TIMED_BUDGET_S, US_PER_S
from tactics.build.isolation import child_limit, run_limit, timeout_reached
from tactics.records import MoveStatus
from tactics.session import GUARD_MARGIN, Codegen, Session
from tactics.stages.categories import MoveName
from tactics.stages.moves import size_arguments
from tactics.stages.performance import Reference
from tactics.wire import MAX_TUNED_VALUES, MIN_TUNED_VALUES

#: The moves that :func:`tune_move` tries at several sizes.
TUNABLE = frozenset({MoveName.TILE_DOALL, MoveName.TILE_FOR, MoveName.VECTORIZE_DOALL})

#: Early-stop slowdown factor for :func:`tune_move` trials to abort runaway configurations.
TUNE_SLOWER_STOP = 5.0

#: Seconds over its run a measured child gets for its init, its checked call and process start.
TUNE_START_MARGIN_S = 30.0

#: The seconds one call may spend on all sizes. Later sizes are skipped and named, so the call still answers.
TUNE_BUDGET_S = 600.0


def size_limit(now: TunedValue) -> float | None:
    """The time limit of one measured size, or ``None`` when the current program has no time."""
    if now.time_us is None or now.correct is not True:
        return None
    return TUNE_SLOWER_STOP * now.time_us / US_PER_S + TIMED_BUDGET_S + TUNE_START_MARGIN_S


def stopped_reason(limit: float, now: TunedValue, budget_bound: bool) -> str:
    """Why a tuned size was stopped, in the words of its two limits."""
    if budget_bound:
        return f"stopped after {limit:.0f} s: tune_move's {TUNE_BUDGET_S:.0f} s for its sizes ran out"
    if now.time_us is None:
        return f"stopped after {limit:.0f} s: no baseline time for the program as it stands"
    seconds = now.time_us / US_PER_S
    return f"stopped after {limit:.0f} s: over {TUNE_SLOWER_STOP:g}x the {seconds:.3g} s of the program as it stands"


def fastest_beating(tried: Sequence[TunedValue]) -> int | None:
    """The fastest correct value that beats the current program by more than :data:`~tactics.session.GUARD_MARGIN`, or
    ``None``."""
    now = tried[0]
    if now.time_us is None or now.correct is not True:
        return None
    timed = [
        (value.time_us, index)
        for index, value in enumerate(tried)
        if value.status is TunedValueStatus.MEASURED and value.correct is True and value.time_us is not None
    ]
    if not timed:
        return None
    time_us, index = min(timed)
    return index if time_us * GUARD_MARGIN < now.time_us else None


def tune_move(
    session: Session,
    kind: str,
    labels: Sequence[str],
    values: Sequence[Sequence[int]],
    inputs: dict[str, np.ndarray],
    reference: Reference | None,
    codegen: Codegen = Codegen.FIRST,
    scope: str | None = None,
) -> TuneResult:
    """Measure the move ``kind`` at each of ``values`` and the program as it stands, then keep the best.

    Each value is applied, measured at full size and taken back. A failed value is reported. The fastest one that beats
    the current program is applied again and marked ``kept``. Labels and undo history are as if only that move ran.

    :raises RuntimeError: The kept value does not apply again."""
    names = tuple(labels)
    if kind not in TUNABLE or not MIN_TUNED_VALUES <= len(values) <= MAX_TUNED_VALUES:
        reason = (
            f"tune_move takes one of {sorted(TUNABLE)} and {MIN_TUNED_VALUES} to {MAX_TUNED_VALUES} values of its sizes"
        )
        return TuneResult(kind=kind, labels=names, values=[TunedValue(status=TunedValueStatus.ILLEGAL, reason=reason)])
    now = session.performance(inputs, reference, codegen=codegen).structured
    tried = [TunedValue(status=TunedValueStatus.NOW, time_us=now.time_us, correct=now.correct, reason=now.error)]
    own_limit = size_limit(tried[0])
    # a trial is no change of the agent's: it neither takes a rollback away nor moves a label counter on
    history = list(session.history)
    started = time.monotonic()
    with run_limit(TUNE_BUDGET_S):
        for sizes in values:
            left = TUNE_BUDGET_S - (time.monotonic() - started)
            if left <= 0:
                reason = (
                    f"not measured: tune_move's {TUNE_BUDGET_S:.0f} s for its sizes ran out; call it with this size"
                )
                tried.append(TunedValue(sizes=tuple(sizes), status=TunedValueStatus.SKIPPED, reason=reason))
                continue
            before = session.saved()
            try:
                result = session.apply_move(kind, names, scope=scope, **size_arguments(kind, sizes))
            except dace.sdfg.InvalidSDFGError as err:
                session.restore(before)
                session.history[:] = history
                reason = f"the program fails validation: {err}"
                tried.append(TunedValue(sizes=tuple(sizes), status=TunedValueStatus.ILLEGAL, reason=reason))
                continue
            if result.status is not MoveStatus.APPLIED:
                tried.append(
                    TunedValue(
                        sizes=tuple(sizes),
                        status=TunedValueStatus[result.status.name],
                        reason=result.reason,
                    )
                )
                continue
            limit = left if own_limit is None else min(own_limit, left)
            try:
                with child_limit(limit):
                    report = session.performance(inputs, reference, codegen=codegen).structured
            finally:
                session.restore(before)
                session.history[:] = history
                forget_stopped_verdicts(session, limit)
            # a child the call's own deadline cut names less time than the size's limit
            cut = report.timeout_s
            own_cut = own_limit is not None and cut is not None and round(cut) == round(own_limit)
            tried.append(tuned_value(sizes, report, limit, tried[0], budget_bound=not own_cut))
    best = fastest_beating(tried)
    if best is not None:
        result = session.apply_move(kind, names, scope=scope, **size_arguments(kind, tried[best].sizes))
        if result.status is not MoveStatus.APPLIED:
            raise RuntimeError(
                f"tune_move: {kind} at {list(tried[best].sizes)} applied and was taken back, but does not apply "
                f"again: {result.reason}"
            )
        tried[best] = tried[best].model_copy(update={"status": TunedValueStatus.KEPT})
    return TuneResult(kind=kind, labels=names, values=tried)


def tuned_value(
    sizes: Sequence[int], report: ProgramReport, limit: float, now: TunedValue, *, budget_bound: bool
) -> TunedValue:
    """What one tuned size measured. A run its :func:`run_limit` cut is ``stopped`` and never ``failed``."""
    stopped = timeout_reached(report.timeout_s, limit)
    status = (
        TunedValueStatus.STOPPED
        if stopped
        else TunedValueStatus.MEASURED
        if not report.error
        else TunedValueStatus.FAILED
    )
    return TunedValue(
        sizes=tuple(sizes),
        status=status,
        time_us=report.time_us,
        correct=report.correct,
        reason=stopped_reason(limit, now, budget_bound) if stopped else report.error,
    )


def forget_stopped_verdicts(session: Session, limit: float) -> None:
    """Drop kernel verdicts that the limit cut short, from trials and checkpoints too, so no timeout is read later."""
    for build in [*session.builds.values(), *session.first_builds.values()]:
        if build.verdict is not None and timeout_reached(build.verdict.timeout_s, limit):
            build.verdict = None
    for checkpoint in session.history:
        for build in checkpoint.builds.values():
            if build.verdict is not None and timeout_reached(build.verdict.timeout_s, limit):
                build.verdict = None
