# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The tools of the ``schedule`` phase (``TACTICS_SYNC_MODE=manual``): ``list_schedule_moves`` and
``apply_schedule_move`` on a :class:`~tactics.session.Session`. The moves and their static check are
:mod:`tactics.stages.schedule`'s; this module lists them per kernel, gates them, runs the stress check and records
each applied move as a change of the session, which ``rollback``, ``undo_phase`` and a journal's replay take back or
repeat like any other."""

from __future__ import annotations

import shutil
from collections.abc import Sequence
from typing import Literal

import dace
from dace.libraries.standard.nodes.external_call import external_calls

from tactics.records import MoveStatus, Record, Refusal, Refused
from tactics.session import CheckData, MoveResult, Session, unknown_kernel
from tactics.stages.kernel import scheduled_kernel
from tactics.stages.moves import ROLLBACK
from tactics.stages.placement import kernel_device
from tactics.stages.schedule import (
    ASSIGN_STREAM,
    ASSUMED_KINDS,
    INSERT_SYNC,
    MARK_NOWAIT,
    REMOVE_SYNC,
    SCHEDULE_KINDS,
    Doall,
    Item,
    ScheduleEdit,
    StageEdge,
    SyncMode,
    SyncNode,
    apply_edit,
    check_happens_before,
    item_text,
    schedule_items,
    stream_of,
    violations_text,
)
from tactics.stages.scopes import node_boundary
from tactics.stages.stress import program_digests
from tactics.wire import SCHEDULE_STREAMS, STRESS_RUNS

#: ``apply_schedule_move``'s check: ``stress`` runs the program :data:`STRESS_RUNS` times against the serial schedule.
StressMode = Literal["stress", "none"]


class ScheduleMove(Record):
    """A schedule move, as :func:`apply_schedule_move` takes it back; ``current`` says what its label stands for."""

    kind: str
    labels: tuple[str, ...]
    scope: str
    current: str
    stream: int | None = None
    sync: str | None = None


def lock_refusal(session: Session, name: str) -> Refused | None:
    """Why kernel ``name`` has no schedule moves: the phase is open to GPU kernels and persistent CPU kernels only."""
    if kernel_device(session.kernel(name)) == "gpu" or session.persistent_of(name):
        return None
    return Refused(
        f"{name} runs on the CPU without a persistent run: the schedule phase orders GPU streams and the stages of "
        "persistent kernels only (persistent-kernel in the phase scopes makes one).",
        Refusal.ARGUMENT,
    )


def scheduled_body(session: Session, name: str) -> dace.SDFG:
    """Kernel ``name``'s body as its unit is rendered from, the schedule moves so far applied."""
    ext = session.kernel(name)
    return scheduled_kernel(ext, node_boundary(ext), session.persistent_of(name), session.schedule_of(name))


def item_moves(name: str, label: str, item: Item) -> list[ScheduleMove]:
    """The moves on ``item`` of kernel ``name``, listed under ``label``."""
    text = item_text(item)
    if isinstance(item, Doall) and not item.persistent:
        others = [s for s in range(SCHEDULE_STREAMS) if s != stream_of(item.entry)]
        return [ScheduleMove(kind=ASSIGN_STREAM, labels=(label,), scope=name, current=text, stream=s) for s in others]
    if isinstance(item, Doall):
        nowait = item.entry.map.omp_nowait
        return [] if nowait else [ScheduleMove(kind=MARK_NOWAIT, labels=(label,), scope=name, current=text)]
    if isinstance(item, SyncNode):
        return [ScheduleMove(kind=REMOVE_SYNC, labels=(label,), scope=name, current=text)]
    syncs = ("grid",) if isinstance(item, StageEdge) else ("stream", "device")
    return [ScheduleMove(kind=INSERT_SYNC, labels=(label,), scope=name, current=text, sync=s) for s in syncs]


def list_schedule_moves(session: Session, kind: str | None = None, scope: str | None = None) -> list[ScheduleMove]:
    """The schedule moves of every kernel the phase is open to, or of ``scope``; of ``kind`` or every kind. A listed
    move is a candidate: :func:`apply_schedule_move` checks it.

    :raises ValueError: ``scope`` names no kernel, or one the phase is not open to."""
    kernels = session.kernels()
    if scope is not None and scope not in kernels:
        raise ValueError(unknown_kernel((scope,), kernels))
    names = [scope] if scope is not None else [n for n in kernels if lock_refusal(session, n) is None]
    if scope is not None and (locked := lock_refusal(session, scope)) is not None:
        raise ValueError(locked)
    listed = [
        move
        for name in names
        for label, item in schedule_items(scheduled_body(session, name)).items()
        for move in item_moves(name, label, item)
    ]
    return [move for move in listed if kind is None or move.kind == kind]


def refused(
    kind: str, labels: tuple[str, ...], scope: str | None, why: Refused, status: MoveStatus = MoveStatus.ILLEGAL
) -> MoveResult:
    return MoveResult(status=status, kind=kind, labels=labels, reason=str(why), scope=scope, refusal=why.refusal)


def apply_schedule_move(
    session: Session,
    kind: str,
    labels: Sequence[str],
    scope: str | None = None,
    stream: int | None = None,
    sync: str | None = None,
    because: str = "",
    verify: StressMode = "stress",
    check: CheckData | None = None,
) -> MoveResult:
    """Apply one schedule move to kernel ``scope``'s scheduled body (``rollback``: take the last change back). It is
    refused, with nothing changed, when its label or arguments do not fit, when :func:`check_happens_before` finds a
    race in the body it leaves, or, with ``verify`` stress and ``check`` data, when the program it leaves does not
    reproduce the serial schedule's outputs bit for bit in each of :data:`STRESS_RUNS` runs at the check sizes.

    :param because: Why the ordering stays correct: a schedule move is assumed (:data:`ASSUMED_KINDS`), so the
        agent asserts it, and a move without it is refused.
    :param check: The check sizes' data; ``None`` (a journal's repeat) runs no stress check."""
    names = tuple(labels)
    if session.sync_mode is not SyncMode.MANUAL:
        why = Refused(
            "schedule moves need TACTICS_SYNC_MODE=manual; this run synchronizes automatically.", Refusal.ARGUMENT
        )
        return refused(kind, names, scope, why)
    if kind == ROLLBACK:
        return session.undo()
    if kind not in SCHEDULE_KINDS:
        raise ValueError(f"no schedule move {kind!r}; the moves are {', '.join(SCHEDULE_KINDS)} and {ROLLBACK}")
    if kind in ASSUMED_KINDS and not because.strip():
        why = Refused(f"{kind} is an assumed move: say why the ordering stays correct (because).", Refusal.ARGUMENT)
        return refused(kind, names, scope, why)
    kernels = session.kernels()
    if scope is None:
        return refused(
            kind, names, scope, Refused(f"{kind} takes scope, one of the kernels {sorted(kernels)}.", Refusal.ARGUMENT)
        )
    if scope not in kernels:
        return refused(kind, names, scope, unknown_kernel((scope,), kernels), MoveStatus.NOT_FOUND)
    if (locked := lock_refusal(session, scope)) is not None:
        return refused(kind, names, scope, locked)
    if len(names) != 1:
        return refused(kind, names, scope, Refused(f"{kind} takes one label, not {len(names)}.", Refusal.ARGUMENT))
    body = scheduled_body(session, scope)
    items = schedule_items(body)
    item = items.get(names[0])
    if item is None:
        why = Refused(
            f"{scope} has no schedule item {names[0]}; list_schedule_moves names them.", Refusal.UNKNOWN_LABEL
        )
        return refused(kind, names, scope, why, MoveStatus.NOT_FOUND)
    edit = ScheduleEdit(scope, kind, names[0], item_text(item), stream, sync)
    if (broken := apply_edit(body, edit, items)) is not None:
        return refused(kind, names, scope, broken)
    if found := check_happens_before(body):
        return refused(
            kind, names, scope, Refused(f"the schedule would race: {violations_text(found)}", Refusal.DEPENDENCE)
        )
    edits = (*session.schedule, edit)
    if verify == "stress" and check is not None and (wrong := stress_refusal(session, edits, check)):
        return refused(kind, names, scope, Refused(wrong, Refusal.DEPENDENCE))
    with session.atomic():
        session.schedule = edits
        session.sources, session.builds, session.measured, session.kernel_times = {}, {}, None, {}
        done = (
            f"{kind} on {edit.what}"
            + (f" (stream {stream})" if stream is not None else "")
            + (f" (sync {sync})" if sync else "")
        )
        return session.recorded(
            MoveResult(
                status=MoveStatus.APPLIED,
                kind=kind,
                labels=names,
                reason=done,
                scope=scope,
                warning=f"assumes: {because.strip()}",
            )
        )


def program_runs(session: Session, edits: tuple[ScheduleEdit, ...], check: CheckData, runs: int) -> list[str] | str:
    """The output digests of ``runs`` runs of the program with the schedule ``edits``, at the check sizes, built on a
    trial; or why it did not build or run."""
    trial = session.trial()
    trial.schedule, trial.sizes, trial.codegen = edits, dict(check.sizes), "first"
    # the trial links the session's prebuilt kernels otherwise, so both schedules would run the same libraries
    trial.sources, trial.builds = {}, {}
    try:
        devices, _, inputs, _ = trial.whole_program_run(check.inputs, None)
        trial.default_builds(ext.name for ext in external_calls(trial.sdfg))
        gpu = "gpu" in devices.values()
        return program_digests(trial.sdfg, trial.work_dir / "program", inputs, trial.sizes, runs, gpu)
    finally:
        shutil.rmtree(trial.work_dir, ignore_errors=True)


def stress_refusal(session: Session, edits: tuple[ScheduleEdit, ...], check: CheckData) -> str:
    """Why the program with the schedule ``edits`` is refused by the stress check, or ``""``: it must build, run and
    match the serial schedule (no schedule move, DaCe's syncs on stream 0) bit for bit in every one of
    :data:`STRESS_RUNS` runs."""
    key = (session.program_version, session.persistent, tuple(sorted(check.sizes.items())))
    if session.serial_digest is None or session.serial_digest[0] != key:
        serial = program_runs(session, (), check, 1)
        if isinstance(serial, str):
            return f"the serial schedule does not build or run at the check sizes: {serial}"
        session.serial_digest = (key, serial[0])
    want = session.serial_digest[1]
    manual = program_runs(session, edits, check, STRESS_RUNS)
    if isinstance(manual, str):
        return f"the program does not build or run with this schedule: {manual}"
    differing = [run for run, got in enumerate(manual) if got != want]
    if differing:
        return (
            f"runs {differing} of {STRESS_RUNS} differ bit for bit from the serial schedule at the check sizes: "
            "a race the static check missed"
        )
    return ""
