# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The tools of the ``schedule`` phase (``TACTICS_SYNC_MODE=manual``): ``list_schedule_moves`` and
``apply_schedule_move`` on a :class:`~tactics.session.Session`. The moves and their static check are
:mod:`tactics.stages.schedule`'s. This module lists them per kernel, gates them, runs the stress check and records
each applied move as a change of the session, which ``rollback``, ``undo_phase`` and a journal's replay take back or
repeat like any other."""

from __future__ import annotations

import hashlib
import shutil
from collections.abc import Sequence
from dataclasses import dataclass

import dace
import numpy as np
from dace.libraries.standard.nodes.external_call import external_calls

from tactics.answer_models import Device, MoveResult
from tactics.records import MoveStatus, Record, Refusal, Refused
from tactics.session import CheckData, Codegen, Session, unknown_kernel
from tactics.stages.categories import MoveName
from tactics.stages.kernel import scheduled_kernel
from tactics.stages.performance import Reference
from tactics.stages.placement import kernel_device
from tactics.stages.schedule import (
    ASSUMED_KINDS,
    SCHEDULE_KINDS,
    SYNC_SCOPES,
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
    unknown_sync,
    violations_text,
)
from tactics.stages.scopes import node_boundary
from tactics.stages.stress import (
    SerialRuns,
    StressOracle,
    digest,
    kept_buffers,
    program_digests,
    serial_reference,
)
from tactics.wire import SCHEDULE_STREAMS, STRESS_RUNS, StressMode


class ScheduleMove(Record):
    """A schedule move, as :func:`apply_schedule_move` takes it back. ``current`` says what its label stands for."""

    kind: str
    labels: tuple[str, ...]
    scope: str
    current: str
    stream: int | None = None
    sync: str | None = None


def lock_refusal(session: Session, name: str) -> Refused | None:
    """Why kernel ``name`` has no schedule moves: the phase is open to GPU kernels and persistent CPU kernels only."""
    if kernel_device(session.kernel(name)) is Device.GPU or session.persistent_of(name):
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
        return [
            ScheduleMove(kind=MoveName.ASSIGN_STREAM, labels=(label,), scope=name, current=text, stream=s)
            for s in others
        ]
    if isinstance(item, Doall):
        return []
    if isinstance(item, SyncNode):
        return [ScheduleMove(kind=MoveName.REMOVE_SYNC, labels=(label,), scope=name, current=text)]
    syncs = ("grid",) if isinstance(item, StageEdge) else ("stream", "device")
    return [ScheduleMove(kind=MoveName.INSERT_SYNC, labels=(label,), scope=name, current=text, sync=s) for s in syncs]


def list_schedule_moves(session: Session, kind: str | None = None, scope: str | None = None) -> list[ScheduleMove]:
    """The schedule moves of every kernel the phase is open to, or of ``scope``. Of ``kind`` or every kind. A listed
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
    verify: StressMode = StressMode.STRESS,
    check: CheckData | None = None,
) -> MoveResult:
    """Apply one schedule move to kernel ``scope``'s scheduled body (``rollback``: take the last change back). It is
    refused, with nothing changed, when its label or arguments do not fit, when :func:`check_happens_before` finds a
    race in the body it leaves, or, with ``verify`` stress and ``check`` data, when the program it leaves does not
    reproduce the serial schedule's outputs in each of :data:`STRESS_RUNS` runs at the check sizes, by the comparison
    :func:`stress_check` names in the answer.

    :param because: Why the ordering stays correct: a schedule move is assumed (:data:`ASSUMED_KINDS`), so the
        agent asserts it, and a move without it is refused.
    :param check: The check sizes' data. ``None`` (a journal's repeat) runs no stress check."""
    names = tuple(labels)
    if session.sync_mode is not SyncMode.MANUAL:
        why = Refused(
            "schedule moves need TACTICS_SYNC_MODE=manual; this run synchronizes automatically.", Refusal.ARGUMENT
        )
        return refused(kind, names, scope, why)
    if kind == MoveName.ROLLBACK:
        return session.undo()
    if kind not in SCHEDULE_KINDS:
        raise ValueError(
            f"no schedule move {kind!r}; the moves are {', '.join(SCHEDULE_KINDS)} and {MoveName.ROLLBACK}"
        )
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
    if sync is not None and sync not in SYNC_SCOPES:
        return refused(kind, names, scope, unknown_sync(sync))
    order = SYNC_SCOPES[sync] if sync is not None else None
    edit = ScheduleEdit(scope, MoveName(kind), names[0], item_text(item), stream, order)
    if (broken := apply_edit(body, edit, items)) is not None:
        return refused(kind, names, scope, broken)
    if found := check_happens_before(body):
        return refused(
            kind, names, scope, Refused(f"the schedule would race: {violations_text(found)}", Refusal.DEPENDENCE)
        )
    edits = (*session.schedule, edit)
    stress = stress_check(session, edits, check) if verify == StressMode.STRESS and check is not None else None
    if stress is not None and stress.refusal:
        return refused(kind, names, scope, Refused(stress.refusal, Refusal.DEPENDENCE))
    with session.atomic():
        session.schedule = edits
        session.sources, session.builds, session.measured, session.kernel_times = {}, {}, None, {}
        done = (
            f"{kind} on {edit.what}"
            + (f" (stream {stream})" if stream is not None else "")
            + (f" (sync {sync})" if sync else "")
            + (f" ({ORACLE_TEXT[stress.oracle]})" if stress is not None and stress.oracle is not None else "")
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


@dataclass(frozen=True, slots=True)
class Runs:
    """What :func:`program_runs` ran: each run's output digest and, when kept, the buffers it left, and the check's
    reference laid out as the program takes its arguments."""

    digests: list[str]
    buffers: list[dict[str, np.ndarray]]
    reference: Reference | None


def program_runs(
    session: Session, edits: tuple[ScheduleEdit, ...], check: CheckData, runs: int, keep: bool
) -> Runs | str:
    """``runs`` runs of the program with the schedule ``edits``, at the check sizes, built on a trial, each run's
    buffers kept when ``keep``, or why it did not build or run."""
    trial = session.trial()
    trial.schedule, trial.sizes, trial.codegen = edits, dict(check.sizes), Codegen.FIRST
    # the trial links the session's prebuilt kernels otherwise, so both schedules would run the same libraries
    trial.sources, trial.builds = {}, {}
    try:
        devices, _, inputs, reference = trial.whole_program_run(check.inputs, check.reference)
        trial.default_builds(ext.name for ext in external_calls(trial.sdfg))
        gpu = Device.GPU in devices.values()
        out_dir = trial.work_dir / "program"
        kept = out_dir / "runs" if keep else None
        if kept is not None:
            kept.mkdir(parents=True)
        digests = program_digests(trial.sdfg, out_dir, inputs, trial.sizes, runs, gpu, kept)
        if isinstance(digests, str):
            return digests
        return Runs(digests, [] if kept is None else [kept_buffers(kept, run) for run in range(runs)], reference)
    finally:
        shutil.rmtree(trial.work_dir, ignore_errors=True)


def serial_key(session: Session, check: CheckData) -> tuple[object, ...]:
    """What the serial schedule's runs depend on: the program version, the persistent kernels, the check sizes, the
    check inputs and the sources the agent wrote."""
    written = hashlib.sha256()
    for name in sorted(session.builds):
        build = session.builds[name]
        if build.written:
            written.update(name.encode())
            for unit in build.source.units:
                written.update(unit.read_bytes())
    return (
        session.program_version,
        tuple(sorted((name, *sorted(tuned.persistent)) for name, tuned in session.tuning.items())),
        tuple(sorted(check.sizes.items())),
        digest(check.inputs),
        written.hexdigest(),
    )


def serial_runs(session: Session, check: CheckData) -> SerialRuns | str:
    """The serial schedule's runs (no schedule move, DaCe's syncs on stream 0), run twice and kept on the session
    while :func:`serial_key` stays, or why they cannot serve as the stress check's oracle."""
    key = serial_key(session, check)
    if session.serial_runs is not None and session.serial_runs.key == key:
        return session.serial_runs
    serial = program_runs(session, (), check, 2, True)
    if isinstance(serial, str):
        return f"the serial schedule does not build or run at the check sizes: {serial}"
    first, second = serial.digests
    if first == second:
        session.serial_runs = SerialRuns(key, StressOracle.BITWISE, first, None)
    elif serial.reference is None:
        return (
            "two runs of the serial schedule differ bit for bit at the check sizes and the task has no oracle "
            "tolerance to compare the schedule within"
        )
    else:
        reference = serial_reference(serial.reference, serial.buffers[0])
        session.serial_runs = SerialRuns(key, StressOracle.TOLERANCE, first, reference)
    return session.serial_runs


#: How the answer of an applied schedule move names the stress check's comparison.
ORACLE_TEXT: dict[StressOracle, str] = {
    StressOracle.BITWISE: "stress: bit for bit against the serial schedule",
    StressOracle.TOLERANCE: "stress: within the oracle tolerance of the serial schedule, whose own two runs differ bit for bit",
}


@dataclass(frozen=True, slots=True)
class Stress:
    """What the stress check found: why it refused the schedule (empty: it passed), and the comparison it used
    (``None``: the serial schedule gave none)."""

    refusal: str
    oracle: StressOracle | None


def stress_check(session: Session, edits: tuple[ScheduleEdit, ...], check: CheckData) -> Stress:
    """The stress check of the program with the schedule ``edits``: it must build, run and, in every one of
    :data:`STRESS_RUNS` runs, match the serial schedule (:func:`serial_runs`) by the oracle the serial runs set."""
    serial = serial_runs(session, check)
    if isinstance(serial, str):
        return Stress(serial, None)
    manual = program_runs(session, edits, check, STRESS_RUNS, serial.oracle == StressOracle.TOLERANCE)
    if isinstance(manual, str):
        return Stress(f"the program does not build or run with this schedule: {manual}", serial.oracle)
    if serial.oracle == StressOracle.BITWISE:
        differing = [run for run, got in enumerate(manual.digests) if got != serial.digest]
        why = "differ bit for bit from the serial schedule"
    else:
        assert serial.reference is not None, "the tolerance oracle keeps the serial run's outputs"
        graded = [serial.reference.mismatched(buffers) for buffers in manual.buffers]
        differing = [run for run, wrong in enumerate(graded) if wrong]
        why = (
            f"differ from the serial schedule beyond the oracle tolerance (rtol {serial.reference.rtol:g}, atol "
            f"{serial.reference.atol:g}) in {sorted({name for wrong in graded for name in wrong})}"
        )
    if differing:
        return Stress(
            f"runs {differing} of {STRESS_RUNS} {why} at the check sizes: a race the static check missed",
            serial.oracle,
        )
    return Stress("", serial.oracle)
