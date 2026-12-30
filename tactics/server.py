# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A :class:`~tactics.session.Session` in its own process, controlled over a pipe.

The caller never forks, and a crash in generated code ends only this process. The HPCAgent-Bench plugin serves each
episode with one. HPCAgent-Bench is imported when a session starts.

A caller can stop a building or running call (:data:`STOP_SIGNAL`). The session keeps what it built and measured."""

from __future__ import annotations

import contextlib
import functools
import hashlib
import multiprocessing
import os
import shutil
import signal
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Collection, Mapping, Sequence
from multiprocessing.connection import Connection
from multiprocessing.util import Finalize
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from dace.libraries.standard.nodes.external_call import external_calls
from pydantic import BaseModel

from tactics.answer_models import (
    BatchResult,
    BatchStatus,
    Device,
    Legality,
    Move,
    MoveKind,
    MoveResult,
    Performance,
    PhaseStep,
    Reach,
    Restored,
    StepStatus,
    TuneResult,
)
from tactics.bench_data import (
    HALF_REPS,
    Setup,
    check_data,
    distributed_arguments,
    half_availability,
    half_data,
    reference_sources,
    required_kernel,
    session_data,
    size_rung,
)
from tactics.build.isolation import (
    CHILD_PLACEMENT,
    SEAL_KEEP_ENV,
    apply_offload_env,
    bind_children_memory,
    restrict_cpus,
)
from tactics.build.pipelines import PipelineIr
from tactics.build.toolchain import Backend
from tactics.corpus.bench import CORPUS_DATATYPE, preset_sizes
from tactics.pass_phase import advance_pass_phase, apply_pass_move, list_pass_moves, set_pipeline, view_ir
from tactics.records import CRASHES, KernelStatus, MoveStatus, Name, Record
from tactics.schedule_phase import apply_schedule_move, list_schedule_moves
from tactics.session import (
    CheckData,
    Codegen,
    KernelDone,
    KernelFocus,
    KernelOutcome,
    PlaceResult,
    Session,
    Stopped,
)
from tactics.stages.canonicalize import Targets
from tactics.stages.categories import MOVES, Group, MoveName, switched_off
from tactics.stages.expand import gpu_backend
from tactics.stages.finalize import BenchTarget, Final
from tactics.stages.moves import (
    DEVICE_KINDS,
    RUN_ON_KINDS,
    move_kinds,
)
from tactics.stages.performance import Reference
from tactics.stages.phases import PhaseName
from tactics.stages.requests import Example, RequestResult, RequestStatus
from tactics.tune import tune_move
from tactics.wire import TOOLS, Effect, Measure, Stage, StressMode, VerifyMode

if TYPE_CHECKING:
    from hpcagent_bench.harness.judge_scheduler import DeviceSlot


class AppliedLine(BaseModel):
    """One line of ``applied_moves.jsonl``: a graded library, its digest, and the moves that made it."""

    library: str
    sha256: str
    moves: list[MoveResult]
    kernels: dict[str, str]
    device_code: bool


def finalize(session: Session) -> Final:
    """The session's program assembled into the folder the judge and the agent share, one folder per session."""
    from hpcagent_bench.harness.sandbox import shared_dir

    folder = Path(session.shared_root or shared_dir()) / "tactics" / session.work_dir.name
    folder.mkdir(parents=True, exist_ok=True)
    # a folder per finalize: a grade still copying an earlier library must not read this one
    final = session.finalize(Path(tempfile.mkdtemp(prefix="final-", dir=folder)))
    # every score and submit finalizes first, so each graded library's moves are on record beside it
    digest = hashlib.sha256(final.library.read_bytes()).hexdigest()
    line = AppliedLine(
        library=str(final.library),
        sha256=digest,
        moves=list(session.applied),
        kernels=final.kernels,
        device_code=bool(final.device_source),
    )
    with (folder / "applied_moves.jsonl").open("a", encoding="utf-8") as log:
        log.write(line.model_dump_json() + "\n")
    return final


def has_kernels(session: Session) -> bool:
    return bool(external_calls(session.sdfg))


def is_placed(session: Session) -> bool:
    return session.unplaced is not None


#: Why a scope is refused: the kernels are placed, and a scope changes which kernels there are.
SCOPES_FIXED = "the kernels are placed: scopes are fixed; roll the placement back to change them"
#: Why run_defaults moves or finish is refused once kernels exist: their defaults run on the whole program.
MOVES_CLOSED = "the program has kernels: the defaults of moves and finish are closed; undo_phase back to structured"


def until(closed: Callable[[Session], bool], why: str, call: Callable[..., object]) -> Callable[..., object]:
    """``call``, refused with ``why`` while ``closed`` holds of the session."""

    @functools.wraps(call)
    def run(session: Session, **arguments: object) -> object:
        if closed(session):
            raise ValueError(why)
        return call(session, **arguments)

    return run


def authored_kinds(session: Session) -> list[MoveKind]:
    """The catalogue's moves as ``list_move_kinds`` names them. None when ``authored`` is off."""
    if Group.AUTHORED in session.disabled_moves:
        return []
    return [
        MoveKind(
            kind=m.kind,
            rows=m.row_kinds(),
            runs=m.transformation.__name__,
            does=m.text,
            category=Group.AUTHORED,
            device="both",
            reach=Reach.BOTH,
            legality=Legality.ASSUMED,
        )
        for m in session.authored.values()
    ]


def kinds_offered(
    disabled: frozenset[str], gpu: bool, phases: Collection[PhaseName], backend: Backend
) -> list[MoveKind]:
    """The move kinds a session can run: switched-off moves, GPU moves without a GPU target, moves for other hardware
    and moves of other phases are left out. ``scripts/gen_moves_doc.py`` lists the same."""
    return [
        kind
        for kind in move_kinds()
        if switched_off(kind.kind, disabled) is None
        and (gpu or kind.device is not Device.GPU)
        and MOVES[kind.kind].backend in (None, backend)
        and not kind_phases(kind.kind).isdisjoint(phases)
    ]


def offered_kinds(session: Session) -> list[MoveKind]:
    """The move kinds ``session`` can run (:func:`kinds_offered`)."""
    return kinds_offered(session.disabled_moves, session.targets.gpu, session.agent_phases, gpu_backend())


def may_have_changed(result: object) -> bool:
    """Whether a result may have changed the program. A tree, a listing or an error cannot."""
    if isinstance(result, MoveResult):
        return result.status is MoveStatus.APPLIED
    if isinstance(result, PlaceResult):
        return result.status is MoveStatus.APPLIED
    if isinstance(result, KernelOutcome):
        return result.status is KernelStatus.OK or result.status is KernelStatus.UNCHECKED
    if isinstance(result, PhaseStep):
        return result.status is StepStatus.MOVED
    if isinstance(result, BatchResult):
        return result.status is BatchStatus.APPLIED
    # a focus or a done kernel changes where the kernel phase stands, which a rebuild repeats
    return isinstance(result, (TuneResult, Restored, KernelFocus, KernelDone))


def listed_moves(
    session: Session, kind: str | None = None, scope: str | None = None, labels: Sequence[str] | None = None
) -> list[Move]:
    """:meth:`~tactics.session.Session.list_moves` without the moves of phases the agent skips. In the scoped phase, a
    missing ``scope`` means every kernel."""
    everywhere = scope is None and session.phase is PhaseName.SCOPED
    scopes: list[str | None] = [*session.kernels()] if everywhere else [scope]
    return [
        move
        for each in scopes
        for move in Session.list_moves(session, kind, each, labels)
        if not kind_phases(move.kind).isdisjoint(session.agent_phases)
    ]


def with_tree(
    call: Callable[..., MoveResult | BatchResult | TuneResult],
) -> Callable[..., MoveResult | BatchResult | TuneResult]:
    """``call`` whose applied answer also holds the rewritten subtree. It keeps the signature, which checks the
    arguments."""

    @functools.wraps(call)
    def answered(session: Session, **arguments: object) -> MoveResult | BatchResult | TuneResult:
        result = call(session, **arguments)
        return result.model_copy(update={"tree": session.changed_tree()}) if may_have_changed(result) else result

    return answered


def run_defaults(session: Session, stage: Stage) -> object:
    if stage in (Stage.MOVES, Stage.FINISH) and has_kernels(session):
        raise ValueError(MOVES_CLOSED)
    return session.run_defaults(stage)


def listed_kinds(session: Session) -> list[MoveKind]:
    """Every move kind ``list_move_kinds`` lists: the built-in ones and the user catalogue's."""
    return offered_kinds(session) + authored_kinds(session)


def applied_moves(session: Session) -> list[MoveResult]:
    """The moves the session applied, oldest first."""
    return session.applied


def unmeasured(session: Session, measure: Measure = Measure.CORRECTNESS) -> None:
    """No direct answer. ``get_performance`` answers the measurement that :func:`timed_call` takes afterwards at
    ``measure``."""
    return None


def set_llvm_pipeline(session: Session, passes: str) -> MoveResult:
    """The session's LLVM pipeline set to ``passes``."""
    return set_pipeline(session, PipelineIr.LLVM, passes)


def set_mlir_pipeline(session: Session, pipeline: str) -> MoveResult:
    """The session's MLIR pipeline set to ``pipeline``."""
    return set_pipeline(session, PipelineIr.MLIR, pipeline)


def request_named_transformation(
    session: Session, name: str, description: str, rows: list[str], examples: Sequence[Example | Mapping[str, str]]
) -> RequestResult:
    """The transformation ``name`` recorded for the authoring step. The program is unchanged."""
    return session.request_transformation(
        name,
        description,
        rows,
        examples,
        reference="\n".join(
            [*(reference_sources(session.bench.kernel) if session.bench is not None else ()), session.printed_bodies()]
        ),
    )


def advanced_phase(session: Session, no_requests: str | None = None) -> PhaseStep:
    """The next phase. ``no_requests`` passed the request question (:func:`phase_refusal`), and the journal keeps it."""
    return session.next_phase()


#: Tool -> the session call it makes, the tool's validated arguments passed as keywords.
CALLS: dict[str, Callable[..., object]] = {
    "get_cpf": Session.cpf,
    "view_tree": Session.view,
    "get_work_depth": Session.work_depth,
    "list_move_kinds": listed_kinds,
    "list_moves": listed_moves,
    "apply_move": with_tree(Session.apply_move),
    "apply_moves": with_tree(Session.apply_moves),
    "applied_moves": applied_moves,
    "run_defaults": run_defaults,
    "set_scope": until(is_placed, SCOPES_FIXED, Session.set_scope),
    "unset_scope": until(is_placed, SCOPES_FIXED, Session.unset_scope),
    "list_scope_moves": Session.list_scope_moves,
    "advance_phase": advanced_phase,
    "undo_phase": Session.prev_phase,
    "return_to_phase": Session.goto_phase,
    "apply_scope_move": with_tree(Session.apply_move),
    "finalize_scope": Session.finalize_scope,
    "list_schedule_moves": list_schedule_moves,
    "apply_schedule_move": apply_schedule_move,
    "list_kernels": Session.list_kernels,
    "focus_kernel": Session.focus_kernel,
    "write_kernel": Session.write_kernel,
    "time_kernel": Session.time_kernel,
    "done_kernel": Session.done_kernel,
    "get_performance": unmeasured,
    "tune_move": with_tree(tune_move),
    "set_llvm_passes": set_llvm_pipeline,
    "set_mlir_passes": set_mlir_pipeline,
    "view_ir": view_ir,
    "list_pass_moves": list_pass_moves,
    "apply_pass_move": apply_pass_move,
    "advance_pass_phase": advance_pass_phase,
    "request_transformation": request_named_transformation,
    "finalize": finalize,
}


def wants_check(tool: str, arguments: Mapping[str, Any], timed: bool) -> bool:
    """Whether the call checks the program: ``apply_moves`` or ``apply_schedule_move`` with ``verify`` other than
    ``none``. A rollback and a rebuild never check."""
    if tool == "apply_schedule_move":
        return (
            timed
            and arguments.get("kind") != MoveName.ROLLBACK
            and arguments.get("verify", StressMode.STRESS) != StressMode.NONE
        )
    return tool == "apply_moves" and timed and arguments.get("verify", VerifyMode.BATCH) != VerifyMode.NONE


def parse_measure(arguments: Mapping[str, Any]) -> Measure:
    """The ``measure`` a call asks for (:attr:`Measure.CORRECTNESS` when absent). Any other spelling is refused."""
    measure = arguments.get("measure", Measure.CORRECTNESS)
    try:
        return Measure(measure)
    except ValueError as err:
        raise ValueError(f"measure takes {', '.join(Measure)}, not {measure!r}") from err


def wants_half(tool: str, arguments: Mapping[str, Any], timed: bool) -> bool:
    """Whether the call measures at half sizes, which need :func:`half_data` first."""
    return tool == "get_performance" and timed and parse_measure(arguments) is Measure.HALF


class Trait(Name):
    """What a tool's call does or needs beside the program (:data:`TOOL_DATA`)."""

    #: Its answer carries :meth:`~tactics.session.Session.performance`. A move answers at once and is measured on request.
    TIMED = "timed"
    #: These calls build or run code, so they hold a device slot and a leaving client stops them.
    MEASURING = "measuring"
    #: It measures inside the call itself, so it takes the bench's data as arguments.
    TAKES_DATA = "takes_data"
    #: It measures on the bench's data the session keeps (its sizes and the kernel probes' inputs).
    LOADS_DATA = "loads_data"
    #: It hands the session agent code (a kernel, or a request's examples): every child from then on is sealed.
    AGENT_CODE = "agent_code"


#: The traits of each tool that has one.
TOOL_DATA: dict[str, frozenset[Trait]] = {
    "write_kernel": frozenset({Trait.TIMED, Trait.MEASURING, Trait.AGENT_CODE}),
    "get_performance": frozenset({Trait.TIMED, Trait.MEASURING}),
    "finalize": frozenset({Trait.MEASURING}),
    "tune_move": frozenset({Trait.MEASURING, Trait.TAKES_DATA}),
    "time_kernel": frozenset({Trait.MEASURING, Trait.LOADS_DATA}),
    "apply_moves": frozenset({Trait.MEASURING}),
    "apply_schedule_move": frozenset({Trait.MEASURING}),
    "request_transformation": frozenset({Trait.AGENT_CODE}),
}


def tools_with(trait: Trait) -> frozenset[str]:
    """The tools of :data:`TOOL_DATA` with ``trait``."""
    return frozenset(tool for tool, traits in TOOL_DATA.items() if trait in traits)


TIMED = tools_with(Trait.TIMED)
MEASURING = tools_with(Trait.MEASURING)
TAKES_DATA = tools_with(Trait.TAKES_DATA)
LOADS_DATA = tools_with(Trait.LOADS_DATA)
AGENT_CODE_TOOLS = tools_with(Trait.AGENT_CODE)


def needs_data(tool: str, arguments: Mapping[str, Any], timed: bool) -> bool:
    """Whether a call needs the bench data: it measures, or it is an ``apply_moves`` that checks."""
    if tool in TAKES_DATA or tool in TIMED or tool in LOADS_DATA:
        return True
    return wants_check(tool, arguments, timed)


def loads_session_data(tool: str, arguments: Mapping[str, Any], timed: bool) -> bool:
    """Whether ``serve`` loads data at the session sizes. ``get_performance`` needs it only at ``full``."""
    if tool != "get_performance":
        return True
    return timed and parse_measure(arguments) is Measure.FULL


#: Tools that change the program. A failed call leaves it unchanged. A fresh session repeats them to rebuild it.
CHANGING = frozenset(name for name, tool in TOOLS.items() if tool.effect is not Effect.READ) - {"finalize"}

#: The feedback builds each kernel with stage 5's first configuration, which is cheap enough to repeat. The sweep stays
#: with finalize.
FEEDBACK_CODEGEN = Codegen.FIRST

#: Seconds a closing session process gets before it is terminated.
CLOSE_TIMEOUT_S = 5.0

#: Seconds one tool call may take. It is below the agents' own limit of 1800 s, so the agent reads why.
TOOL_TIMEOUT_S = 1500.0

#: How often a waiting caller looks for its client and the session's answer.
POLL_S = 0.25

#: Seconds a stopped call gets to answer before its session is ended (a long NumPy call takes signals when it returns).
STOP_GRACE_S = 30.0

#: What asks a session process to stop its call.
STOP_SIGNAL = signal.SIGUSR1


class Reply(Record):
    """The answer of one call: the result and, for a timed tool, the performance, or ``error``. ``stopped``: the session
    keeps what it did. ``ended``: the process is gone. ``forced_moves`` counts moves forced past a check."""

    result: Any = None
    performance: Performance | None = None
    error: str = ""
    stopped: bool = False
    ended: bool = False
    forced_moves: int | None = None


def start(setup: Setup, codegen: Codegen = Codegen.SWEEP) -> tuple[Session, dict[str, np.ndarray], Reference]:
    """The canonicalized session of ``setup``'s kernel, and the data its whole program runs on."""
    session = started_session(setup, codegen)
    return session, *session_data(setup, session)


def started_session(setup: Setup, codegen: Codegen = Codegen.SWEEP) -> Session:
    """The canonicalized session of the kernel of ``setup``, without data. Scopes, placement and ``codegen`` run on
    defaults.

    :raises LookupError: No program of the kernel, or none in the graded datatype."""
    from hpcagent_bench import config
    from hpcagent_bench.support.bindings.contract import graded_datatype

    kernel = required_kernel(setup.kernel)
    graded = graded_datatype(kernel.spec, setup.datatype)
    if graded != graded_datatype(kernel.spec, CORPUS_DATATYPE):  # the programs are built in it (CorpusKernel.program)
        raise LookupError(
            f"the judge grades {setup.kernel!r} in {graded}, and Tactics starts from its {CORPUS_DATATYPE} program; "
            f"set the bench's service.datatype to {CORPUS_DATATYPE}"
        )
    session = Session(
        kernel.to_sdfg(),
        Targets(gpu=setup.gpu),
        sizes=preset_sizes(kernel, size_rung(setup.preset)),
        codegen=codegen,
        settings=setup.settings,
    )
    session.bench = BenchTarget(
        kernel.short_name, setup.datatype, setup.gpu, {ours: bench for bench, ours in kernel.renames().items()}
    )
    if config.current().mpi.grade_distributed:
        session.distributed = distributed_arguments(kernel.short_name)
    session.shared_root = setup.shared_root
    session.canonicalize()
    session.enter_first_phase()
    return session


def stopped_text(tool: str, timeout_s: float) -> str:
    """What the agent reads when ``tool`` ran out of its budget: nothing was lost, and repeating it continues."""
    return (
        f"{tool} ran out of its {timeout_s:.0f} s budget and stopped. Your moves are kept, and every kernel it already "
        "built and measured is cached: call it again to go on from there."
    )


def failure(err: BaseException) -> Reply:
    return Reply(error=f"{type(err).__name__}: {err}")


def move_text(arguments: dict[str, Any]) -> str:
    """How an answer names the move ``apply_move`` was called with: its kind and labels."""
    return f"{arguments['kind']} on {', '.join(arguments['labels'])}"


def applied(tool: str, reply: Reply) -> bool:
    """Whether ``reply`` changed the program or the requests. A recorded request counts, because a rebuilt session must
    hold it."""
    if reply.error:
        return False
    if tool == "run_defaults" and not isinstance(reply.result, PlaceResult):
        return True
    if isinstance(reply.result, RequestResult):
        return reply.result.status is RequestStatus.RECORDED
    return may_have_changed(reply.result)


def timed_call(
    session: Session,
    tool: str,
    arguments: dict[str, Any],
    data: tuple[dict[str, np.ndarray], Reference | None] | None,
    timed: bool = True,
    setup: Setup | None = None,
) -> Reply:
    """The result of ``tool``, with its performance when timed. A stop during the measurement keeps the result.

    :param timed: False for a rebuild: nobody reads the performance.
    :param setup: The kernel of the session, used to load ``correctness`` and ``half`` data."""
    if tool in TAKES_DATA:
        if data is None:
            raise LookupError(f"{tool} measures, so its data must be loaded first")
        arguments = {**arguments, "inputs": data[0], "reference": data[1], "codegen": FEEDBACK_CODEGEN}
    result = CALLS[tool](session, **arguments)
    if tool == "get_cpf" and setup is not None and isinstance(result, str):
        if line := half_availability(setup):
            result = f"{result}\n{line}"
    if tool not in TIMED or not timed:
        return Reply(result=result)
    if tool == "get_performance":
        return timed_performance(session, arguments, data, setup)
    if data is None:
        raise LookupError(f"{tool} is timed, so its data must be loaded first")
    try:
        performance = session.performance(*data, codegen=FEEDBACK_CODEGEN)
        return Reply(result=result, performance=performance)
    except Stopped:
        return Reply(result=result)


def timed_performance(
    session: Session,
    arguments: dict[str, Any],
    data: tuple[dict[str, np.ndarray], Reference | None] | None,
    setup: Setup | None,
) -> Reply:
    """The answer of ``get_performance``. ``correctness`` (default) builds and runs once at check sizes. ``half`` adds
    times at half sizes. ``full`` times at session sizes, as ``score`` grades."""
    measure = parse_measure(arguments)
    if measure is Measure.FULL:
        if data is None:
            raise LookupError("get_performance is timed, so its data must be loaded first")
        performance = session.performance(*data, codegen=FEEDBACK_CODEGEN)
        return Reply(result=session.keep_fastest(performance.structured, Measure.FULL), performance=performance)
    if measure is Measure.HALF:
        if setup is None:
            raise LookupError("get_performance is timed, so its data must be loaded first")
        inputs, reference, sizes = half_data(setup, session)
        performance = session.performance(inputs, reference, HALF_REPS, FEEDBACK_CODEGEN, sizes=sizes)
        return Reply(result=session.keep_fastest(performance.structured, Measure.HALF), performance=performance)
    if setup is None:
        raise LookupError("get_performance is timed, so its data must be loaded first")
    check = check_data(setup, session)
    return Reply(result=None, performance=session.correctness(check.inputs, check.reference, check.sizes))


#: The phases of each tool, from :data:`tactics.wire.TOOLS`. A tool not listed works in every phase.
TOOL_PHASES: dict[str, frozenset[PhaseName]] = {name: tool.phases for name, tool in TOOLS.items() if tool.phases}
#: The ``run_defaults`` stages of each phase.
STAGE_PHASES: dict[str, PhaseName] = {
    Stage.MOVES: PhaseName.STRUCTURED,
    Stage.FINISH: PhaseName.STRUCTURED,
    Stage.SCOPES: PhaseName.SCOPES,
    Stage.PLACEMENT: PhaseName.SCOPES,
}
#: The move kinds of the scopes phase. Every other move with a ``scope`` belongs to the scoped phase.
SCOPES_PHASE_KINDS = frozenset(
    {MoveName.SET_SCHEDULE_CPU, MoveName.SET_SCHEDULE_GPU, MoveName.PERSISTENT_KERNEL, *RUN_ON_KINDS}
)


def kind_phases(kind: str) -> frozenset[PhaseName]:
    """The phases whose tools apply ``kind``."""
    if kind in SCOPES_PHASE_KINDS:
        return frozenset({PhaseName.SCOPES})
    if kind in DEVICE_KINDS or kind == MoveName.SET_FP_MODE:
        return frozenset({PhaseName.SCOPED})
    # a user kind has no row of the table
    if kind in MOVES and MOVES[kind].reach is Reach.PROGRAM:
        return frozenset({PhaseName.STRUCTURED})
    if kind == MoveName.ROLLBACK:
        return frozenset({PhaseName.STRUCTURED, PhaseName.SCOPES, PhaseName.SCOPED})
    return frozenset({PhaseName.STRUCTURED, PhaseName.SCOPED})


def apply_moves_refusal(session: Session, moves: object) -> str | None:
    """Why one of the ``apply_move`` calls ``moves`` names cannot run in the session's phase, the first one, or
    ``None``."""
    refusals = (
        (phase_refusal(session, "apply_move", move) for move in moves if isinstance(move, Mapping))
        if isinstance(moves, list)
        else ()
    )
    return next((f"move {i}: {why}" for i, why in enumerate(refusals) if why), None)


def run_defaults_refusal(session: Session, stage: str) -> str | None:
    """Why the ``run_defaults`` ``stage`` cannot run in the session's phase (no stage, or another phase's), or
    ``None``."""
    phase, home = session.phase, STAGE_PHASES.get(stage)
    if home is None:
        return f"run_defaults {stage} is not a stage of the phase {phase}"
    if home is not phase:
        return (
            f"run_defaults {stage} is a stage of the phase {home.value}; this kernel is in the phase {phase}: "
            "call advance_phase or undo_phase"
        )
    return None


def phase_refusal(session: Session, tool: str, arguments: Mapping[str, Any]) -> str | None:
    """Why ``tool`` cannot run in the session's phase, or ``None``."""
    phase = session.phase
    allowed = TOOL_PHASES.get(tool)
    if allowed is not None and phase not in allowed:
        names = ", ".join(sorted(p.value for p in allowed))
        return f"{tool} is a tool of the phase {names}; this kernel is in the phase {phase}: call advance_phase or undo_phase"
    if tool == "advance_phase":
        return session.requests_refusal(arguments.get("no_requests"))
    if tool == "apply_moves":
        return apply_moves_refusal(session, arguments.get("moves"))
    kind, scoped = str(arguments.get("kind") or ""), arguments.get("scope") is not None
    if tool == "run_defaults":
        return run_defaults_refusal(session, str(arguments.get("stage")))
    if tool in ("apply_move", "tune_move") and kind_phases(kind).isdisjoint(session.agent_phases):
        names = ", ".join(p.value for p in session.agent_phases)
        return f"{kind} is a move of the phase {', '.join(sorted(p.value for p in kind_phases(kind)))}; this agent runs the phases {names}"
    if tool == "list_moves" and phase is PhaseName.SCOPED and not scoped:
        # every kernel's moves; two kernels may hold rows of one label
        return "labels are the rows of one kernel: name it (scope)" if arguments.get("labels") else None
    if tool in ("list_moves", "apply_move", "tune_move"):
        return move_phase_refusal(phase, kind, scoped)
    if tool == "apply_scope_move" and kind not in SCOPES_PHASE_KINDS and kind != MoveName.ROLLBACK:
        if PhaseName.SCOPED not in session.agent_phases:
            names = ", ".join(p.value for p in session.agent_phases)
            return f"the phase scopes applies {sorted(SCOPES_PHASE_KINDS)}; this agent runs the phases {names}"
        return f"the phase scopes applies {sorted(SCOPES_PHASE_KINDS)}; {kind} belongs to the phase scoped"
    return None


def move_phase_refusal(phase: PhaseName, kind: str, scoped: bool) -> str | None:
    """Why a move of ``kind``, inside a kernel (``scoped``) or on the whole program, is not one of ``phase``."""
    if phase is PhaseName.STRUCTURED and scoped:
        return "moves inside a kernel (scope) belong to the phase scoped, after scopes"
    if phase is PhaseName.SCOPED and not scoped and kind != MoveName.ROLLBACK:
        return "in the phase scoped every move names its kernel (scope); the whole program's are the phase structured's"
    if phase is PhaseName.SCOPED and kind in SCOPES_PHASE_KINDS:
        return f"{kind} belongs to the phase scopes"
    return None


def answer(
    session: Session,
    tool: str,
    arguments: dict[str, Any],
    data: tuple[dict[str, np.ndarray], Reference | None] | None,
    timed: bool = True,
    setup: Setup | None = None,
) -> Reply:
    """The reply to one call. A change stays only if the whole answer succeeds. A tool of another phase is refused,
    except in a rebuild.

    :param setup: The kernel of the session, used to load ``correctness`` and ``half`` data."""
    refused = phase_refusal(session, tool, arguments) if timed else None
    if refused is not None:
        return Reply(error=refused)
    try:
        if tool not in CHANGING:
            return timed_call(session, tool, arguments, data, timed, setup)
        with session.atomic():
            return timed_call(session, tool, arguments, data, timed, setup)
    except CRASHES as err:  # the caller reads it as the tool's error
        if tool not in CHANGING:
            return failure(err)
        if tool == "apply_move":
            error = f"transformation {move_text(arguments)} crashed: {failure(err).error}"
            return Reply(error=f"{error}. It was rolled back; the session is intact, try another move.")
        return Reply(
            error=f"{failure(err).error} (the program is unchanged; the session is intact, other calls still work)"
        )


def pin(slot: DeviceSlot | None, gpu: bool, cores: set[int], environment: dict[str, str]) -> None:
    """Run what this call starts like a graded child of device slot ``slot``: its cores, memory, team size and GPU.
    Every call starts from the first cores and environment of the session."""
    from hpcagent_bench import flags
    from hpcagent_bench.harness import native_call

    restrict_cpus(cores)
    bind_children_memory(set())
    os.environ.clear()
    os.environ.update(environment)
    if gpu:
        apply_offload_env()
    if slot is None:
        return
    cpus = native_call.grading_cpus(slot.index)
    if cpus:
        restrict_cpus(cpus)
        bind_children_memory(native_call.numa_nodes(cpus))
        os.environ.update(flags.cpu_env(flags.Mode.MULTI_CORE, threads=native_call.slot_threads(cpus)))
        os.environ.update(native_call.CHILD_BIND_ENV)
    if gpu and slot.kind == "gpu":  # a CPU slot's index is no GPU ordinal
        native_call.restrict_visible_device(os.environ, slot.index)


def stale_check(check: CheckData | None, session: Session, checked_at: int | None) -> bool:
    """Whether to rebuild the check bundle: there is none, or the program changed since it was taken."""
    return check is None or session.program_version != checked_at


def serve(connection: Connection, setup: Setup) -> None:
    """The child process: build the session, report ready, then answer calls until closed."""
    try:
        session = started_session(setup)
    except Exception as err:  # noqa: BLE001 -- the caller reads why the session could not start
        connection.send(failure(err))
        return
    signal.signal(STOP_SIGNAL, lambda signum, frame: session.stopper.ask())
    connection.send(Reply())
    data: tuple[dict[str, np.ndarray], Reference | None] | None = None
    check: CheckData | None = None
    checked_at: int | None = None
    # the session's own mask, not the current one: libomp may have bound this thread to one CPU already
    cores, environment = set(CHILD_PLACEMENT.cpus), dict(os.environ)
    while True:
        try:
            received = connection.recv()
        except EOFError:
            return
        if (
            not isinstance(received, tuple)
            or len(received) != 4
            or not isinstance(received[0], str)
            or not isinstance(received[1], dict)
            or not isinstance(received[3], bool)
        ):
            connection.send(Reply(error=f"a call is (tool, arguments, slot, timed); got {received!r}"))
            continue
        tool, arguments, slot, timed = received
        session.stopper.clear()
        if tool in AGENT_CODE_TOOLS:
            environment[SEAL_KEEP_ENV] = tempfile.gettempdir()  # the session holds agent code from here on
        try:
            pin(slot, setup.gpu, cores, environment)
            if data is None and needs_data(tool, arguments, timed) and loads_session_data(tool, arguments, timed):
                with session.stopper.armed():
                    data = session_data(setup, session)
            if wants_check(tool, arguments, timed):
                if stale_check(check, session, checked_at):
                    with session.stopper.armed():
                        check = check_data(setup, session)
                    checked_at = session.program_version
                if check is None:  # unreachable: only a built bundle is not stale
                    raise LookupError("a checked call builds its check bundle first")
                arguments = {**arguments, "check": check}
            if wants_half(tool, arguments, timed):
                with session.stopper.armed():  # drawn once, before the call: a refused half measure is no failed change
                    half_data(setup, session)
            reply = answer(session, tool, arguments, data, timed, setup)
            connection.send(reply.model_copy(update={"forced_moves": sum(move.forced for move in session.applied)}))
        except Stopped:
            connection.send(Reply(stopped=True))
        except CRASHES as err:  # the caller reads it as the tool's error
            connection.send(failure(err))


def end_with_parent(parent: int, scratch: str) -> None:
    """End the session when ``parent``, the judge, is gone, because only the judge limits calls. ``PR_SET_PDEATHSIG``
    fires too early, and a PID may be reused."""
    while os.getppid() == parent:
        time.sleep(POLL_S)
    try:
        shutil.rmtree(scratch, ignore_errors=False)
    except OSError as err:
        print(f"tactics: the session scratch {scratch} was not removed: {err}", file=sys.stderr)
    os.killpg(0, signal.SIGKILL)


def own_group(
    target: Callable[[Connection, Setup], None], connection: Connection, setup: Setup, parent: int, scratch: str
) -> None:
    """Run ``target`` in its own process group with temporary files in ``scratch``, so ending the session ends all it
    started."""
    os.setpgrp()
    tempfile.tempdir = os.environ["TMPDIR"] = scratch
    threading.Thread(target=end_with_parent, args=(parent, scratch), daemon=True).start()
    target(connection, setup)


def kill_group(pid: int | None) -> None:
    """Kill the session process ``pid`` and everything it started. A group already gone is fine."""
    assert pid is not None, "a started process has a pid"
    with contextlib.suppress(ProcessLookupError):
        os.killpg(pid, signal.SIGKILL)


def end_session(pid: int | None, scratch: str) -> None:
    """Kill the session process ``pid`` with what it started, and remove its files."""
    kill_group(pid)
    shutil.rmtree(scratch, ignore_errors=True)


class SessionProcess:
    """The caller's handle on one session process."""

    __slots__ = ("__weakref__", "connection", "end", "process")

    def __init__(self, setup: Setup, target: Callable[[Connection, Setup], None] = serve) -> None:
        from hpcagent_bench.plugins import openmp_environment

        context = multiprocessing.get_context("spawn")
        self.connection, child = context.Pipe()
        scratch = tempfile.mkdtemp(prefix="nfsession_")
        # Not a daemon, because the session starts children. The finalizer ends it before multiprocessing joins
        # children.
        self.process = context.Process(target=own_group, args=(target, child, setup, os.getpid(), scratch))
        # libomp, the one runtime Tactics links (plugin.yaml openmp), with the BLAS and FFTW built against it
        with openmp_environment("tactics"):
            self.process.start()
        child.close()
        self.end = Finalize(self, end_session, args=(self.process.pid, scratch), exitpriority=0)
        deadline = time.monotonic() + TOOL_TIMEOUT_S
        while not self.connection.poll(POLL_S):
            if time.monotonic() > deadline:
                self.close()
                raise LookupError(f"the session did not start within {TOOL_TIMEOUT_S:.0f} s")
        ready = self.receive()
        if ready.error:
            self.close()
            raise LookupError(ready.error)

    def received(self, tool: str, timeout_s: float) -> Reply:
        reply = self.receive()
        return Reply(error=stopped_text(tool, timeout_s), stopped=True) if reply.stopped else reply

    def receive(self) -> Reply:
        try:
            reply: Reply = self.connection.recv()
            return reply
        except (EOFError, ConnectionResetError):
            self.process.join(CLOSE_TIMEOUT_S)
            return Reply(error=f"the session process died (exit code {self.process.exitcode})")

    @property
    def alive(self) -> bool:
        """Whether the session process still runs. A dead one answers no further call."""
        return self.process.is_alive()

    def call(
        self,
        tool: str,
        arguments: dict[str, object],
        gone: threading.Event | None = None,
        timeout_s: float = TOOL_TIMEOUT_S,
        slot: DeviceSlot | None = None,
        timed: bool = True,
    ) -> Reply:
        """Run ``tool`` in the session process. A measuring call stops once ``gone`` is set, any call after
        ``timeout_s``.

        :param gone: Set when the client left. A call without a device slot still finishes.
        :param slot: The device slot the call holds.
        :param timed: False to skip the performance of a timed tool."""
        try:
            self.connection.send((tool, arguments, slot, timed))
        except (BrokenPipeError, ConnectionResetError):  # a dead session: read its EOF below, not a timeout
            return self.receive()
        deadline = time.monotonic() + timeout_s
        while not self.connection.poll(POLL_S):
            if not self.alive:  # its forked child keeps the pipe open, so no EOF comes
                kill_group(self.process.pid)
                return self.receive()
            client_left = gone is not None and gone.is_set() and tool in MEASURING
            if client_left or time.monotonic() > deadline:
                return self.stop(tool, timeout_s)
        return self.received(tool, timeout_s)

    def stop(self, tool: str, timeout_s: float) -> Reply:
        """Stop ``tool`` with one signal per poll, because an early signal can be lost. An unresponsive session is
        ended."""
        pid, give_up = self.process.pid, time.monotonic() + STOP_GRACE_S
        assert pid is not None, "a started process has a pid"
        while time.monotonic() < give_up:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, STOP_SIGNAL)
            if self.connection.poll(POLL_S):
                return self.received(tool, timeout_s)
        self.close()
        return Reply(error=f"{tool} did not answer within {timeout_s:.0f} s; the session was ended", stopped=True)

    def close(self) -> None:
        self.connection.close()
        self.process.join(CLOSE_TIMEOUT_S)
        self.end()
        self.process.kill()  # one still starting has no group yet
        self.process.join()
