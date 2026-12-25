# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A :class:`~tactics.session.Session` in a process of its own, controlled over a pipe: the caller's threads never fork,
and a crash in generated code ends this process and leaves the caller alone. The HPCAgent-Bench plugin serves each
episode's kernel with one. HPCAgent-Bench is imported when a session starts, so importing tactics never loads it.

A call that builds or runs code stops when its caller asks (:data:`STOP_SIGNAL`), keeping the session and everything
it already built and measured, so the same call goes on from there."""

from __future__ import annotations

import contextlib
import dataclasses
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
from collections.abc import Callable, Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass
from multiprocessing.connection import Connection
from multiprocessing.util import Finalize
from pathlib import Path
from typing import TYPE_CHECKING, Any

import dace
import numpy as np
from dace.codegen.common import get_gpu_backend
from dace.frontend.python.parser import DaceProgram
from dace.libraries.standard.nodes.external_call import external_calls
from pydantic import BaseModel

from tactics.build.grading import ProgramRule
from tactics.build.isolation import CHILD_CPUS, SEAL_KEEP_ENV, apply_offload_env, bind_children_memory, restrict_cpus
from tactics.build.toolchain import SymbolValue
from tactics.corpus.bench import CorpusKernel, corpus_kernel, preset_sizes
from tactics.records import CRASHES, KernelStatus, MoveStatus, Record
from tactics.schedule_phase import apply_schedule_move, list_schedule_moves
from tactics.session import (
    MEASURE_DEFAULT,
    MEASURE_FULL,
    MEASURE_HALF,
    MEASURE_MODES,
    BatchResult,
    CheckData,
    Codegen,
    KernelDone,
    KernelFocus,
    KernelOutcome,
    Move,
    MoveResult,
    PhaseStep,
    PlaceResult,
    Restored,
    Session,
    Stage,
    Stopped,
    TuneResult,
    VerifyMode,
)
from tactics.stages.authored import load_catalogue
from tactics.stages.canonicalize import Targets
from tactics.stages.categories import (
    AUTHORED,
    MOVES,
    Category,
    Device,
    Legality,
    Reach,
    checked_moves,
    switched_off,
)
from tactics.stages.finalize import BenchTarget, Final
from tactics.stages.moves import (
    DEVICE_KINDS,
    PERSISTENT_KERNEL,
    ROLLBACK,
    RUN_ON_KINDS,
    SET_FP_MODE,
    SET_SCHEDULE_CPU,
    SET_SCHEDULE_GPU,
    MoveKind,
    move_kinds,
)
from tactics.stages.performance import Performance, Reference
from tactics.stages.phases import PhaseName
from tactics.stages.requests import Example, RequestResult
from tactics.wire import TOOLS, MeasureData, Phase

if TYPE_CHECKING:
    from hpcagent_bench.harness.judge_scheduler import DeviceSlot
    from hpcagent_bench.numerical_oracle import ScaledSizes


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
    if AUTHORED in session.disabled_moves:
        return []
    return [
        MoveKind(
            kind=m.kind,
            rows=m.row_kinds(),
            runs=m.transformation.__name__,
            does=m.text,
            category=AUTHORED,
            device=Device.BOTH,
            reach=Reach.BOTH,
            legality=Legality.ASSUMED,
        )
        for m in session.authored.values()
    ]


def kinds_offered(disabled: frozenset[str], gpu: bool, phases: Collection[PhaseName], backend: str) -> list[MoveKind]:
    """The move kinds a session can run: none that is switched off, none that acts on a GPU without a GPU target, none
    whose hardware ``backend`` lacks, and none of a phase the agent does not run. The skill pages
    (``scripts/gen_moves_doc.py``) list the same."""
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
    return kinds_offered(session.disabled_moves, session.targets.gpu, session.agent_phases, get_gpu_backend())


#: Statuses of serialized records that changed the program. Live results go through :func:`may_have_changed`. Dicts
#: from older journals go through this set in :func:`applied`.
APPLIED_STATUSES = frozenset({"applied", "moved", "ok", "unchecked", "kept"})


def may_have_changed(result: object) -> bool:
    """Whether a call's result may have changed the program: an applied move, scope, kernel source or phase step did,
    and a tuning or restore may have (:func:`repeats_of` repeats only a kept size or a rollback). Any other shape (a
    tree, a listing, an error's payload) did not."""
    if isinstance(result, MoveResult):
        return result.status is MoveStatus.APPLIED
    if isinstance(result, PlaceResult):
        return result.status is MoveStatus.APPLIED
    if isinstance(result, KernelOutcome):
        return result.status is KernelStatus.OK or result.status is KernelStatus.UNCHECKED
    if isinstance(result, PhaseStep):
        return result.status == "moved"
    if isinstance(result, BatchResult):
        return result.status == "applied"
    # a focus or a done kernel changes where the kernel phase stands, which a rebuild repeats
    return isinstance(result, (TuneResult, Restored, KernelFocus, KernelDone))


def listed_moves(
    session: Session, kind: str | None = None, scope: str | None = None, labels: Sequence[str] | None = None
) -> list[Move]:
    """:meth:`~tactics.session.Session.list_moves` without the moves of a phase the agent does not run (the session's
    own checks, and the default stages, still list every phase's)."""
    return [
        move
        for move in Session.list_moves(session, kind, scope, labels)
        if not kind_phases(move.kind).isdisjoint(session.agent_phases)
    ]


def with_tree(
    call: Callable[..., MoveResult | BatchResult | TuneResult],
) -> Callable[..., MoveResult | BatchResult | TuneResult]:
    """``call``, whose applied answer carries the subtree it rewrote, so the agent need not read the whole tree again.
    It keeps ``call``'s signature, which the tool's arguments are checked against."""

    @functools.wraps(call)
    def answered(session: Session, **arguments: object) -> MoveResult | BatchResult | TuneResult:
        result = call(session, **arguments)
        return result.model_copy(update={"tree": session.changed_tree()}) if may_have_changed(result) else result

    return answered


def run_defaults(session: Session, stage: Stage) -> object:
    if stage in ("moves", "finish") and has_kernels(session):
        raise ValueError(MOVES_CLOSED)
    return session.run_defaults(stage)


def listed_kinds(session: Session) -> list[MoveKind]:
    """Every move kind ``list_move_kinds`` lists: the built-in ones and the user catalogue's."""
    return offered_kinds(session) + authored_kinds(session)


def applied_moves(session: Session) -> list[MoveResult]:
    """The moves the session applied, oldest first."""
    return session.applied


def unmeasured(session: Session, measure: MeasureData = MEASURE_DEFAULT) -> None:
    """No direct answer: ``get_performance`` answers the measurement :func:`timed_call` takes after the call, at
    ``measure`` (``correctness`` for correctness only, ``half`` with times at half the session's sizes, ``full`` at
    the session's sizes)."""
    return None


def set_llvm_pipeline(session: Session, passes: str) -> MoveResult:
    """The session's LLVM pipeline set to ``passes``."""
    return session.set_pipeline("llvm", passes)


def set_mlir_pipeline(session: Session, pipeline: str) -> MoveResult:
    """The session's MLIR pipeline set to ``pipeline``."""
    return session.set_pipeline("mlir", pipeline)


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
    "tune_move": with_tree(Session.tune_move),
    "set_llvm_passes": set_llvm_pipeline,
    "set_mlir_passes": set_mlir_pipeline,
    "view_ir": Session.view_ir,
    "list_pass_moves": Session.list_pass_moves,
    "apply_pass_move": Session.apply_pass_move,
    "advance_pass_phase": Session.advance_pass_phase,
    "request_transformation": request_named_transformation,
    "finalize": finalize,
}

#: The ``apply_moves`` check the batch path runs by default. ``none`` checks nothing.
VERIFY_DEFAULT: VerifyMode = "batch"
#: The ``apply_moves`` spelling that checks nothing. ``get_performance`` checks later.
VERIFY_NONE: VerifyMode = "none"


def wants_check(tool: str, arguments: Mapping[str, Any], timed: bool) -> bool:
    """Whether the call checks the program at the check sizes: an ``apply_moves`` or ``apply_schedule_move`` whose
    ``verify`` is not :data:`VERIFY_NONE`, unless the call is a rebuild's repeat (``timed`` false), which never
    checks."""
    if tool == "apply_schedule_move":
        return timed and arguments.get("verify", "stress") != VERIFY_NONE
    return tool == "apply_moves" and timed and arguments.get("verify", VERIFY_DEFAULT) != VERIFY_NONE


def parse_measure(arguments: Mapping[str, Any]) -> MeasureData:
    """The ``measure`` a call asks for (:data:`MEASURE_DEFAULT` when absent). Any other spelling is refused."""
    measure = arguments.get("measure", MEASURE_DEFAULT)
    for mode in MEASURE_MODES:
        if measure == mode:
            return mode
    raise ValueError(f"measure takes {', '.join(MEASURE_MODES)}, not {measure!r}")


def wants_half(tool: str, arguments: Mapping[str, Any], timed: bool) -> bool:
    """Whether the call measures at half the session's sizes: a timed ``get_performance`` with ``measure`` half, for
    which ``serve`` builds the half bundle (:func:`half_data`) itself. A rebuild's repeat (``timed`` false) measures
    nothing."""
    return tool == "get_performance" and timed and parse_measure(arguments) == MEASURE_HALF


#: What each measuring-adjacent tool does: ``timed`` answers carry :meth:`~tactics.session.Session.performance`, ``measuring`` calls
#: hold a device slot, ``takes_data`` calls measure inside the call itself and take the bench's data as arguments,
#: ``loads_data`` calls measure on the bench's data the session keeps, so it must be loaded first.
TOOL_DATA: dict[str, frozenset[str]] = {
    "write_kernel": frozenset({"timed", "measuring"}),
    "get_performance": frozenset({"timed", "measuring"}),
    "finalize": frozenset({"measuring"}),
    "tune_move": frozenset({"measuring", "takes_data"}),
    "time_kernel": frozenset({"measuring", "loads_data"}),
    "apply_moves": frozenset({"measuring"}),
    "apply_schedule_move": frozenset({"measuring"}),
}

#: Tools whose answer carries :meth:`~tactics.session.Session.performance`. A move answers at once and is measured on request.
TIMED = frozenset({tool for tool, traits in TOOL_DATA.items() if "timed" in traits})

#: Tools that build or run code, so they hold a device slot and a leaving client stops them. Everything else is
#: Python on the session's program: a read or a move takes a fraction of a second and no device. Which of them loads
#: the bench's data is :func:`needs_data`'s call, not this set's.
MEASURING = frozenset({tool for tool, traits in TOOL_DATA.items() if "measuring" in traits})

#: Tools that measure inside the call itself, so they take the bench's data as arguments.
TAKES_DATA = frozenset({tool for tool, traits in TOOL_DATA.items() if "takes_data" in traits})

#: Tools that measure on the bench's data the session keeps (its sizes and the kernel probes' inputs).
LOADS_DATA = frozenset({tool for tool, traits in TOOL_DATA.items() if "loads_data" in traits})


def needs_data(tool: str, arguments: Mapping[str, Any], timed: bool) -> bool:
    """Whether a call needs the bench's data loaded first: a tool that measures on it (:data:`TAKES_DATA` or
    :data:`TIMED`), or an ``apply_moves`` that checks the program. ``finalize`` builds from the session's sizes, and
    a rebuild's repeat (``timed`` false) never checks, so neither loads it."""
    if tool in TAKES_DATA or tool in TIMED or tool in LOADS_DATA:
        return True
    return wants_check(tool, arguments, timed)


def loads_session_data(tool: str, arguments: Mapping[str, Any], timed: bool) -> bool:
    """Whether the call runs on the bench's data at the session's sizes, which ``serve`` loads for it: every tool but
    ``get_performance``, which loads that only at ``measure`` full (``correctness`` and ``half`` load their own smaller
    bundles). A rebuild's repeat (``timed`` false) runs on nothing."""
    if tool != "get_performance":
        return True
    return timed and parse_measure(arguments) == MEASURE_FULL


#: Tools whose calls change the session's program. One that fails, its timed answer included, leaves it as it was.
#: A fresh session repeats them to be the program the agent left: a tune_move as the move it kept, and a
#: get_performance as the rollbacks that restored the fastest version.
CHANGING = frozenset(
    {
        "advance_phase",
        "undo_phase",
        "return_to_phase",
        "apply_move",
        "apply_moves",
        "run_defaults",
        "set_scope",
        "unset_scope",
        "apply_scope_move",
        "finalize_scope",
        "apply_schedule_move",
        "focus_kernel",
        "write_kernel",
        "done_kernel",
        "tune_move",
        "get_performance",
        "set_llvm_passes",
        "set_mlir_passes",
        "apply_pass_move",
        "advance_pass_phase",
    }
)

#: The size rung a kernel falls back to when its NumPy oracle cannot finish at the graded rung.
CHECK_RUNG = "S"

#: How the program's feedback builds its kernels: stage 5's first configuration of each kernel, as cheap to repeat
#: after every move as a comparison needs. The compiler sweep of stage 6 stays with finalize, what is graded.
FEEDBACK_CODEGEN: Codegen = "first"

#: Timed calls of a half ``get_performance``: one, after the correctness run :func:`time_program` always does.
HALF_REPS = 1

#: What a half ``get_performance`` measures on: the bench's inputs at half the session's sizes, the reference over
#: them, and the sizes it binds.
HalfBundle = tuple[dict[str, np.ndarray], Reference | None, dict[str, SymbolValue]]

#: The factor the half measure scales the integer sizes by (the bench's ``scaled_sizes``).
HALF_FACTOR = 0.5

#: Seconds a closing session process gets before it is terminated.
CLOSE_TIMEOUT_S = 5.0

#: Seconds of work one tool call may take before it is stopped. Below the agents' own limit on a call (1800 s), so an
#: agent reads why and what to do instead of its client's timeout.
TOOL_TIMEOUT_S = 1500.0

#: How often a waiting caller looks for its client and the session's answer.
POLL_S = 0.25

#: Seconds a stopped call gets to answer before its session is ended (a long NumPy call takes signals when it returns).
STOP_GRACE_S = 30.0

#: What asks a session process to stop its call.
STOP_SIGNAL = signal.SIGUSR1


#: The bench config key that points an ML kernel's PyTorch reference at a KernelBench checkout. A pip install of the
#: bench does not ship the submodule.
KERNELBENCH_DIR_KEY = "ml.kernelbench_dir"


@dataclass(frozen=True, slots=True)
class Setup:
    """Which kernel a session serves: a bench kernel name, the size preset, the graded datatype and the device."""

    kernel: str
    preset: str
    datatype: str
    gpu: bool
    #: The episode\'s folder, where finalize builds. The shared folder when empty.
    shared_root: str = ""
    #: What the run switches off (:func:`tactics.stages.categories.checked_moves`), sorted.
    disabled_moves: tuple[str, ...] = ()
    #: The phases the agent runs (:mod:`tactics.stages.phases`). Empty: every phase.
    agent_phases: tuple[str, ...] = ()
    #: The folder of user moves (``TACTICS_CATALOGUE``). Empty: the judge's own (``catalogue_dir``).
    catalogue: str = ""
    #: The phase entered only after a transformation request (``TACTICS_REQUESTS_AT``). Empty: never asked.
    requests_at: str = ""
    #: How streams and synchronization are made (:mod:`tactics.stages.schedule`): ``auto`` (empty) or ``manual``.
    sync_mode: str = ""


class Reply(Record):
    """One call's answer: the session's result and, for a timed tool, its performance. ``error`` instead on failure.
    ``stopped``: the call was stopped, nothing is wrong and the session keeps what it did. ``ended``: the session
    process is gone, this call's change with it."""

    result: Any = None
    performance: Performance | None = None
    error: str = ""
    stopped: bool = False
    ended: bool = False


#: The tools that hand the session agent code (a kernel, or a request's examples): every child from then on is sealed.
AGENT_CODE_TOOLS = frozenset({"write_kernel", "request_transformation"})


def bench_data(setup: Setup, sizes: Mapping[str, int] | None = None) -> tuple[dict[str, np.ndarray], Reference]:
    """The bench's inputs at ``setup``'s preset, and its reference outputs with the grading tolerance. Raises
    ``ReferenceUnavailable`` when the bench has none for this kernel.

    :param sizes: Integer sizes of the rung the data is drawn at instead of the rung's own (a half measure's scaled
        sizes). The rung still decides the draw around them."""
    from hpcagent_bench.frameworks.test import kernel_tolerances
    from hpcagent_bench.numerical_oracle import compiled_reference
    from hpcagent_bench.plugin_api import ReferenceUnavailable, contracted_extents, grade_eps
    from hpcagent_bench.support.bindings.contract import graded_datatype

    kernel, data, inputs = bench_draw(setup, sizes)
    renames = kernel.renames()
    try:
        # the bench ships no type information (its names are Unknown); the declared return type is this one
        expected: dict[str, np.ndarray] = compiled_reference(kernel.spec, dict(data))
    except ReferenceUnavailable as err:
        hint = (
            f"; set the bench config key {KERNELBENCH_DIR_KEY} to a KernelBench checkout"
            if "KernelBench" in str(err)
            else ""
        )
        raise ReferenceUnavailable(f"{setup.kernel}: the bench has no reference outputs: {err}{hint}") from err
    datatype = graded_datatype(kernel.spec, setup.datatype)
    rtol, atol = kernel_tolerances(kernel.spec, datatype)
    # the judge's l comes from a write probe of the oracle (contracted_extents(..., written=probe_mask)); without the
    # probe, l is the declared chain length or the contracted extent, which the probe only changes for partly written
    # outputs
    rule = ProgramRule(
        kernel.spec,
        contracted_extents(kernel.spec, data),
        grade_eps(datatype),
        {renames.get(name, name): name for name in expected},
    )
    return inputs, Reference({renames.get(k, k): v for k, v in expected.items()}, rtol, atol, rule=rule)


def reference_sources(kernel_name: str) -> tuple[str, ...]:
    """The kernel's references an agent can read, which no example of a request may copy: the NumPy reference
    (``<module>_numpy.py``, when the kernel has one) and the C and C++ ``*_reference.<ext>`` staged in the agent's
    folder."""
    from hpcagent_bench.categories import Language as BenchLanguage
    from hpcagent_bench.harness.agent import starting_source
    from hpcagent_bench.spec import numpy_reference_path

    kernel = corpus_kernel(kernel_name)
    path = None if kernel is None else numpy_reference_path(kernel.spec.relative_path, kernel.spec.module_name)
    staged = tuple(starting_source(kernel_name, language) for language in (BenchLanguage.C, BenchLanguage.CPP))
    return staged if path is None else (path.read_text(), *staged)


def size_rung(preset: str) -> str:
    """The rung a session of the judge's ``preset`` token runs on: a fuzzed token (``XL+fuzz``, ``fuzzed``) draws its
    sizes around a rung, and a session measures on that rung."""
    from hpcagent_bench.plugin_api import parse_preset

    return str(parse_preset(preset).anchor.text)


def session_preset(preset: str) -> str:
    """The token a session of the judge's resolved ``preset`` starts from: ``resolve_preset`` leaves a fuzzed token
    as the bare ``fuzzed`` and moves its rung into the ``fuzz.anchor`` override, which a spawned session process does
    not see, so ``fuzzed`` gets that rung back (``L+fuzz``). Every other token is kept. Call it in the judge's
    process, as the bench reads the rung of a fuzzed run (``hpcagent_bench.harness.service.profile_size``)."""
    from hpcagent_bench import config
    from hpcagent_bench.categories import Preset
    from hpcagent_bench.plugin_api import FUZZ_SUFFIX

    if preset != Preset.FUZZED.text:
        return preset
    return f"{config.current().fuzz.anchor.text}+{FUZZ_SUFFIX}"


def start(setup: Setup, codegen: Codegen = "sweep") -> tuple[Session, dict[str, np.ndarray], Reference | None]:
    """The canonicalized session of ``setup``'s kernel, and the data its whole program runs on."""
    session = started_session(setup, codegen)
    return session, *session_data(setup, session)


def bench_disabled_moves(names: Iterable[str]) -> tuple[str, ...]:
    """What an episode switches off, sorted: ``names``, and communication unless the bench grades distributed. The
    episode's record lists all of it.

    :raises ValueError: As :func:`~tactics.stages.categories.checked_moves`."""
    from hpcagent_bench import config

    one_node = not config.current().mpi.grade_distributed
    return tuple(sorted(checked_moves(names) | ({Category.COMMUNICATION.value} if one_node else set())))


def started_session(setup: Setup, codegen: Codegen = "sweep") -> Session:
    """The canonicalized session of ``setup``'s kernel, before any data. The agent chooses the moves. Scopes, placement
    and code generation (``codegen``, the stage 6 sweep by default) run on their defaults."""
    from hpcagent_bench import config

    kernel = corpus_kernel(setup.kernel)
    if kernel is None:
        raise LookupError(f"{setup.kernel!r} has no DaCe program Tactics can start from")
    session = Session(
        kernel.to_sdfg(),
        Targets(gpu=setup.gpu),
        sizes=preset_sizes(kernel, size_rung(setup.preset)),
        codegen=codegen,
        disabled_moves=setup.disabled_moves,
        agent_phases=setup.agent_phases,
        catalogue=load_catalogue(Path(setup.catalogue)) if setup.catalogue else None,
        requests_at=setup.requests_at,
        sync_mode=setup.sync_mode,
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


def distributed_arguments(short_name: str) -> frozenset[str]:
    """The arguments the bench splits over the ranks: its spec's ``mpi.arrays``. None for a kernel without them."""
    from hpcagent_bench.spec import load_spec

    arrays = load_spec(short_name).mpi.get("arrays") or {}
    assert isinstance(arrays, dict), "the spec keeps mpi.arrays by argument name"
    return frozenset(str(name) for name in arrays)


def bench_draw(
    setup: Setup, sizes: Mapping[str, int] | None = None
) -> tuple[CorpusKernel, dict[str, Any], dict[str, np.ndarray]]:
    """The bench's data at ``setup``'s preset as the generator returns it, and the program's inputs from it, each
    under the name the program gives it: no reference is run.

    :param sizes: As :func:`bench_data`'s."""
    from hpcagent_bench.categories import Preset
    from hpcagent_bench.frameworks.benchmark import Benchmark

    kernel = corpus_kernel(setup.kernel)
    if kernel is None:
        raise LookupError(f"{setup.kernel!r} has no corpus kernel to load bench data from")
    data: dict[str, Any] = Benchmark(kernel.short_name).get_data(
        preset=Preset.parse(size_rung(setup.preset)), sizes=sizes
    )
    # the program names an argument the generator renamed by its new name; unmapped, it would run on zeros
    renames = kernel.renames()
    # a scalar argument (cloudsc's timestep ptsphy) is a 0-d array; dropping it would zero it
    inputs = {
        renames.get(key, key): np.asarray(value)
        for key, value in data.items()
        if isinstance(value, (np.ndarray, np.generic, int, float, complex))
    }
    return kernel, data, inputs


def with_closure(
    setup: Setup, session: Session, drawn: tuple[dict[str, np.ndarray], Reference]
) -> tuple[dict[str, np.ndarray], Reference]:
    """``drawn``, the bench's inputs and reference, with the program's closure arrays added to a copy of the inputs.
    The inputs are kept on ``session`` for kernel probes."""
    inputs, reference = drawn
    kernel = corpus_kernel(setup.kernel)
    if kernel is None:
        raise LookupError(f"{setup.kernel!r} has no corpus kernel to load inputs from")
    inputs = inputs | closure_inputs(kernel.program(), session.sdfg)
    session.keep_bench_inputs(inputs)
    return inputs, reference


def session_data(setup: Setup, session: Session) -> tuple[dict[str, np.ndarray], Reference | None]:
    """The data ``session``'s whole program runs on. Binds the sizes that come from it. Only code that runs needs it,
    so a read never waits for the reference. Call it after canonicalization: that promotes a scalar input to a
    symbol."""
    inputs, reference = with_closure(setup, session, bench_data(setup))
    session.sizes = session.sizes | symbol_inputs(session.sdfg, inputs)
    session.check_sizes = check_rung_sizes(setup, session)
    keep_check_rung_inputs(setup, session)
    return inputs, reference


def keep_check_rung_inputs(setup: Setup, session: Session) -> None:
    """Keep the bench's inputs at :data:`CHECK_RUNG` on ``session``, where kernel probes check (no reference runs)."""
    kernel, _, inputs = bench_draw(dataclasses.replace(setup, preset=CHECK_RUNG))
    session.keep_bench_inputs(inputs | closure_inputs(kernel.program(), session.sdfg))


def check_data(setup: Setup, session: Session) -> CheckData:
    """What ``apply_moves`` checks its program on: the bench's data at :data:`CHECK_RUNG`, and the sizes it binds.
    The draw and its reference are made once per session (:attr:`~tactics.session.Session.check_draw`). The closure
    arrays and the sizes follow the program."""
    if session.check_draw is None:
        session.check_draw = bench_data(dataclasses.replace(setup, preset=CHECK_RUNG))
    inputs, reference = with_closure(setup, session, session.check_draw)
    kernel = corpus_kernel(setup.kernel)
    if kernel is None:
        raise LookupError(f"{setup.kernel!r} has no corpus kernel to load check sizes from")
    sizes = session.sizes | preset_sizes(kernel, CHECK_RUNG) | symbol_inputs(session.sdfg, inputs)
    return CheckData(inputs, reference, sizes)


def check_rung_sizes(setup: Setup, session: Session) -> dict[str, SymbolValue]:
    """:attr:`~tactics.session.Session.sizes` at :data:`CHECK_RUNG` where the rung gives a value."""
    from hpcagent_bench.categories import Preset
    from hpcagent_bench.frameworks.benchmark import Benchmark

    kernel = corpus_kernel(setup.kernel)
    if kernel is None:
        raise LookupError(f"{setup.kernel!r} has no corpus kernel to load check sizes from")
    data: dict[str, Any] = Benchmark(kernel.short_name).get_data(preset=Preset.parse(CHECK_RUNG))
    renames = kernel.renames()
    # a scalar argument comes back as an array in the program; a rung that names no value keeps the graded one
    scalars: dict[str, np.ndarray] = {
        renames.get(k, k): np.asarray(v)
        for k, v in data.items()
        if k is not None and isinstance(v, (np.generic, int, float))
    }
    return session.sizes | symbol_inputs(session.sdfg, scalars) | preset_sizes(kernel, CHECK_RUNG)


def half_scaled(setup: Setup) -> ScaledSizes:
    """The bench's :func:`~hpcagent_bench.numerical_oracle.scaled_sizes` of ``setup``'s rung at :data:`HALF_FACTOR`:
    the scaled integer sizes (declared trip counts and config knobs keep their rung value), or the bench's reason
    the kernel is not scaled down."""
    # hpcagent_bench is the optional 'bench' extra: importing tactics must never load it, hence deferred
    from hpcagent_bench.numerical_oracle import scaled_sizes

    kernel = corpus_kernel(setup.kernel)
    if kernel is None:
        raise LookupError(f"{setup.kernel!r} has no corpus kernel to scale sizes of")
    return scaled_sizes(kernel.spec, size_rung(setup.preset), HALF_FACTOR)


def half_sizes(setup: Setup) -> dict[str, int]:
    """The integer sizes of ``setup``'s rung at half (:func:`half_scaled`).

    :raises ValueError: The bench refuses to scale this kernel down. Its reason is in the message. Measure
        correctness only (the default) or time this run's sizes (``measure="full"``) instead."""
    scaled = half_scaled(setup)
    if scaled.refusal:
        raise ValueError(
            f"the half measure needs scaled-down sizes: {scaled.refusal}; measure correctness only (the default) "
            'or time this run\'s sizes (measure="full")'
        )
    sizes: dict[str, int] = scaled.sizes
    return sizes


def half_availability(setup: Setup) -> str:
    """Whether ``measure=half`` is available for ``setup``'s kernel, and the bench's reason when it is not, from the
    manifest alone (no build, no probe), so the first answer of a session can say it before the agent asks. Empty
    when the kernel has no corpus kernel to judge."""
    if corpus_kernel(setup.kernel) is None:
        return ""
    scaled = half_scaled(setup)
    if scaled.refusal:
        return (
            f"measure=half: refused for this kernel ({scaled.refusal}); "
            "use the default measure correctness or measure=full"
        )
    return "measure=half: available for this kernel, at half this run's sizes"


def half_data(setup: Setup, session: Session) -> HalfBundle:
    """What a half ``get_performance`` measures: the bench's data at half the session's preset sizes, the reference
    over it, and the sizes it binds. The draw and its reference are made once per session
    (:attr:`~tactics.session.Session.half_draw`). The closure arrays and the sizes follow the program. A session that
    has not loaded its own data yet gets its check sizes here, so the kernels are probed under the oracle's time cap
    (:func:`~tactics.stages.kernel.bounded_probe`) on the first call too.

    :raises ValueError: The bench refuses to scale this kernel (:func:`half_sizes`)."""
    half = half_sizes(setup)
    if session.half_draw is None:
        session.half_draw = bench_data(setup, half)
    inputs, reference = with_closure(setup, session, session.half_draw)
    sizes = session.sizes | half | symbol_inputs(session.sdfg, inputs)
    if session.check_sizes is None:
        session.check_sizes = check_rung_sizes(setup, session)
        keep_check_rung_inputs(setup, session)
    return inputs, reference, sizes


def symbol_inputs(sdfg: dace.SDFG, inputs: dict[str, np.ndarray]) -> dict[str, SymbolValue]:
    """The numeric scalars ``initialize()`` returns that the program reads as symbols and never as data.
    Canonicalization promotes them to symbols and only sizes bind a symbol, so each becomes one, a float kept a float.
    The data's value wins over the preset's, since a preset may name a nominal count the data does not have, and the
    arrays take the data's size."""
    free = {str(s) for s in sdfg.free_symbols}
    return {
        name: value.item()
        for name, value in inputs.items()
        if name in free and value.ndim == 0 and numeric_scalar(value.dtype)
    }


def closure_inputs(program: DaceProgram, sdfg: dace.SDFG) -> dict[str, np.ndarray]:
    """The arrays ``program`` computed when it was parsed, which ``sdfg`` takes as arguments: DaCe evaluates a
    subscripted NumPy call on constants (cp2k_density_matrix_trs4's ``np.arange(3, dtype=np.int64)[None, :]``) once,
    at parse time, and passes the result in as a closure array. Only the program holds its value, and the bench's
    inputs do not name it: left out, it would be zero-filled with the outputs and the program would run on zeros.
    ``program`` must have been parsed (``to_sdfg``), as :func:`started_session` does."""
    return {
        name: np.asarray(value)
        for name, value in program.__sdfg_closure__().items()
        if name in sdfg.arrays and isinstance(value, np.ndarray)
    }


def numeric_scalar(dtype: np.dtype) -> bool:
    """A bool, an integer or a float: the kinds a symbol takes (vexx_k's ``gamma_only`` flag becomes one)."""
    return np.issubdtype(dtype, np.bool_) or np.issubdtype(dtype, np.integer) or np.issubdtype(dtype, np.floating)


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
    """Whether the change of ``tool`` that ``reply`` answers changed the program, or the session's requests: a refused
    move or kernel is an answer and changes nothing. Any text (a tree, a listing) is not, and neither is any other shape but a
    serialized record whose status says it changed. A recorded transformation request counts, since the requests
    gate (:meth:`~tactics.session.Session.requests_refusal`) reads it and a rebuilt session must hold it. A default
    stage that answers the tree or its new kernels counts too: repeating one that changed nothing changes nothing."""
    if reply.error:
        return False
    if tool == "run_defaults" and not isinstance(reply.result, PlaceResult):
        return True
    if isinstance(reply.result, RequestResult):
        return reply.result.status == "recorded"
    if may_have_changed(reply.result):
        return True
    if isinstance(reply.result, dict):
        return str(reply.result.get("status")) in APPLIED_STATUSES
    return False


def timed_call(
    session: Session,
    tool: str,
    arguments: dict[str, Any],
    data: tuple[dict[str, np.ndarray], Reference | None] | None,
    timed: bool = True,
    setup: Setup | None = None,
    half: HalfBundle | None = None,
) -> Reply:
    """``tool``'s result on ``session``, and its performance when it is timed. A stop during that measurement does not
    undo the tool: its result stands, without the feedback.

    :param timed: False for a rebuild's repeat: nobody reads its performance.
    :param setup: The kernel the session serves. A ``correctness`` or ``half`` ``get_performance`` loads its data
        through it.
    :param half: What a half ``get_performance`` measures on. Loaded through ``setup`` when ``None``."""
    if tool in TAKES_DATA:
        if data is None:
            raise LookupError(f"{tool} measures, so its data must be loaded first")
        arguments = {**arguments, "inputs": data[0], "reference": data[1], "codegen": FEEDBACK_CODEGEN}
    result = CALLS[tool](session, **arguments)
    if tool == "get_cpf" and setup is not None and isinstance(result, str):
        # the session's first answer says whether measure=half is available for this kernel, before the agent asks
        if line := half_availability(setup):
            result = f"{result}\n{line}"
    if tool not in TIMED or not timed:
        return Reply(result=result)
    if tool == "get_performance":
        return timed_performance(session, arguments, data, setup, half)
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
    half: HalfBundle | None = None,
) -> Reply:
    """``get_performance``'s answer on ``session``: a stop during it stops the call, leaving no result. A
    ``correctness`` measure (the default) builds the program and runs it once at the small check sizes, answering only
    whether it is correct. A ``half`` one adds the whole-program, offloading and per-kernel times at half the session's
    sizes, and is refused when the bench cannot scale the kernel down. A ``full`` one times them at the session's
    sizes, as ``score`` grades it.

    :param half: What the half measure runs on. Loaded through ``setup`` when ``None``."""
    measure = parse_measure(arguments)
    if measure == MEASURE_FULL:
        if data is None:
            raise LookupError("get_performance is timed, so its data must be loaded first")
        performance = session.performance(*data, codegen=FEEDBACK_CODEGEN)
        return Reply(result=session.keep_fastest(performance.structured, MEASURE_FULL), performance=performance)
    if measure == MEASURE_HALF:
        if half is None:
            if setup is None:
                raise LookupError("get_performance is timed, so its data must be loaded first")
            half = half_data(setup, session)
        inputs, reference, sizes = half
        performance = session.performance(inputs, reference, HALF_REPS, FEEDBACK_CODEGEN, sizes=sizes)
        return Reply(result=session.keep_fastest(performance.structured, MEASURE_HALF), performance=performance)
    if setup is None:
        raise LookupError("get_performance is timed, so its data must be loaded first")
    check = check_data(setup, session)
    return Reply(result=None, performance=session.correctness(check.inputs, check.reference, check.sizes))


#: The phases each tool works in, from the wire table (:data:`tactics.wire.TOOLS`). A tool not here (an ``any``
#: tool there) works in every phase. ``list_moves``, ``apply_move`` and ``tune_move`` take the program in the
#: structured phase and a kernel (``scope``) in the scoped phase.
TOOL_PHASES: dict[str, frozenset[PhaseName]] = {
    name: frozenset(PhaseName(phase.value) for phase in tool.phases if phase is not Phase.ANY)
    for name, tool in TOOLS.items()
    if any(phase is not Phase.ANY for phase in tool.phases)
}
#: The ``run_defaults`` stages of each phase. ``round`` is ``return_to_phase`` now.
STAGE_PHASES: dict[str, PhaseName] = {
    "moves": PhaseName.STRUCTURED,
    "finish": PhaseName.STRUCTURED,
    "scopes": PhaseName.SCOPES,
    "placement": PhaseName.SCOPES,
}
#: The move kinds of the scopes phase: where kernels run (``run-on-*``) and how their doalls are scheduled. Every other move with a
#: ``scope`` is the scoped phase's.
SCOPES_PHASE_KINDS = frozenset({SET_SCHEDULE_CPU, SET_SCHEDULE_GPU, PERSISTENT_KERNEL, *RUN_ON_KINDS})


def kind_phases(kind: str) -> frozenset[PhaseName]:
    """The phases whose tools apply ``kind``: the scopes phase's (:data:`SCOPES_PHASE_KINDS`), the scoped phase's
    (device moves and ``set-fp-mode``), the structured phase's (whole-program reach), ``rollback`` in all three, and
    every other kind in structured and scoped. A user (authored) kind is no catalogue kind and works in both of
    those."""
    if kind in SCOPES_PHASE_KINDS:
        return frozenset({PhaseName.SCOPES})
    if kind in DEVICE_KINDS or kind == SET_FP_MODE:
        return frozenset({PhaseName.SCOPED})
    # a user kind has no row of the table
    if kind in MOVES and MOVES[kind].reach is Reach.PROGRAM:
        return frozenset({PhaseName.STRUCTURED})
    if kind == ROLLBACK:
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
        return f"run_defaults {stage} is not a stage of the phase {phase}" + (
            "; return_to_phase returns to an earlier phase" if stage == "round" else ""
        )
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
    if tool in ("list_moves", "apply_move", "tune_move"):
        return move_phase_refusal(phase, kind, scoped)
    if tool == "apply_scope_move" and kind not in SCOPES_PHASE_KINDS and kind != ROLLBACK:
        if PhaseName.SCOPED not in session.agent_phases:
            names = ", ".join(p.value for p in session.agent_phases)
            return f"the phase scopes applies {sorted(SCOPES_PHASE_KINDS)}; this agent runs the phases {names}"
        return f"the phase scopes applies {sorted(SCOPES_PHASE_KINDS)}; {kind} belongs to the phase scoped"
    return None


def move_phase_refusal(phase: PhaseName, kind: str, scoped: bool) -> str | None:
    """Why a move of ``kind``, inside a kernel (``scoped``) or on the whole program, is not one of ``phase``."""
    if phase is PhaseName.STRUCTURED and scoped:
        return "moves inside a kernel (scope) belong to the phase scoped, after scopes"
    if phase is PhaseName.SCOPED and not scoped and kind != ROLLBACK:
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
    half: HalfBundle | None = None,
) -> Reply:
    """The reply to one call. A change stays only if its whole answer succeeds, and its error says so. A tool of
    another phase is refused (:func:`phase_refusal`), unless the call is a rebuild's repeat (``timed`` false): it
    passed the gate when the agent made it, and a journal from before the phases has no phase calls.

    :param setup: The kernel the session serves. A ``correctness`` or ``half`` ``get_performance`` loads its data
        through it.
    :param half: What a half ``get_performance`` measures on. Loaded through ``setup`` when ``None``."""
    refused = phase_refusal(session, tool, arguments) if timed else None
    if refused is not None:
        return Reply(error=refused)
    try:
        if tool not in CHANGING:
            return timed_call(session, tool, arguments, data, timed, setup, half)
        with session.atomic():
            return timed_call(session, tool, arguments, data, timed, setup, half)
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
    """What this call starts runs as a graded child of device slot ``slot`` does: on the slot's cores and memory, with
    a team of their size, and on its GPU if it is a GPU slot. On all of ``cores`` without a slot. Each call starts from
    the session's first ``cores`` and ``environment``, as the bench narrows the current mask and device list. The slot's
    memory binds only the children the call starts, never the session, which holds its data across calls."""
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
    """Whether the check bundle must be (re)built: none yet, or the program changed since it was taken (a retreat
    returns to other sizes than the bundle's). The stamp is the session's program clock, since two batches can name the
    same kind and labels while carrying different parameters."""
    return check is None or session.program_version != checked_at


def serve(connection: Connection, setup: Setup) -> None:
    """The child: build the session, report ready (or why not), then answer ``(tool, arguments, slot, timed)`` until
    closed: ``slot`` is the device slot the call holds, ``timed`` as :func:`timed_call` takes it."""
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
    half: HalfBundle | None = None
    half_at: int | None = None
    # the session's own mask, not the current one: libomp may have bound this thread to one CPU already
    cores, environment = set(CHILD_CPUS.cpus), dict(os.environ)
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
            if wants_half(tool, arguments, timed) and (half is None or session.program_version != half_at):
                with session.stopper.armed():
                    half = half_data(setup, session)
                half_at = session.program_version
            connection.send(answer(session, tool, arguments, data, timed, setup, half))
        except Stopped:
            connection.send(Reply(stopped=True))
        except CRASHES as err:  # the caller reads it as the tool's error
            connection.send(failure(err))


def end_with_parent(parent: int, scratch: str) -> None:
    """End the session once ``parent``, the judge, is gone: only the judge bounds its calls. ``PR_SET_PDEATHSIG`` does
    not serve, because it fires when the creating thread ends, and a handler thread ends with its connection. A PID read
    once may be reused by an unrelated process by the time the parent is gone. The session then ends with that process'
    group, and a scratch removed here is one this session made, so ending early only loses this session."""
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
    """``target`` in a process group of its own, so that ending the session ends the builds and runs it started, and
    with its temporary files in ``scratch``, which outlives a SIGKILL of the session."""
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
        # not a daemon: the session forks and spawns children of its own; the finalizer ends it with the caller, ahead
        # of the join of every child that multiprocessing makes at exit, which a weakref.finalize may come after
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
        """Run ``tool`` (a key of :data:`CALLS`) with ``arguments`` in the session process. A measuring call is stopped
        once ``gone`` is set, and any call after ``timeout_s``.

        :param gone: Set when the client left. A call that holds no device slot finishes either way, for its retry.
        :param slot: The device slot the call holds, which what it starts runs on.
        :param timed: False to leave out the performance of a timed tool."""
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
        """Stop the running ``tool``, a signal per poll (one sent before the session took the call would be lost). A
        session that does not answer is ended, and only then its process is lost."""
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
