# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
""":class:`~tactics.session.Session`: the one API over the seven stages.

Callers name tree rows by label and kernels by name. A row keeps its label while it lives. A change retires the labels
of the rows it consumed. An old label therefore names the same row or is unknown. Every stage has a deterministic
default, and agent calls replace it."""

from __future__ import annotations

import atexit
import concurrent.futures
import copy
import dataclasses
import functools
import re
import shutil
import tempfile
from collections.abc import Callable, Container, Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from functools import wraps
from pathlib import Path
from string import digits
from typing import Any, Concatenate, cast

import dace
import numpy as np
from dace.libraries.standard.nodes.external_call import ExternalCall, data_name, external_calls
from dace.sdfg import nodes
from dace.sdfg.performance_evaluation.helpers import get_uuid
from dace.sdfg.state import BreakBlock, ControlFlowBlock, LoopRegion, SDFGState
from dace.sdfg.validation import InvalidSDFGError
from dace.transformation.passes.privatize_transients import privatize_transient
from ordered_set import OrderedSet
from relayout.ops import Cast, Operation, Unzip
from relayout.passes.sdfg.split_complex import complex_arrays
from relayout.requests import parse_operation

from tactics.answer_models import (
    DEFAULT_ISA,
    PROBE_PIPELINE_DEPTH,
    PROBE_UNROLL,
    BatchResult,
    BatchStatus,
    BatchSubstep,
    Device,
    Legality,
    Move,
    MoveResult,
    Performance,
    PhaseStep,
    ProgramReport,
    Reach,
    Restored,
    StepStatus,
)
from tactics.build.arena import TIMED_REPS
from tactics.build.flags import FpMode
from tactics.build.grading import output_precision, require_bench
from tactics.build.isolation import one_spawned_child
from tactics.build.pass_moves import Pipeline, build_pass_moves
from tactics.build.pipelines import PipelineIr, build_llvm_pipeline, build_mlir_pipeline, pipeline_compiler
from tactics.build.sdfg import force_register_arrays
from tactics.build.toolchain import SymbolValue, parse_params, raw_signature
from tactics.corpus.translate import Prepared, prepare, runtime_sized_scratch
from tactics.ir.comm import Skeleton, comm_class, isolation_refusal, skeleton, skeleton_difference
from tactics.ir.costs import WorkDepth, cost_text, guarded_work_depth
from tactics.ir.dace_types import strings
from tactics.ir.depends import KernelGraph, UnsupportedProgram, kernel_dependencies
from tactics.ir.extract import find_state_of_node
from tactics.ir.introspect import PYTHON, C, Language, Row, describe_graph, enclosing_rows, tree_rows
from tactics.ir.loops import loop_symbol_values
from tactics.ir.names import ROW_NAME, Namer, inline_top_level_nsdfgs, normalize_labels, tree_label
from tactics.ir.subtree import changed_view, subtree
from tactics.records import (
    CRASHES,
    KernelStatus,
    MoveStatus,
    Name,
    Record,
    Refusal,
    Refused,
)
from tactics.run_settings import RunSettings
from tactics.stages import feedback
from tactics.stages.authored import (
    AuthoredMove,
    apply_authored,
    catalogue_dir,
    load_catalogue,
    matches,
)
from tactics.stages.canonicalize import (
    Targets,
    canonicalize,
    explicit_copies,
    finish,
    fuse_and_finish,
    implicit_copies,
    move_cleanup,
    narrow_nested_memlets,
    skew_wavefronts,
)
from tactics.stages.categories import INVERSE, MOVES, Group, MoveName, switched_off
from tactics.stages.compress_indices import (
    NARROW_DTYPES,
    compress_index_arrays,
    compression_refusal,
    index_candidates,
    narrow_index_arrays,
)
from tactics.stages.expand import gpu_backend, implementations, in_doall, set_default_implementations, settle
from tactics.stages.feedback import Evidence, Origin
from tactics.stages.finalize import BenchTarget, Final, assemble
from tactics.stages.gpu_schedule import (
    GPU_QUEUE_SCHEDULES,
    GpuChoice,
    GpuRole,
    GpuSchedule,
    gpu_role,
    plan_set_schedule_gpu,
    set_gpu_choices,
)
from tactics.stages.kernel import (
    DEVICE_UNIT_MARKER,
    DEVICE_UNIT_SUFFIX,
    KernelSource,
    KernelVerdict,
    Probe,
    bounded_probe,
    build_kernel_library,
    computed_symbols_reason,
    cpu_runtime_libraries,
    full_probe,
    kernel_form,
    kernel_runtime_libraries,
    measure_kernel,
    schedule_kernel,
    scheduled_kernel,
    split_kernel_text,
    unchecked_verdict,
    use_kernel_library,
)
from tactics.stages.layout import (
    argument_layouts,
    argument_operation,
    complex_arguments,
    judge_refusal,
    laid_out,
    layout_operation,
    local_operation,
    names_locals,
    physical_inputs,
    planar,
    requests_of,
    transposes,
    unzipped,
)
from tactics.stages.lib_motion import in_flight_refusal
from tactics.stages.moves import (
    DEVICE_KINDS,
    FORCED_LOOP_TO_MAP,
    RUN_ON_KINDS,
    SCOPE_KINDS,
    SIZED,
    SPECS,
    PlanContext,
    check_kind,
    chosen_sizes,
    legal_moves,
    plan_move,
    probe_sizes,
    schedule_text,
    sinkable_containers,
    size_argument,
    split_points,
)
from tactics.stages.performance import Reference, kernel_reports, offload_report, time_program
from tactics.stages.persistent import (
    block_chain,
    consecutive_refusal,
    external_calls_in,
    holds_doall,
    lies_in,
    megakernel_refusal,
    persistent_runs,
    run_blocks,
)
from tactics.stages.phases import PhaseName, checked_phases, phase_order
from tactics.stages.placement import (
    Placement,
    Transfer,
    check_devices,
    default_devices,
    has_device_memory,
    insert_copies,
    kernel_device,
    kernel_interfaces,
    place,
    transfers,
)
from tactics.stages.precision import (
    DTYPES,
    PRECISION_WARNING,
    fp_modes,
    mixed_products,
    precision_candidates,
    precision_refusal,
    set_precision,
)
from tactics.stages.requests import Example, Request, RequestResult, RequestStatus, example_refusal
from tactics.stages.requests import refused as request_refused
from tactics.stages.rewrite import Rewrite
from tactics.stages.schedule import (
    ASSUMED_KINDS,
    SCHEDULE_KINDS,
    ScheduleEdit,
    SyncMode,
    check_happens_before,
    violations_text,
)
from tactics.stages.scopes import (
    is_parallel_kernel,
    lower_default_scopes,
    lower_group_to_external_call,
    node_boundary,
)
from tactics.stages.storage import (
    change_lifetime,
    lifetime_options,
    lifetime_refusal,
    lift_facts,
    liftable,
    privatization_refusal,
    privatize_candidates,
)
from tactics.stages.stress import SerialRuns
from tactics.stages.variants import Variant, VariantCell, build_workers, device_variants, select_variant
from tactics.wire import ROLLBACK_SLOWDOWN, UNDO_DEPTH, Measure, Stage, VerifyMode

#: Characters of a failed build's error text a caller gets back.
ERROR_TAIL = 1500


def kernel_language(device: Device) -> str:
    """The ``write_kernel`` language of a kernel on ``device``: ``cpp`` on the CPU, the GPU form's dialect on the GPU
    (``cuda`` or ``hip``)."""
    return "cpp" if device is Device.CPU else kernel_form(device).language


class Stopped(BaseException):
    """A stopped call's work ends here: not an ``Exception``, so no refused build or failed run absorbs it."""


class Stopper:
    """Stops long measuring work on a signal of the caller. Only an armed section stops at once. It holds no change to
    the program, so the session stays whole."""

    __slots__ = ("armed_now", "asked")

    def __init__(self) -> None:
        self.armed_now = False
        self.asked = False

    def ask(self) -> None:
        """Stop the call: at once in an armed section, else on entering the next one."""
        self.asked = True
        if self.armed_now:
            self.armed_now = False  # the caller signals until it hears back: cleanup on the way out runs to its end
            raise Stopped

    def clear(self) -> None:
        self.asked = False

    @contextmanager
    def armed(self) -> Iterator[None]:
        before, self.armed_now = self.armed_now, True
        try:
            if self.asked:
                raise Stopped
            yield
        finally:
            self.armed_now = before and not self.asked


def computed_symbols(src: KernelSource, sizes: Mapping[str, SymbolValue]) -> list[str]:
    """The symbols kernel ``src`` takes that ``sizes`` has no value for: ones only the running program computes."""
    return [s for s in src.boundary.symbols if s not in sizes]


def marked_persistent(tree: str, tuning: Mapping[str, KernelTuning]) -> str:
    """``tree`` with ``persistent: <blocks>`` on each kernel row whose blocks run as one persistent kernel."""
    held = {kernel: sorted(tuned.persistent) for kernel, tuned in tuning.items() if tuned.persistent}
    if not held:
        return tree

    def marked(line: str) -> str:
        for kernel, names in held.items():
            if f"{kernel}  LIBNODE ExternalCall" in line:
                return f"{line}  persistent: {', '.join(names)}"
        return line

    return "\n".join(marked(line) for line in tree.splitlines())


#: What builds a kernel through :attr:`~tactics.session.Session.pipeline`.
PIPELINES: dict[PipelineIr, Callable[..., None]] = {
    PipelineIr.LLVM: build_llvm_pipeline,
    PipelineIr.MLIR: build_mlir_pipeline,
    PipelineIr.MOVES: build_pass_moves,
}
#: The FP mode a pipeline build is checked at: its passes decide the rounding, so the gate is the strict one.
PIPELINE_FP_MODE = FpMode.STRICT_IEEE


#: What a forced move tells the agent.
FORCED_WARNING = (
    "forced: the compiler did not prove this move legal. If the iterations depend on each other, the program is "
    "wrong, and only a run on data shows it; rollback takes the move back."
)
#: The kind a default stage records in ``Session.applied``, before the stage's name.
DEFAULTS_PREFIX = "defaults-"


#: An MPI, NCCL or RCCL call or header in a kernel source: communication stays in the program's own rows.
COMMUNICATION_SYMBOL = re.compile(r"\bP?MPI_\w+|\b[nr]ccl[A-Z]\w*|<(?:mpi|nccl|rccl)\.h>")


def illegal(kind: str, labels: tuple[str, ...], reason: str, status: MoveStatus = MoveStatus.ILLEGAL) -> MoveResult:
    """The answer of a call that changed nothing, for ``reason``: ``illegal`` unless another ``status`` is given."""
    return MoveResult(status=status, kind=kind, labels=labels, reason=reason)


def stated_assumption[F: Callable[..., "MoveResult"]](apply: F) -> F:
    """``apply`` for an assumed kind. It refuses an empty ``because`` before any change and answers ``assumes:
    <because>``. :meth:`~tactics.session.Session.commit_structured` checks kinds that are assumed only for some
    arguments."""

    @functools.wraps(apply)
    def run(
        session: Session, kind: str, labels: Sequence[str], *args: Any, because: str = "", **kwargs: Any
    ) -> MoveResult:
        legality = MOVES[kind].legality if kind in MOVES else Legality.CHECKED
        if legality is Legality.CHECKED:
            return apply(session, kind, labels, *args, because=because, **kwargs)
        stated = because.strip()
        if not stated and legality is Legality.ASSUMED:
            why = Refused(f"{kind} is an assumed move: say why it stays correct (because).", Refusal.ARGUMENT)
            return illegal(kind, tuple(labels), why)
        result = apply(session, kind, labels, *args, because=because, **kwargs)
        if result.status is not MoveStatus.APPLIED or result.legality is not Legality.ASSUMED:
            return result
        assumes = f"assumes: {stated}"
        return result.model_copy(
            update={"warning": assumes if result.warning is None else f"{assumes}. {result.warning}"}
        )

    return cast(F, run)


def unknown_kernel(missing: Sequence[str], kernels: Iterable[str]) -> Refused:
    """Why names that are no kernel change nothing: one name, or several, with the kernels there are."""
    names = sorted(kernels)
    there = f"kernels are {', '.join(names)}" if names else "the program has no kernel yet"
    if len(missing) == 1:
        return Refused(f"no kernel is named {missing[0]}; {there}.", Refusal.UNKNOWN_LABEL)
    return Refused(f"{', '.join(sorted(missing))} are no kernels; {there}.", Refusal.UNKNOWN_LABEL)


def same_objects(kept: Sequence[object], now: Sequence[object]) -> bool:
    """Whether ``now`` holds the very objects ``kept`` holds, position by position."""
    return len(kept) == len(now) and all(a is b for a, b in zip(kept, now, strict=True))


def row_kind(obj: object) -> str:
    """What a tree row is, in the words of a hint: a kernel, an opaque library call (its node type), a map or a loop."""
    if isinstance(obj, ExternalCall):
        return "kernel"
    if isinstance(obj, nodes.LibraryNode):
        return f"opaque library call ({type(obj).__name__})"
    if isinstance(obj, nodes.MapEntry):
        return "map"
    return "loop" if isinstance(obj, LoopRegion) else "block"


class KernelScope(Record):
    """A kernel :meth:`~tactics.session.Session.default_scopes` made, with the containers it reads and writes."""

    name: str
    reads: tuple[str, ...]
    writes: tuple[str, ...]
    symbols: tuple[str, ...]
    parallel: bool
    #: Temporaries the kernel sizes while it runs: it allocates them itself, has no NumPy oracle (the whole program
    #: checks it) and stays on the CPU.
    runtime_sized: tuple[str, ...] = ()


class KernelProgress(Name):
    """Where the kernel phase stands on a kernel: no source written, a source linked (``write_kernel``), or marked
    done."""

    UNTOUCHED = "untouched"
    EDITED = "edited"
    DONE = "done"


#: The suffix of a kernel scope's read-only contract file, beside its units (``<kernel>.contract.md``).
CONTRACT_SUFFIX = ".contract.md"
#: What ``advance_phase`` into the packet's ``requests_at`` phase asks first (:meth:`~tactics.session.Session.requests_refusal`).
REQUESTS_QUESTION = (
    "Which transformations did you need in the structured and scoped phases that no move offered? Ask with "
    "request_transformation (3+ small before/after pairs each), or pass no_requests with one line why."
)


class KernelInfo(Record):
    """A kernel: device, arguments, producers of each argument (``depends``), loops a value crossed (``carried``),
    ``status`` in the kernel phase and the last measured ``time_us``."""

    name: str
    device: Device
    parallel: bool
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    symbols: tuple[str, ...]
    depends: dict[str, list[str]]
    carried: dict[str, list[str]]
    status: KernelProgress = KernelProgress.UNTOUCHED
    time_us: float | None = None


class KernelFocus(Record):
    """The kernel in focus and its files, one per translation unit, host first. ``write_kernel`` refuses the
    ``read_only`` contract."""

    kernel: str
    files: dict[str, str]
    read_only: tuple[str, ...]


class KernelDone(Record):
    """The finished kernel, the next kernel without a source (``None``: none) and all kernels not done."""

    kernel: str
    next: str | None
    remaining: tuple[str, ...]


def kernel_named(sdfg: dace.SDFG, name: str) -> ExternalCall:
    return next(ext for ext in external_calls(sdfg) if ext.name == name)


class PlaceResult(Record):
    """Once ``applied``: every kernel's device, the copies placed and the transfers the kernel DAG implies
    (``None`` when the analysis refuses the program)."""

    status: MoveStatus
    reason: str = ""
    devices: dict[str, Device] = {}
    copies: tuple[tuple[str, str], ...] = ()
    transfers: tuple[Transfer, ...] | None = None


class KernelLibrary(Record):
    """What :meth:`~tactics.session.Session.optimize_kernel` built and linked."""

    kernel: str
    symbol: str
    abi_order: tuple[str, ...]
    unit: Path
    library: Path
    variant: str

    @property
    def entry(self) -> str:
        return f"{self.symbol}({', '.join(self.abi_order)})"


class KernelOutcome(Record):
    """The result of :meth:`~tactics.session.Session.set_kernel_source` or :meth:`~tactics.session.Session.time_kernel`.
    ``before_us`` is the time before ``write_kernel``."""

    kernel: str
    status: KernelStatus
    reason: str = ""
    time_us: float | None = None
    before_us: float | None = None
    remaining: tuple[str, ...] = ()


def verdict_outcome(kernel: str, verdict: KernelVerdict) -> KernelOutcome:
    """What ``verdict`` says of ``kernel``: unchecked, wrong, or ok with its time."""
    if verdict.unchecked:
        return KernelOutcome(kernel=kernel, status=KernelStatus.UNCHECKED, reason=verdict.unchecked)
    if not verdict.ok:
        reason = verdict.error or f"max rel err {verdict.md_rel:.3g} at {verdict.fp_mode}"
        return KernelOutcome(kernel=kernel, status=KernelStatus.WRONG, reason=reason)
    return KernelOutcome(kernel=kernel, status=KernelStatus.OK, time_us=verdict.time_us)


class Config(Record):
    """The configuration stage 6 chose."""

    compiler: str
    fp_mode: FpMode
    cost_model: str
    flags: tuple[str, ...]
    time_us: float


class Sweep(Record):
    """Stage 6 over one kernel: how many variants were measured, and the winner."""

    kernel: str
    cells: int
    winner: str | None
    config: Config | None


@dataclass(slots=True)
class KernelBuild:
    """The library a kernel links now: the unit it was built from, the variant that built it, its last verdict and
    the compiler's remarks on it."""

    source: KernelSource
    variant: Variant
    archive: Path
    verdict: KernelVerdict | None = None
    remarks: str | None = None
    #: Whether the agent wrote the source (``write_kernel``). A default or swept build is not.
    written: bool = False


@dataclass(frozen=True, slots=True)
class DeviceMove:
    """A device move made in a kernel's placed body. Every later placement lowers the body afresh and makes it again."""

    move: Move
    #: The labels retired before the move, and those its rows got: made again, the rows get them back.
    retired: frozenset[str]
    made: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class KernelTuning:
    """What moves set on one kernel besides its body. It goes with the kernel: a later kernel may take its name."""

    #: What set-schedule-gpu chose for its doalls, by label. Set again after every placement.
    gpu_choices: Mapping[str, GpuChoice] = field(default_factory=dict)
    #: The device moves in its placed body, in order. Kept while the kernel is on the CPU, for its return.
    device_moves: tuple[DeviceMove, ...] = ()
    #: The floating-point mode ``set-fp-mode`` fixed. ``None``: its sweep picks one.
    fp_mode: FpMode | None = None
    #: The blocks of its body that run as its one persistent kernel.
    persistent: frozenset[str] = frozenset()

    def moves(self) -> list[str]:
        """The moves that made it, as an answer names them."""
        made = [f"{MoveName.SET_SCHEDULE_GPU} {label}" for label in self.gpu_choices]
        made += [f"{done.move.kind} {' '.join(done.move.labels)}" for done in self.device_moves]
        made += [f"{MoveName.SET_FP_MODE} {self.fp_mode}"] if self.fp_mode is not None else []
        return made + ([f"{MoveName.PERSISTENT_KERNEL} {' '.join(sorted(self.persistent))}"] if self.persistent else [])


def dropped_tuning(tuning: Mapping[str, KernelTuning], names: Iterable[str]) -> str | None:
    """What a change that removes the kernels ``names`` tells the agent of their ``tuning``. ``None``: they had none."""
    dropped = [f"{', '.join(made)} of {name}" for name in names if name in tuning and (made := tuning[name].moves())]
    return f"dropped with the kernel: {'; '.join(dropped)}" if dropped else None


def keep_labels(body: dace.SDFG, before: Container[str], made: Sequence[str]) -> None:
    """Name the new rows of kind ``made`` in ``body`` as ``made``, in tree order, so the labels the agent read stay
    valid."""
    rows = tree_rows(body)
    fresh = [label for label in rows if label not in before]
    if [label.rstrip(digits) for label in fresh] != [label.rstrip(digits) for label in made]:
        return
    for label, name in zip(fresh, made, strict=True):
        obj = rows[label][0]
        if isinstance(obj, nodes.MapEntry):
            obj.map.label = name
            continue
        obj.label = name
        if isinstance(obj, nodes.LibraryNode):
            obj.name = name


#: Why a rebuild's repeat links a kernel unchecked.
REPEATED = "checked when the agent made it; repeated after the session restarted"


class Codegen(Name):
    """How a kernel without a build of its own is built: stage 5's first configuration, or stage 6's sweep."""

    FIRST = "first"
    SWEEP = "sweep"


@dataclass(frozen=True, slots=True)
class Measured:
    """A measurement and what it was of."""

    inputs: dict[str, np.ndarray]
    reference: Reference | None
    reps: int
    codegen: Codegen
    performance: Performance


@dataclass(frozen=True, slots=True)
class Fastest:
    """The fastest correct program one measure took: its time and the changes that made it."""

    time_us: float
    applied: list[MoveResult]


#: A sweep winner's identity: the kernel, the text of its units, the sizes it was timed at, and the FP mode.
SweepKey = tuple[str, tuple[str, ...], tuple[tuple[str, SymbolValue], ...], str | None]
#: The identity of a first build: everything that changes what it produces.
FirstBuildKey = tuple[
    str,
    tuple[str, ...],
    tuple[tuple[str, SymbolValue], ...],
    str | None,
    Pipeline | None,
    tuple[ScheduleEdit, ...],
    tuple[str, ...],
]


def kept(build: KernelBuild, folder: Path) -> KernelBuild:
    """``build`` with its files copied into ``folder``, so it outlives the work directory. Only bytes are copied,
    because metadata is slow on parallel file systems."""
    folder.mkdir(parents=True, exist_ok=True)
    shared = build.archive.with_suffix(".so")
    paths = [*build.source.units, build.archive, *([shared] if shared.exists() else [])]
    copies = {path: Path(shutil.copyfile(path, folder / path.name)) for path in paths}
    device = build.source.device_unit
    source = dataclasses.replace(
        build.source, unit=copies[build.source.unit], device_unit=copies[device] if device is not None else None
    )
    return KernelBuild(source, build.variant, copies[build.archive], build.verdict)


def scratch_dir() -> Path:
    """A work directory of the session's own, removed when the process exits."""
    path = Path(tempfile.mkdtemp(prefix="nfsession_"))
    atexit.register(shutil.rmtree, path, ignore_errors=True)
    return path


def undone_on_failure[**Params, Answer](
    change: Callable[Concatenate[Session, Params], Answer],
) -> Callable[Concatenate[Session, Params], Answer]:
    """``change``, a :class:`~tactics.session.Session` method, under :meth:`~tactics.session.Session.atomic`."""

    @wraps(change)
    def guarded(session: Session, /, *args: Params.args, **kwargs: Params.kwargs) -> Answer:
        with session.atomic():
            return change(session, *args, **kwargs)

    return guarded


#: A version must be this much slower than the fastest one before ``performance`` restores it, so timing noise undoes
#: nothing.
GUARD_MARGIN = 1 + ROLLBACK_SLOWDOWN / 100


#: The exact spellings ``verify`` takes: a value outside these is refused, never silently treated as ``none``.
VERIFY_MODES: tuple[str, ...] = tuple(VerifyMode)


@dataclass(frozen=True, slots=True)
class CheckData:
    """What a numerical check runs on: the bench's inputs and reference at the small check sizes, and those sizes."""

    inputs: dict[str, np.ndarray]
    reference: Reference | None
    sizes: dict[str, SymbolValue]


def arrays_equal(first: Mapping[str, np.ndarray], second: Mapping[str, np.ndarray]) -> bool:
    """Whether two name-to-array maps hold the same arrays: same names, shapes, dtypes and values."""
    if first.keys() != second.keys():
        return False
    return all(
        first[name].shape == second[name].shape
        and first[name].dtype == second[name].dtype
        and bool(np.array_equal(first[name], second[name]))
        for name in first
    )


def references_equal(first: Reference | None, second: Reference | None) -> bool:
    """Whether two references grade the same: same tolerances, rule, sizes, layouts, parts and outputs."""
    if first is None or second is None:
        return first is None and second is None
    return (
        first.rule is second.rule
        and first.rtol == second.rtol
        and first.atol == second.atol
        and dict(first.sizes) == dict(second.sizes)
        and dict(first.layouts) == dict(second.layouts)
        and dict(first.parts) == dict(second.parts)
        and arrays_equal(first.outputs, second.outputs)
    )


@dataclass(slots=True)
class Checkpoint:
    """What a change to the program can touch: :meth:`~tactics.session.Session.atomic` puts it back when the change
    fails."""

    sdfg: dace.SDFG
    unplaced: dace.SDFG | None
    finished: bool
    unlaid: dace.SDFG | None
    layout: tuple[Operation, ...]
    namer: Namer
    applied: list[MoveResult]
    expanded: dict[str, bool]
    languages: dict[str, Language]
    costs: WorkDepth | None
    costs_skipped: str | None
    sources: dict[str, KernelSource]
    builds: dict[str, KernelBuild]
    prepared: dict[str, Prepared]
    measured: Measured | None
    tuning: dict[str, KernelTuning]
    pipeline: Pipeline | None
    made_by_last: tuple[int, frozenset[str]]
    schedule: tuple[ScheduleEdit, ...]


class PublishingCache[K, V](dict[K, V]):
    """The build cache of a trial. It adds its entries to the session cache too, so no kernel is built twice."""

    __slots__ = ("parent",)

    def __init__(self, parent: dict[K, V]) -> None:
        super().__init__(parent)
        self.parent = parent

    def __setitem__(self, key: K, value: V) -> None:
        super().__setitem__(key, value)
        self.parent[key] = value


class Session:
    """Owner of one program SDFG, advanced stage by stage."""

    __slots__ = (
        "shown",
        "shown_options",
        "applied",
        "shared_root",
        "sdfg",
        "name",
        "targets",
        "sizes",
        "namer",
        "rows",
        "expanded",
        "languages",
        "costs",
        "costs_skipped",
        "work_dir",
        "kernel_deps",
        "unplaced",
        "finished",
        "unlaid",
        "layout",
        "distributed",
        "sources",
        "builds",
        "prepared",
        "codegen",
        "swept",
        "swept_dir",
        "first_builds",
        "sweep_cells",
        "check_sizes",
        "check_draw",
        "half_draw",
        "oracles_out_of_time",
        "oracles_failed",
        "bench_inputs",
        "measured",
        "tuning",
        "pipeline",
        "made_by_last",
        "bench",
        "stopper",
        "in_atomic",
        "checkpoint",
        "history",
        "program_version",
        "offered_memo",
        "focus",
        "kernels_done",
        "kernel_times",
        "disabled_moves",
        "authored",
        "agent_phases",
        "sync_mode",
        "schedule",
        "serial_runs",
        "phase",
        "phase_exits",
        "phase_starts",
        "fastest",
        "requests",
        "requests_at",
        "requests_mark",
        "settings",
    )

    def __init__(
        self,
        sdfg: dace.SDFG,
        targets: Targets | None = None,
        name: str | None = None,
        work_dir: str | None = None,
        sizes: Mapping[str, SymbolValue] | None = None,
        codegen: Codegen = Codegen.FIRST,
        namer: Namer | None = None,
        settings: RunSettings | None = None,
        catalogue: Mapping[str, AuthoredMove] | None = None,
    ) -> None:
        """Open a session on ``sdfg``.

        :param sizes: Value of every symbol, to check and time kernels.
        :param codegen: The build of a kernel without its own: ``first`` takes stage 5's first configuration, ``sweep``
            the fastest correct one of stage 6.
        :param namer: The row names ``sdfg`` already carries. Fresh by default.
        :param settings: What the run fixes, such as switched-off moves and agent phases. By default every move and
            phase is on.
        :param catalogue: Authored moves by kind. By default from the settings' folder, else the judge's.
        :raises ValueError: A catalogue entry does not load."""
        #: What the run fixes.
        self.settings = settings if settings is not None else RunSettings()
        #: How streams and synchronization are made. ``manual`` adds the ``schedule`` phase.
        self.sync_mode = self.settings.sync_mode
        #: The schedule phase's edits of the kernels' scheduled bodies, in the order they were applied.
        self.schedule: tuple[ScheduleEdit, ...] = ()
        #: The serial schedule's runs at the check sizes. Every schedule move is compared with them.
        self.serial_runs: SerialRuns | None = None
        #: The phases the agent runs, in order. The session starts in the first (:meth:`enter_first_phase`).
        self.agent_phases = self.settings.phases
        #: The phase the agent is in.
        self.phase: PhaseName = self.agent_phases[0]
        #: The program as the agent left each phase it left, for :meth:`prev_phase`.
        self.phase_exits: dict[PhaseName, Checkpoint] = {}
        #: Where each phase the agent entered starts in :attr:`applied`, for the summary of the phase it leaves.
        self.phase_starts: dict[PhaseName, int] = {}
        #: What is switched off for the whole run.
        self.disabled_moves = self.settings.disabled
        #: The authored moves this session offers, by kind. It is a copy, so a change to the caller's catalogue has no
        #: effect.
        self.authored: Mapping[str, AuthoredMove] = (
            dict(catalogue) if catalogue is not None else load_catalogue(self.settings.catalogue or catalogue_dir())
        )
        self.sdfg: dace.SDFG = sdfg
        self.targets = targets if targets is not None else Targets()
        self.name = name or sdfg.label
        self.sizes: dict[str, SymbolValue] = dict(sizes) if sizes is not None else {}
        self.namer = namer if namer is not None else Namer()
        normalize_labels(sdfg, self.namer)
        self.rows: dict[str, Row] | None = None
        #: Every call that changed the program, in order: moves, defaults, scopes and written kernels.
        self.applied: list[MoveResult] = []
        #: The folder under which finalize builds a library the judge accepts. The shared folder when ``None``.
        self.shared_root: str | None = None
        # labels whose content describe() shows, kept while their rows live, and the work and depth it prints
        self.expanded: dict[str, bool] = {}
        # the tree the agent last read whole, which a move's answer brings up to date with the subtree it rewrote
        self.shown: str | None = None
        #: How :attr:`shown` was printed, so a move answers in the same form. Never with costs, which are slow.
        self.shown_options: tuple[bool, bool] = (False, False)
        # labels whose leaf bodies describe() prints in another language than the row around them, kept while they live
        self.languages: dict[str, Language] = {}
        self.costs: WorkDepth | None = None
        # why describe() printed no costs for this program, or None when it printed them
        self.costs_skipped: str | None = None
        self.work_dir = Path(work_dir) if work_dir else scratch_dir()
        self.kernel_deps: KernelGraph | None = None
        # the program before stage 4, so a new placement starts from it
        self.unplaced: dace.SDFG | None = None
        #: Whether the stages after fusion ran. The cleanup then keeps map bodies flat.
        self.finished = False
        # the program before its first request, which every request rewrites again with all the operations so far
        self.unlaid: dace.SDFG | None = None
        #: The layout and cast operations the program works on its arguments by, in order. The bench's ``requests``.
        self.layout: tuple[Operation, ...] = ()
        #: The arguments the bench splits over the ranks (its spec's ``mpi.arrays``): their layout is the bench's.
        self.distributed: frozenset[str] = frozenset()
        self.sources: dict[str, KernelSource] = {}
        self.builds: dict[str, KernelBuild] = {}
        self.prepared: dict[str, Prepared] = {}
        self.codegen: Codegen = codegen
        # sweep winners by kernel source and sizes, shared with every trial so a kernel is swept once
        self.swept: dict[SweepKey, KernelBuild] = {}
        # where a cached winner's units and archive are kept, so they outlive the trial that swept them
        self.swept_dir = self.work_dir / "swept"
        # first-configuration builds by the same key, with their verdicts: a move rebuilds only the kernels it changed
        self.first_builds: dict[FirstBuildKey, KernelBuild] = {}
        # the cells of a stopped sweep, by the same key
        self.sweep_cells: dict[SweepKey, dict[Variant, VariantCell]] = {}
        # the sizes a kernel's oracle falls back to when it cannot finish at ``sizes``; None: no bound on the oracle
        self.check_sizes: dict[str, SymbolValue] | None = None
        #: The bench inputs at the check sizes and their reference, drawn once. ``None`` until the first check.
        self.check_draw: tuple[dict[str, np.ndarray], Reference] | None = None
        #: The same for the half measure: the bench's inputs at half the rung's sizes and their reference, drawn once.
        self.half_draw: tuple[dict[str, np.ndarray], Reference] | None = None
        # the oracles (by source) that did not finish at ``sizes``, so a retry does not spend their budget again
        self.oracles_out_of_time: set[str] = set()
        # Oracles that did not finish at the check sizes, with why, so no retry spends budget on them.
        self.oracles_failed: dict[str, str] = {}
        # Cached benchmark inputs per array-shape signature so kernel probes reuse program argument data.
        self.bench_inputs: dict[tuple[tuple[str, tuple[int, ...]], ...], dict[str, np.ndarray]] = {}
        # :meth:`performance` of the current program, dropped by every change to it
        self.measured: Measured | None = None
        #: What moves set on each kernel, by name (:meth:`tune`). Replaced when it changes, never changed in place.
        self.tuning: dict[str, KernelTuning] = {}
        #: The agent's own pass pipeline every CPU kernel is built through. ``None``: Tactics'.
        self.pipeline: Pipeline | None = None
        # the bench task :meth:`finalize` assembles for; set by whoever started the session from a bench kernel
        self.bench: BenchTarget | None = None
        self.stopper = Stopper()
        # inside :meth:`atomic`: its outermost call owns the checkpoint
        self.in_atomic = False
        # the program before the change :meth:`atomic` is running, and before each of the last changes kept for undo
        self.checkpoint: Checkpoint | None = None
        self.history: list[Checkpoint] = []
        #: A clock on the program. Every commit and restore moves it forward, so a check bundle can tell that the
        #: program changed.
        self.program_version: int = 0
        #: :meth:`origins` as last listed, with :attr:`program_version` and :meth:`listing_state` at that time.
        self.offered_memo: tuple[int, tuple[object, ...], dict[str, Origin]] | None = None
        #: The rows the last applied move made, with that move's index in :attr:`applied`. Any later change voids it.
        self.made_by_last: tuple[int, frozenset[str]] = (-1, frozenset())
        #: The kernel the agent's kernel work is scoped to (:meth:`focus_kernel`). ``None`` before the first.
        self.focus: str | None = None
        #: The kernels the agent marked done (:meth:`done_kernel`) in this kernels phase.
        self.kernels_done: OrderedSet[str] = OrderedSet([])
        #: The last time ``write_kernel`` or ``time_kernel`` measured of each kernel, in microseconds.
        self.kernel_times: dict[str, float] = {}
        #: The fastest correct program by measure: half and full times never compare, so each keeps its own version.
        self.fastest: dict[Measure, Fastest] = {}
        #: The transformations the agent asked for (:meth:`request_transformation`), recorded in order.
        self.requests: list[Request] = []
        #: The phase entered only after a request or a reason for none (:meth:`requests_refusal`). ``None``: never.
        self.requests_at = self.settings.requests_at
        #: How many :attr:`requests` there were when the agent entered its phase.
        self.requests_mark = 0

    @contextmanager
    def atomic(self) -> Iterator[None]:
        """A failure or stop inside the block leaves the session unchanged. A copy waits to replace the program. Calls
        nest. A nested block keeps its own checkpoint for :meth:`undo`, because ``tune_move`` and ``apply_moves`` run
        moves inside an outer block."""
        if self.in_atomic:
            outer, self.checkpoint = self.checkpoint, self.saved()
            try:
                yield
            finally:
                self.checkpoint = outer
            return
        saved, history = self.saved(), list(self.history)
        self.in_atomic, self.checkpoint = True, saved
        try:
            yield
        except (*CRASHES, Stopped):
            self.restore(saved)
            self.history[:] = history  # by content: a full history drops its oldest for each new one
            raise
        finally:
            self.in_atomic, self.checkpoint = False, None

    def saved(self) -> Checkpoint:
        """The program and all that a change can touch, copied for :meth:`restore`. Check sizes belong to the caller and
        stay out."""
        return Checkpoint(
            sdfg=copy.deepcopy(self.sdfg),
            unplaced=copy.deepcopy(self.unplaced),
            finished=self.finished,
            unlaid=self.unlaid,  # replaced, never changed
            layout=self.layout,
            namer=copy.deepcopy(self.namer),
            applied=list(self.applied),
            expanded=dict(self.expanded),
            languages=dict(self.languages),
            costs=self.costs,
            costs_skipped=self.costs_skipped,
            sources=dict(self.sources),
            builds={name: copy.deepcopy(build) for name, build in self.builds.items()},
            prepared=dict(self.prepared),
            measured=self.measured,
            tuning=self.tuning,  # replaced, never changed
            pipeline=self.pipeline,
            made_by_last=self.made_by_last,
            schedule=self.schedule,
        )

    def restore(self, saved: Checkpoint) -> None:
        """Restore ``saved``, including the namer, so a session rebuilt from the journal names rows the same way. Open
        rows and languages stay where their row still exists."""
        viewed, languages = self.expanded, self.languages
        live = tree_rows(saved.sdfg).keys()
        self.program_version += 1
        self.namer = saved.namer
        self.sdfg, self.unplaced, self.finished = saved.sdfg, saved.unplaced, saved.finished
        self.unlaid, self.layout = saved.unlaid, saved.layout
        self.applied = saved.applied
        self.expanded = {**saved.expanded, **{label: shown for label, shown in viewed.items() if label in live}}
        self.languages = {**saved.languages, **{label: lang for label, lang in languages.items() if label in live}}
        self.costs, self.costs_skipped = saved.costs, saved.costs_skipped
        # the rows and the kernel graph hold nodes of the program just dropped
        self.rows, self.kernel_deps = None, None
        self.sources, self.builds, self.prepared = saved.sources, saved.builds, saved.prepared
        self.kernel_times = {}  # timed against builds the restored program may no longer link
        self.measured = saved.measured
        self.tuning = saved.tuning
        self.pipeline = saved.pipeline
        self.made_by_last = saved.made_by_last
        self.schedule = saved.schedule

    def take_back(self, saved: Checkpoint) -> None:
        """:meth:`restore` past changes the agent read the answers of: no label handed out since is handed out again."""
        counters = self.namer.counters
        self.restore(saved)
        self.namer.counters = counters

    def tuning_of(self, name: str) -> KernelTuning:
        return self.tuning.get(name, KernelTuning())

    def tune(self, name: str, **changes: Any) -> None:
        """Set the fields ``changes`` of kernel ``name``'s :class:`KernelTuning`."""
        self.tuning = {**self.tuning, name: dataclasses.replace(self.tuning_of(name), **changes)}

    def drop_tuning(self, names: Sequence[str]) -> str | None:
        """Forget the tuning of the removed kernels ``names``. What the answer says of it (:func:`dropped_tuning`)."""
        dropped = dropped_tuning(self.tuning, names)
        self.tuning = {kernel: tuned for kernel, tuned in self.tuning.items() if kernel not in names}
        return dropped

    def unchanged[Answer](self, answer: Answer) -> Answer:
        """``answer``, which refuses the change :meth:`atomic` is running, with the program put back as it was."""
        assert self.checkpoint is not None, "a change runs under atomic"
        self.restore(self.checkpoint)
        return answer

    def remember(self) -> None:
        """Keep the program as it was before the change :meth:`atomic` is running, for :meth:`undo`. The last
        :data:`UNDO_DEPTH` changes are kept."""
        assert self.checkpoint is not None, "a change runs under atomic"
        self.history.append(self.checkpoint)
        del self.history[:-UNDO_DEPTH]

    def recorded(self, done: MoveResult) -> MoveResult:
        """Add ``done`` to :attr:`applied` and keep the program before it for :meth:`undo`.

        :raises ValueError: A move that is no schedule move broke the schedule. The :meth:`atomic` block then undoes it.
        """
        if self.schedule and done.kind not in SCHEDULE_KINDS:
            self.check_schedule(done.kind)
        done = self.justified(done)
        self.applied.append(done)
        # a schedule move leaves the program and its serial schedule as they were
        if done.kind not in SCHEDULE_KINDS:
            self.program_version += 1
        self.made_by_last = (-1, frozenset())
        self.remember()
        return done

    def justified(self, done: MoveResult) -> MoveResult:
        """``done`` with its legality: the planner's finding, else assumed for forced, schedule and agent-written moves.

        :raises ValueError: A kind that depends on its arguments came without a finding."""
        if done.legality is not None:
            return done
        authored = done.kind in self.authored or done.kind == MoveName.WRITE_KERNEL
        if done.forced or authored or done.kind in ASSUMED_KINDS:
            legality = Legality.ASSUMED
        else:
            legality = MOVES[done.kind].legality if done.kind in MOVES else Legality.CHECKED
        if legality is Legality.EITHER:
            raise ValueError(f"{done.kind}: nothing says whether this application is checked or assumed")
        return done.model_copy(update={"legality": legality})

    @undone_on_failure
    def undo(self) -> MoveResult:
        """Return to the program before the last kept move or default stage. No label is handed out twice. With nothing
        kept it changes nothing."""
        if not self.history:
            reason = f"nothing to roll back: no change was made, or the last {UNDO_DEPTH} are taken back; unchanged."
            return self.justified(
                MoveResult(status=MoveStatus.APPLIED, kind=MoveName.ROLLBACK, labels=(), reason=reason)
            )
        saved = self.history.pop()
        undone = self.applied[min(len(saved.applied), len(self.applied) - 1)]
        self.take_back(saved)
        return self.justified(
            MoveResult(
                status=MoveStatus.APPLIED, kind=MoveName.ROLLBACK, labels=undone.labels, reason=f"undid {undone.kind}"
            )
        )

    def request_transformation(
        self,
        name: str,
        description: str,
        rows: Sequence[str],
        examples: Sequence[Example | Mapping[str, str]],
        reference: str = "",
    ) -> RequestResult:
        """Record a transformation that no move offers. The program does not change. A failed check refuses it. No
        example may copy ``reference``."""
        pairs = [Example.model_validate(example) for example in examples]
        unknown = [row for row in rows if row not in self.row_index()]
        if unknown:
            return request_refused(name, rows, f"no tree row is labeled {', '.join(unknown)}.", Refusal.UNKNOWN_LABEL)
        reason = example_refusal(pairs, self.targets, reference)
        if reason:
            return request_refused(name, rows, reason, Refusal.ARGUMENT)
        self.requests.append(Request(name=name, description=description, rows=tuple(rows), examples=pairs))
        return RequestResult(status=RequestStatus.RECORDED, name=name, rows=tuple(rows))

    def keep_fastest(self, report: ProgramReport, measure: Measure = Measure.FULL) -> Restored | None:
        """Keep the fastest correct version and roll back a version slower by more than :data:`GUARD_MARGIN`. Half and
        full times never compare. A correctness measure keeps nothing."""
        if measure is Measure.CORRECTNESS or report.correct is not True or report.time_us is None:
            return None
        quickest = self.fastest.get(measure)
        if quickest is None or report.time_us < quickest.time_us:
            self.fastest[measure] = Fastest(report.time_us, list(self.applied))
            return None
        # by identity: a record holds no sizes, so two tile sizes leave equal records
        if report.time_us <= quickest.time_us * GUARD_MARGIN or same_objects(quickest.applied, self.applied):
            return None
        depth = next(
            (
                len(self.history) - index
                for index in reversed(range(len(self.history)))
                if same_objects(quickest.applied, self.history[index].applied)
            ),
            0,
        )
        rolled = depth
        while depth:
            self.undo()
            depth -= 1
        if rolled == 0:
            # A rollback of the other measure removed this version from history. Adopt the current one, which is
            # correct.
            self.fastest[measure] = Fastest(report.time_us, list(self.applied))
            return None
        return Restored(fastest_us=quickest.time_us, now_us=report.time_us, rolled_back=rolled)

    def bump(self, consumed: Sequence[str] = ()) -> None:
        """After a change to the program: retire the labels of the rows it ``consumed`` and name its new rows."""
        self.namer.retire(tuple(consumed))
        issued = dict(self.namer.counters)
        normalize_labels(self.sdfg, self.namer)
        set_default_implementations(self.sdfg, self.targets)
        # placement decides a kernel's device: pinned to the host stack now, a GPU kernel's arrays would stay there
        force_register_arrays(self.sdfg, kernels=not self.targets.gpu)
        self.rows = None
        opened = any(self.expanded.get(label) for label in consumed)
        spoken: set[Language] = {self.languages[label] for label in consumed if label in self.languages}
        self.expanded = {label: is_open for label, is_open in self.expanded.items() if label in self.row_index()}
        self.languages = {label: lang for label, lang in self.languages.items() if label in self.row_index()}
        self.inherit_view(issued, opened, spoken.pop() if len(spoken) == 1 else None)
        self.costs = None
        self.costs_skipped = None
        self.kernel_deps = None
        self.sources, self.builds, self.prepared = {}, {}, {}
        self.measured, self.kernel_times = None, {}

    def inherit_view(self, issued: Mapping[str, int], opened: bool, language: Language | None) -> None:
        """Give new rows the view of the rows they replaced. Only the outermost new rows take it."""
        if not opened and language is None:
            return
        rows = self.row_index()
        fresh: OrderedSet[str] = OrderedSet([])
        for label in rows:
            match = ROW_NAME.match(label)
            if match is not None and int(match["index"]) >= issued.get(match["kind"], 0):
                fresh.add(label)
        for label in fresh:
            obj, state = rows[label]
            if any(row in fresh for row in enclosing_rows(obj, state)):
                continue
            if opened and isinstance(obj, (SDFGState, nodes.MapEntry)) and not self.is_open(label):
                self.expanded[label] = True
            if language is not None:
                self.languages.setdefault(label, language)

    def row_index(self) -> dict[str, Row]:
        """Tree label -> ``(block or node, state)``, built once per change of the program."""
        if self.rows is None:
            self.rows = tree_rows(self.sdfg)
        return self.rows

    def named_rows(
        self, kind: str, names: tuple[str, ...], rows: dict[str, Row] | None = None
    ) -> list[Row] | MoveResult:
        """The rows ``names`` label (in ``rows``, the program's by default), or the ``not-found`` result: a label no
        row holds, or one a change retired."""
        rows = self.row_index() if rows is None else rows
        missing = [name for name in names if name not in rows]
        if missing:
            gone = [name for name in missing if name in self.namer.retired]
            why = f" ({', '.join(gone)} changed; read the tree again)" if gone else ""
            reason = Refused(f"no tree row is labeled {', '.join(missing)}{why}.", Refusal.UNKNOWN_LABEL)
            return illegal(kind, names, reason, MoveStatus.NOT_FOUND)
        return [rows[name] for name in names]

    def move_rows(self, kind: str, scope: str | None) -> dict[str, Row]:
        """The rows the labels of a ``kind`` move name: the program's, or the body of the kernel ``scope``, as placed
        for a device move."""
        if scope is None:
            return self.row_index()
        structured, device = self.move_programs(scope)
        return tree_rows(device if kind in DEVICE_KINDS else structured)

    def move_programs(self, scope: str | None) -> tuple[dace.SDFG, dace.SDFG]:
        """The programs that structured moves and device moves rewrite, for ``scope`` before and after placement."""
        if scope is None:
            return self.sdfg, self.sdfg
        lowered = self.kernel(scope).standalone_sdfg
        source = lowered if self.unplaced is None else kernel_named(self.unplaced, scope).standalone_sdfg
        if source is None or lowered is None:
            raise ValueError(f"{scope} keeps no SDFG of its nest to rewrite.")
        return source, lowered

    # Stage 1: canonicalize

    def canonicalize(self) -> str:
        """Canonicalize for the session's targets, fusion included and nothing after it. Returns the new tree."""
        canonicalize(self.sdfg, self.targets)
        self.finished = False
        self.bump()
        return self.describe()

    # Stage 2: moves

    def describe(self, bodies: bool = False, deps: bool = False, costs: bool = False) -> str:
        """The program as a text tree with the labels that moves take. A state shows its kernels after :meth:`expand`.
        ``deps`` adds the kernel graph lines, ``costs`` adds work and depth."""
        if costs and self.costs is None:
            self.costs, self.costs_skipped = guarded_work_depth(self.sdfg)
        tree = describe_graph(
            self.sdfg,
            bodies=bodies,
            notes=self.deps_line if deps else None,
            expanded=self.expanded,
            costs=(self.costs or {}) if costs else {},
            languages=self.languages,
        )
        tree = marked_persistent(tree, self.tuning)
        if not costs or self.costs_skipped is None:
            return tree
        header, _, rows = tree.partition("\n")
        return f"{header}\n(no work= or depth=: {self.costs_skipped})\n{rows}"

    def work_depth(self, labels: Sequence[str] = (), formula: bool = False) -> str:
        """Work and depth of the rows ``labels``, or of all rows. Formulas use sizes unless ``formula``. The analysis is
        cached until the program changes."""
        rows = self.row_index()
        named = self.named_rows("get_work_depth", tuple(labels)) if labels else list(rows.values())
        if isinstance(named, MoveResult):
            return f"{named.status}: {named.reason}"
        if self.costs is None:
            self.costs, self.costs_skipped = guarded_work_depth(self.sdfg)
        if self.costs_skipped is not None:
            return f"no work or depth: {self.costs_skipped}"
        facts = self.sdfg.facts()
        lines = []
        for label, (obj, state) in zip(labels or rows, named):
            found = self.costs.get(get_uuid(obj, state) if state is not None else get_uuid(obj))
            if found is not None:
                work, depth = (cost_text(expr, facts, {} if formula else self.sizes) for expr in found)
                lines.append(f"{label}  work={work} depth={depth}")
            elif labels:
                lines.append(f"{label}  no work or depth (DaCe's analysis gives none for this row)")
        sizes = ", ".join(f"{name}={value}" for name, value in sorted(self.sizes.items()))
        note = "formulas in the sizes" if formula or not sizes else f"at {sizes}; formula=true for the formulas"
        if any(isinstance(block, BreakBlock) for block in self.sdfg.all_control_flow_blocks(recursive=True)):
            note += "; a loop with a break is costed at all its iterations"
        return "\n".join([f"work and depth ({note})", *lines])

    def expand(self, labels: Sequence[str]) -> str:
        """Show everything below the states and maps ``labels``. Rows stay open across moves. Return what opened, or why
        nothing did."""
        rows = self.named_rows("expand", tuple(labels))
        if isinstance(rows, MoveResult):
            return f"{rows.status}: {rows.reason}"
        closed = [name for name, (obj, _) in zip(labels, rows) if not isinstance(obj, (SDFGState, nodes.MapEntry))]
        if closed:
            return f"illegal: only states and maps expand; {', '.join(closed)} is neither."
        for label in labels:
            # opened whole: what was closed inside it opens with it
            inner = [row for row, (obj, state) in self.row_index().items() if label in enclosing_rows(obj, state)]
            for row in inner:
                self.expanded.pop(row, None)
            self.expanded[label] = True
        return f"ok: expanded {', '.join(labels)}"

    def is_open(self, label: str) -> bool:
        """Whether the row ``label`` shows its content: its own view entry, else that of the nearest row around it."""
        obj, state = self.row_index()[label]
        for row in (label, *enclosing_rows(obj, state)):
            if row in self.expanded:
                return self.expanded[row]
        return False

    def view(
        self,
        expand: Sequence[str] = (),
        collapse: Sequence[str] = (),
        c: Sequence[str] = (),
        python: Sequence[str] = (),
        root: str | None = None,
    ) -> str:
        """:meth:`expand`, :meth:`collapse` and :meth:`set_language` in one call. Return the tree, or the subtree of
        ``root``. The program stays unchanged."""
        notes = [self.expand(expand)] if expand else []
        if collapse:
            notes.append(self.collapse(collapse))
        requested: tuple[tuple[Sequence[str], Language], ...] = ((c, C), (python, PYTHON))
        notes += [self.set_language(labels, lang) for labels, lang in requested if labels]
        tree = self.describe()
        if root is None:
            self.shown, self.shown_options = tree, (False, False)
            return "\n".join([*notes, tree])
        part = subtree(tree, root)
        return "\n".join([*notes, part if part is not None else f"not-found: no row is labeled {root}."])

    def cpf(self, bodies: bool = False, deps: bool = False, costs: bool = False) -> str:
        """:meth:`describe`, as the agent reads it whole: a later move answers with what it rewrote of this tree."""
        self.shown = self.describe(bodies=bodies, deps=deps, costs=costs)
        self.shown_options = bodies, deps
        return self.shown

    def printed_bodies(self) -> str:
        """Every row body in Python and C. No request example may copy it."""
        rows = self.row_index()
        return "\n".join(
            describe_graph(self.sdfg, bodies=True, costs={}, languages=dict.fromkeys(rows, language))
            for language in (PYTHON, C)
        )

    def changed_tree(self) -> str:
        """The part of the tree that changed since the agent last read it, else the whole tree."""
        bodies, deps = self.shown_options
        tree = self.describe(bodies=bodies, deps=deps)
        text = changed_view(self.shown, tree)
        self.shown = tree
        return text

    def set_language(self, labels: Sequence[str], language: Language) -> str:
        """Print the bodies below ``labels`` in ``language`` until the rows retire. Return what changed, or why nothing
        did."""
        rows = self.row_index()
        unknown = [label for label in labels if label not in rows]
        if unknown:
            return f"illegal: no tree row is labeled {', '.join(unknown)}; nothing changed."
        for label in labels:
            self.languages[label] = language
        return f"ok: {', '.join(labels)} print bodies in {language}"

    def check_numerics(self, check: CheckData) -> str:
        """Why the program computes wrong at the check sizes, or ``""``. A trial builds and runs it once.

        :raises RuntimeError: The program does not build or run."""
        trial = self.trial()
        trial.sizes, trial.codegen = dict(check.sizes), Codegen.FIRST
        try:
            report = trial.check_program(check.inputs, check.reference)
        finally:
            shutil.rmtree(trial.work_dir, ignore_errors=True)
        if report.error:
            # no move is to blame for a compiler or environment failure: naming one would send the agent after it
            raise RuntimeError(f"the batch check could not build or run the program: {report.error}")
        if report.correct is False:
            return f"the outputs {report.mismatched} differ from the reference"
        return ""

    def apply_moves(
        self,
        moves: Sequence[Mapping[str, Any]],
        check: CheckData | None = None,
        verify: VerifyMode = VerifyMode.BATCH,
    ) -> BatchResult:
        """Apply all ``moves`` or none, at most :data:`UNDO_DEPTH`, and check them at the check sizes.

        :param verify: ``batch`` checks at the end and scans prefixes on failure. ``each`` checks after every move.
            ``none`` skips."""
        if verify not in VERIFY_MODES:
            return BatchResult(
                status=BatchStatus.REFUSED,
                failed_at=None,
                substep=BatchSubstep.APPLY,
                reason=f"verify takes {', '.join(VERIFY_MODES)}, not {verify!r}",
                unchecked="not checked (verify refused)",
                refusal=Refusal.ARGUMENT,
            )
        if len(moves) > UNDO_DEPTH:
            return BatchResult(
                status=BatchStatus.REFUSED,
                failed_at=None,
                substep=BatchSubstep.APPLY,
                reason=f"a batch takes at most {UNDO_DEPTH} moves, as many as rollback reaches; got {len(moves)}: "
                "split it",
                unchecked="not checked (batch refused)",
                refusal=Refusal.ARGUMENT,
            )
        saved, history = self.saved(), list(self.history)
        try:
            return self.applied_batch(moves, check, verify, saved, history)
        except BaseException:
            self.restore(saved)
            self.history[:] = history
            raise

    def applied_batch(
        self,
        moves: Sequence[Mapping[str, Any]],
        check: CheckData | None,
        verify: VerifyMode,
        saved: Checkpoint,
        history: list[Checkpoint],
    ) -> BatchResult:
        """:meth:`apply_moves` past its argument checks. A refusal restores ``saved`` and ``history`` itself, and
        the caller restores them when this raises."""
        results: list[MoveResult] = []
        checked = check if verify != "none" and check is not None and check.reference is not None else None
        if verify == VerifyMode.NONE:
            unchecked = "not checked (verify none): performance checks the program"
        elif check is None or check.reference is None:
            unchecked = "the bench has no reference here"
        else:
            unchecked = ""
        after: list[Checkpoint] = []

        def refused(index: int, substep: BatchSubstep, reason: str, refusal: Refusal | None = None) -> BatchResult:
            self.restore(saved)
            self.history[:] = history
            return BatchResult(
                status=BatchStatus.REFUSED,
                failed_at=index,
                substep=substep,
                reason=reason,
                unchecked=unchecked,
                refusal=refusal,
                forced=any(result.forced for result in results),
            )

        for index, arguments in enumerate(moves):
            try:
                result = self.apply_move(**arguments)
            except ValueError as err:
                return refused(index, BatchSubstep.APPLY, f"{type(err).__name__}: {err}", Refusal.ARGUMENT)
            except dace.sdfg.InvalidSDFGError as err:
                return refused(index, BatchSubstep.APPLY, f"{type(err).__name__}: {err}", Refusal.OTHER)
            except (NotImplementedError, RecursionError):
                raise  # a bug of Tactics or DaCe, as any other exception: restored and propagated
            except RuntimeError as err:  # a build or run of the move failed: the move is refused
                return refused(index, BatchSubstep.APPLY, f"{type(err).__name__}: {err}", Refusal.OTHER)
            if result.status is not MoveStatus.APPLIED:
                return refused(index, BatchSubstep.APPLY, str(result.reason) or result.status, result.refusal)
            results.append(result)
            if checked is not None and verify == VerifyMode.EACH:
                try:
                    wrong = self.check_numerics(checked)
                except RuntimeError as err:
                    return refused(index, BatchSubstep.CHECK, str(err))
                if wrong:
                    return refused(index, BatchSubstep.CHECK, wrong)
            elif checked is not None and index < len(moves) - 1:
                after.append(self.saved())
        if checked is not None and verify == VerifyMode.BATCH:
            try:
                wrong = self.check_numerics(checked)
            except RuntimeError as err:  # the program the whole batch leaves: the check after its last move
                return refused(len(moves) - 1, BatchSubstep.CHECK, str(err))
            if wrong:
                first, reason = self.first_wrong(after, checked, wrong)
                return refused(first, BatchSubstep.CHECK, reason)
        return BatchResult(
            status=BatchStatus.APPLIED,
            results=tuple(results),
            unchecked=unchecked,
            forced=any(result.forced for result in results),
        )

    def first_wrong(self, after: Sequence[Checkpoint], check: CheckData, last_wrong: str) -> tuple[int, str]:
        """The first wrong move of a failed batch. Only a forward scan finds it, because a later move can repair a
        prefix. The caller restores the program."""
        for index, checkpoint in enumerate(after):
            self.restore(checkpoint)
            try:
                wrong = self.check_numerics(check)
            except RuntimeError as err:  # the prefix through this move does not build or run
                return index, str(err)
            if wrong:
                return index, wrong
        return len(after), last_wrong

    # Phases (``tactics.stages.phases``)

    def phase_default(self, phase: PhaseName) -> str:
        """Run the default of ``phase``, which the agent does not run, and say what it did."""
        match phase:
            case PhaseName.STRUCTURED:
                self.run_defaults(Stage.MOVES)
                return f"{phase}: the default moves"
            case PhaseName.SCOPES:
                kernels = self.default_scopes()
                return f"{phase}: {len(kernels)} default scopes"
        if phase is PhaseName.KERNELS:
            return f"{phase}: nothing now (finalize builds every kernel)"
        if phase is PhaseName.SCHEDULE:
            return f"{phase}: DaCe's streams and syncs"
        return f"{phase}: no move inside the kernels"

    def close_phase(self, phase: PhaseName) -> str | None:
        """What leaving ``phase`` does: leaving the scopes places every kernel (what no scope covers gets its default
        scope first)."""
        if phase is PhaseName.SCOPES:
            self.run_defaults(Stage.PLACEMENT)
            return "placement: every kernel placed"
        return None

    def pass_phase(self, phase: PhaseName) -> list[str]:
        """Run ``phase``, which the agent passes, by its default and leave it. What each step did."""
        ran = [self.phase_default(phase)]
        return [*ran, closed] if (closed := self.close_phase(phase)) else ran

    def enter_first_phase(self) -> tuple[str, ...]:
        """Run the defaults of the phases before the agent's first. What they did. Called once, after
        canonicalization."""
        order = phase_order(self.sync_mode is SyncMode.MANUAL)
        ran = [line for phase in order[: order.index(self.phase)] for line in self.pass_phase(phase)]
        self.history.clear()
        self.phase_starts[self.phase] = len(self.applied)
        return tuple(ran)

    def next_phase(self) -> PhaseStep:
        """Go to the agent's next phase. The phases between run their defaults. Refused in the last phase."""
        position = self.agent_phases.index(self.phase)
        if position == len(self.agent_phases) - 1:
            reason = f"{self.phase} is the last phase: finalize and score, or return_to_phase to run a phase again."
            return PhaseStep(status=StepStatus.REFUSED, phase=self.phase, reason=reason)
        target = self.agent_phases[position + 1]
        moves = self.applied[self.phase_starts.get(self.phase, 0) :]
        exit_point = self.saved()
        with self.atomic():
            ran = [closed] if (closed := self.close_phase(self.phase)) else []
            order = phase_order(self.sync_mode is SyncMode.MANUAL)
            for phase in order[order.index(self.phase) + 1 : order.index(target)]:
                ran += self.pass_phase(phase)
        summary = self.phase_summary(moves)
        self.phase_exits[self.phase] = exit_point
        self.phase, self.focus, self.requests_mark = target, None, len(self.requests)
        self.kernels_done, self.kernel_times = OrderedSet([]), {}
        self.history.clear()  # rollback takes back changes of the phase the agent is in
        self.phase_starts[target] = len(self.applied)
        return PhaseStep(status=StepStatus.MOVED, phase=target, ran=tuple(ran), summary=summary)

    def requests_refusal(self, no_requests: str | None) -> str | None:
        """Why ``advance_phase`` waits at :attr:`requests_at`: the agent gave no request and no ``no_requests`` reason.
        ``None``: go on."""
        position = self.agent_phases.index(self.phase) + 1
        entering = self.agent_phases[position] if position < len(self.agent_phases) else None
        if (
            entering is None
            or entering is not self.requests_at
            or no_requests
            or len(self.requests) > self.requests_mark
        ):
            return None
        return REQUESTS_QUESTION

    def phase_summary(self, moves: Sequence[MoveResult]) -> str:
        """The phase the agent leaves, in a few lines: the ``moves`` it applied there, and the kernels with their
        devices as leaving it made them."""
        lines = [f"{self.phase}: {len(moves)} move(s) applied"]
        lines += [
            f"  {move.kind} {' '.join(move.labels)}" + (f" in {move.scope}" if move.scope else "") for move in moves
        ]
        devices = self.devices()
        if devices:
            lines.append("kernels: " + ", ".join(f"{name} on {device}" for name, device in devices.items()))
        return "\n".join(lines)

    def prev_phase(self) -> PhaseStep:
        """Undo the current phase and the defaults run on the way into it. Refused in the first phase."""
        position = self.agent_phases.index(self.phase)
        if position == 0:
            reason = f"{self.phase} is the first phase; the canonical parallel form before it runs once."
            return PhaseStep(status=StepStatus.REFUSED, phase=self.phase, reason=reason)
        target = self.agent_phases[position - 1]
        undone = self.phase
        self.take_back(self.phase_exits.pop(target))
        self.phase, self.focus, self.requests_mark = target, None, len(self.requests)
        self.kernels_done, self.kernel_times = OrderedSet([]), {}
        self.history.clear()
        return PhaseStep(status=StepStatus.MOVED, phase=target, undone=(undone,))

    def goto_phase(self, phase: str) -> PhaseStep:
        """Back to the earlier phase ``phase``, every phase after it taken back (:meth:`prev_phase` until there). For
        a later phase, ``advance_phase``."""
        try:
            (wanted,) = checked_phases([phase], self.sync_mode is SyncMode.MANUAL)
        except ValueError as err:
            return PhaseStep(status=StepStatus.REFUSED, phase=self.phase, reason=str(err))
        if wanted not in self.agent_phases or self.agent_phases.index(wanted) >= self.agent_phases.index(self.phase):
            reason = f"return_to_phase returns to an earlier phase the agent runs, one of {self.earlier_phases()}."
            return PhaseStep(status=StepStatus.REFUSED, phase=self.phase, reason=reason)
        undone: list[str] = []
        while self.phase is not wanted:
            undone += self.prev_phase().undone
        return PhaseStep(status=StepStatus.MOVED, phase=wanted, undone=tuple(undone))

    def earlier_phases(self) -> list[str]:
        return [p.value for p in self.agent_phases[: self.agent_phases.index(self.phase)]]

    @undone_on_failure
    def run_defaults(self, stage: Stage) -> object:
        """Run the default of ``stage``.

        :raises ValueError: ``stage`` has no default."""
        done: object
        match stage:
            case Stage.MOVES:
                done = self.default_moves()
            case Stage.FINISH:
                done = self.finish_moves()
            case Stage.SCOPES:
                done = self.default_scopes()
            case Stage.PLACEMENT:
                reason = "the kernels are placed already."
                return self.finish_scopes() or PlaceResult(status=MoveStatus.ILLEGAL, reason=reason)
            case _:
                raise ValueError(f"no default runs at stage {stage!s}")
        if done:
            self.recorded(MoveResult(status=MoveStatus.APPLIED, kind=f"{DEFAULTS_PREFIX}{stage}", labels=(), reason=""))
        return done

    def collapse(self, labels: Sequence[str]) -> str:
        """Hide the content of the open states and maps ``labels``. Return what closed."""
        rows = self.row_index()
        closed = [label for label in labels if label in rows and self.is_open(label)]
        shut = [label for label in labels if label not in closed]
        for label in closed:
            self.expanded[label] = False
        notes = [f"ok: collapsed {', '.join(closed)}"] if closed else []
        if shut:
            notes.append(f"not open: {', '.join(shut)}; only an open state or map collapses.")
        return " ".join(notes)

    def deps_line(self, node: nodes.LibraryNode) -> str | None:
        graph = self.kernel_graph()
        return graph.line(node.label) if node.label in graph.kernels else None

    def list_moves(
        self, kind: str | None = None, scope: str | None = None, labels: Sequence[str] | None = None
    ) -> list[Move]:
        """Every legal move of ``kind``, or of all kinds, in the program or in kernel ``scope``. ``labels`` keeps the
        moves whose rows hold all of them.

        :raises ValueError: Unknown ``scope`` or label."""
        self.check_scope(scope)
        structured, device = self.move_programs(scope)
        rows = self.row_index() if scope is None else tree_rows(structured)
        # a device move names rows of the body as placed, which staging gives rows of its own
        device_rows = rows if scope is None else tree_rows(device)
        wanted = OrderedSet(labels or ())
        unknown = [label for label in wanted if label not in rows and label not in device_rows]
        if unknown:
            raise ValueError(f"no tree row is labeled {', '.join(unknown)}; view_tree prints the labels")
        found = self.legal_matches(kind, structured, device)
        moves = [
            move
            for k, names in found
            for move in self.row_moves(k, names, device_rows if k in DEVICE_KINDS else rows, scope)
        ]
        moves += self.authored_moves(kind, structured)
        if scope is not None:  # an answer carries the fields set, so a move of the program sets no scope
            moves = [move.model_copy(update={"scope": scope}) for move in moves]
        if kind in (None, MoveName.PERSISTENT_KERNEL) and scope is not None:
            moves += [Move(kind=MoveName.PERSISTENT_KERNEL, labels=run, scope=scope) for run in self.runs_of(scope)]
        moves += self.program_moves(kind, scope)
        moves = self.unstaged(moves, scope)
        return [
            move
            for move in moves
            # an authored kind has no row of the table: authored_moves already left it out when switched off
            if (move.kind not in MOVES or self.runs_here(move.kind))
            and (scope is None or move.kind not in MOVES or MOVES[move.kind].reach is not Reach.PROGRAM)
            and wanted <= OrderedSet(move.labels)
        ]

    def runs_here(self, kind: str) -> bool:
        """Whether the built-in ``kind`` is switched on and this machine's GPU backend has its hardware."""
        backend = MOVES[kind].backend
        return switched_off(kind, self.disabled_moves) is None and (backend is None or backend is gpu_backend())

    def unstaged(self, moves: list[Move], scope: str | None) -> list[Move]:
        """``moves`` without the device moves that clash with what the GPU kernel ``scope`` holds."""
        if scope is None:
            return moves
        return [
            move for move in moves if move.kind not in DEVICE_KINDS or self.staging_refusal(move.kind, scope) is None
        ]

    def legal_matches(
        self, kind: str | None, structured: dace.SDFG, device: dace.SDFG
    ) -> list[tuple[str, tuple[str, ...]]]:
        """The legal matches of ``kind``: structured moves on ``structured``, device moves on ``device``."""
        target = self.targets.canon_target
        built_in = kind is None or kind not in self.authored  # an authored kind is no kind legal_moves knows
        found = [m for m in legal_moves(structured, kind, target) if m[0] not in DEVICE_KINDS] if built_in else []
        return found + [m for k in sorted(DEVICE_KINDS) if kind in (None, k) for m in legal_moves(device, k, target)]

    def authored_moves(self, kind: str | None, structured: dace.SDFG) -> list[Move]:
        """The authored moves of ``kind`` (every kind when ``None``) that match rows of ``structured``. None while
        they are switched off."""
        if Group.AUTHORED in self.disabled_moves:
            return []
        return [
            Move(kind=move.kind, labels=tuple(tree_label(obj) for obj in found))
            for move in self.authored.values()
            if kind in (None, move.kind)
            for found in matches(structured, move)
        ]

    def row_moves(self, kind: str, labels: tuple[str, ...], rows: Mapping[str, Row], scope: str | None) -> list[Move]:
        """The moves :meth:`list_moves` offers for one legal match, for example one per implementation or size."""
        if kind == MoveName.SET_LIBRARY_IMPLEMENTATION:
            node, state = rows[labels[0]].call()
            return [
                Move(kind=kind, labels=labels, implementation=name, current=node.implementation)
                for name in implementations(node, self.targets.gpu, in_doall(node, state))
            ]
        if kind == MoveName.SINK_INVARIANT_CODE:
            return [Move(kind=kind, labels=labels, container=name) for name in sinkable_containers(rows[labels[0]])]
        if kind == MoveName.LIFT_TRANSIENT:
            entry, state = rows[labels[0]].doall()
            return [
                Move(kind=kind, labels=labels, container=name)
                for name in liftable(state, entry, lift_facts(state.sdfg.root_sdfg))
            ]
        if kind == MoveName.SPLIT_DOALL:
            entry, state = rows[labels[0]].doall()
            return [Move(kind=kind, labels=labels, at=at) for at in split_points(state, entry)]
        if kind in SCOPE_KINDS:
            if self.scope_refusal(kind, scope) is not None:
                return []
            assert scope is not None, "scope_refusal requires one"
            entry, state = rows[labels[0]].doall()
            if self.in_persistent_run(scope, state, self.move_programs(scope)[0]):
                # the persistent kernel sets the CPU schedule, and the thread block, all a GPU kernel doall takes
                if kind == MoveName.SET_SCHEDULE_CPU or gpu_role(state, entry) is GpuRole.KERNEL:
                    return []
            held = self.tuning_of(scope).gpu_choices.get(labels[0], GpuChoice())
            current = schedule_text(entry) if kind == MoveName.SET_SCHEDULE_CPU else held.text()
            return [Move(kind=kind, labels=labels, current=current)]
        sized = kind in SIZED or kind == MoveName.VECTORIZE_DOALL
        sizes = probe_sizes(kind, [rows[label] for label in labels]) if sized else ()
        return [Move.model_validate({"kind": kind, "labels": labels, size_argument(kind): sizes})]

    def program_moves(self, kind: str | None, scope: str | None) -> list[Move]:
        """The moves on no row that :meth:`list_moves` offers: a kernel's FP mode, an array's precision, a relayout,
        and rollback."""
        moves: list[Move] = []
        # moves on the whole program close with its first kernel, as the program's own rows do
        program_wide = scope is None and not external_calls(self.sdfg)
        if kind in (None, MoveName.SET_FP_MODE) and scope is not None:
            moves += [
                Move(kind=MoveName.SET_FP_MODE, labels=(), fp_mode=mode, scope=scope)
                for mode in fp_modes(self.targets.gpu)
                if mode != self.mode_of(scope)
            ]
        if kind in (None, MoveName.CHANGE_PRECISION) and program_wide:
            moves += [
                Move(kind=MoveName.CHANGE_PRECISION, labels=(), container=name, dtype="float32")
                for name in precision_candidates(self.sdfg)
                if self.sdfg.arrays[name].transient or self.castable(name, "float32")
            ]
        indices = index_candidates(self.sdfg)
        if indices and program_wide:
            moves += [
                Move(kind=compress, labels=(), containers=indices, dtype="uint16")
                for compress in (MoveName.COMPRESS_INDICES, MoveName.COMPRESS_INDICES_ASSUMED)
                if kind in (None, compress)
            ]
        if kind in (None, MoveName.PRIVATIZE_TRANSIENT) and program_wide:
            moves += [
                Move(kind=MoveName.PRIVATIZE_TRANSIENT, labels=(), container=name)
                for name in privatize_candidates(self.sdfg)
            ]
        if kind in (None, MoveName.SET_LIFETIME) and program_wide:
            moves += [
                Move(kind=MoveName.SET_LIFETIME, labels=(), container=name, lifetime=lifetime)
                for name, lifetime in lifetime_options(self.sdfg)
            ]
        if kind in (None, MoveName.RELAYOUT) and program_wide and self.relayout_refusal() is None:
            unlaid = self.unlaid if self.unlaid is not None else self.sdfg
            for listed in transposes(unlaid, self.distributed):
                op = layout_operation(parse_operation(dict(listed), "operation"), unlaid, self.distributed)
                if self.undeliverable((*self.layout, op)) is None:
                    moves.append(Move(kind=MoveName.RELAYOUT, labels=(), operation=listed))
                    break
        if kind in (None, MoveName.COMPLEX_TO_REAL) and program_wide and complex_arrays(self.sdfg):
            moves.append(Move(kind=MoveName.COMPLEX_TO_REAL, labels=()))
        if kind in (None, MoveName.ROLLBACK) and not external_calls(self.sdfg):  # moves close at the first kernel
            moves.append(Move(kind=MoveName.ROLLBACK, labels=()))
        return moves

    def scope_refusal(self, kind: str, scope: str | None) -> Refused | None:
        """Why ``kind`` takes no row of ``scope`` (the program when ``None``), or ``None``: a schedule belongs to the
        device of the kernel it runs in."""
        if kind not in SCOPE_KINDS:
            return None
        if scope is None:
            return Refused(
                f"{kind} sets the schedule of a doall inside a kernel: name its scope (list_kernels).", Refusal.ARGUMENT
            )
        device = kernel_device(self.kernel(scope))
        if kind == MoveName.SET_SCHEDULE_CPU and device is not Device.CPU:
            return Refused(f"{scope} runs on the GPU; set-schedule-cpu sets OpenMP schedules.", Refusal.ARGUMENT)
        if kind == MoveName.SET_SCHEDULE_GPU and device is not Device.GPU:
            return Refused(
                f"{scope} runs on the CPU; set-schedule-gpu takes a kernel placed on the GPU (run-on-gpu).",
                Refusal.ARGUMENT,
            )
        return None

    def keep_valid_gpu_choices(self, scope: str) -> None:
        """Drop the GPU choices that the body of ``scope`` no longer takes after a move."""
        held = self.tuning_of(scope).gpu_choices
        if not held:
            return
        rows = tree_rows(self.move_programs(scope)[0])
        kept: dict[str, GpuChoice] = {}
        for label, choice in held.items():  # in the order they were made, each checked against those kept before it
            if label not in rows:
                continue
            schedule = None if choice.block else choice.schedule
            chunk = choice.chunk if choice.schedule in GPU_QUEUE_SCHEDULES else None
            again = plan_set_schedule_gpu(rows[label], choice.block, schedule, kept, chunk)
            if again == choice:
                kept[label] = choice
        self.tune(scope, gpu_choices=kept)

    def staging_refusal(self, kind: str, scope: str) -> Refused | None:
        """Why ``kind`` clashes with the thread block of the GPU kernel ``scope``, or ``None``."""
        staged = [done.move.kind for done in self.tuning_of(scope).device_moves]
        if kind == MoveName.SET_SCHEDULE_GPU and staged:
            return Refused(
                f"{scope} stages loads through shared memory ({', '.join(staged)}), which sets a thread block of its "
                "own; take one or the other (roll the staging back to set a GPU schedule).",
                Refusal.ARGUMENT,
            )
        if kind in DEVICE_KINDS and any(
            choice.block or choice.schedule is not GpuSchedule.SEQUENTIAL
            for choice in self.tuning_of(scope).gpu_choices.values()
        ):
            return Refused(
                f"{scope} has a GPU schedule, and staging sets a thread block of its own; take one or the other.",
                Refusal.ARGUMENT,
            )
        return None

    def set_gpu_schedule(
        self, names: tuple[str, ...], scope: str, block: Sequence[int], schedule: str | None, chunk: int | None = None
    ) -> MoveResult:
        """Apply ``set-schedule-gpu`` to the doall ``names``. The choice holds through every later placement."""
        kind = MoveName.SET_SCHEDULE_GPU
        structured = self.move_programs(scope)[0]
        rows = self.named_rows(kind, names, tree_rows(structured))
        if isinstance(rows, MoveResult):
            return rows
        held = self.tuning_of(scope).gpu_choices
        choice = plan_set_schedule_gpu(rows[0], block, schedule, held, chunk)
        if not isinstance(choice, GpuChoice):
            return illegal(kind, names, choice)
        if choice.block and self.in_persistent_run(scope, rows[0][1], structured):
            reason = (
                f"{names[0]} runs in the persistent kernel of {scope}, which sets the thread block for all its doalls."
            )
            return illegal(kind, names, Refused(reason, Refusal.ARGUMENT))
        with self.atomic():
            self.tune(scope, gpu_choices={**held, names[0]: choice})
            self.lower_again()
            self.bump()
            reason = f"GPU schedule {choice.text()}"
            return self.recorded(
                MoveResult(status=MoveStatus.APPLIED, kind=kind, labels=names, reason=reason, scope=scope)
            )

    def program_change(
        self, kind: str, reason: str, change: Callable[[], None], warning: str | None = None
    ) -> MoveResult:
        """Apply a kernel setting as one change of ``kind``. Every kernel is rendered and built again. ``warning`` goes
        into the answer."""
        with self.atomic():
            change()
            self.sources, self.builds, self.measured = {}, {}, None
            self.kernel_times = {}
            return self.recorded(
                MoveResult(status=MoveStatus.APPLIED, kind=kind, labels=(), reason=reason, warning=warning)
            )

    def program_rewrite(
        self, kind: str, reason: str, rewrite: Callable[[], None], warning: str | None = None
    ) -> MoveResult:
        """Apply ``rewrite`` of the whole program as one :meth:`program_change`; a placement of the program before it
        no longer holds."""

        def change() -> None:
            rewrite()
            self.unplaced = None
            self.bump()
            self.sdfg.validate()

        return self.program_change(kind, reason, change, warning)

    def apply_authored_move(self, move: AuthoredMove, names: tuple[str, ...], scope: str | None) -> MoveResult:
        """Apply an authored ``move`` to the rows ``names``. A refusal changes nothing."""
        if Group.AUTHORED in self.disabled_moves:
            reason = Refused(
                f"{move.kind} belongs to {Group.AUTHORED}, which this run has switched off.", Refusal.CATEGORY_OFF
            )
            return illegal(move.kind, names, reason)
        if len(names) != len(move.rows):
            raise ValueError(f"{move.kind} takes {len(move.rows)} label(s); got {len(names)}")
        program = self.move_programs(scope)[0]
        rows = self.named_rows(move.kind, names, None if scope is None else tree_rows(program))
        if isinstance(rows, MoveResult):
            return rows

        def commit() -> Refused | None:
            why = apply_authored(program, move, [obj for obj, _ in rows])
            return None if why is None else Refused(why, Refusal.WRONG_ROW_KIND)

        return self.committed(move.kind, names, Rewrite(move.text, commit), scope, program)

    def in_persistent_run(self, scope: str | None, state: ControlFlowBlock | None, body: dace.SDFG) -> bool:
        """Whether ``state`` of kernel ``scope``'s ``body`` lies in a block that runs as the kernel's persistent run."""
        return scope is not None and lies_in(state, self.persistent_of(scope), body)

    def own_schedule_refusal(self, scope: str, run: Sequence[str]) -> Refused | None:
        """Why ``run`` cannot run persistent: a doall in it has a thread block or OpenMP schedule of its own."""
        body = self.move_programs(scope)[0]
        rows = tree_rows(body)
        chosen = [
            label
            for label, choice in self.tuning_of(scope).gpu_choices.items()
            if choice.block and lies_in(rows[label][1], set(run), body)
        ]
        if chosen:
            return Refused(
                f"{', '.join(chosen)} has a thread block of its own, and a persistent kernel sets one for all its "
                "doalls. Roll set-schedule-gpu back first.",
                Refusal.ARGUMENT,
            )
        # on a GPU kernel too: the schedule comes back into force when the kernel moves to the CPU
        scheduled = [
            label
            for label, (node, state) in rows.items()
            if isinstance(node, nodes.MapEntry) and schedule_text(node) != "default" and lies_in(state, set(run), body)
        ]
        if not scheduled:
            return None
        return Refused(
            f"{', '.join(scheduled)} has an OpenMP schedule of its own, and a persistent kernel shares the work of all "
            "its doalls out statically. Set the schedule to default first.",
            Refusal.ARGUMENT,
        )

    def make_persistent(self, names: tuple[str, ...], scope: str | None) -> MoveResult:
        """Run the rows ``names`` of kernel ``scope`` as one persistent kernel. Refused when nothing fuses or the kernel
        already has one."""
        kernels = self.kernels()
        if scope is None:
            reason = Refused(f"persistent-kernel takes scope, one of the kernels {sorted(kernels)}.", Refusal.ARGUMENT)
            return illegal(MoveName.PERSISTENT_KERNEL, names, reason)
        held = sorted(self.persistent_of(scope))
        if held:
            reason = Refused(
                f"{scope} runs {held} as one persistent kernel already; roll it back and apply a longer list.",
                Refusal.ARGUMENT,
            )
            return illegal(MoveName.PERSISTENT_KERNEL, names, reason)
        rows = self.named_rows(MoveName.PERSISTENT_KERNEL, names, tree_rows(self.move_programs(scope)[0]))
        if isinstance(rows, MoveResult):
            return rows
        blocks = run_blocks(rows)
        if isinstance(blocks, Refused):
            return illegal(MoveName.PERSISTENT_KERNEL, names, blocks)
        own_schedule = self.own_schedule_refusal(scope, blocks)
        if own_schedule is not None:
            return illegal(MoveName.PERSISTENT_KERNEL, names, own_schedule)
        ext = kernels[scope]
        blocked = megakernel_refusal(ext, kernel_device(ext), blocks)
        if blocked is not None:
            return illegal(MoveName.PERSISTENT_KERNEL, names, blocked)

        def change() -> None:
            self.tune(scope, persistent=frozenset(blocks))

        done = f"{', '.join(blocks)} of {scope} run as one persistent kernel"
        return self.program_change(MoveName.PERSISTENT_KERNEL, done, change)

    def list_scope_moves(self, kind: str | None = None, scope: str | None = None) -> list[Move]:
        """The legal scope moves of ``kind``, or all: ``run-on-*`` moves, and with ``scope`` its schedules and
        persistent runs.

        :raises ValueError: ``scope`` names no kernel."""
        self.check_scope(scope)
        inside = (
            [m for m in self.list_moves(kind, scope) if m.kind in {*SCOPE_KINDS, MoveName.PERSISTENT_KERNEL}]
            if scope
            else []
        )
        devices = self.devices()
        targets = (
            MoveName.RUN_ON_CPU,
            MoveName.RUN_ON_CPU_PERSISTENT,
            *((MoveName.RUN_ON_GPU, MoveName.RUN_ON_GPU_PERSISTENT) if self.targets.gpu else ()),
        )
        groups = [(name,) for name in devices if scope in (None, name)] + [
            run for run in self.consecutive_kernels() if scope is None or scope in run
        ]
        offered = [
            Move(kind=k, labels=group, current=",".join(devices[name] for name in group))
            for group in groups
            for k in targets
            if kind in (None, k) and self.runs_on(k, group)
        ]
        return inside + offered

    def runs_on(self, kind: str, group: tuple[str, ...]) -> bool:
        """Whether ``kind`` is offered for ``group``. Only a ``-persistent`` kind merges several kernels."""
        if kind not in (MoveName.RUN_ON_CPU_PERSISTENT, MoveName.RUN_ON_GPU_PERSISTENT):
            return len(group) == 1
        return len(group) > 1 or any(self.runs_of(name) for name in group)

    def runs_of(self, name: str) -> list[tuple[str, ...]]:
        """What kernel ``name`` could run as one persistent kernel: none once it does."""
        if self.persistent_of(name):
            return []
        runs = persistent_runs(self.move_programs(name)[0])
        return [run for run in runs if self.own_schedule_refusal(name, run) is None]

    def consecutive_kernels(self) -> list[tuple[str, ...]]:
        """The longest runs of consecutive blocks that each hold only one kernel. A ``-persistent`` move can merge a
        run."""
        runs: list[tuple[str, ...]] = []
        for region in self.sdfg.all_control_flow_regions(recursive=True):
            current: list[str] = []
            for block in [*(block_chain(region) or []), None]:
                held = external_calls_in(block) if block is not None else []
                if isinstance(block, SDFGState) and len(held) == 1 and not holds_doall(block):
                    current.append(held[0].name)
                    continue
                if len(current) > 1:
                    runs.append(tuple(current))
                current = []
        return runs

    def run_on(self, kind: str, names: tuple[str, ...]) -> MoveResult:
        """Place the kernels ``names`` on the device of ``kind``. A ``-persistent`` kind merges them first and makes
        them persistent. A refusal changes nothing."""
        device = Device.GPU if kind in (MoveName.RUN_ON_GPU, MoveName.RUN_ON_GPU_PERSISTENT) else Device.CPU
        kernels = self.kernels()
        unknown = sorted(set(names) - kernels.keys())
        if unknown:
            return illegal(kind, names, unknown_kernel(unknown, kernels), MoveStatus.NOT_FOUND)
        if device is Device.GPU and not self.targets.gpu:
            reason = Refused(f"{kind}: this run has no GPU target.", Refusal.ARGUMENT)
            return illegal(kind, names, reason)
        with self.atomic():
            kept_applied, history = len(self.applied), list(self.history)
            dropped = dropped_tuning(self.tuning, names) if len(names) > 1 else None  # several are merged into one
            outcome = self.placed_on(kind, device, names)
            if isinstance(outcome, Refused):
                self.history[:] = history
                return self.unchanged(illegal(kind, names, outcome))
            del self.applied[kept_applied:]
            self.history[:] = history
            return self.recorded(
                MoveResult(status=MoveStatus.APPLIED, kind=kind, labels=names, reason=outcome, warning=dropped)
            )

    def placed_on(self, kind: str, device: Device, names: tuple[str, ...]) -> str | Refused:
        """:meth:`run_on`'s change, without its bookkeeping: what it did, or why it refuses."""
        placed = self.devices() if self.unplaced is not None else {}
        if kind in (MoveName.RUN_ON_CPU_PERSISTENT, MoveName.RUN_ON_GPU_PERSISTENT):
            merged = self.merged_persistent(device, names)
            if isinstance(merged, Refused):
                return merged
            names = (merged,)
        kernels = self.kernels()
        devices = {k: d for k, d in placed.items() if k in kernels} | dict.fromkeys(names, device)
        result = self.place(devices)
        if result.status is not MoveStatus.APPLIED:
            return Refused(str(result.reason), Refusal.ARGUMENT)
        persistent = sorted(block for name in names for block in self.persistent_of(name))
        return f"{', '.join(names)} on the {device.upper()}" + (
            f", {', '.join(persistent)} persistent" if persistent else ""
        )

    def merged_persistent(self, device: Device, names: tuple[str, ...]) -> str | Refused:
        """Merge ``names`` into one persistent kernel on ``device``. Return its name, or why not."""
        if self.unplaced is not None:
            self.sdfg, self.unplaced = copy.deepcopy(self.unplaced), None
        merged = self.merge_kernels(names) if len(names) > 1 else next(iter(names))
        if isinstance(merged, Refused):
            return merged
        if self.persistent_of(merged):
            return Refused(f"{merged} runs as a persistent kernel already.", Refusal.ARGUMENT)
        runs = persistent_runs(self.move_programs(merged)[0])
        if not runs:
            return Refused(f"{merged} holds no for loop or run of blocks with doalls to run as one.", Refusal.ARGUMENT)
        run = max(runs, key=len)
        blocked = self.own_schedule_refusal(merged, run) or megakernel_refusal(self.kernel(merged), device, run)
        if blocked is not None:
            return blocked
        self.tune(merged, persistent=frozenset(run))
        return merged

    def merge_kernels(self, names: tuple[str, ...]) -> str | Refused:
        """Merge the kernels ``names`` into one. Return its name, or why not."""
        homes = [find_state_of_node(self.sdfg, self.kernel(name)) for name in names]
        refused = consecutive_refusal(names, homes)
        if refused is not None:
            return refused
        region = homes[0].parent_graph
        before = set(region.nodes())
        for name in names:
            unset = self.unset_scope(name)
            if unset.status is not MoveStatus.APPLIED:
                return Refused(str(unset.reason), Refusal.WRONG_ROW_KIND)
        after = block_chain(region) or []
        members = [i for i, block in enumerate(after) if block not in before or block in homes]
        labels = [block.label for block in after[members[0] : members[-1] + 1]]
        scoped = self.set_scope(labels)
        if scoped.status is not MoveStatus.APPLIED:
            return Refused(str(scoped.reason), Refusal.WRONG_ROW_KIND)
        return str(scoped.reason)

    def set_fp_mode(self, scope: str | None, fp_mode: str | None) -> MoveResult:
        """Build kernel ``scope`` in ``fp_mode`` only, from now on. Refused for a mode the target has no build of."""
        kernels = sorted(self.kernels())
        offered = fp_modes(self.targets.gpu)
        if scope is None:
            reason = Refused(f"set-fp-mode takes scope, one of the kernels {kernels}.", Refusal.ARGUMENT)
            return illegal(MoveName.SET_FP_MODE, (), reason)
        if fp_mode is None or fp_mode not in offered:
            reason = Refused(
                f"set-fp-mode takes one of {list(offered)} on this target; not {fp_mode!r}.", Refusal.ARGUMENT
            )
            return illegal(MoveName.SET_FP_MODE, (), reason)
        mode = FpMode(fp_mode)

        def change() -> None:
            self.tune(scope, fp_mode=mode)

        return self.program_change(MoveName.SET_FP_MODE, f"{scope} builds in {mode}", change, PRECISION_WARNING)

    def change_precision(self, container: str | None, dtype: str | None) -> MoveResult:
        """Store ``container`` as ``dtype``. An argument becomes a ``cast`` request."""
        refused = precision_refusal(self.sdfg, container, dtype, self.targets.gpu)
        if refused is not None:
            return illegal(MoveName.CHANGE_PRECISION, (), refused)
        assert container is not None and dtype is not None, "precision_refusal requires both"
        stored, precision = f"{container} stored as {dtype}", DTYPES[dtype]
        if not self.sdfg.arrays[container].transient:
            cast_to = Cast(array=container, to=precision)
            done = self.request(
                MoveName.CHANGE_PRECISION,
                stored,
                lambda unlaid: argument_operation(cast_to, unlaid, self.distributed),
                PRECISION_WARNING,
            )
        else:

            def rewrite() -> None:
                set_precision(self.sdfg, container, precision)

            done = self.program_rewrite(MoveName.CHANGE_PRECISION, stored, rewrite, PRECISION_WARNING)
        mixed = mixed_products(self.sdfg) if done.status is MoveStatus.APPLIED else []
        if not mixed:
            return done
        build = (
            f"arrays of two types now meet in {', '.join(mixed)}, which does not build before {MoveName.INLINE_LIBRARY}"
        )
        return done.model_copy(update={"warning": f"{done.warning}; {build}"})

    def castable(self, name: str, dtype: str) -> bool:
        """Whether a cast of argument ``name`` to ``dtype`` is taken now, for ``list_moves``."""
        cast_to = Cast(array=name, to=DTYPES[dtype])
        return self.relayout_refusal() is None and self.undeliverable((*self.layout, cast_to)) is None

    def compress_indices(self, kind: str, containers: Sequence[str], dtype: str | None) -> MoveResult:
        """Narrow integer index arrays to ``dtype``. ``compress-indices`` keeps a range check, the ``-assumed`` kind has
        none."""
        refused = compression_refusal(self.sdfg, containers, dtype)
        if refused is not None:
            return illegal(kind, (), refused)
        assert dtype is not None, "compression_refusal requires dtype"
        target_dtype = NARROW_DTYPES[dtype]
        narrow = compress_index_arrays if kind == MoveName.COMPRESS_INDICES else narrow_index_arrays

        def rewrite() -> None:
            narrow(self.sdfg, containers, target_dtype)

        how = "first-call range check" if kind == MoveName.COMPRESS_INDICES else "no check"
        return self.program_rewrite(kind, f"{', '.join(containers)} as {dtype} ({how})", rewrite)

    def privatize_transient(self, container: str | None) -> MoveResult:
        """Move the program's temporary ``container`` into the one doall body that uses it."""
        refused = privatization_refusal(self.sdfg, container)
        if refused is not None:
            return illegal(MoveName.PRIVATIZE_TRANSIENT, (), refused)
        assert container is not None, "privatization_refusal requires one"

        def rewrite() -> None:
            privatize_transient(self.sdfg, container)

        return self.program_rewrite(
            MoveName.PRIVATIZE_TRANSIENT, f"{container} moved into the doall that uses it", rewrite
        )

    def set_lifetime(self, container: str | None, lifetime: str | None) -> MoveResult:
        """Allocate the temporary ``container`` per ``lifetime``. Refused with :func:`lifetime_refusal`'s reason."""
        refused = lifetime_refusal(self.sdfg, container, lifetime)
        if refused is not None:
            return illegal(MoveName.SET_LIFETIME, (), refused)
        assert container is not None and lifetime is not None, "lifetime_refusal requires both"

        def rewrite() -> None:
            change_lifetime(self.sdfg, container, lifetime)

        return self.program_rewrite(MoveName.SET_LIFETIME, f"{container} has lifetime {lifetime}", rewrite)

    def complex_to_real(self) -> MoveResult:
        """Store complex arrays as real and imaginary arrays and compute in real arithmetic. Only a relayout may come
        first."""
        if not complex_arrays(self.sdfg):
            return illegal(
                MoveName.COMPLEX_TO_REAL, (), Refused("the program holds no complex array.", Refusal.ARGUMENT)
            )
        unlaid = self.unlaid if self.unlaid is not None else self.sdfg
        passed: list[Unzip] = []
        if self.bench is not None and self.relayout_refusal() is None:
            for op in complex_arguments(unlaid, self.layout):
                if self.undeliverable((*self.layout, *passed, op)) is None:
                    passed.append(op)
        try:
            split = planar(self.sdfg, passed)
        except ValueError as err:  # relayout's refusal, naming what has no split form
            return illegal(MoveName.COMPLEX_TO_REAL, (), Refused(str(err), Refusal.ARGUMENT))

        def rewrite() -> None:
            if passed:
                self.unlaid, self.layout = unlaid, (*self.layout, *passed)
            self.sdfg = split

        parts = f"; the call passes {[op.array for op in passed]} as two arrays each" if passed else ""
        return self.program_rewrite(MoveName.COMPLEX_TO_REAL, f"complex data stored as real parts{parts}", rewrite)

    def relayout_refusal(self) -> str | None:
        """Why no argument can be laid out or cast now, or None: the requests come first, before every other
        change."""
        # Each request adds one layout operation before all other moves. complex-to-real adds several, so nothing
        # follows it.
        split = [move.kind for move in self.applied if move.kind == MoveName.COMPLEX_TO_REAL]
        others = split or sorted({move.kind for move in self.applied[len(self.layout) :]})
        if others:
            return Refused(
                f"lay out or cast the arguments before any other change; {others} came first (roll them back, or keep "
                "the arguments as they are).",
                Refusal.ARGUMENT,
            )
        return None

    def undeliverable(self, operations: Sequence[Operation]) -> str | None:
        """Why no submission of a bench kernel can carry the argument requests ``operations``, or None."""
        if self.bench is None:
            return None
        return judge_refusal(self.bench, operations)

    def relayout_local(self, operation: Operation) -> MoveResult:
        """Lay out internal arrays in place. No caller sees them, so the bench gets no request."""
        try:
            op = local_operation(operation)
            laid = laid_out(self.sdfg, (op,))
        except ValueError as err:  # relayout's refusal, naming what it cannot lay out
            return illegal(MoveName.RELAYOUT, (), Refused(str(err), Refusal.ARGUMENT))

        def rewrite() -> None:
            self.sdfg = laid

        return self.program_rewrite(MoveName.RELAYOUT, f"relayout {op.action.value} (internal)", rewrite)

    def relayout(self, operation: Mapping[str, object]) -> MoveResult:
        """Lay out one argument by ``operation`` as a request. Internal arrays are laid out in place
        (:meth:`relayout_local`)."""
        try:
            op = parse_operation(dict(operation), "operation")
        except ValueError as err:
            return illegal(MoveName.RELAYOUT, (), Refused(str(err), Refusal.ARGUMENT))
        if names_locals(op, self.sdfg):
            return self.relayout_local(op)
        return self.request(
            MoveName.RELAYOUT,
            f"relayout {op.action.value}",
            lambda unlaid: layout_operation(op, unlaid, self.distributed),
        )

    def request(
        self,
        kind: str,
        reason: str,
        operation: Callable[[dace.SDFG], Operation],
        warning: str | None = None,
    ) -> MoveResult:
        """Rebuild from the program before the first request and apply all requests again, so each sees the digits of
        the earlier ones."""
        refused = self.relayout_refusal()
        if refused is not None:
            return illegal(kind, (), refused)
        unlaid = self.unlaid if self.unlaid is not None else self.sdfg
        try:
            op = operation(unlaid)
            undeliverable = self.undeliverable((*self.layout, op))
            if undeliverable is not None:
                raise ValueError(undeliverable)
            laid = laid_out(unlaid, (*self.layout, op))
            laid.validate()
        # relayout's or the judge's refusal, or a library node that takes one element type only
        except (ValueError, InvalidSDFGError) as err:
            return illegal(kind, (), Refused(str(err), Refusal.ARGUMENT))

        def rewrite() -> None:
            self.unlaid, self.layout, self.sdfg = unlaid, (*self.layout, op), laid

        return self.program_rewrite(kind, reason, rewrite, warning)

    @stated_assumption
    def apply_move(
        self,
        kind: str,
        labels: Sequence[str],
        tile_sizes: Sequence[int] = (),
        implementation: str | None = None,
        max_iterations: int = PROBE_UNROLL,
        lanes: Sequence[int] = (),
        block: Sequence[int] = (),
        config_values: Mapping[str, Sequence[int | float]] | None = None,
        symbol: str | None = None,
        value: int | float | None = None,
        scope: str | None = None,
        operation: Mapping[str, object] | None = None,
        isa: str = DEFAULT_ISA,
        force: bool = False,
        schedule: str | None = None,
        chunk: int | None = None,
        threads: int | None = None,
        container: str | None = None,
        containers: Sequence[str] = (),
        fp_mode: str | None = None,
        dtype: str | None = None,
        depth: int = PROBE_PIPELINE_DEPTH,
        at: Mapping[str, str] | None = None,
        because: str = "",
        lifetime: str | None = None,
        condition: str | None = None,
        tolerance: float | None = None,
        every: int = 1,
    ) -> MoveResult:
        """Apply the move ``kind`` to the rows ``labels``. Their labels retire and new rows get new names.

        With ``scope``, a structured move rewrites the kernel body before placement. A device move rewrites the placed
        body and repeats after every placement.

        :param kind: A key of :data:`~tactics.stages.moves.SPECS`.
        :param labels: Labels in the order of the kind: first and second, outer and inner, or map and cut block.
        :param tile_sizes: ``tile-doall``: one positive size per dimension. ``tile-for``: one. ``skew-wavefront``: two
            extents.
        :param implementation: ``set-library-implementation``: one that :meth:`list_moves` offers.
        :param max_iterations: ``unroll-for``, ``unroll-doall``: the largest trip count to unroll.
        :param config_values: ``propagate-config``: values per scalar argument or symbol. The program dispatches on
            them.
        :param symbol: ``specialize-symbol``: the scalar argument or symbol to fix.
        :param value: ``specialize-symbol``: its value on every call.
        :param scope: The kernel that holds the rows. ``None``: the program.
        :param operation: ``relayout``: one operation on an argument (:meth:`relayout`).
        :param lanes: ``vectorize-doall``: lanes per dimension, innermost last.
        :param block: ``stage-loads-shared``, ``set-schedule-gpu``: the thread block, at most three sizes.
        :param isa: ``vectorize-doall``: the ISA of the tiles.
        :param force: ``for-to-doall``: apply although the dependence check fails.
        :param schedule: ``set-schedule-cpu``: the OpenMP schedule, with ``chunk`` and ``threads``.
        :param container: ``sink-invariant-code``: the temporary that sinks. ``lift-transient``,
            ``privatize-transient``, ``set-lifetime``: the temporary.
        :param containers: ``compress-indices``: the read-only integer arrays to narrow to ``dtype``.
            ``exit-on-convergence``: the watched arrays, empty for all.
        :param tolerance: ``exit-on-convergence``: the largest change that counts as none.
        :param every: ``exit-on-convergence``: compare every n-th iteration.
        :param lifetime: ``set-lifetime``: ``scope``, ``program`` or ``persistent``.
        :param depth: ``set-pipeline-depth``: stages, 2 or more.
        :param at: ``split-doall``: parameter and cut, such as ``{"i": "2"}``.
        :param condition: ``early-exit``: the test that leaves the loop.
        :param because: Assumed kinds: the fact about the inputs. Without it the move is refused.
        :returns: The outcome. Only ``applied`` changes the program.
        :raises ValueError: Unknown ``kind`` or wrong number of ``labels``."""
        move = Move(
            kind=kind,
            labels=tuple(labels),
            tile_sizes=tuple(tile_sizes),
            lanes=tuple(lanes),
            block=tuple(block),
            implementation=implementation,
            max_iterations=max_iterations,
            config_values={name: list(values) for name, values in (config_values or {}).items()},
            symbol=symbol,
            value=value,
            scope=scope,
            operation=dict(operation or {}),
            isa=isa,
            force=force,
            schedule=schedule,
            chunk=chunk,
            threads=threads,
            container=container,
            containers=list(containers),
            fp_mode=fp_mode,
            dtype=dtype,
            depth=depth,
            at=dict(at or {}),
            because=because,
            lifetime=lifetime,
            condition=condition,
            tolerance=tolerance,
            every=every,
        )
        made = len(self.applied)
        done = self.dispatch(move)
        if len(self.applied) > made:  # a rollback and an inverse take a change back and add none
            self.applied[-1] = self.applied[-1].model_copy(update={"move": move})
        return done

    def dispatch(self, move: Move) -> MoveResult:
        """``move`` applied by what makes its kind, or why it is refused."""
        kind, names, scope = move.kind, move.labels, move.scope
        if kind in self.authored:
            missing = self.unknown_scope(kind, names, scope)
            if missing is not None:
                return missing
            return self.apply_authored_move(self.authored[kind], names, scope)
        off = self.call_refusal(kind, names)
        if off is not None:
            return illegal(kind, names, off)
        missing = self.unknown_scope(kind, names, scope)
        if missing is not None:
            return missing
        if kind == MoveName.ROLLBACK:
            return self.undo()
        if kind in RUN_ON_KINDS:
            return self.run_on(kind, names)
        sizes = chosen_sizes(kind, move.tile_sizes, move.lanes, move.block)
        if isinstance(sizes, Refused):
            return illegal(kind, names, sizes)
        undone = self.inverse_of_last(kind, names, scope, move.force)
        if undone is not None:
            return undone
        program = self.apply_program_kind(move)
        if program is not None:
            return program
        refusal = self.where_refusal(kind, scope)
        if refusal is not None:
            return illegal(kind, names, refusal)
        if kind == MoveName.SET_SCHEDULE_GPU:
            assert scope is not None, "scope_refusal requires one"
            return self.set_gpu_schedule(names, scope, sizes, move.schedule, move.chunk)
        return self.commit_structured(move.model_copy(update={"tile_sizes": tuple(sizes)}))

    def unknown_scope(self, kind: str, names: tuple[str, ...], scope: str | None) -> MoveResult | None:
        """``not-found`` when ``scope`` names no kernel of the program, else ``None``: a scoped move names its
        kernel."""
        if scope is not None and scope not in self.kernels():
            return illegal(kind, names, unknown_kernel((scope,), self.kernels()), MoveStatus.NOT_FOUND)
        return None

    def check_scope(self, scope: str | None) -> None:
        """:raises ValueError: ``scope`` names no kernel of the program."""
        if scope is not None and scope not in self.kernels():
            raise ValueError(unknown_kernel((scope,), self.kernels()))

    def apply_program_kind(self, move: Move) -> MoveResult | None:
        """Apply a program-wide ``move``, or ``None`` when its kind is none."""
        match move.kind:
            case MoveName.PERSISTENT_KERNEL:
                return self.make_persistent(move.labels, move.scope)
            case MoveName.SET_FP_MODE:
                return self.set_fp_mode(move.scope, move.fp_mode)
            case MoveName.CHANGE_PRECISION:
                return self.change_precision(move.container, move.dtype)
            case MoveName.COMPRESS_INDICES | MoveName.COMPRESS_INDICES_ASSUMED:
                return self.compress_indices(move.kind, move.containers, move.dtype)
            case MoveName.RELAYOUT:
                return self.relayout(move.operation)
            case MoveName.COMPLEX_TO_REAL:
                return self.complex_to_real()
            case MoveName.PRIVATIZE_TRANSIENT:
                return self.privatize_transient(move.container)
            case MoveName.SET_LIFETIME:
                return self.set_lifetime(move.container, move.lifetime)
        return None

    def commit_structured(self, move: Move) -> MoveResult:
        """Rewrite the rows of ``move`` in its scope, restore canonical form, name and record. A device move is kept per
        kernel."""
        kind, names, scope = move.kind, move.labels, move.scope
        structured, device = self.move_programs(scope)
        target = device if kind in DEVICE_KINDS else structured
        rows = self.named_rows(kind, names, None if scope is None else tree_rows(target))
        if isinstance(rows, MoveResult):
            return rows
        persistent = kind == MoveName.SET_SCHEDULE_CPU and self.in_persistent_run(scope, rows[0].state, target)
        context = PlanContext(target, self.work_dir / "config", self.targets.canon_target, persistent)
        plan = plan_move(move, rows, context)
        if kind == MoveName.SET_LIBRARY_IMPLEMENTATION and isinstance(plan, Rewrite):
            node, state = rows[0].call()
            offered = implementations(node, self.targets.gpu, in_doall(node, state))
            if move.implementation not in offered:
                plan = Refused(
                    f"{names[0]} takes one of {list(offered)} on this target; not {move.implementation!r}.",
                    Refusal.ARGUMENT,
                )
        if kind == MoveName.EARLY_EXIT and scope is not None and isinstance(plan, Rewrite):
            plan = self.persistent_exit_refusal(scope, rows[0].loop()) or plan
        if not isinstance(plan, Rewrite):
            return illegal(kind, names, plan)
        if plan.unproven and not move.because.strip():
            why = f"{kind} is not proven here: {plan.unproven}. Say why it stays correct (because)."
            return illegal(kind, names, Refused(why, Refusal.ARGUMENT))
        done = self.committed(kind, names, plan, scope, target)
        if kind in DEVICE_KINDS and scope is not None and done.status is MoveStatus.APPLIED:
            made = Move(
                kind=kind, labels=names, block=tuple(move.tile_sizes), depth=move.depth, isa=move.isa, scope=scope
            )
            rows_made = tuple(label for label in tree_rows(target) if label in self.made_by_last[1])
            kept = DeviceMove(made, frozenset(self.namer.retired - set(names)), rows_made)
            self.tune(scope, device_moves=(*self.tuning_of(scope).device_moves, kept))
        return done

    def persistent_exit_refusal(self, scope: str, loop: LoopRegion) -> Refused | None:
        """Why ``loop`` of kernel ``scope`` takes no early exit: it runs inside the kernel's persistent run or is
        pipelined, and neither takes a break."""
        tuning = self.tuning_of(scope)
        pipelined = (done.move.labels for done in tuning.device_moves if done.move.kind == MoveName.SET_PIPELINE_DEPTH)
        held = tuning.persistent.union(*pipelined)
        block: ControlFlowBlock | None = loop
        while block is not None and not isinstance(block, dace.SDFG):
            if block.label in held:
                return Refused(
                    f"{loop.label} is in the persistent run or the pipeline of {scope}, which take no break: roll that "
                    "move back first.",
                    Refusal.ARGUMENT,
                )
            block = block.parent_graph
        return None

    def committed(
        self, kind: str, names: tuple[str, ...], plan: Rewrite, scope: str | None, target: dace.SDFG
    ) -> MoveResult:
        """Commit ``plan`` on ``target``, restore canonical form, name rows, check and record."""
        before = skeleton(self.sdfg)
        with self.atomic():
            if kind in DEVICE_KINDS:
                normalize_labels(target, self.namer)  # the lowering's own rows, which are none this move makes
            labels_now = self.labels_in(scope, target)
            ran_persistent = (
                self.persistent_of(scope) if scope is not None and kind not in DEVICE_KINDS else frozenset()
            )
            persistent = [b for b in target.all_control_flow_blocks(recursive=True) if b.label in ran_persistent]
            made = plan.commit()
            if isinstance(made, Refused):  # the rewrite may have stopped halfway
                return self.unchanged(illegal(kind, names, made))
            if kind == MoveName.INLINE_LIBRARY:
                # the expansion's maps join the program in canonical form, as rows the other moves take
                settle(cast(list[nodes.NestedSDFG], made), self.targets)
            if kind in (MoveName.PROPAGATE_CONFIG, MoveName.SPECIALIZE_SYMBOL):
                # a new program whose branches call nests; the inlining below makes their blocks rows
                target = cast(dace.SDFG, made)
                self.sdfg = target
            # an authored move leaves canonical form itself: its gate refuses one the cleanup would change
            if kind not in DEVICE_KINDS and kind not in self.authored:
                # a move may leave a nest at the top of a state (MapFission does), which only canonical form keeps
                # correct
                inline_top_level_nsdfgs(target)
                # the cleanup keeps the map-body form the move was listed and planned on
                move_cleanup(target, normalize_bodies=not self.finished)
                # a copy the move made, or one the cleanup left, is a lib_copy row
                explicit_copies(target)
                # an interchange that builds a nest leaves its outer memlets whole; fusions and the schedule
                # inference read them
                narrow_nested_memlets(target)
            # setting an implementation changes a property of the row, not the row: its label stays
            consumed = () if kind == MoveName.SET_LIBRARY_IMPLEMENTATION else names
            if scope is None:
                self.unplaced = None
            else:
                self.namer.retire(consumed)
                normalize_labels(target, self.namer)
                consumed = ()
                if persistent:
                    left = set(target.all_control_flow_blocks(recursive=True))
                    renamed = [b.label for b in persistent if b in left]
                    rewritten = self.sdfg if self.unplaced is None else self.unplaced
                    ext, device = kernel_named(rewritten, scope), self.devices().get(scope, Device.CPU)
                    if len(renamed) != len(persistent) or megakernel_refusal(ext, device, renamed) is not None:
                        why = f"{kind} would take apart the persistent run {sorted(ran_persistent)} of {scope}: roll it back first."
                        return self.unchanged(illegal(kind, names, Refused(why, Refusal.WRONG_ROW_KIND)))
                    self.tune(scope, persistent=frozenset(renamed))
                if self.unplaced is not None and kind not in DEVICE_KINDS:
                    self.keep_valid_gpu_choices(scope)
                    self.lower_again()
            self.bump(consumed)
            # a move DaCe's own check let through may still build what its validation refuses: refused here, undone
            target.validate()
            broken = None if before is None else self.comm_refusal(before)
            if broken is not None:
                return self.unchanged(illegal(kind, names, Refused(f"{kind} would {broken}.", Refusal.EFFECTS)))
            forced = plan.name == FORCED_LOOP_TO_MAP
            done = MoveResult(
                status=MoveStatus.APPLIED,
                kind=kind,
                labels=names,
                reason=plan.name,
                scope=scope,
                forced=forced,
                legality=plan.legality,
                warning=FORCED_WARNING if forced else None,
            )
            done = self.recorded(done)
            self.made_by_last = (len(self.applied) - 1, frozenset(self.labels_in(scope, target) - labels_now))
        return done

    def comm_refusal(self, before: Skeleton) -> str | None:
        """The invariant of a distributed program that the change breaks (``docs/design/comm-nodes.rst``, section 4), or
        ``None``."""
        reason = (
            skeleton_difference(before, skeleton(self.sdfg))
            or isolation_refusal(self.sdfg)
            or in_flight_refusal(self.sdfg)
        )
        if reason is not None:
            return reason
        for name, ext in self.kernels().items():
            held = [n for n, _ in node_boundary(ext).standalone_sdfg.all_nodes_recursive() if comm_class(n) is not None]
            if held:
                return f"take {held[0].label} into kernel {name}"
        return None

    def call_refusal(self, kind: str, names: tuple[str, ...]) -> Refused | None:
        """Why a built-in ``kind`` is switched off, or ``None``.

        :raises ValueError: Unknown ``kind`` or wrong number of ``names``."""
        spec = SPECS[check_kind(kind)]
        if spec.variadic and not names:
            raise ValueError(f"{kind} takes one label or more; got none")
        if not spec.variadic and len(names) != len(spec.shape):
            raise ValueError(f"{kind} takes {len(spec.shape)} label(s); got {len(names)}")
        off = switched_off(kind, self.disabled_moves)
        if off is None:
            return None
        what = (
            f"{kind} is switched off" if off == kind else f"{kind} belongs to the category {off}, which is switched off"
        )
        return Refused(f"{what} for this run.", Refusal.CATEGORY_OFF)

    def where_refusal(self, kind: str, scope: str | None) -> Refused | None:
        """Why ``kind`` does not apply here: a program move inside a kernel, a wrong device or a staging clash."""
        if scope is not None and MOVES[kind].reach is Reach.PROGRAM:
            return Refused(f"{kind} acts on the whole program, not a kernel's body: name no scope.", Refusal.ARGUMENT)
        refusal = self.scope_refusal(kind, scope)
        if refusal is not None or scope is None or (kind != MoveName.SET_SCHEDULE_GPU and kind not in DEVICE_KINDS):
            return refusal
        return self.staging_refusal(kind, scope)

    def labels_in(self, scope: str | None, target: dace.SDFG) -> frozenset[str]:
        """The row labels of the program, or of the kernel body ``target`` a scope move rewrites."""
        return frozenset(self.row_index()) if scope is None else frozenset(tree_rows(target))

    def inverse_of_last(self, kind: str, names: tuple[str, ...], scope: str | None, force: bool) -> MoveResult | None:
        """:meth:`undo` when ``kind`` on ``names`` exactly takes back the last change, else ``None``. A sized inverse
        never counts."""
        index, made = self.made_by_last
        if force or not self.history or index != len(self.applied) - 1 or not set(names) <= made:
            return None
        last = self.applied[index]
        if INVERSE.get(last.kind) != kind or kind in SIZED or last.scope != scope:
            return None
        if not any(set(listed.labels) == set(names) for listed in self.list_moves(kind, scope=scope)):
            return None
        self.undo()
        self.made_by_last = (-1, frozenset())
        reason = (
            f"rollback: {kind} on the rows {last.kind} made takes it back; the program and its labels are as before it"
        )
        return self.justified(
            MoveResult(status=MoveStatus.APPLIED, kind=kind, labels=names, reason=reason, scope=scope)
        )

    @undone_on_failure
    def default_moves(self) -> str:
        """Stage 2 default: the remaining wavefronts, the fusion stage and the later stages. A switched-off move is
        skipped."""
        if not self.targets.wavefront and switched_off("skew-wavefront", self.disabled_moves) is None:
            skew_wavefronts(self.sdfg, self.targets)
        if switched_off("doall-fusion", self.disabled_moves) is not None:
            return self.finish_moves()
        fuse_and_finish(self.sdfg, self.targets)
        self.unplaced, self.finished = None, True
        self.bump()
        return self.describe()

    @undone_on_failure
    def finish_moves(self) -> str:
        """The stages after fusion, once :meth:`apply_move` chose the granularity by hand."""
        finish(self.sdfg, self.targets)
        narrow_nested_memlets(self.sdfg)
        self.unplaced, self.finished = None, True
        self.bump()
        return self.describe()

    # Stage 3: scopes

    def end_moves(self) -> bool:
        """Turn the ``lib_copy`` rows back into copy edges, because a scope makes no kernel of one. Return whether there
        was one, so :meth:`unchanged` can put them back."""
        if not implicit_copies(self.sdfg):
            return False
        self.bump()
        return True

    @undone_on_failure
    def default_scopes(self) -> list[KernelScope]:
        """Stage 3 default (:func:`~tactics.stages.scopes.default_units`): parallel maps, loops and conditionals, with
        large maps split first. Return the new kernels."""
        ended = self.end_moves()
        lowered = lower_default_scopes(self.sdfg, self.targets)
        if not lowered and ended:
            return self.unchanged([])
        if lowered:
            self.unplaced = None
            self.bump()
        return [
            KernelScope(
                name=ext.name,
                reads=tuple(boundary.inputs),
                writes=tuple(boundary.outputs),
                symbols=tuple(boundary.symbols),
                parallel=is_parallel_kernel(ext),
                runtime_sized=() if ext.numpy_source else runtime_sized_scratch(boundary),
            )
            for ext, boundary in lowered
        ]

    @undone_on_failure
    def set_scope(self, labels: Sequence[str]) -> MoveResult:
        """Make one kernel of the regions ``labels``: top-level maps of one state, or a straight run of blocks. The
        written kernel can fuse what no move could.

        :param labels: Labels of the maps or blocks, as :meth:`describe` printed them.
        :returns: ``applied`` with the kernel name as ``reason``, or why nothing changed."""
        names = tuple(labels)
        ended = self.end_moves()
        rows = self.named_rows(MoveName.DEFINE_SCOPE, names)
        if isinstance(rows, MoveResult):
            return self.unchanged(rows) if ended else rows
        before = self.kernels()
        lowered = lower_group_to_external_call(self.sdfg, rows)
        if isinstance(lowered, str):
            reason = lowered if isinstance(lowered, Refused) else Refused(lowered, Refusal.WRONG_ROW_KIND)
            refused = illegal(MoveName.DEFINE_SCOPE, names, reason)
            return self.unchanged(refused) if ended else refused
        self.unplaced = None
        # by identity: the new kernel may have the name of one it took in
        kept = self.kernels()
        warning = self.drop_tuning([name for name, ext in before.items() if kept.get(name) is not ext])
        self.bump(names)
        name = lowered[0].name
        return self.recorded(
            MoveResult(
                status=MoveStatus.APPLIED, kind=MoveName.DEFINE_SCOPE, labels=names, reason=name, warning=warning
            )
        )

    @undone_on_failure
    def unset_scope(self, name: str) -> MoveResult:
        """Inline the kernel ``name`` back into the program. Its placement, source and tuning are dropped.

        :returns: ``applied`` with ``name`` as ``reason``, or why nothing changed."""
        calls = self.kernels()
        if name not in calls:
            missing = self.unknown_scope(MoveName.UNSET_SCOPE, (name,), name)
            assert missing is not None, "an unknown scope is not found"
            return missing
        if calls[name].standalone_sdfg is None:
            reason = Refused(f"{name} keeps no SDFG of its nest to inline.", Refusal.WRONG_ROW_KIND)
            return illegal(MoveName.UNSET_SCOPE, (name,), reason)
        if self.unplaced is not None:
            self.sdfg, self.unplaced = copy.deepcopy(self.unplaced), None
        ext = self.kernel(name)
        assert ext.standalone_sdfg is not None, "placement keeps every kernel's nest"
        # A container private to the kernel is only an argument of its standalone SDFG. An argument carries the
        # connector name (``_out_x``) or the data name (``x``).
        connectors = {*ext.in_connectors, *ext.out_connectors}
        connected = connectors | {data_name(conn) for conn in connectors}
        for array, desc in ext.standalone_sdfg.arrays.items():
            if array not in connected:
                desc.transient = True
        ext.expand(find_state_of_node(self.sdfg, ext), "DaceReference")
        inline_top_level_nsdfgs(self.sdfg)
        warning = self.drop_tuning([name])
        self.bump()
        return self.recorded(
            MoveResult(
                status=MoveStatus.APPLIED, kind=MoveName.UNSET_SCOPE, labels=(name,), reason=name, warning=warning
            )
        )

    def kernel_graph(self) -> KernelGraph:
        """What can reach every kernel argument and program output (:func:`kernel_dependencies`), once per change."""
        if self.kernel_deps is None:
            self.kernel_deps = kernel_dependencies(self.sdfg)
        return self.kernel_deps

    def kernels(self) -> dict[str, ExternalCall]:
        """Every kernel node of the program, by name, in program order."""
        return {ext.name: ext for ext in external_calls(self.sdfg)}

    def kernel(self, name: str) -> ExternalCall:
        """The kernel node named ``name``."""
        calls = self.kernels()
        if name not in calls:
            raise KeyError(f"no kernel is named {name!r}; kernels are {sorted(calls)}")
        return calls[name]

    def list_kernels(self) -> list[KernelInfo]:
        """Every kernel, in program order."""
        graph = self.kernel_graph()
        out: list[KernelInfo] = []
        for name in graph.kernels:
            ext, arguments = self.kernel(name), graph.arguments(name)
            out.append(
                KernelInfo(
                    name=name,
                    device=kernel_device(ext),
                    parallel=is_parallel_kernel(ext),
                    inputs=tuple(edge.arg for edge in arguments if edge.role == "input"),
                    outputs=tuple(sorted(data_name(conn) for conn in ext.out_connectors)),
                    symbols=tuple(edge.arg for edge in arguments if edge.role == "symbol"),
                    depends={edge.arg: edge.labels() for edge in arguments},
                    carried={edge.arg: list(edge.carried) for edge in arguments if edge.carried},
                    status=self.kernel_progress(name),
                    time_us=self.kernel_times.get(name),
                )
            )
        return out

    # Stage 4: placement

    @undone_on_failure
    def place(self, devices: Mapping[str, str] | None = None) -> PlaceResult:
        """Run each kernel on a device. By default parallel kernels go to a GPU target and the rest to the CPU. A GPU
        kernel copies its arguments at its boundary, until :meth:`insert_copies`. A later call starts from the program
        before the first placement.

        :param devices: Kernel name -> ``cpu`` or ``gpu``."""
        ended = self.unplaced is None and self.end_moves()
        chosen: dict[str, str] = {**default_devices(self.sdfg, self.targets), **(devices or {})}
        if skeleton(self.sdfg) is not None:
            on_gpu = sorted(name for name, device in (devices or {}).items() if device != Device.CPU)
            if on_gpu:
                reason = f"a program that communicates runs on the CPU in this version; place {on_gpu[0]} on the cpu."
                refused = PlaceResult(status=MoveStatus.ILLEGAL, reason=reason)
                return self.unchanged(refused) if ended else refused
            chosen = dict.fromkeys(chosen, Device.CPU)
        refusal = check_devices(self.sdfg, self.targets, chosen)
        if refusal is not None:
            refused = PlaceResult(status=MoveStatus.ILLEGAL, reason=refusal)
            return self.unchanged(refused) if ended else refused
        checked = {name: Device(device) for name, device in chosen.items()}
        interfaces, builds = kernel_interfaces(self.sdfg), self.builds
        if self.unplaced is not None:
            self.sdfg = copy.deepcopy(self.unplaced)
            self.kernel_deps = None
        moves = self.transfers(checked)
        self.unplaced = copy.deepcopy(self.sdfg)
        return self.placed(place(self.sdfg, checked), moves, interfaces, builds)

    @undone_on_failure
    def insert_copies(self) -> PlaceResult:
        """Offload the placed program with DaCe, so adjacent GPU kernels share one copy."""
        if self.unplaced is None:
            return PlaceResult(
                status=MoveStatus.ILLEGAL, reason="no kernel is placed yet; run-on-cpu or run-on-gpu first."
            )
        devices = self.devices()
        moves = self.transfers(devices)
        interfaces, builds = kernel_interfaces(self.sdfg), self.builds
        self.sdfg = copy.deepcopy(self.unplaced)
        return self.placed(insert_copies(self.sdfg, devices), moves, interfaces, builds)

    def placed(
        self,
        placement: Placement,
        moves: tuple[Transfer, ...] | None,
        interfaces: dict[str, tuple[object, ...]],
        builds: dict[str, KernelBuild],
    ) -> PlaceResult:
        """Bump the program after a placement. A build stays linked while its kernel's ``interfaces`` entry holds."""
        self.tune_placed()
        self.bump()
        # a build stays linked while placement leaves its kernel's device and argument storage as they were
        placed = kernel_interfaces(self.sdfg)
        for name, build in builds.items():
            if placed.get(name, ()) == interfaces.get(name):
                self.bind(name, build)
        return PlaceResult(
            status=MoveStatus.APPLIED, devices=dict(placement.devices), copies=tuple(placement.copies), transfers=moves
        )

    def lower_again(self) -> None:
        """The placed program again from :attr:`unplaced`, on the same devices and with copies where they were."""
        devices, lower = self.devices(), insert_copies if has_device_memory(self.sdfg) else place
        self.sdfg = copy.deepcopy(self.unplaced)
        lower(self.sdfg, devices)
        self.tune_placed()

    def tune_placed(self) -> None:
        """Set the :class:`KernelTuning` of each GPU kernel on its freshly placed body.

        :raises ValueError: A device move lost its rows to a change inside the kernel."""
        set_gpu_choices(self.sdfg, {name: tuned.gpu_choices for name, tuned in self.tuning.items()})
        devices = self.devices()
        for scope, tuned in self.tuning.items():
            if devices.get(scope) is not Device.GPU:
                continue
            device = self.move_programs(scope)[1]
            for done in tuned.device_moves:
                move = done.move
                normalize_labels(device, Namer(self.namer.counters, set(done.retired)))
                before = tree_rows(device)
                rows = self.named_rows(move.kind, move.labels, before)
                again = move.model_copy(update={"tile_sizes": move.block})
                context = PlanContext(target=self.targets.canon_target)
                plan = rows.reason if isinstance(rows, MoveResult) else plan_move(again, rows, context)
                if not isinstance(plan, Rewrite):
                    raise ValueError(
                        f"{move.kind} on {', '.join(move.labels)} in {scope} does not apply after this change: {plan} "
                        f"Roll {move.kind} back first."
                    )
                plan.commit()
                normalize_labels(device, Namer(self.namer.counters, {*done.retired, *move.labels}))
                keep_labels(device, before, done.made)

    def devices(self) -> dict[str, Device]:
        """Every kernel's device."""
        return {ext.name: kernel_device(ext) for ext in external_calls(self.sdfg)}

    def transfers(self, devices: dict[str, Device]) -> tuple[Transfer, ...] | None:
        """The transfers the kernel DAG implies for ``devices``, or ``None`` when its analysis refuses the program."""
        try:
            return tuple(transfers(self.kernel_graph(), devices))
        except UnsupportedProgram:
            return None

    def finalize_scope(self) -> PlaceResult:
        """End the scopes phase (:meth:`finish_scopes`). Later phases build this program, so measure from here. The
        answer names the default scopes."""
        scoped = self.kernels().keys()
        result = self.finish_scopes() or PlaceResult(status=MoveStatus.APPLIED, devices=self.devices())
        if result.status is not MoveStatus.APPLIED:
            return result
        reason = "every kernel is placed and its copies are in the program: get_performance now measures what you built"
        made = [name for name in self.kernels() if name not in scoped]
        if made:
            reason += f"; default scopes for the work no scope covered: {', '.join(made)}"
        return result.model_copy(update={"reason": reason})

    @undone_on_failure
    def finish_scopes(self) -> PlaceResult | None:
        """Give uncovered work a default scope and unplaced kernels a default device, as one change. ``None``: nothing
        was left."""
        devices: dict[str, Device] = {}
        if self.unplaced is None:
            self.default_scopes()
        else:
            devices, placed = self.devices(), (self.sdfg, self.unplaced)
            # scopes are cut in the program before its placement: a placed one is lowered already
            self.sdfg, self.unplaced = copy.deepcopy(self.unplaced), None
            if not self.default_scopes():
                self.sdfg, self.unplaced = placed
        done = self.default_placement(devices)
        if done is not None and done.status is MoveStatus.APPLIED:
            kind = f"{DEFAULTS_PREFIX}{Stage.PLACEMENT}"
            self.recorded(MoveResult(status=MoveStatus.APPLIED, kind=kind, labels=(), reason=""))
        return done

    def default_placement(self, devices: Mapping[str, str] | None = None) -> PlaceResult | None:
        """Stage 4 default: :meth:`place`, then :meth:`insert_copies`. ``None`` when both are done."""
        done = self.place(devices) if self.unplaced is None else None
        if Device.GPU in self.devices().values() and not has_device_memory(self.sdfg):
            done = self.insert_copies()
        return done

    # Stage 5: kernels

    def default_kernel(self, name: str) -> KernelSource:
        """The kernel's CPF unit for its device, rendered once per change of the program."""
        if name not in self.sources:
            ext = self.kernel(name)
            out = self.work_dir / name / "kernel"
            self.sources[name] = schedule_kernel(
                ext,
                node_boundary(ext),
                out,
                persistent=self.persistent_of(name),
                edits=self.schedule_of(name),
                manual=self.sync_mode is SyncMode.MANUAL,
            )
        return self.sources[name]

    def persistent_of(self, name: str) -> frozenset[str]:
        """The blocks of kernel ``name`` that run as its one persistent kernel."""
        return self.tuning_of(name).persistent

    def check_schedule(self, kind: str) -> None:
        """Check that every schedule edit still applies and that the body passes :func:`check_happens_before`.

        :raises ValueError: Names the broken move and edit."""
        kernels = self.kernels()
        for name in sorted({edit.kernel for edit in self.schedule}):
            if name not in kernels:
                edit = self.schedule_of(name)[0]
                raise ValueError(
                    f"{kind} removes kernel {name}, which the schedule move {edit.kind} {edit.label} ({edit.what}) "
                    "orders: return_to_phase schedule first"
                )
            ext = kernels[name]
            try:
                body = scheduled_kernel(ext, node_boundary(ext), self.persistent_of(name), self.schedule_of(name))
            except ValueError as err:
                raise ValueError(f"{kind} breaks {err}") from err
            if found := check_happens_before(body):
                raise ValueError(f"{kind} makes the schedule of {name} race: {violations_text(found)}")

    def schedule_of(self, name: str) -> tuple[ScheduleEdit, ...]:
        """The schedule phase's edits of kernel ``name``, in order."""
        return tuple(edit for edit in self.schedule if edit.kernel == name)

    def mode_of(self, name: str) -> FpMode | None:
        """The floating-point mode ``set-fp-mode`` fixed for kernel ``name``, or ``None``: its sweep picks one."""
        return self.tuning_of(name).fp_mode

    def mode_variants(self, variants: Sequence[Variant], name: str) -> list[Variant]:
        """``variants`` in kernel ``name``'s floating-point mode (``set-fp-mode``), all of them when it is unset."""
        mode = self.mode_of(name)
        return [v for v in variants if mode is None or v.fp_mode == mode]

    def first_variant(self, device: Device, name: str) -> Variant:
        variants = self.mode_variants(device_variants(device), name)
        if not variants:
            raise LookupError(f"no {device} toolchain on this machine")
        return variants[0]

    def bind(self, name: str, build: KernelBuild) -> None:
        """Link ``build`` into the kernel's ``ExternalCall``."""
        src = build.source
        runtime = kernel_runtime_libraries(src, build.variant.compiler)
        ext = self.kernel(name)
        if kernel_device(ext) is Device.GPU and not has_device_memory(self.sdfg):
            raise ValueError(f"{name} takes device memory, which the program passes once insert_copies ran.")
        use_kernel_library(ext, build.archive, src, runtime)
        self.builds[name] = build
        self.measured = None
        self.kernel_times.pop(name, None)  # timed with the library just replaced

    def optimize_kernel(self, name: str) -> KernelLibrary:
        """Stage 5 default: render the kernel, build it with the first configuration or the agent's pass pipeline, and
        link it."""
        src = self.default_kernel(name)
        variant, archive = self.stage5_build(name, src, self.work_dir / name / "library")
        self.bind(name, KernelBuild(src, variant, archive))
        return KernelLibrary(
            kernel=name,
            symbol=src.symbol,
            abi_order=tuple(src.abi_order),
            unit=src.unit,
            library=archive,
            variant=variant.label,
        )

    def stage5_build(self, name: str, src: KernelSource, folder: Path) -> tuple[Variant, Path]:
        """Build ``src`` as stage 5 does, into ``folder``."""
        if self.pipeline is not None and src.device is Device.CPU:
            return self.pipeline_build(name, src)
        variant = self.first_variant(src.device, name)
        with self.stopper.armed():
            return variant, build_kernel_library(src, variant.compiler, list(variant.flags), folder)

    def pipeline_build(self, name: str, src: KernelSource) -> tuple[Variant, Path]:
        """Build the kernel through the session's pass pipeline, in its own folder.

        :raises PipelineError: A step failed."""
        assert self.pipeline is not None, "a pipeline is set"
        pipeline, ir = self.pipeline, self.pipeline.ir
        compiler = pipeline_compiler()
        out = self.work_dir / name / f"{ir}{len(list((self.work_dir / name).glob(f'{ir}*')))}"
        out.mkdir(parents=True)
        unit = out / src.unit.name
        shutil.copy(src.unit, unit)
        archive = out / f"lib{name}.a"
        with self.stopper.armed():
            PIPELINES[ir]([unit], compiler, pipeline.spec, archive, [*src.link, *cpu_runtime_libraries(compiler)])
        return Variant(compiler, PIPELINE_FP_MODE, ir, (pipeline.text(),), f"{ir}-pipeline"), archive

    # The kernel phase: one kernel in focus at a time (docs/phases.rst)

    def focus_kernel(self, name: str) -> KernelFocus:
        """Scope the kernel work to the kernel ``name``, reopening it when it was done: its files, one per
        translation unit, and its read-only contract."""
        focus: str = self.kernel(name).name
        contract = f"{focus}{CONTRACT_SUFFIX}"
        files = {**self.kernel_files(focus), contract: self.kernel_contract(focus)}  # before the state changes
        self.focus = focus
        self.kernels_done.discard(focus)
        return KernelFocus(kernel=focus, files=files, read_only=(contract,))

    def focused_kernel(self) -> str:
        """The kernel in focus.

        :raises ValueError: No kernel is in focus."""
        if self.focus is None:
            raise ValueError("no kernel is in focus: call focus_kernel first")
        return self.focus

    def kernel_progress(self, name: str) -> KernelProgress:
        if name in self.kernels_done:
            return KernelProgress.DONE
        build = self.builds.get(name)
        return KernelProgress.EDITED if build is not None and build.written else KernelProgress.UNTOUCHED

    def unfinished_kernels(self, besides: str) -> tuple[str, ...]:
        """The kernels not done, in program order, ``besides`` left out."""
        return tuple(name for name in self.kernels() if name not in self.kernels_done and name != besides)

    def kernel_units(self, name: str) -> KernelSource:
        """The source of the kernel's current library, or its default CPF unit before one is built."""
        build = self.builds.get(name)
        return build.source if build is not None else self.default_kernel(name)

    def kernel_files(self, name: str) -> dict[str, str]:
        """The kernel's translation units by file name, host unit first."""
        return {unit.name: unit.read_text() for unit in self.kernel_units(name).units}

    def kernel_source(self, name: str) -> str:
        """The kernel units as the one text that :meth:`set_kernel_source` takes: host, then the marker line and device
        unit."""
        return f"\n{DEVICE_UNIT_MARKER}\n".join(self.kernel_files(name).values())

    def kernel_contract(self, name: str) -> str:
        """The text of ``<kernel>.contract.md``: entry, arguments, tolerance and what may change."""
        require_bench()
        from hpcagent_bench.precision import tolerance_band

        default = self.default_kernel(name)
        arrays = default.boundary.standalone_sdfg.arrays
        outputs = OrderedSet(default.boundary.outputs)
        lines = [
            f"# {name}: contract (read-only)",
            "",
            f'Entry, unchanged: `extern "C" void {name}({raw_signature(default.unit.read_text(), name)})`',
            f"Device {default.device}, language {kernel_language(default.device)}.",
            "",
            "Arguments, in order:",
        ]
        for arg in default.abi_order:
            role = "output" if arg in outputs else "input" if arg in arrays else "symbol"
            shape = (
                f" {arrays[arg].dtype.to_string()}[{', '.join(map(str, arrays[arg].shape))}]" if arg in arrays else ""
            )
            lines.append(f"- `{arg}`: {role}{shape}")
        lines += [
            "",
            "Oracle: the kernel's NumPy oracle at the check sizes; each output passes at its precision's band:",
        ]
        for arg in outputs:
            if arg not in arrays:
                lines.append(f"- `{arg}`: symbol")
                continue
            try:
                dtype = arrays[arg].dtype.as_numpy_dtype()
            except (TypeError, NotImplementedError) as err:
                raise ValueError(
                    f"the output {arg} of kernel {name} is {arrays[arg].dtype.to_string()}, which has no NumPy dtype "
                    f"to grade it at: {err}"
                ) from err
            band = tolerance_band(output_precision(np.empty(0, dtype)))
            lines.append(
                f"- `{arg}`: rtol {band.rtol:g}, atol {band.atol:g} (plus eps_acc * sqrt(l) for a sum of l terms)"
            )
        lines += [
            "",
            "May change: the bodies, helper functions, includes, pragmas, and the device unit's launches.",
            'Must keep: the extern "C" entry name and parameters in order, the outputs within the band, and no communication (MPI) calls.',
        ]
        return "\n".join(lines) + "\n"

    def write_kernel(self, files: Mapping[str, str], reps: int = TIMED_REPS, checked: bool = True) -> KernelOutcome:
        """Replace units of the kernel in focus by ``files`` and link them when they match the oracle. The answer adds
        the old time and the kernels not done.

        :param checked: False for a rebuild: built and linked unchecked and untimed.
        :raises ValueError: No kernel is in focus."""
        name = self.focused_kernel()
        current = self.kernel_files(name)
        unknown = sorted(set(files) - set(current))
        if unknown:
            reason = f"{unknown} is not a unit of {name}: its units are {sorted(current)}; the contract is read-only."
            return KernelOutcome(kernel=name, status=KernelStatus.REFUSED, reason=reason)
        before = self.kernel_times.get(name)
        if checked and before is None:
            before = self.kernel_time(name, reps).time_us
        source = f"\n{DEVICE_UNIT_MARKER}\n".join({**current, **files}.values())
        language = kernel_language(self.default_kernel(name).device)
        outcome = self.set_kernel_source(name, source, language, reps, checked)
        if outcome.status is KernelStatus.OK and outcome.time_us is not None:
            self.kernel_times[name] = outcome.time_us
        return outcome.model_copy(update={"before_us": before, "remaining": self.unfinished_kernels(name)})

    def time_kernel(self, reps: int = TIMED_REPS) -> KernelOutcome:
        """Time the kernel in focus as it stands, with no edit, as ``write_kernel`` times a source.

        :raises ValueError: No kernel is in focus."""
        name = self.focused_kernel()
        return self.kernel_time(name, reps).model_copy(update={"remaining": self.unfinished_kernels(name)})

    def kernel_time(self, name: str, reps: int) -> KernelOutcome:
        """The kernel's current library (its default build before one is linked) against its oracle, timed."""
        build = self.builds.get(name)
        if build is None:
            src = self.default_kernel(name)
            folder = self.work_dir / name / "timed"
            folder.mkdir(parents=True, exist_ok=True)
            variant, archive = self.stage5_build(name, src, folder)
        else:
            src, variant, archive = build.source, build.variant, build.archive
        with self.stopper.armed():
            verdict = self.kernel_verdict(name, src, archive, reps, variant.fp_mode)
        outcome = verdict_outcome(name, verdict)
        if outcome.status is KernelStatus.OK:
            self.kernel_times[name] = verdict.time_us
        return outcome

    def done_kernel(self) -> KernelDone:
        """Mark the kernel in focus done and name the next kernel without a source.

        :raises ValueError: No kernel is in focus."""
        name = self.focused_kernel()
        self.kernels_done.add(name)
        self.focus = None
        remaining = self.unfinished_kernels(name)
        untouched = [kernel for kernel in remaining if self.kernel_progress(kernel) is KernelProgress.UNTOUCHED]
        return KernelDone(kernel=name, next=untouched[0] if untouched else None, remaining=remaining)

    def set_kernel_source(
        self, name: str, source: str, language: str, reps: int = TIMED_REPS, checked: bool = True
    ) -> KernelOutcome:
        """Build a kernel source, check it against the Python oracle and link it when it matches.

        :param source: A unit that defines ``extern "C" void <name>(...)`` with the parameters of :meth:`kernel_source`.
            A GPU kernel may add a device unit after ``DEVICE_UNIT_MARKER``.
        :param language: ``cpp`` for a CPU kernel, else ``cuda`` or ``hip``.
        :param checked: False for a rebuild: the source already matched once.
        :returns: ``ok`` and ``unchecked`` change the library. ``unchecked`` had no oracle, so only the program check
            covers it."""
        named = COMMUNICATION_SYMBOL.search(source)
        if named is not None:
            return KernelOutcome(
                kernel=name,
                status=KernelStatus.REFUSED,
                reason=f"a kernel computes; it does not communicate ({named.group(0)}): the program's rows exchange.",
            )
        default = self.default_kernel(name)
        if language != kernel_language(default.device):
            return KernelOutcome(
                kernel=name,
                status=KernelStatus.REFUSED,
                reason=f"a {default.device} kernel is {kernel_language(default.device)}.",
            )
        try:
            params = [p.name for p in parse_params(raw_signature(source, name))]
        except (LookupError, ValueError) as err:
            return KernelOutcome(kernel=name, status=KernelStatus.REFUSED, reason=str(err))
        if params != default.abi_order:
            return KernelOutcome(
                kernel=name,
                status=KernelStatus.REFUSED,
                reason=f"the entry takes {params}; it must take {default.abi_order}.",
            )
        attempt = self.work_dir / name / f"agent{len(list((self.work_dir / name).glob('agent*')))}"
        attempt.mkdir(parents=True)
        host, device_text = split_kernel_text(source)
        suffix = kernel_form(default.device).suffix
        unit = attempt / f"{name}{suffix}"
        unit.write_text(host)
        device_unit = None
        if device_text is not None:
            device_unit = attempt / f"{name}{DEVICE_UNIT_SUFFIX}{suffix}"
            device_unit.write_text(device_text)
        src = KernelSource(
            name,
            unit,
            list(default.abi_order),
            default.boundary,
            default.device,
            device_unit,
            list(default.link),
            list(default.includes),
        )
        variant = self.first_variant(src.device, name)
        with self.stopper.armed():
            try:
                archive = build_kernel_library(src, variant.compiler, list(variant.flags), attempt)
            except RuntimeError as err:
                return KernelOutcome(kernel=name, status=KernelStatus.BUILD_FAILED, reason=str(err)[-ERROR_TAIL:])
            verdict = (
                self.kernel_verdict(name, src, archive, reps, variant.fp_mode)
                if checked
                else unchecked_verdict(variant.fp_mode, REPEATED)
            )
        outcome = verdict_outcome(name, verdict)
        if outcome.status is KernelStatus.WRONG:
            return outcome
        build = KernelBuild(src, variant, archive, verdict, written=True)
        with self.atomic():
            self.bind(name, build)
            self.recorded(MoveResult(status=MoveStatus.APPLIED, kind=MoveName.WRITE_KERNEL, labels=(name,), reason=""))
        return outcome

    def kernel_verdict(self, name: str, src: KernelSource, archive: Path, reps: int, fp_mode: FpMode) -> KernelVerdict:
        """``archive`` against the kernel's oracle, unchecked when the oracle has no value for a symbol it takes."""
        computed = computed_symbols(src, self.kernel_sizes(name))
        if computed:
            return unchecked_verdict(fp_mode, computed_symbols_reason(computed))
        unspelled = self.prepare_kernel(name).unspelled
        if unspelled:
            return unchecked_verdict(fp_mode, f"{unspelled}; the whole program checks it")
        return measure_kernel(archive, src, self.kernel_probe(name, src), reps, fp_mode)

    def prepare_kernel(self, name: str) -> Prepared:
        """The NumPy oracle of the kernel, from the boundary of its rendered source. Binding a library changes
        ``abi_order``, so the node can no longer give it."""
        if name not in self.prepared:
            self.prepared[name] = prepare(self.default_kernel(name).boundary, name)
        return self.prepared[name]

    def keep_bench_inputs(self, inputs: Mapping[str, np.ndarray]) -> None:
        """Keep the bench's data ``inputs`` for kernel probes. A draw at the same shapes replaces the one before."""
        key = tuple(sorted((name, np.shape(value)) for name, value in inputs.items()))
        self.bench_inputs[key] = {name: np.asarray(value) for name, value in inputs.items()}

    def kernel_probe(self, name: str, src: KernelSource) -> Probe:
        """What builds of the kernel are measured on. Without :attr:`check_sizes` the oracle runs at the kernel's sizes
        however long it takes.

        :raises ImportError: The ``bench`` extra, which checks and times kernels, is missing."""
        require_bench()
        prep, sizes = self.prepare_kernel(name), self.kernel_sizes(name)
        bench = list(self.bench_inputs.values())
        if self.check_sizes is None:
            return full_probe(prep, src.boundary, sizes, bench)
        check = {**self.loop_values(name, self.check_sizes), **self.check_sizes}
        full = prep.numpy_source not in self.oracles_out_of_time
        known_failure = self.oracles_failed.get(prep.numpy_source, "")
        probe = bounded_probe(prep, src.boundary, sizes, check, full, bench, known_failure)
        if probe.unchecked:
            self.oracles_failed[prep.numpy_source] = probe.unchecked
        elif probe.checked is not probe.timed:
            self.oracles_out_of_time.add(prep.numpy_source)
        return probe

    def need_sizes(self) -> dict[str, SymbolValue]:
        if not self.sizes:
            raise ValueError("this session has no sizes; pass Session(..., sizes={symbol: value})")
        return self.sizes

    def kernel_sizes(self, name: str) -> dict[str, SymbolValue]:
        """The sizes plus, for a kernel inside a sequential loop, a middle value of each loop iterator it takes.
        A value given in ``sizes`` wins."""
        sizes = self.need_sizes()
        return {**self.loop_values(name, sizes), **sizes}

    def loop_values(self, name: str, sizes: Mapping[str, SymbolValue]) -> dict[str, int]:
        """A middle value at ``sizes`` of each loop iterator around the kernel."""
        return loop_symbol_values(find_state_of_node(self.sdfg, self.kernel(name)), sizes)

    # Stage 6: variants

    def sweep(self, name: str, reps: int = TIMED_REPS, compilers: list[str] | None = None) -> Sweep:
        """Build and time the kernel under every configuration of its device and link the fastest correct one.

        :param compilers: Toolchain names to keep, such as ``gcc`` or ``nvcc``. ``None``: all discovered."""
        build = self.builds.get(name)
        src = build.source if build is not None else self.default_kernel(name)
        sizes = self.kernel_sizes(name)
        computed = computed_symbols(src, sizes)
        if computed:
            raise ValueError(
                f"{name} takes {computed}, which only the running program computes; its oracle has no value for "
                "them, so it cannot be swept. finalize builds its first configuration."
            )
        unspelled = self.prepare_kernel(name).unspelled
        if unspelled:
            raise ValueError(f"{name}: {unspelled}, so it cannot be swept. finalize builds its first configuration.")
        variants = self.mode_variants(device_variants(src.device, compilers), name)
        key = self.sweep_key(name, src)
        cells = self.sweep_cells.setdefault(key, {})
        out_dir = self.swept_dir / f"{name}_cells_{list(self.sweep_cells).index(key)}"
        with self.stopper.armed():
            result = select_variant(src, self.kernel_probe(name, src), reps, variants, out_dir, cells)
        winner = result.winner
        if winner is not None and winner.archive is not None:
            build = KernelBuild(src, winner.variant, winner.archive, winner.verdict)
            # a folder of its own: a count reused by a sweep again of a key would overwrite a linked winner
            self.swept[key] = kept(build, Path(tempfile.mkdtemp(prefix=f"{name}_", dir=self.swept_dir)))
            self.bind(name, self.swept[key])
        if winner is None:
            return Sweep(kernel=name, cells=len(result.cells), winner=None, config=None)
        won = winner.variant
        config = Config(
            compiler=won.toolchain,
            fp_mode=won.fp_mode,
            cost_model=won.cost_model,
            flags=tuple(won.flags),
            time_us=winner.verdict.time_us,
        )
        return Sweep(kernel=name, cells=len(result.cells), winner=won.label, config=config)

    def sweep_key(self, name: str, src: KernelSource) -> SweepKey:
        units = tuple(unit.read_text() for unit in src.units)
        return name, units, tuple(sorted(self.kernel_sizes(name).items())), self.mode_of(name)

    def default_build(self, name: str) -> None:
        """Build and link a kernel without a build: the first configuration, or with ``codegen="sweep"`` the sweep
        winner. An earlier sweep of the same source is relinked. Without a correct winner or a NumPy oracle it takes the
        first configuration."""
        if self.codegen == Codegen.FIRST or self.pipeline is not None:
            self.first_build(name)
            return
        src = self.default_kernel(name)
        if computed_symbols(src, self.kernel_sizes(name)) or self.prepare_kernel(name).unspelled:
            self.optimize_kernel(name)
            return
        known = self.swept.get(self.sweep_key(name, src))
        if known is not None:
            self.bind(name, known)
        elif self.sweep(name).winner is None:
            self.optimize_kernel(name)

    def first_build(self, name: str) -> None:
        """The default build of stage 5, or an earlier one for the same body and sizes. The key needs no rendering,
        which is slow."""
        key = self.first_build_key(name)
        known = self.first_builds.get(key)
        if known is None:
            self.optimize_kernel(name)
            known = self.remember_first_build(name, key)
        self.bind(name, known)

    def first_build_key(self, name: str) -> FirstBuildKey:
        ext = self.kernel(name)
        body = (kernel_device(ext), ext.standalone_sdfg.hash_sdfg(), *strings(ext.abi_order))
        sizes = tuple(sorted(self.kernel_sizes(name).items()))
        persistent = tuple(sorted(self.persistent_of(name)))
        return name, body, sizes, self.mode_of(name), self.pipeline, self.schedule_of(name), persistent

    def remember_first_build(self, name: str, key: FirstBuildKey) -> KernelBuild:
        """The kernel's bound build, copied out of its work folder and kept as the first build of ``key``."""
        known = kept(self.builds[name], self.swept_dir / f"{name}_first_{len(self.first_builds)}")
        self.first_builds[key] = known
        return known

    def default_builds(self, names: Iterable[str]) -> None:
        """:meth:`default_build` for every kernel in ``names`` without one.

        With ``codegen="first"`` and no pass pipeline, kernels render one by one and compile in a thread pool. They link
        in the order of ``names``, so the result equals the serial one. A failed build raises after the kernels before
        it are linked."""
        todo = [name for name in dict.fromkeys(names) if name not in self.builds]
        if self.codegen != Codegen.FIRST or self.pipeline is not None:
            for name in todo:
                self.default_build(name)
            return
        keys = {name: self.first_build_key(name) for name in todo}
        known = {name: self.first_builds[key] for name, key in keys.items() if key in self.first_builds}
        jobs = {
            name: (src, self.first_variant(src.device, name), self.work_dir / name / "library")
            for name in todo
            if name not in known
            for src in [self.default_kernel(name)]
        }
        archives = self.compile_at_once(jobs)
        for name in todo:
            if name not in known:
                src, variant, folder = jobs[name]
                self.bind(name, KernelBuild(src, variant, archives[name].result()))
                known[name] = self.remember_first_build(name, keys[name])
            self.bind(name, known[name])

    def compile_at_once(
        self, jobs: Mapping[str, tuple[KernelSource, Variant, Path]]
    ) -> dict[str, concurrent.futures.Future[Path]]:
        """Compile every job, at most :func:`build_workers` at once. A stop starts no new compiler."""
        pool = concurrent.futures.ThreadPoolExecutor(max(1, min(build_workers(), len(jobs))))
        try:
            with self.stopper.armed():
                futures = {
                    name: pool.submit(build_kernel_library, src, variant.compiler, list(variant.flags), folder)
                    for name, (src, variant, folder) in jobs.items()
                }
                concurrent.futures.wait(futures.values())
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
        return futures

    # Stage 7: feedback

    def last_change(self) -> str:
        """The change applied last, as a hint names it (``<kind> on <labels>``). Empty before any."""
        if not self.applied:
            return ""
        done = self.applied[-1]
        return f"{done.kind} on {', '.join(done.labels)}" if done.labels else done.kind

    def origins(self) -> dict[str, Origin]:
        """Every row by label: what it is and which move kinds it offers. Listed again only after
        :attr:`program_version` or :meth:`listing_state` changes, because listing is slow."""
        state = self.listing_state()
        memo = self.offered_memo
        if memo is not None and memo[0] == self.program_version and same_objects(memo[1], state):
            return dict(memo[2])
        offered: dict[str, set[str]] = {}
        for move in self.list_moves():
            for label in move.labels:
                offered.setdefault(label, set()).add(move.kind)
        listed = {
            label: Origin(label, row_kind(obj), tuple(sorted(offered.get(label, set()))))
            for label, (obj, _) in self.row_index().items()
        }
        self.offered_memo = (self.program_version, state, listed)
        return dict(listed)

    def listing_state(self) -> tuple[object, ...]:
        """The session state that :meth:`list_moves` reads. Each part is replaced, never edited, so equal objects mean
        equal moves."""
        return (
            self.sdfg,
            self.targets,
            self.distributed,
            self.row_index(),
            self.unplaced,
            self.unlaid,
            self.tuning,
            self.applied,
            self.authored,
            self.disabled_moves,
        )

    def feedback(self, reps: int = TIMED_REPS) -> str:
        """A few hint lines for the next round, most important first, from the current libraries."""
        return feedback.report(self.kernel_evidence(reps))

    def kernel_evidence(self, reps: int = TIMED_REPS) -> list[Evidence]:
        """Validation, time and compiler remarks of every kernel. Remarks compile at once, before the timing. GPU
        kernels are measured in one spawned interpreter."""
        evidence: list[Evidence] = []
        self.default_builds(ext.name for ext in external_calls(self.sdfg))
        self.remarks_at_once([ext.name for ext in external_calls(self.sdfg)])
        with one_spawned_child():
            for ext in external_calls(self.sdfg):
                build = self.builds[ext.name]
                if build.verdict is None:
                    with self.stopper.armed():
                        build.verdict = self.kernel_verdict(
                            ext.name, build.source, build.archive, reps, build.variant.fp_mode
                        )
                assert build.remarks is not None, f"{ext.name}: remarks_at_once left no remarks"
                evidence.append(Evidence(ext.name, build.verdict, build.remarks))
        return evidence

    def remarks_at_once(self, names: Sequence[str]) -> None:
        """The missing compiler remarks of ``names``, at most :func:`build_workers` at once."""
        todo = []
        for build in (self.builds[name] for name in names if self.builds[name].remarks is None):
            if isinstance(build.variant.cost_model, PipelineIr):
                build.remarks = ""  # its flags are the agent's passes, which no plain compile takes
            else:
                todo.append(build)
        if not todo:
            return
        with concurrent.futures.ThreadPoolExecutor(max(1, min(build_workers(), len(todo)))) as pool:
            remarks = pool.map(
                lambda build: feedback.compiler_remarks(
                    build.source, build.variant.compiler, list(build.variant.flags)
                ),
                todo,
            )
            for build, text in zip(todo, remarks, strict=True):
                build.remarks = text

    # Assembly

    def finalize(self, out_dir: Path | None = None) -> Final:
        """Build the program as a bench submission on a :meth:`trial`, so the session stays in its phase. The trial
        takes default scopes, placement and builds where missing.

        :param out_dir: Build folder. ``<work_dir>/final`` when ``None``."""
        if self.bench is None:
            raise ValueError("this session was not started from a bench kernel; set Session.bench to finalize")
        # all of it on a trial, so a stop anywhere changes nothing and keeps the session and its sweeps
        with self.stopper.armed():
            trial = self.trial()
            try:
                if not external_calls(trial.sdfg):
                    trial.default_scopes()
                if trial.targets.gpu:
                    trial.default_placement()  # a GPU program is assembled as placed, its copies inserted
                trial.default_builds(ext.name for ext in external_calls(trial.sdfg))
                variants = {name: build.variant.label for name, build in trial.builds.items()}
                final_dir = out_dir or self.work_dir / "final"
                return assemble(trial.sdfg, self.bench, variants, final_dir, requests_of(self.layout, self.bench.names))
            finally:
                # the library holds the kernels' archives; a long session would otherwise keep every trial until it exits
                shutil.rmtree(trial.work_dir, ignore_errors=True)

    def trial(self, sizes: Mapping[str, SymbolValue] | None = None) -> Session:
        """A copy of the session at the same stage in its own folder, for defaults that must not stick.

        :param sizes: Sizes of the copy. ``None``: the session's."""
        # same labels, same namer state: what was read on this session names the same rows of the copy
        copied = Session(
            copy.deepcopy(self.sdfg),
            self.targets,
            self.name,
            sizes=self.sizes if sizes is None else dict(sizes),
            codegen=self.codegen,
            namer=copy.deepcopy(self.namer),
            catalogue=self.authored,
            settings=self.settings,
        )
        # a winner or first build the trial makes is keyed by its source and sizes, so it also serves the session
        copied.swept, copied.swept_dir = PublishingCache(self.swept), self.swept_dir
        copied.first_builds = PublishingCache(self.first_builds)
        copied.sweep_cells = {key: dict(cells) for key, cells in self.sweep_cells.items()}
        copied.check_sizes, copied.oracles_out_of_time = self.check_sizes, set(self.oracles_out_of_time)
        copied.oracles_failed = dict(self.oracles_failed)
        copied.bench_inputs = self.bench_inputs  # read only: make_inputs copies what it takes
        copied.stopper = self.stopper
        copied.unplaced, copied.finished = copy.deepcopy(self.unplaced), self.finished
        copied.unlaid, copied.layout = self.unlaid, self.layout
        copied.tuning, copied.pipeline, copied.schedule = self.tuning, self.pipeline, self.schedule
        # the copied kernels link this session's libraries, so the trial measures them instead of rebuilding defaults
        copied.sources, copied.builds = dict(self.sources), dict(self.builds)
        if sizes is not None:
            copied.builds = {name: dataclasses.replace(build, verdict=None) for name, build in self.builds.items()}
        return copied

    def performance(
        self,
        inputs: dict[str, np.ndarray],
        reference: Reference | None = None,
        reps: int = TIMED_REPS,
        codegen: Codegen | None = None,
        sizes: Mapping[str, SymbolValue] | None = None,
    ) -> Performance:
        """Measure program, offloading and kernels on a :meth:`trial` with the missing defaults. Cached until the
        program changes.

        :param codegen: Build of kernels without their own. ``None``: the session's.
        :param sizes: Sizes to measure at. ``None``: the session's."""
        codegen = codegen if codegen is not None else self.codegen
        cached = self.measured
        # A cached measurement needs the same inputs, reps and codegen, so half and full measures never mix.
        if (
            cached is not None
            and (cached.reps, cached.codegen) == (reps, codegen)
            and arrays_equal(cached.inputs, inputs)
            and references_equal(cached.reference, reference)
        ):
            return cached.performance
        with self.stopper.armed():
            origins = self.origins()  # the rows as the agent sees them, before the trial cuts them into kernels
            trial = self.trial(sizes)
            trial.codegen = codegen
            try:
                measured = trial.measure(inputs, reference, reps, origins, self.last_change())
            finally:
                # the trial's builds are measured; a long session would otherwise keep every one until it exits
                shutil.rmtree(trial.work_dir, ignore_errors=True)
        self.measured = Measured(inputs, reference, reps, codegen, measured)
        return measured

    def whole_program_run(
        self, inputs: dict[str, np.ndarray], reference: Reference | None
    ) -> tuple[dict[str, Device], tuple[Transfer, ...] | None, dict[str, np.ndarray], Reference | None]:
        """Prepare a run of the whole program: default scopes and placement, devices, transfers and laid-out inputs."""
        if not external_calls(self.sdfg):
            self.default_scopes()
        # as finalize: placing a CPU program changes nothing but drops its kernels' builds
        if self.targets.gpu:
            self.default_placement()
        devices = self.devices()
        moves = self.transfers(devices)
        if self.layout:
            # the program works on its arguments laid out: they go in laid out and its outputs come back read
            assert self.unlaid is not None, "a laid-out program keeps the program before its layout"
            layouts = argument_layouts(self.unlaid, self.layout)
            sizes = {name: int(value) for name, value in self.sizes.items()}
            parts = unzipped(self.layout)
            inputs = physical_inputs(inputs, layouts, sizes, parts)
            if reference is not None:
                reference = dataclasses.replace(reference, layouts=layouts, sizes=sizes, parts=parts)
        return devices, moves, inputs, reference

    def check_program(self, inputs: dict[str, np.ndarray], reference: Reference | None) -> ProgramReport:
        """Build and run the whole program once against ``reference`` without per-kernel evidence or compiler
        remarks."""
        devices, _, inputs, reference = self.whole_program_run(inputs, reference)
        self.default_builds(ext.name for ext in external_calls(self.sdfg))
        return time_program(
            self.sdfg, self.work_dir / "program", inputs, reference, self.sizes, 1, Device.GPU in devices.values()
        )

    def correctness(
        self,
        inputs: dict[str, np.ndarray],
        reference: Reference | None,
        sizes: Mapping[str, SymbolValue],
    ) -> Performance:
        """Whether the program is correct at ``sizes``, on a :meth:`trial` with the missing defaults. It runs once and
        reports no time."""
        with self.stopper.armed():
            trial = self.trial()
            # stage 5's first configuration, as check_numerics builds it: a check builds once, never sweeps
            trial.codegen = Codegen.FIRST
            trial.sizes = dict(sizes)
            try:
                report = trial.check_program(inputs, reference)
                devices = trial.devices()
                moves = trial.transfers(devices)
            finally:
                # the trial's builds are checked; a long session would otherwise keep every one until it exits
                shutil.rmtree(trial.work_dir, ignore_errors=True)
        return Performance(
            structured=report.model_copy(update={"time_us": None}),
            offloading=offload_report(trial.sdfg, devices, moves, trial.sizes),
            kernels=[],
            hints="",
        )

    def measure(
        self,
        inputs: dict[str, np.ndarray],
        reference: Reference | None,
        reps: int,
        origins: Mapping[str, Origin] | None = None,
        last: str = "",
    ) -> Performance:
        """The feedback of :meth:`performance` on this session. ``origins`` are the rows the hints name."""
        devices, moves, inputs, reference = self.whole_program_run(inputs, reference)
        evidence = self.kernel_evidence(reps)
        program = time_program(
            self.sdfg, self.work_dir / "program", inputs, reference, self.sizes, reps, Device.GPU in devices.values()
        )
        return Performance(
            structured=program,
            offloading=offload_report(self.sdfg, devices, moves, self.sizes),
            kernels=kernel_reports(evidence, devices),
            hints=feedback.report(evidence, origins, last=last),
        )
