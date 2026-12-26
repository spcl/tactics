# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
""":class:`~tactics.session.Session`: the one API over the seven stages, shared by the deterministic driver, humans and
agents.

Callers name tree rows by their labels and kernels by name. A label stays on its row while the row lives. A change
retires the labels of the rows it consumed and names what it made afresh, so a label read before it either still
names the same row or is refused as unknown, never acting on a moved graph. Every stage has a deterministic default. The
agent calls are the alternatives to it.
"""

from __future__ import annotations

import atexit
import concurrent.futures
import copy
import dataclasses
import functools
import re
import shutil
import tempfile
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from collections.abc import Set as AbstractSet
from contextlib import contextmanager
from dataclasses import dataclass
from functools import wraps
from pathlib import Path
from typing import Any, Concatenate, Literal, cast, get_args

import dace
import numpy as np
from dace.codegen.common import get_gpu_backend
from dace.libraries.standard.nodes.external_call import ExternalCall, data_name, external_calls
from dace.sdfg import nodes
from dace.sdfg.performance_evaluation.helpers import get_uuid
from dace.sdfg.state import BreakBlock, ControlFlowBlock, ControlFlowRegion, LoopRegion, SDFGState
from dace.sdfg.validation import InvalidSDFGError
from dace.transformation.passes.megakernel.discovery import holds_jump, linear_chain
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
    Legality,
    Move,
    MoveResult,
    Performance,
    PhaseStep,
    ProgramReport,
    Reach,
    Restored,
    TunedValue,
    TunedValueStatus,
    TuneResult,
)
from tactics.build.arena import TIMED_BUDGET_S, TIMED_REPS
from tactics.build.isolation import one_spawned_child, run_limit, timeout_reached
from tactics.build.pass_moves import (
    KINDS,
    PassProgram,
    build_pass_moves,
    ir_text,
    llvm_after,
    llvm_outline,
    made_move,
    mlir_after,
    mlir_outline,
    outline_text,
    parsed,
    registered,
    spec_text,
)
from tactics.build.pipelines import (
    PipelineError,
    build_llvm_pipeline,
    build_mlir_pipeline,
    pipeline_syntax_error,
    sibling,
)
from tactics.build.sdfg import PERSISTENT_MIN_BYTES, force_register_arrays, make_persistent
from tactics.build.toolchain import SymbolValue, parse_params, raw_signature
from tactics.corpus.translate import Prepared, prepare, runtime_sized_scratch
from tactics.ir.comm import Skeleton, comm_class, isolation_refusal, skeleton, skeleton_difference
from tactics.ir.dace_types import strings
from tactics.ir.depends import KernelGraph, UnsupportedProgram, kernel_dependencies
from tactics.ir.extract import find_state_of_node
from tactics.ir.introspect import (
    PYTHON,
    WORK_DEPTH_FAILURES,
    C,
    Language,
    Row,
    WorkDepth,
    cost_text,
    describe_graph,
    enclosing_rows,
    guarded_work_depth,
    tree_rows,
)
from tactics.ir.loops import loop_symbol_values
from tactics.ir.names import ROW_NAME, Namer, inline_top_level_nsdfgs, normalize_labels
from tactics.ir.subtree import changed_view, subtree
from tactics.records import (
    CRASHES,
    KernelOutcomeStatus,
    KernelStatus,
    MoveOutcome,
    MoveStatus,
    Name,
    Record,
    Refusal,
    Refused,
    spelled,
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
from tactics.stages.categories import INVERSE, MOVES, Group, switched_off
from tactics.stages.compress_indices import (
    NARROW_DTYPES,
    compress_index_arrays,
    compression_refusal,
    index_candidates,
    narrow_index_arrays,
)
from tactics.stages.expand import implementations, in_doall, set_default_implementations, settle
from tactics.stages.feedback import Evidence, Origin
from tactics.stages.finalize import BenchTarget, Final, assemble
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
    persistent_loops,
    schedule_kernel,
    scheduled_kernel,
    split_kernel_text,
    unchecked_verdict,
    use_kernel_library,
)
from tactics.stages.layout import (
    COMPLEX_TO_REAL,
    RELAYOUT,
    argument_layouts,
    argument_operation,
    complex_arguments,
    judge_refusal,
    laid_out,
    layout_operation,
    local_operation,
    locally_laid_out,
    names_locals,
    physical_inputs,
    planar,
    requests_of,
    transposes,
    unzipped,
)
from tactics.stages.lib_motion import in_flight_refusal
from tactics.stages.moves import (
    CHANGE_PRECISION,
    COMPRESS_INDICES,
    COMPRESS_INDICES_ASSUMED,
    DEVICE_KINDS,
    EARLY_EXIT,
    FORCED_LOOP_TO_MAP,
    GPU_QUEUE_SCHEDULES,
    INLINE_LIBRARY,
    MOVE_SHAPES,
    PERSISTENT_KERNEL,
    PROPAGATE_CONFIG,
    ROLLBACK,
    RUN_ON_CPU,
    RUN_ON_CPU_PERSISTENT,
    RUN_ON_GPU,
    RUN_ON_GPU_PERSISTENT,
    RUN_ON_KINDS,
    SCOPE_KINDS,
    SET_FP_MODE,
    SET_IMPLEMENTATION,
    SET_PIPELINE_DEPTH,
    SET_SCHEDULE_CPU,
    SET_SCHEDULE_GPU,
    SINK_INVARIANT_CODE,
    SIZED,
    SPECIALIZE_SYMBOL,
    SPLIT_DOALL,
    VARIADIC,
    GpuChoice,
    Rewrite,
    check_kind,
    chosen_sizes,
    gpu_role,
    legal_moves,
    plan_move,
    plan_set_schedule_gpu,
    probe_sizes,
    schedule_text,
    scope_metrics,
    sdfg_metrics,
    set_gpu_choices,
    sinkable_containers,
    size_argument,
    size_arguments,
    split_points,
    tree_label,
)
from tactics.stages.performance import Reference, kernel_reports, offload_report, time_program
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
from tactics.stages.requests import Example, Request, RequestResult, example_refusal
from tactics.stages.requests import refused as request_refused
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
    LIFT_TRANSIENT,
    PRIVATIZE_TRANSIENT,
    SET_LIFETIME,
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
from tactics.stages.vectorize import VECTORIZE_DOALL
from tactics.wire import MeasureData, Stage, VerifyMode

#: Characters of a failed build's error text a caller gets back.
ERROR_TAIL = 1500

#: How many of the last moves and default move stages :meth:`~tactics.session.Session.undo` can take back, each a copy of the program.
UNDO_DEPTH = 8


def kernel_language(device: str) -> str:
    """The ``write_kernel`` language of a kernel on ``device``: ``cpp`` on the CPU, the GPU form's dialect on the GPU
    (``cuda`` or ``hip``)."""
    return "cpp" if device == "cpu" else kernel_form(device).language


class Stopped(BaseException):
    """A stopped call's work ends here: not an ``Exception``, so no refused build or failed run absorbs it."""


class Stopper:
    """Stops long measuring work between signals of the caller. Only an armed section stops at once, in the middle of a
    build or a run. It holds no change to the program, so stopping there leaves the session whole."""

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


def copied_unit(unit: Path, folder: Path) -> Path:
    """``unit`` copied into ``folder``, which is made."""
    folder.mkdir(parents=True, exist_ok=True)
    return Path(shutil.copy(unit, folder))


def computed_symbols(src: KernelSource, sizes: Mapping[str, SymbolValue]) -> list[str]:
    """The symbols kernel ``src`` takes that ``sizes`` has no value for: ones only the running program computes."""
    return [s for s in src.boundary.symbols if s not in sizes]


def holds_doall(block: ControlFlowBlock) -> bool:
    return any(isinstance(n, nodes.MapEntry) for n, _ in block.all_nodes_recursive())


def block_chain(region: ControlFlowRegion) -> list[ControlFlowBlock] | None:
    """Ordered blocks of ``region`` if they form a single unconditional chain, else ``None`` (conditionals have no
    start block)."""
    if region.start_block is None:
        return None
    chain: list[ControlFlowBlock] | None = linear_chain(region)
    return chain


def persistent_runs(body: dace.SDFG) -> list[tuple[str, ...]]:
    """What ``persistent-kernel`` is offered on in a kernel's ``body``: each for loop holding doalls, and each longest
    run of two or more blocks holding doalls in a region whose blocks follow one another. Blocks without doalls between
    them are glue MegakernelLoops runs inside the persistent kernel."""
    runs: list[tuple[str, ...]] = []
    for region in body.all_control_flow_regions(recursive=True):
        blocks = [b for b in region.nodes() if not holds_jump(b)]  # MegakernelLoops runs no block with a jump
        runs += [(b.label,) for b in blocks if isinstance(b, LoopRegion) and b.loop_variable and holds_doall(b)]
        with_doalls = [b.label for b in block_chain(region) or [] if b in blocks and holds_doall(b)]
        if len(with_doalls) > 1:
            runs.append(tuple(with_doalls))
    return runs


def external_calls_in(block: ControlFlowBlock) -> list[ExternalCall]:
    """The kernels ``block`` holds, at any depth."""
    return [n for n, _ in block.all_nodes_recursive() if isinstance(n, ExternalCall)]


def lies_in(state: ControlFlowBlock | None, blocks: AbstractSet[str], body: dace.SDFG) -> bool:
    """Whether the outermost block of ``body`` around ``state`` is one of ``blocks``."""
    block = state
    while block is not None and block.parent_graph is not body:
        block = block.parent_graph
    return block is not None and block.label in blocks


def megakernel_refusal(ext: ExternalCall, device: str, blocks: Sequence[str]) -> Refused | None:
    """Why MegakernelLoops runs none of ``blocks`` of kernel ``ext`` as one persistent kernel on ``device``, or
    ``None``: tried on the kernel's scheduled body."""
    trial = kernel_form(device).schedule(node_boundary(ext))
    if persistent_loops(trial, device, set(blocks)) > 0:
        return None
    return Refused(
        f"blocked by MegakernelLoops: {', '.join(blocks)} are not consecutive blocks of one region whose doalls run "
        "together (control flow reading only grid-uniform values), or, on the GPU, no bound of their doalls' work is "
        "known.",
        Refusal.WRONG_ROW_KIND,
    )


def run_block(row: Row) -> ControlFlowBlock | Refused:
    """The block a ``persistent-kernel`` row stands for: a for loop or a state itself, a doall its state."""
    obj, state = row
    if isinstance(obj, nodes.MapEntry) and state is not None:
        return state
    if isinstance(obj, LoopRegion) and holds_jump(obj):
        return Refused(
            f"persistent-kernel runs no loop that leaves early: {tree_label(obj)!r} breaks, continues or returns.",
            Refusal.WRONG_ROW_KIND,
        )
    if isinstance(obj, SDFGState) or (isinstance(obj, LoopRegion) and obj.loop_variable):
        return obj
    return Refused(
        f"persistent-kernel takes for loops, states and doalls; {tree_label(obj)!r} is a {type(obj).__name__}.",
        Refusal.WRONG_ROW_KIND,
    )


def run_blocks(rows: Sequence[Row]) -> list[str] | Refused:
    """The labels of the blocks ``rows`` name, in program order without repeats: a for loop or a state itself, a doall
    its state, or why they are no persistent run: a row of another kind, blocks of two regions, or a block between
    them that holds doalls."""
    found: list[ControlFlowBlock] = []
    for row in rows:
        block = run_block(row)
        if isinstance(block, Refused):
            return block
        if block not in found:
            found.append(block)
    region = found[0].parent_graph
    order = block_chain(region) or [found[0]]
    if any(b.parent_graph is not region or b not in order for b in found):
        return Refused(
            f"persistent-kernel takes rows of one region that follow one another; {[b.label for b in found]} are not.",
            Refusal.WRONG_ROW_KIND,
        )
    held = sorted(order.index(b) for b in found)
    if any(holds_doall(b) for b in order[held[0] : held[-1] + 1] if b not in found):
        return Refused(
            f"persistent-kernel takes consecutive rows; a block between {[b.label for b in found]} holds doalls.",
            Refusal.WRONG_ROW_KIND,
        )
    return [b.label for b in sorted(found, key=order.index)]


def consecutive_refusal(names: Sequence[str], homes: Sequence[SDFGState]) -> Refused | None:
    """Why the kernels ``names``, in the states ``homes``, are no consecutive kernels: they sit in different regions,
    a block between them holds a doall or another kernel, or their states hold work besides them."""
    region = homes[0].parent_graph
    order = block_chain(region) if all(home.parent_graph is region for home in homes) else None
    if order is None or not all(home in order for home in homes):
        return Refused(f"{', '.join(names)} are not kernels of one straight run of blocks.", Refusal.WRONG_ROW_KIND)
    span = order[min(map(order.index, homes)) : max(map(order.index, homes)) + 1]
    busy = [block.label for block in span if holds_doall(block) or len(external_calls_in(block)) != (block in homes)]
    if not busy:
        return None
    return Refused(
        f"{', '.join(busy)} hold work besides the kernels {', '.join(names)}: they are no consecutive kernels.",
        Refusal.WRONG_ROW_KIND,
    )


def marked_persistent(tree: str, loops: frozenset[tuple[str, str]]) -> str:
    """``tree`` with each kernel row marked ``persistent: <blocks>``: those blocks of its body run as one persistent
    kernel, with a barrier where a launch or an implicit barrier was."""
    if not loops:
        return tree
    held: dict[str, list[str]] = {}
    for kernel, loop in sorted(loops):
        held.setdefault(kernel, []).append(loop)

    def marked(line: str) -> str:
        for kernel, names in held.items():
            if f"{kernel}  LIBNODE ExternalCall" in line:
                return f"{line}  persistent: {', '.join(names)}"
        return line

    return "\n".join(marked(line) for line in tree.splitlines())


#: The pass pipelines :meth:`~tactics.session.Session.set_pipeline` builds through, by the IR they run on.
#: The kind of :attr:`~tactics.session.Session.pipeline` that holds the MLIR and LLVM agent's moves (:mod:`tactics.build.pass_moves`).
PASS_MOVES = "moves"
PIPELINES = {"llvm": build_llvm_pipeline, "mlir": build_mlir_pipeline, PASS_MOVES: build_pass_moves}
#: The compiler of a pipeline build: its IR is LLVM's, so it is clang.
PIPELINE_COMPILER = "clang++"
#: The FP mode a pipeline build is checked at: its passes decide the rounding, so the gate is the strict one.
PIPELINE_FP_MODE = "strict-ieee"


#: What a forced move tells the agent.
FORCED_WARNING = (
    "forced: the compiler did not prove this move legal. If the iterations depend on each other, the program is "
    "wrong, and only a run on data shows it; rollback takes the move back."
)
#: The kind a default stage records in ``Session.applied``, before the stage's name.
DEFAULTS_PREFIX = "defaults-"


#: The moves :meth:`~tactics.session.Session.tune_move` tries at several sizes, each in the sizes argument it takes
#: (:func:`~tactics.stages.moves.size_argument`): tile sizes or vector lanes.
TUNABLE = frozenset({"tile-doall", "tile-for", VECTORIZE_DOALL})
#: The most values one :meth:`~tactics.session.Session.tune_move` call tries.
MAX_TUNED_VALUES = 4

#: Early-stop slowdown factor for :meth:`~tactics.session.Session.tune_move` trials to abort runaway configurations.
TUNE_SLOWER_STOP = 5.0

#: Seconds over its run a measured child gets for its init, its checked call and process start.
TUNE_START_MARGIN_S = 30.0

#: Seconds the sizes of one :meth:`~tactics.session.Session.tune_move` call may take together. A size that would start later is skipped
#: and named, so the call answers with what it measured instead of running into the tool's own timeout.
TUNE_BUDGET_S = 600.0

#: Microseconds in one second: program times are kept in microseconds, limits in seconds.
US_PER_S = 1_000_000.0


def size_limit(now: TunedValue) -> float | None:
    """Seconds one measured child of a tuned size may run: its first call at :data:`TUNE_SLOWER_STOP` times the program
    as it stands, then the timed calls (at most :data:`~tactics.build.arena.TIMED_BUDGET_S`) and a margin. ``None``
    (no limit of its own) when the program as it stands has no time to compare with."""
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
    """The index of the fastest correct measured value that is faster than the program as it stands (``tried[0]``) by
    more than :data:`GUARD_MARGIN`, or ``None``: an incorrect or failed program never wins, and neither does a win
    within the timing noise."""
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


#: An MPI, NCCL or RCCL call or header in a kernel source: communication stays in the program's own rows.
COMMUNICATION_SYMBOL = re.compile(r"\bP?MPI_\w+|\b[nr]ccl[A-Z]\w*|<(?:mpi|nccl|rccl)\.h>")


def illegal(kind: str, labels: tuple[str, ...], reason: str, status: MoveStatus = MoveStatus.ILLEGAL) -> MoveResult:
    """The answer of a call that changed nothing, for ``reason``: ``illegal`` unless another ``status`` is given."""
    return MoveResult(status=status, kind=kind, labels=labels, reason=reason)


def stated_assumption[F: Callable[..., "MoveResult"]](apply: F) -> F:
    """``apply`` (:meth:`~tactics.session.Session.apply_move`) for a kind :data:`~tactics.stages.categories.MOVES`
    marks assumed: refused before anything changes when ``because`` is empty, and an applied one answers ``assumes:
    <because>``. A kind that is checked or assumed by its arguments answers so when this application is assumed
    (:meth:`~tactics.session.Session.commit_structured` refuses it without ``because``)."""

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
    listed = ", ".join(names)
    if len(missing) == 1:
        return Refused(f"no kernel is named {missing[0]}; kernels are {listed}.", Refusal.UNKNOWN_LABEL)
    return Refused(f"{', '.join(sorted(missing))} are no kernels; kernels are {listed}.", Refusal.UNKNOWN_LABEL)


def same_objects(kept: tuple[object, ...], now: tuple[object, ...]) -> bool:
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


#: Where the kernel phase stands on a kernel: no source written, a source linked (``write_kernel``), or marked done.
KernelProgress = Literal["untouched", "edited", "done"]

#: The suffix of a kernel scope's read-only contract file, beside its units (``<kernel>.contract.md``).
CONTRACT_SUFFIX = ".contract.md"
#: What ``advance_phase`` into the packet's ``requests_at`` phase asks first (:meth:`~tactics.session.Session.requests_refusal`).
REQUESTS_QUESTION = (
    "Which transformations did you need in the structured and scoped phases that no move offered? Ask with "
    "request_transformation (3+ small before/after pairs each), or pass no_requests with one line why."
)


class KernelInfo(Record):
    """A kernel, its device and arguments, the producer labels reaching each argument (``depends``) and the loops a
    reaching value crossed (``carried``), where the kernel phase stands on it (``status``) and the last time
    ``write_kernel`` or ``time_kernel`` measured (``time_us``)."""

    name: str
    device: str
    parallel: bool
    inputs: tuple[str, ...]
    outputs: tuple[str, ...]
    symbols: tuple[str, ...]
    depends: dict[str, list[str]]
    carried: dict[str, list[str]]
    status: KernelProgress = "untouched"
    time_us: float | None = None


class KernelFocus(Record):
    """What :meth:`~tactics.session.Session.focus_kernel` answers: the kernel in focus and its files, one per
    translation unit (host first) plus the ``read_only`` contract, which ``write_kernel`` refuses."""

    kernel: str
    files: dict[str, str]
    read_only: tuple[str, ...]


class KernelDone(Record):
    """What :meth:`~tactics.session.Session.done_kernel` answers: the kernel marked done, the next kernel no source was
    written for (``None`` when none is left), and every kernel not done yet."""

    kernel: str
    next: str | None
    remaining: tuple[str, ...]


def kernel_named(sdfg: dace.SDFG, name: str) -> ExternalCall:
    return next(ext for ext in external_calls(sdfg) if ext.name == name)


class PlaceResult(Record):
    """Once ``applied``: every kernel's device, the copies placed and the transfers the kernel DAG implies
    (``None`` when the analysis refuses the program)."""

    status: MoveOutcome
    reason: str = ""
    devices: dict[str, str] = {}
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
    """What :meth:`~tactics.session.Session.set_kernel_source` did, or what :meth:`~tactics.session.Session.time_kernel`
    measured: ``time_us`` the kernel's time, ``before_us`` its time before a ``write_kernel``, ``remaining`` the kernels
    not done besides it."""

    kernel: str
    status: KernelOutcomeStatus
    reason: str = ""
    time_us: float | None = None
    before_us: float | None = None
    remaining: tuple[str, ...] = ()


class Config(Record):
    """The configuration stage 6 chose."""

    compiler: str
    fp_mode: str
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


#: Why a rebuild's repeat links a kernel unchecked.
REPEATED = "checked when the agent made it; repeated after the session restarted"


#: How :meth:`~tactics.session.Session.default_build` builds a kernel: stage 5's first configuration or stage 6's sweep winner.
class Codegen(Name):
    """How a kernel without a build of its own is built: stage 5's first configuration, or stage 6's sweep."""

    FIRST = "first"
    SWEEP = "sweep"


#: What :meth:`~tactics.session.Session.run_defaults` finishes.
#: The exact spellings ``measure`` takes: a value outside these is refused, never silently treated as ``correctness``.
MEASURE_MODES: tuple[MeasureData, ...] = get_args(MeasureData)
#: The measure that checks correctness at the check sizes without timing the program.
MEASURE_CORRECTNESS: MeasureData = "correctness"
#: The measure that checks correctness and times the program at half the session's sizes.
MEASURE_HALF: MeasureData = "half"
#: The measure that measures at the session's sizes.
MEASURE_FULL: MeasureData = "full"
#: The measure ``get_performance`` takes when not asked.
MEASURE_DEFAULT: MeasureData = MEASURE_CORRECTNESS
#: A measurement and what it was of: the inputs, the reference, the repetitions and the codegen.
Measured = tuple[dict[str, np.ndarray], Reference | None, int, Codegen, Performance]
#: A sweep winner's identity: the kernel, the text of its units, the sizes it was timed at, and the FP mode.
SweepKey = tuple[str, tuple[str, ...], tuple[tuple[str, SymbolValue], ...], str | None]
#: A first build's identity: the kernel, its device and body, its sizes, its FP mode, the CPU pipeline, its schedule
#: edits, and the blocks it runs as one persistent kernel.
FirstBuildKey = tuple[
    str,
    tuple[str, ...],
    tuple[tuple[str, SymbolValue], ...],
    str | None,
    tuple[str, str] | None,
    tuple[ScheduleEdit, ...],
    tuple[str, ...],
]


def kept(build: KernelBuild, folder: Path) -> KernelBuild:
    """``build`` with its units, archive and shared twin copied into ``folder``, so it outlives the work directory it
    was built in. Only the bytes are copied: no reader needs the files' times, modes or extended attributes, each a
    metadata round trip on a parallel file system."""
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


#: How much slower than the fastest version a measured program must be before ``performance`` restores that
#: version: a margin over the timing noise, so a tie never undoes the agent's work.
GUARD_MARGIN = 1.03


#: How often ``apply_moves`` checks the program: once for the batch, after every move, or not at all.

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
    """Whether two references grade the same: same tolerances, source, rule, sizes, layouts and outputs."""
    if first is None or second is None:
        return first is None and second is None
    if first.rule is not second.rule:
        return False
    try:
        layouts_same = dict(first.layouts) == dict(second.layouts)
    except (ValueError, TypeError):
        return False
    return (
        first.rtol == second.rtol
        and first.atol == second.atol
        and dict(first.sizes) == dict(second.sizes)
        and layouts_same
        and arrays_equal(first.outputs, second.outputs)
    )


@dataclass(slots=True)
class Checkpoint:
    """What a change to the program can touch: :meth:`~tactics.session.Session.atomic` puts it back when the change
    fails."""

    sdfg: dace.SDFG
    unplaced: dace.SDFG | None
    finished: bool
    unscoped: tuple[dace.SDFG, Namer, list[MoveResult], bool] | None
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
    gpu_choices: dict[str, dict[str, GpuChoice]]
    device_moves: dict[str, tuple[Move, ...]]
    kernel_modes: frozenset[tuple[str, str]]
    pipeline: tuple[str, str] | None
    persistent: frozenset[tuple[str, str]]
    made_by_last: tuple[int, frozenset[str]]
    schedule: tuple[ScheduleEdit, ...]


class PublishingCache[K, V](dict[K, V]):
    """A trial's copy of a session's build cache: it starts with the session's entries, and each entry it adds goes to
    the session's cache too, so a kernel swept or built on a trial is not swept or built again after the trial."""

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
        "reissue_dropped_labels",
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
        "unscoped",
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
        "gpu_choices",
        "device_moves",
        "kernel_modes",
        "pipeline",
        "persistent",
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
        "fastest_half",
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

        :param sizes: Value of every symbol, used to validate and time kernels (stages 5 to 7).
        :param codegen: How a kernel without a build of its own is built when the program is timed or finalized:
            ``first``, stage 5's first configuration. ``sweep``, the fastest correct one of stage 6's sweep.
        :param namer: The row names ``sdfg`` already carries (a copy of another session's). Fresh by default.
        :param settings: What the run fixes: the moves switched off (no listing offers them, no call applies one, and
            no default runs one), the phases its agent runs (every other phase runs its default when the agent passes
            it), the synchronization mode, the phase requests are asked at and the folder of user moves. Nothing
            switched off and every phase by default.
        :param catalogue: The authored moves by kind (:mod:`~tactics.stages.authored`). The settings' catalogue
            folder's by default, else the judge's.
        :raises ValueError: A catalogue entry does not load."""
        #: What the run fixes.
        self.settings = settings if settings is not None else RunSettings()
        #: How streams and synchronization are made. ``manual`` adds the ``schedule`` phase.
        self.sync_mode = self.settings.sync_mode
        #: The schedule phase's edits of the kernels' scheduled bodies, in the order they were applied.
        self.schedule: tuple[ScheduleEdit, ...] = ()
        #: The serial schedule's runs at the check sizes, keyed by what they depend on
        #: (:func:`~tactics.schedule_phase.serial_key`): the stress check of every schedule move compares against them.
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
        #: The authored moves this session offers, by kind (``authored``).
        # a copy: the caller may drop entries from its own catalogue, and the session's listing must not change with it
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
        #: How :attr:`shown` was printed (``bodies``, ``deps``), so a move answers in the same print. Never with costs,
        #: which take up to a minute per tree (a tree read with them is answered whole once).
        self.shown_options: tuple[bool, bool] = (False, False)
        #: Replaying a journal of plugin-record version 1, written when ``rewind`` reset the namer and so handed a
        #: dropped label out again (``plugin_record.REISSUING_SCHEMAS``). Never set for a live session.
        self.reissue_dropped_labels = False
        # labels whose leaf bodies describe() prints in another language than the row around them, kept while they live
        self.languages: dict[str, Language] = {}
        self.costs: WorkDepth | None = None
        # why describe() printed no costs for this program, or None when it printed them
        self.costs_skipped: str | None = None
        self.work_dir = Path(work_dir) if work_dir else scratch_dir()
        self.kernel_deps: KernelGraph | None = None
        # the program before stage 4, so a new placement starts from it
        self.unplaced: dace.SDFG | None = None
        #: Whether the stages after fusion (the default moves, :meth:`finish_moves`) ran on the program: they leave
        #: single-state map bodies flattened, and the cleanup after a move keeps that form instead of nesting each body.
        self.finished = False
        # the program before its first kernel, its row names, what it holds and whether it is finished, so a new round
        # starts from it
        self.unscoped: tuple[dace.SDFG, Namer, list[MoveResult], bool] | None = None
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
        #: The bench's inputs at the check rung and their reference, drawn once: the reference runs the bench's oracle,
        #: and neither changes with the program. ``None`` until the first check.
        self.check_draw: tuple[dict[str, np.ndarray], Reference] | None = None
        #: The same for the half measure: the bench's inputs at half the rung's sizes and their reference, drawn once.
        self.half_draw: tuple[dict[str, np.ndarray], Reference] | None = None
        # the oracles (by source) that did not finish at ``sizes``, so a retry does not spend their budget again
        self.oracles_out_of_time: set[str] = set()
        # the oracles (by source) that did not finish at the check sizes, with why, so a retry spends no oracle
        # budget on them again: one out of time only at ``sizes`` is not here, it still checks at the check sizes
        self.oracles_failed: dict[str, str] = {}
        # Cached benchmark inputs per array-shape signature so kernel probes reuse program argument data.
        self.bench_inputs: dict[tuple[tuple[str, tuple[int, ...]], ...], dict[str, np.ndarray]] = {}
        # :meth:`performance` of the current program, dropped by every change to it
        self.measured: Measured | None = None
        #: Per GPU kernel, what set-schedule-gpu chose for its doalls, by label. Set again after every placement.
        self.gpu_choices: dict[str, dict[str, GpuChoice]] = {}
        #: Per GPU kernel, the device moves made in its placed body, in order. Made again after every placement.
        self.device_moves: dict[str, tuple[Move, ...]] = {}
        #: ``(kernel, mode)``: the floating-point mode a kernel is built in (``set-fp-mode``). A kernel not here is
        #: built in the mode its sweep picks.
        self.kernel_modes: frozenset[tuple[str, str]] = frozenset()
        #: The agent's own pass pipeline every CPU kernel is built through (``ir``, pipeline). ``None``: Tactics'.
        self.pipeline: tuple[str, str] | None = None
        #: ``(kernel, block)``: the blocks of each kernel's body that run as its one persistent kernel.
        self.persistent: frozenset[tuple[str, str]] = frozenset()
        # the bench task :meth:`finalize` assembles for; set by whoever started the session from a bench kernel
        self.bench: BenchTarget | None = None
        self.stopper = Stopper()
        # inside :meth:`atomic`: its outermost call owns the checkpoint
        self.in_atomic = False
        # the program before the change :meth:`atomic` is running, and before each of the last changes kept for undo
        self.checkpoint: Checkpoint | None = None
        self.history: list[Checkpoint] = []
        #: A clock on the program itself: every commit and every restore moves it forward, never back, so a stamp
        #: taken with a check bundle tells whether the program changed since (names and labels alone can repeat).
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
        #: The fastest correct program the full measure took: its time and the changes that made it.
        self.fastest: tuple[float, list[MoveResult]] | None = None
        #: The fastest correct program the half measure took, under the same rule at half the session's sizes: half
        #: and full times never compare, so each measure keeps its own version.
        self.fastest_half: tuple[float, list[MoveResult]] | None = None
        #: The transformations the agent asked for (:meth:`request_transformation`), recorded in order.
        self.requests: list[Request] = []
        #: The phase entered only after a request or a reason for none (:meth:`requests_refusal`). ``None``: never.
        self.requests_at = self.settings.requests_at
        #: How many :attr:`requests` there were when the agent entered its phase.
        self.requests_mark = 0

    @contextmanager
    def atomic(self) -> Iterator[None]:
        """A failure or a stop inside the block leaves the session as it was: a rewrite in place cannot be undone, so
        the block runs on the program while a copy waits to replace it. Calls nest. The outermost restores. A nested
        block still keeps its own program from before it as the checkpoint :meth:`remember` keeps for :meth:`undo`: the
        outer one's is the program before the whole call, and a change made after an undo would rewrite it in place
        (``tune_move`` and ``apply_moves`` run their moves nested under the server's block)."""
        if self.in_atomic:
            outer, self.checkpoint = self.checkpoint, self.saved()
            try:
                yield
            finally:
                self.checkpoint = outer
            return
        saved = self.saved()
        kept = len(self.history)
        self.in_atomic, self.checkpoint = True, saved
        try:
            yield
        except (*CRASHES, Stopped):
            self.restore(saved)
            del self.history[kept:]
            raise
        finally:
            self.in_atomic, self.checkpoint = False, None

    def saved(self) -> Checkpoint:
        """The program and everything a change can touch, copied so that :meth:`restore` brings it back. The check
        sizes are caller-owned configuration, never touched by a move, so they stay out of the checkpoint."""
        return Checkpoint(
            copy.deepcopy(self.sdfg),
            copy.deepcopy(self.unplaced),
            self.finished,
            self.unscoped,  # replaced, never changed
            self.unlaid,  # replaced, never changed
            self.layout,
            copy.deepcopy(self.namer),
            list(self.applied),
            dict(self.expanded),
            dict(self.languages),
            self.costs,
            self.costs_skipped,
            dict(self.sources),
            {name: copy.deepcopy(build) for name, build in self.builds.items()},
            dict(self.prepared),
            self.measured,
            {name: dict(held) for name, held in self.gpu_choices.items()},
            dict(self.device_moves),
            self.kernel_modes,
            self.pipeline,
            self.persistent,
            self.made_by_last,
            self.schedule,
        )

    def restore(self, saved: Checkpoint) -> None:
        """Make ``saved`` the session's program again, its namer as it was: a crashed move or a refused batch is not
        journaled and the agent never read what it named, so a session rebuilt from the journal names the next rows
        as this one does (:meth:`undo` and :meth:`rewind` keep labels growing). What the agent opened or set a
        language for stays where its row is still there."""
        viewed, languages = self.expanded, self.languages
        live = tree_rows(saved.sdfg).keys()
        self.program_version += 1
        self.namer = saved.namer
        self.sdfg, self.unplaced, self.finished = saved.sdfg, saved.unplaced, saved.finished
        self.unscoped = saved.unscoped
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
        self.gpu_choices = saved.gpu_choices
        self.device_moves = saved.device_moves
        self.kernel_modes = saved.kernel_modes
        self.pipeline = saved.pipeline
        self.persistent = saved.persistent
        self.made_by_last = saved.made_by_last
        self.schedule = saved.schedule

    def namer_back(self, kept: Namer, live: Iterable[str]) -> Namer:
        """The namer for the program ``kept`` named, back in place of this one: ``kept``'s names, but no counter lower
        than this one's and every label retired since retired still, unless its row (one of ``live``) is back. So a
        label the agent read is never handed out again. A version-1 journal's replay takes ``kept`` as it is."""
        if self.reissue_dropped_labels:
            return copy.deepcopy(kept)
        handed = self.namer
        counters = {kind: max(n, handed.counters.get(kind, 0)) for kind, n in kept.counters.items()}
        counters |= {kind: n for kind, n in handed.counters.items() if kind not in counters}
        return Namer(counters, kept.retired | (handed.retired - set(live)))

    def remember(self) -> None:
        """Keep the program as it was before the change :meth:`atomic` is running, for :meth:`undo`. The last
        :data:`UNDO_DEPTH` changes are kept."""
        assert self.checkpoint is not None, "a change runs under atomic"
        self.history.append(self.checkpoint)
        del self.history[:-UNDO_DEPTH]

    def recorded(self, done: MoveResult) -> MoveResult:
        """``done`` on :attr:`applied`, and the program before it kept for :meth:`undo`.

        :raises ValueError: ``done`` is no schedule move and breaks one of :attr:`schedule` (the caller's
            :meth:`atomic` block takes it back), so the refusal comes on the move that broke it and never at a later
            build."""
        if self.schedule and done.kind not in SCHEDULE_KINDS:
            self.check_schedule(done.kind)
        done = self.justified(done)
        self.applied.append(done)
        self.program_version += 1
        self.made_by_last = (-1, frozenset())
        self.remember()
        return done

    def justified(self, done: MoveResult) -> MoveResult:
        """The applied ``done`` with its legality: the planner's where it found one, else assumed for a forced move,
        a schedule move and what the agent wrote, else the kind's own.

        :raises ValueError: A kind that is checked or assumed by its arguments came without the planner's finding."""
        if done.legality is not None:
            return done
        authored = done.kind in self.authored or done.kind == "write-kernel"
        if done.forced or authored or done.kind in ASSUMED_KINDS:
            legality = Legality.ASSUMED
        else:
            legality = MOVES[done.kind].legality if done.kind in MOVES else Legality.CHECKED
        if legality is Legality.EITHER:
            raise ValueError(f"{done.kind}: nothing says whether this application is checked or assumed")
        return done.model_copy(update={"legality": legality})

    @undone_on_failure
    def undo(self) -> MoveResult:
        """Back to the program before the last move or default stage :meth:`remember` kept, its row labels and
        :attr:`applied` included. A label handed out since is never handed out again. Always legal: with nothing kept,
        it changes nothing."""
        if not self.history:
            reason = f"nothing to roll back: no change was made, or the last {UNDO_DEPTH} are taken back; unchanged."
            return self.justified(MoveResult(status=MoveStatus.APPLIED, kind=ROLLBACK, labels=(), reason=reason))
        saved, counters = self.history.pop(), self.namer.counters
        undone = self.applied[min(len(saved.applied), len(self.applied) - 1)]
        viewed, languages = self.expanded, self.languages
        # the marker comes back with the checkpoint in restore, which holds the previous move's rows
        self.restore(saved)
        # what the agent opened or set a language for since stays, where its row is still there
        live = tree_rows(self.sdfg).keys()
        self.expanded |= {label: shown for label, shown in viewed.items() if label in live}
        self.languages |= {label: lang for label, lang in languages.items() if label in live}
        self.namer.counters = {kind: max(n, saved.namer.counters.get(kind, 0)) for kind, n in counters.items()}
        return self.justified(
            MoveResult(status=MoveStatus.APPLIED, kind=ROLLBACK, labels=undone.labels, reason=f"undid {undone.kind}")
        )

    def request_transformation(
        self,
        name: str,
        description: str,
        rows: Sequence[str],
        examples: Sequence[Example | Mapping[str, str]],
        reference: str = "",
    ) -> RequestResult:
        """Record a transformation no move offers, for the authoring step between rounds. The program is unchanged.
        Refused, with the reason, when a row is unknown or an example fails a check of
        :mod:`tactics.stages.requests` (``reference``: the task's reference source, which no example may copy)."""
        pairs = [Example.model_validate(example) for example in examples]
        unknown = [row for row in rows if row not in self.row_index()]
        if unknown:
            return request_refused(name, rows, f"no tree row is labeled {', '.join(unknown)}.", Refusal.UNKNOWN_LABEL)
        reason = example_refusal(pairs, self.targets, reference)
        if reason:
            return request_refused(name, rows, reason, Refusal.ARGUMENT)
        self.requests.append(Request(name=name, description=description, rows=tuple(rows), examples=pairs))
        return RequestResult(status="recorded", name=name, rows=tuple(rows))

    def keep_fastest(self, report: ProgramReport, measure: MeasureData = MEASURE_FULL) -> Restored | None:
        """After ``performance`` measured ``report`` with ``measure``: a correct program faster than every one before
        becomes the fastest version. One slower by more than :data:`GUARD_MARGIN` is rolled back to it, when rollbacks
        reach it. One rule per measure, no argument besides it: half times never compare with full ones, so no measured
        program is ever lost to a slower one measured the same way. A correctness measure carries no time and keeps
        nothing."""
        if measure == MEASURE_CORRECTNESS or report.correct is not True or report.time_us is None:
            return None
        quickest = self.fastest if measure == MEASURE_FULL else self.fastest_half
        if quickest is None or report.time_us < quickest[0]:
            quickest = (report.time_us, list(self.applied))
            if measure == MEASURE_FULL:
                self.fastest = quickest
            else:
                self.fastest_half = quickest
            return None
        fastest_us, made = quickest
        if report.time_us <= fastest_us * GUARD_MARGIN or self.applied == made:
            return None
        depth = next(
            (
                len(self.history) - index
                for index in reversed(range(len(self.history)))
                if self.history[index].applied == made
            ),
            0,
        )
        rolled = depth
        while depth:
            self.undo()
            depth -= 1
        if rolled == 0:
            # the bucket's version is gone from history (a rollback of the other measure undid past it): adopt what
            # stands, which is measured and correct, instead of guarding an unrestorable ghost
            adopted = (report.time_us, list(self.applied))
            if measure == MEASURE_FULL:
                self.fastest = adopted
            else:
                self.fastest_half = adopted
            return None
        return Restored(fastest_us=fastest_us, now_us=report.time_us, rolled_back=rolled)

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
        """Give the rows a change made in place of the rows it consumed those rows' view: open when one of them was
        expanded, and their language when they shared one. A new row is one named after ``issued`` (the counters
        before the change). Only the outermost new rows take the view, the rows inside them follow it."""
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
        """``(what the structured moves rewrite, what the device moves rewrite)``: the program, or the body of the
        kernel ``scope`` before placement and as placement lowered it."""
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
        """The program as a text tree. Rows are named by the labels the labeled calls take.
        Every loop and state is a row with what it reads and writes, and a state shows its kernels only once
        :meth:`expand` opened it. ``deps`` puts each kernel's :meth:`kernel_graph` line under its row. ``costs`` adds
        each loop and map row's work and depth. Without it they are :meth:`work_depth`'s, on request."""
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
        tree = marked_persistent(tree, self.persistent)
        if not costs or self.costs_skipped is None:
            return tree
        header, _, rows = tree.partition("\n")
        return f"{header}\n(no work= or depth=: {self.costs_skipped})\n{rows}"

    def work_depth(self, labels: Sequence[str] = (), formula: bool = False) -> str:
        """The work and depth of the rows ``labels`` name (every row with a cost when empty), one line each: under the
        program's facts, and at the session's sizes unless ``formula``. DaCe's work-depth analysis, run once per
        program and kept until it changes."""
        rows = self.row_index()
        named = self.named_rows("get_work_depth", tuple(labels)) if labels else list(rows.values())
        if isinstance(named, MoveResult):
            return f"{spelled(named.status)}: {named.reason}"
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
        """Show everything below the states and maps ``labels`` name (kernels, nested maps and leaf bodies, a map's
        nested states, all opened) while the row lives: a move inside it keeps it open, and the rows a move makes in
        place of an open row open with them (:meth:`inherit_view`). Returns what opened, or why nothing did."""
        rows = self.named_rows("expand", tuple(labels))
        if isinstance(rows, MoveResult):
            return f"{spelled(rows.status)}: {rows.reason}"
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
        """:meth:`expand`, :meth:`collapse`, then :meth:`set_language` for ``c`` and ``python``, so one call opens a
        row, closes some inside it and picks how bodies print. The tree after them, each note first, or only the
        subtree of the row ``root``. Only what is shown changes, never the program."""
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
        """Every row with its body, once printed as Python and once as C: all that ``get_cpf`` and ``view_tree``
        can show of the program, which no example of a request may copy."""
        rows = self.row_index()
        return "\n".join(
            describe_graph(self.sdfg, bodies=True, costs={}, languages=dict.fromkeys(rows, language))
            for language in (PYTHON, C)
        )

    def changed_tree(self) -> str:
        """What changed in the tree since the agent last read it: the rewritten subtree under the rows around it, or
        the whole tree. The agent holds the new tree after it."""
        bodies, deps = self.shown_options
        tree = self.describe(bodies=bodies, deps=deps)
        text = changed_view(self.shown, tree)
        self.shown = tree
        return text

    def set_language(self, labels: Sequence[str], language: Language) -> str:
        """Print the leaf bodies below the rows ``labels`` name in ``language`` (Python by default, and C shows C++
        tasklets, intrinsics and inline assembly, as written), until they retire. A row inside one keeps its own choice.
        Returns what changed, or why nothing did."""
        rows = self.row_index()
        unknown = [label for label in labels if label not in rows]
        if unknown:
            return f"illegal: no tree row is labeled {', '.join(unknown)}; nothing changed."
        for label in labels:
            self.languages[label] = language
        return f"ok: {', '.join(labels)} print bodies in {language}"

    def check_numerics(self, check: CheckData) -> str:
        """Why the program computes wrong at the check sizes, or ``""``: built on a trial (the session is untouched)
        with stage 5's first configuration and run once against the reference.

        :raises RuntimeError: The program does not build or run. That is no wrong result."""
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
        """Apply ``moves`` atomically (all or nothing, at most :data:`UNDO_DEPTH` moves) and optionally check
        correctness at check sizes.

        :param verify: ``batch`` checks once at the end (scanning prefixes only on failure). ``each`` checks after
            every move. ``none`` skips checking."""
        if verify not in VERIFY_MODES:
            return BatchResult(
                status="refused",
                failed_at=None,
                substep="apply",
                reason=f"verify takes {', '.join(VERIFY_MODES)}, not {verify!r}",
                unchecked="not checked (verify refused)",
                refusal=Refusal.ARGUMENT,
            )
        if len(moves) > UNDO_DEPTH:
            return BatchResult(
                status="refused",
                failed_at=None,
                substep="apply",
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

        def refused(
            index: int, substep: Literal["apply", "check"], reason: str, refusal: Refusal | None = None
        ) -> BatchResult:
            self.restore(saved)
            self.history[:] = history
            return BatchResult(
                status="refused",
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
                return refused(index, "apply", f"{type(err).__name__}: {err}", Refusal.ARGUMENT)
            except dace.sdfg.InvalidSDFGError as err:
                return refused(index, "apply", f"{type(err).__name__}: {err}", Refusal.OTHER)
            except (NotImplementedError, RecursionError):
                raise  # a bug of Tactics or DaCe, as any other exception: restored and propagated
            except RuntimeError as err:  # a build or run of the move failed: the move is refused
                return refused(index, "apply", f"{type(err).__name__}: {err}", Refusal.OTHER)
            if result.status is not MoveStatus.APPLIED:
                return refused(index, "apply", str(result.reason) or result.status.name.lower(), result.refusal)
            results.append(result)
            if checked is not None and verify == VerifyMode.EACH:
                try:
                    wrong = self.check_numerics(checked)
                except RuntimeError as err:
                    return refused(index, "check", str(err))
                if wrong:
                    return refused(index, "check", wrong)
            elif checked is not None and index < len(moves) - 1:
                after.append(self.saved())
        if checked is not None and verify == VerifyMode.BATCH:
            try:
                wrong = self.check_numerics(checked)
            except RuntimeError as err:  # the program the whole batch leaves: the check after its last move
                return refused(len(moves) - 1, "check", str(err))
            if wrong:
                first, reason = self.first_wrong(after, checked, wrong)
                return refused(first, "check", reason)
        return BatchResult(
            status="applied",
            results=tuple(results),
            unchecked=unchecked,
            forced=any(result.forced for result in results),
        )

    def first_wrong(self, after: Sequence[Checkpoint], check: CheckData, last_wrong: str) -> tuple[int, str]:
        """The first wrong move of a failed batch. A later move may repair a wrong prefix, so prefixes are not
        monotone and only a forward scan can name the first. The caller restores the pre-batch program afterwards."""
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
        """Leave the current phase for the agent's next one: the phases between run their defaults. Refused in the
        agent's last phase: ``finalize`` and ``score`` follow, and ``goto_phase`` returns to an earlier phase."""
        position = self.agent_phases.index(self.phase)
        if position == len(self.agent_phases) - 1:
            reason = f"{self.phase} is the last phase: finalize and score, or return_to_phase to run a phase again."
            return PhaseStep(status="refused", phase=self.phase, reason=reason)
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
        return PhaseStep(status="moved", phase=target, ran=tuple(ran), summary=summary)

    def requests_refusal(self, no_requests: str | None) -> str | None:
        """Why ``advance_phase`` waits: it enters :attr:`requests_at`, and since entering its phase the agent neither
        asked for a transformation nor gave ``no_requests``, one line why it needs none. ``None`` when it may go."""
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
        """Take the current phase back completely, with the defaults run on the way into it: the program is again as
        the agent left the previous phase, and the agent is in it. Refused in the agent's first phase: the canonical
        parallel form runs once."""
        position = self.agent_phases.index(self.phase)
        if position == 0:
            reason = f"{self.phase} is the first phase; the canonical parallel form before it runs once."
            return PhaseStep(status="refused", phase=self.phase, reason=reason)
        target = self.agent_phases[position - 1]
        undone = self.phase
        self.restore(self.phase_exits.pop(target))
        self.phase, self.focus, self.requests_mark = target, None, len(self.requests)
        self.kernels_done, self.kernel_times = OrderedSet([]), {}
        self.history.clear()
        return PhaseStep(status="moved", phase=target, undone=(undone,))

    def goto_phase(self, phase: str) -> PhaseStep:
        """Back to the earlier phase ``phase``, every phase after it taken back (:meth:`prev_phase` until there). For
        a later phase, ``advance_phase``."""
        try:
            (wanted,) = checked_phases([phase], self.sync_mode is SyncMode.MANUAL)
        except ValueError as err:
            return PhaseStep(status="refused", phase=self.phase, reason=str(err))
        if wanted not in self.agent_phases or self.agent_phases.index(wanted) >= self.agent_phases.index(self.phase):
            reason = f"return_to_phase returns to an earlier phase the agent runs, one of {self.earlier_phases()}."
            return PhaseStep(status="refused", phase=self.phase, reason=reason)
        undone: list[str] = []
        while self.phase is not wanted:
            undone += self.prev_phase().undone
        return PhaseStep(status="moved", phase=wanted, undone=tuple(undone))

    def earlier_phases(self) -> list[str]:
        return [p.value for p in self.agent_phases[: self.agent_phases.index(self.phase)]]

    @undone_on_failure
    def run_defaults(self, stage: Stage) -> object:
        """Finish ``stage`` with its default: :meth:`default_moves`, :meth:`finish_moves`, :meth:`default_scopes`,
        :meth:`default_placement` after the default scopes of what no scope covers, or :meth:`rewind`. A default that
        changed the program is on :attr:`applied`, which a round takes back to what the program it restores holds."""
        done: object
        changed: object
        match stage:
            case Stage.MOVES:
                done = changed = self.default_moves()
            case Stage.FINISH:
                done = changed = self.finish_moves()
            case Stage.SCOPES:
                self.keep_unscoped()
                done = changed = self.default_scopes()
            case Stage.PLACEMENT:
                self.keep_unscoped()
                scoped = self.default_scopes() if self.unplaced is None else []
                placed = self.default_placement()
                changed = scoped or placed is not None
                done = placed or PlaceResult(status=MoveStatus.ILLEGAL, reason="the kernels are placed already.")
            case Stage.ROUND:
                return self.rewind()
        if changed:
            self.recorded(MoveResult(status=MoveStatus.APPLIED, kind=f"{DEFAULTS_PREFIX}{stage}", labels=(), reason=""))
        return done

    def collapse(self, labels: Sequence[str]) -> str:
        """Hide the content of the open states and maps ``labels`` name, also one opened with a row around it. Returns
        what closed, and which labels were not open."""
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
        """Every legal move right now, of ``kind`` or of every kind, in the program or inside the kernel ``scope``.
        None when ``scope`` names no kernel. With ``labels``, only the moves whose rows hold every one of them.

        :raises ValueError: A label names no row of the program or of ``scope``'s body."""
        if scope is not None and scope not in self.kernels():
            return []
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
        moves += self.authored_moves(kind, structured, scope)
        if kind in (None, PERSISTENT_KERNEL) and scope is not None and all(k != scope for k, _ in self.persistent):
            moves += [Move(kind=PERSISTENT_KERNEL, labels=run, scope=scope) for run in persistent_runs(structured)]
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
        return switched_off(kind, self.disabled_moves) is None and (backend is None or backend == get_gpu_backend())

    def unstaged(self, moves: list[Move], scope: str | None) -> list[Move]:
        """``moves`` without the device moves that would clash with what the GPU kernel ``scope`` holds: staging sets
        a thread block of its own, so what :meth:`staging_refusal` would refuse is not offered."""
        if scope is None:
            return moves
        return [
            move for move in moves if move.kind not in DEVICE_KINDS or self.staging_refusal(move.kind, scope) is None
        ]

    def legal_matches(
        self, kind: str | None, structured: dace.SDFG, device: dace.SDFG
    ) -> list[tuple[str, tuple[str, ...]]]:
        """Every match of ``kind`` (every kind when ``None``) that :func:`legal_moves` finds: the structured moves on
        ``structured``, the device moves on ``device``."""
        target = self.targets.canon_target
        built_in = kind is None or kind not in self.authored  # an authored kind is no kind legal_moves knows
        found = [m for m in legal_moves(structured, kind, target) if m[0] not in DEVICE_KINDS] if built_in else []
        return found + [m for k in sorted(DEVICE_KINDS) if kind in (None, k) for m in legal_moves(device, k, target)]

    def authored_moves(self, kind: str | None, structured: dace.SDFG, scope: str | None) -> list[Move]:
        """The authored moves of ``kind`` (every kind when ``None``) that match rows of ``structured``. None while
        they are switched off."""
        if Group.AUTHORED in self.disabled_moves:
            return []
        # set only inside a kernel: an answer carries the fields set, and apply_move takes no scope
        scoped: dict[str, str] = {} if scope is None else {"scope": scope}
        return [
            Move.model_validate({"kind": move.kind, "labels": tuple(tree_label(obj) for obj in found), **scoped})
            for move in self.authored.values()
            if kind in (None, move.kind)
            for found in matches(structured, move)
        ]

    def row_moves(self, kind: str, labels: tuple[str, ...], rows: Mapping[str, Row], scope: str | None) -> list[Move]:
        """The moves :meth:`list_moves` offers for one legal match of ``kind`` on ``labels`` (rows of ``rows``): one per
        implementation or sinkable container, the schedule now, or the sizes a probe checked."""
        # set only inside a kernel: an answer carries the fields set, and apply_move takes no scope
        scoped: dict[str, str] = {} if scope is None else {"scope": scope}
        if kind == SET_IMPLEMENTATION:
            node, state = rows[labels[0]]
            node = cast(nodes.LibraryNode, node)
            inside = state is not None and in_doall(node, state)
            return [
                Move.model_validate(
                    {"kind": kind, "labels": labels, "implementation": name, "current": node.implementation, **scoped}
                )
                for name in implementations(node, self.targets.gpu, inside)
            ]
        if kind == SINK_INVARIANT_CODE:
            return [
                Move.model_validate({"kind": kind, "labels": labels, "container": name, **scoped})
                for name in sinkable_containers(rows[labels[0]])
            ]
        if kind == LIFT_TRANSIENT:
            entry, state = rows[labels[0]]
            assert state is not None, "lift-transient is listed on a doall"
            return [
                Move.model_validate({"kind": kind, "labels": labels, "container": name, **scoped})
                for name in liftable(state, cast(nodes.MapEntry, entry), lift_facts(state.sdfg.root_sdfg))
            ]
        if kind == SPLIT_DOALL:
            entry, state = rows[labels[0]]
            assert state is not None, "split-doall is listed on a doall"
            return [
                Move.model_validate({"kind": kind, "labels": labels, "at": at, **scoped})
                for at in split_points(state, cast(nodes.MapEntry, entry))
            ]
        if kind in SCOPE_KINDS:
            if self.scope_refusal(kind, scope) is not None:
                return []
            assert scope is not None, "scope_refusal requires one"
            entry, state = cast(nodes.MapEntry, rows[labels[0]][0]), rows[labels[0]][1]
            if kind == SET_SCHEDULE_GPU and self.in_persistent_run(scope, state, self.move_programs(scope)[0]):
                assert state is not None, "a doall row has its state"
                if gpu_role(state, entry) == "kernel":  # it takes a block only, which the persistent kernel sets
                    return []
            held = self.gpu_choices.get(scope, {}).get(labels[0], GpuChoice())
            current = schedule_text(entry) if kind == SET_SCHEDULE_CPU else held.text()
            return [Move.model_validate({"kind": kind, "labels": labels, "current": current, **scoped})]
        sized = kind in SIZED or kind == VECTORIZE_DOALL
        sizes = probe_sizes(kind, [rows[label] for label in labels]) if sized else ()
        return [Move.model_validate({"kind": kind, "labels": labels, size_argument(kind): sizes, **scoped})]

    def program_moves(self, kind: str | None, scope: str | None) -> list[Move]:
        """The moves on no row that :meth:`list_moves` offers: a kernel's FP mode, an array's precision, a relayout,
        and rollback."""
        moves: list[Move] = []
        # moves on the whole program close with its first kernel, as the program's own rows do
        program_wide = scope is None and not external_calls(self.sdfg)
        if kind in (None, SET_FP_MODE) and scope is not None:
            moves += [
                Move(kind=SET_FP_MODE, labels=(), fp_mode=mode, scope=scope)
                for mode in fp_modes(self.targets.gpu)
                if mode != self.mode_of(scope)
            ]
        if kind in (None, CHANGE_PRECISION) and program_wide:
            moves += [
                Move(kind=CHANGE_PRECISION, labels=(), container=name, dtype="float32")
                for name in precision_candidates(self.sdfg)
                if self.sdfg.arrays[name].transient or self.castable(name, "float32")
            ]
        indices = index_candidates(self.sdfg)
        if indices and program_wide:
            moves += [
                Move(kind=compress, labels=(), containers=indices, dtype="uint16")
                for compress in (COMPRESS_INDICES, COMPRESS_INDICES_ASSUMED)
                if kind in (None, compress)
            ]
        if kind in (None, PRIVATIZE_TRANSIENT) and program_wide:
            moves += [
                Move(kind=PRIVATIZE_TRANSIENT, labels=(), container=name) for name in privatize_candidates(self.sdfg)
            ]
        if kind in (None, SET_LIFETIME) and program_wide:
            moves += [
                Move(kind=SET_LIFETIME, labels=(), container=name, lifetime=lifetime)
                for name, lifetime in lifetime_options(self.sdfg)
            ]
        if kind in (None, RELAYOUT) and program_wide and self.relayout_refusal() is None:
            unlaid = self.unlaid if self.unlaid is not None else self.sdfg
            for listed in transposes(unlaid, self.distributed):
                if self.undeliverable((*self.layout, layout_operation(listed, unlaid, self.distributed))) is None:
                    moves.append(Move(kind=RELAYOUT, labels=(), operation=listed))
                    break
        if kind in (None, COMPLEX_TO_REAL) and program_wide and complex_arrays(self.sdfg):
            moves.append(Move(kind=COMPLEX_TO_REAL, labels=()))
        if kind in (None, ROLLBACK) and not external_calls(self.sdfg):  # moves close at the first kernel
            moves.append(Move(kind=ROLLBACK, labels=()))
        return moves

    def scope_refusal(self, kind: str, scope: str | None) -> str | None:
        """Why ``kind`` takes no row of ``scope`` (the program when ``None``), or ``None``: a schedule belongs to the
        device of the kernel it runs in."""
        if kind not in SCOPE_KINDS:
            return None
        if scope is None:
            return Refused(
                f"{kind} sets the schedule of a doall inside a kernel: name its scope (list_kernels).", Refusal.ARGUMENT
            )
        device = kernel_device(self.kernel(scope))
        if kind == SET_SCHEDULE_CPU and device != "cpu":
            return Refused(f"{scope} runs on the GPU; set-schedule-cpu sets OpenMP schedules.", Refusal.ARGUMENT)
        if kind == SET_SCHEDULE_GPU and device != "gpu":
            return Refused(
                f"{scope} runs on the CPU; set-schedule-gpu takes a kernel placed on the GPU (run-on-gpu).",
                Refusal.ARGUMENT,
            )
        return None

    def keep_valid_gpu_choices(self, scope: str) -> None:
        """Drop the GPU choices of ``scope`` that its body, after a move, no longer takes: a doall that moved out of or
        into the kernel doall, or one whose extent changed. A dropped choice runs as DaCe's default."""
        held = self.gpu_choices.get(scope)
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
        self.gpu_choices = {**self.gpu_choices, scope: kept}

    def staging_refusal(self, kind: str, scope: str) -> str | None:
        """Why ``kind`` would clash with what the GPU kernel ``scope`` holds, or ``None``: staging sets a thread block
        of its own and adds a thread-block map, and DaCe takes a kernel's block from one place only."""
        staged = [move.kind for move in self.device_moves.get(scope, ())]
        if kind == SET_SCHEDULE_GPU and staged:
            return Refused(
                f"{scope} stages loads through shared memory ({', '.join(staged)}), which sets a thread block of its "
                "own; take one or the other (roll the staging back to set a GPU schedule).",
                Refusal.ARGUMENT,
            )
        if kind in DEVICE_KINDS and any(
            choice.block or choice.schedule != "sequential" for choice in self.gpu_choices.get(scope, {}).values()
        ):
            return Refused(
                f"{scope} has a GPU schedule, and staging sets a thread block of its own; take one or the other.",
                Refusal.ARGUMENT,
            )
        return None

    def set_gpu_schedule(
        self, names: tuple[str, ...], scope: str, block: Sequence[int], schedule: str | None, chunk: int | None = None
    ) -> MoveResult:
        """``set-schedule-gpu`` on the doall ``names`` of the GPU kernel ``scope``: the choice is kept per kernel and
        set on its placed body, now and after every later placement, which resets thread blocks and schedules."""
        kind = SET_SCHEDULE_GPU
        structured = self.move_programs(scope)[0]
        rows = self.named_rows(kind, names, tree_rows(structured))
        if isinstance(rows, MoveResult):
            return rows
        held = self.gpu_choices.get(scope, {})
        choice = plan_set_schedule_gpu(rows[0], block, schedule, held, chunk)
        if not isinstance(choice, GpuChoice):
            return illegal(kind, names, choice)
        if choice.block and self.in_persistent_run(scope, rows[0][1], structured):
            reason = (
                f"{names[0]} runs in the persistent kernel of {scope}, which sets the thread block for all its doalls."
            )
            return illegal(kind, names, Refused(reason, Refusal.ARGUMENT))
        with self.atomic():
            self.gpu_choices = {**self.gpu_choices, scope: {**held, names[0]: choice}}
            self.lower_again()
            self.bump()
            reason = f"GPU schedule {choice.text()}"
            return self.recorded(
                MoveResult(status=MoveStatus.APPLIED, kind=kind, labels=names, reason=reason, scope=scope)
            )

    def program_change(
        self, kind: str, reason: str, change: Callable[[], None], warning: str | None = None
    ) -> MoveResult:
        """Apply ``change``, a setting of the kernels, as one change of ``kind``, undone by ``rollback``: every kernel
        is rendered and built again where it is placed. ``warning``: what the answer tells the agent besides."""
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
        """Apply the authored ``move`` on the rows ``names`` (of kernel ``scope``'s body, or the program). Refused,
        with nothing changed, when authored moves are off, a label is unknown, or the transformation does not apply."""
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
        with self.atomic():
            why = apply_authored(program, move, [obj for obj, _ in rows])
            if why is not None:
                return illegal(move.kind, names, Refused(why, Refusal.WRONG_ROW_KIND))
            if scope is None:
                self.unplaced = None
            elif self.unplaced is not None:
                self.keep_valid_gpu_choices(scope)
                self.lower_again()
            self.bump()
            program.validate()
            self.sources, self.builds, self.measured = {}, {}, None
            self.kernel_times = {}
            return self.recorded(MoveResult(status=MoveStatus.APPLIED, kind=move.kind, labels=names, reason=move.text))

    def in_persistent_run(self, scope: str | None, state: ControlFlowBlock | None, body: dace.SDFG) -> bool:
        """Whether ``state`` of kernel ``scope``'s ``body`` lies in a block that runs as the kernel's persistent run."""
        return lies_in(state, {block for kernel, block in self.persistent if kernel == scope}, body)

    def own_block_refusal(self, scope: str, run: Sequence[str]) -> Refused | None:
        """Why the blocks ``run`` of kernel ``scope`` cannot run persistent: a doall in them holds a thread block that
        ``set-schedule-gpu`` chose, and a persistent kernel sets one block for all its doalls."""
        body = self.move_programs(scope)[0]
        rows = tree_rows(body)
        chosen = [
            label
            for label, choice in self.gpu_choices.get(scope, {}).items()
            if choice.block and lies_in(rows[label][1], set(run), body)
        ]
        if not chosen:
            return None
        return Refused(
            f"{', '.join(chosen)} has a thread block of its own, and a persistent kernel sets one for all its doalls. "
            "Roll set-schedule-gpu back first.",
            Refusal.ARGUMENT,
        )

    def make_persistent(self, names: tuple[str, ...], scope: str | None) -> MoveResult:
        """Run the rows ``names`` of kernel ``scope`` (for loops, states, doalls for their states, consecutive in one
        region) as one persistent kernel from now on. Refused, before anything changes, when MegakernelLoops fuses
        nothing of them in the scheduled body, or the kernel holds a persistent run already."""
        kernels = self.kernels()
        if scope is None:
            reason = Refused(f"persistent-kernel takes scope, one of the kernels {sorted(kernels)}.", Refusal.ARGUMENT)
            return illegal(PERSISTENT_KERNEL, names, reason)
        if scope not in kernels:
            missing = self.unknown_scope(PERSISTENT_KERNEL, names, scope)
            assert missing is not None, "an unknown scope is not found"
            return missing
        held = sorted(block for kernel, block in self.persistent if kernel == scope)
        if held:
            reason = Refused(
                f"{scope} runs {held} as one persistent kernel already; roll it back and apply a longer list.",
                Refusal.ARGUMENT,
            )
            return illegal(PERSISTENT_KERNEL, names, reason)
        rows = self.named_rows(PERSISTENT_KERNEL, names, tree_rows(self.move_programs(scope)[0]))
        if isinstance(rows, MoveResult):
            return rows
        blocks = run_blocks(rows)
        if isinstance(blocks, Refused):
            return illegal(PERSISTENT_KERNEL, names, blocks)
        own_block = self.own_block_refusal(scope, blocks)
        if own_block is not None:
            return illegal(PERSISTENT_KERNEL, names, own_block)
        ext = kernels[scope]
        blocked = megakernel_refusal(ext, kernel_device(ext), blocks)
        if blocked is not None:
            return illegal(PERSISTENT_KERNEL, names, blocked)

        def change() -> None:
            self.persistent = self.persistent | {(scope, block) for block in blocks}

        done = f"{', '.join(blocks)} of {scope} run as one persistent kernel"
        return self.program_change(PERSISTENT_KERNEL, done, change)

    def list_scope_moves(self, kind: str | None = None, scope: str | None = None) -> list[Move]:
        """The moves of the scopes phase legal now, of ``kind`` or every kind: where kernels run (``run-on-*``, every
        kernel and every run of consecutive kernels), and with ``scope`` the schedules and persistent runs inside it.
        None when ``scope`` names no kernel."""
        if scope is not None and scope not in self.kernels():
            return []
        inside = (
            [m for m in self.list_moves(kind, scope) if m.kind in {*SCOPE_KINDS, PERSISTENT_KERNEL}] if scope else []
        )
        devices = self.devices()
        targets = (
            RUN_ON_CPU,
            RUN_ON_CPU_PERSISTENT,
            *((RUN_ON_GPU, RUN_ON_GPU_PERSISTENT) if self.targets.gpu else ()),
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
        """Whether the run-on ``kind`` is offered for the kernels ``group``: only a ``-persistent`` kind merges
        several, and on one kernel it needs a run of blocks to make persistent."""
        if kind not in (RUN_ON_CPU_PERSISTENT, RUN_ON_GPU_PERSISTENT):
            return len(group) == 1
        return len(group) > 1 or any(self.runs_of(name) for name in group)

    def runs_of(self, name: str) -> list[tuple[str, ...]]:
        """What kernel ``name`` could run as one persistent kernel: none once it does."""
        if any(k == name for k, _ in self.persistent):
            return []
        return persistent_runs(self.move_programs(name)[0])

    def consecutive_kernels(self) -> list[tuple[str, ...]]:
        """Every longest run of two or more kernels in consecutive blocks of one region, each block holding one kernel
        and no other work: what a ``-persistent`` run-on move merges."""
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
        """Place the kernels ``names`` on the device ``kind`` names, every other kernel keeping its device. A
        ``-persistent`` kind first merges them into one kernel (when several) and runs its longest run of blocks with
        doalls as one persistent kernel. One change for ``rollback``. Refused, with nothing changed, when a name is no
        kernel, the GPU is no target, or the kernels cannot run as one."""
        device = "gpu" if kind in (RUN_ON_GPU, RUN_ON_GPU_PERSISTENT) else "cpu"
        kernels = self.kernels()
        unknown = sorted(set(names) - kernels.keys())
        if unknown:
            return illegal(kind, names, unknown_kernel(unknown, kernels), MoveStatus.NOT_FOUND)
        if device == "gpu" and not self.targets.gpu:
            reason = Refused(f"{kind}: this run has no GPU target.", Refusal.ARGUMENT)
            return illegal(kind, names, reason)
        with self.atomic():
            assert self.checkpoint is not None, "run_on runs under atomic"
            kept_applied, kept_history = len(self.applied), len(self.history)
            outcome = self.placed_on(kind, device, names)
            if isinstance(outcome, Refused):
                self.restore(self.checkpoint)
                del self.history[kept_history:]
                return illegal(kind, names, outcome)
            del self.applied[kept_applied:]
            del self.history[kept_history:]
            return self.recorded(MoveResult(status=MoveStatus.APPLIED, kind=kind, labels=names, reason=outcome))

    def placed_on(self, kind: str, device: str, names: tuple[str, ...]) -> str | Refused:
        """:meth:`run_on`'s change, without its bookkeeping: what it did, or why it refuses."""
        placed = self.devices() if self.unplaced is not None else {}
        if kind in (RUN_ON_CPU_PERSISTENT, RUN_ON_GPU_PERSISTENT):
            merged = self.merged_persistent(device, names)
            if isinstance(merged, Refused):
                return merged
            names = (merged,)
        kernels = self.kernels()
        devices = {k: d for k, d in placed.items() if k in kernels} | dict.fromkeys(names, device)
        result = self.place(devices)
        if result.status is not MoveStatus.APPLIED:
            return Refused(str(result.reason), Refusal.ARGUMENT)
        persistent = sorted(block for k, block in self.persistent if k in names)
        return f"{', '.join(names)} on the {device.upper()}" + (
            f", {', '.join(persistent)} persistent" if persistent else ""
        )

    def merged_persistent(self, device: str, names: tuple[str, ...]) -> str | Refused:
        """The kernels ``names`` merged into one (when several) whose longest run of blocks with doalls runs as one
        persistent kernel on ``device``: its name, or why not."""
        if self.unplaced is not None:
            self.sdfg, self.unplaced = copy.deepcopy(self.unplaced), None
        merged = self.merge_kernels(names) if len(names) > 1 else next(iter(names))
        if isinstance(merged, Refused):
            return merged
        if any(k == merged for k, _ in self.persistent):
            return Refused(f"{merged} runs as a persistent kernel already.", Refusal.ARGUMENT)
        runs = persistent_runs(self.move_programs(merged)[0])
        if not runs:
            return Refused(f"{merged} holds no for loop or run of blocks with doalls to run as one.", Refusal.ARGUMENT)
        run = max(runs, key=len)
        blocked = self.own_block_refusal(merged, run) or megakernel_refusal(self.kernel(merged), device, run)
        if blocked is not None:
            return blocked
        self.persistent = self.persistent | {(merged, block) for block in run}
        return merged

    def merge_kernels(self, names: tuple[str, ...]) -> str | Refused:
        """The kernels ``names`` inlined and scoped again as one kernel, its name, or why not: they sit in different
        regions, a block between them holds a doall or another kernel, or their states hold work besides them."""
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
        """Build kernel ``scope`` in ``fp_mode`` only, from now on. Refused for an unknown kernel or a mode the target
        has no build of."""
        kernels = sorted(self.kernels())
        offered = fp_modes(self.targets.gpu)
        if scope is None:
            reason = Refused(f"set-fp-mode takes scope, one of the kernels {kernels}.", Refusal.ARGUMENT)
            return illegal(SET_FP_MODE, (), reason)
        if scope not in kernels:
            missing = self.unknown_scope(SET_FP_MODE, (), scope)
            assert missing is not None, "an unknown scope is not found"
            return missing
        if fp_mode is None or fp_mode not in offered:
            reason = Refused(
                f"set-fp-mode takes one of {list(offered)} on this target; not {fp_mode!r}.", Refusal.ARGUMENT
            )
            return illegal(SET_FP_MODE, (), reason)

        def change() -> None:
            self.kernel_modes = frozenset((k, m) for k, m in self.kernel_modes if k != scope) | {(scope, fp_mode)}

        return self.program_change(SET_FP_MODE, f"{scope} builds in {fp_mode}", change, PRECISION_WARNING)

    def change_precision(self, container: str | None, dtype: str | None) -> MoveResult:
        """Store the array ``container`` as ``dtype``: an internal one in place, an argument by a ``cast`` request
        (:meth:`request`). Refused with the reason :func:`~tactics.stages.precision.precision_refusal` gives."""
        refused = precision_refusal(self.sdfg, container, dtype, self.targets.gpu)
        if refused is not None:
            return illegal(CHANGE_PRECISION, (), refused)
        assert container is not None and dtype is not None, "precision_refusal requires both"
        stored = f"{container} stored as {dtype}"
        if not self.sdfg.arrays[container].transient:
            cast_to = Cast(array=container, to=DTYPES[dtype])
            done = self.request(
                CHANGE_PRECISION,
                stored,
                lambda unlaid: argument_operation(cast_to, unlaid, self.distributed),
                PRECISION_WARNING,
            )
        else:

            def rewrite() -> None:
                set_precision(self.sdfg, container, dtype)

            done = self.program_rewrite(CHANGE_PRECISION, stored, rewrite, PRECISION_WARNING)
        mixed = mixed_products(self.sdfg) if done.status is MoveStatus.APPLIED else []
        if not mixed:
            return done
        build = f"arrays of two types now meet in {', '.join(mixed)}, which does not build before {INLINE_LIBRARY}"
        return done.model_copy(update={"warning": f"{done.warning}; {build}"})

    def castable(self, name: str, dtype: str) -> bool:
        """Whether a cast of argument ``name`` to ``dtype`` is taken now, for ``list_moves``."""
        cast_to = Cast(array=name, to=DTYPES[dtype])
        return self.relayout_refusal() is None and self.undeliverable((*self.layout, cast_to)) is None

    def compress_indices(self, kind: str, containers: Sequence[str], dtype: str | None) -> MoveResult:
        """Narrow the integer index arrays ``containers`` to ``dtype``: ``compress-indices`` keeps the original body
        for a first-call range check that finds a value not fitting, ``compress-indices-assumed`` has no check."""
        refused = compression_refusal(self.sdfg, containers, dtype)
        if refused is not None:
            return illegal(kind, (), refused)
        assert dtype is not None, "compression_refusal requires dtype"
        target_dtype, _, _ = NARROW_DTYPES[dtype]
        narrow = compress_index_arrays if kind == COMPRESS_INDICES else narrow_index_arrays

        def rewrite() -> None:
            narrow(self.sdfg, containers, target_dtype)

        how = "first-call range check" if kind == COMPRESS_INDICES else "no check"
        return self.program_rewrite(kind, f"{', '.join(containers)} as {dtype} ({how})", rewrite)

    def privatize_transient(self, container: str | None) -> MoveResult:
        """Move the program's temporary ``container`` into the one doall body that uses it."""
        refused = privatization_refusal(self.sdfg, container)
        if refused is not None:
            return illegal(PRIVATIZE_TRANSIENT, (), refused)
        assert container is not None, "privatization_refusal requires one"

        def rewrite() -> None:
            privatize_transient(self.sdfg, container)

        return self.program_rewrite(PRIVATIZE_TRANSIENT, f"{container} moved into the doall that uses it", rewrite)

    def set_lifetime(self, container: str | None, lifetime: str | None) -> MoveResult:
        """Allocate the temporary ``container`` per ``lifetime``. Refused with :func:`lifetime_refusal`'s reason."""
        refused = lifetime_refusal(self.sdfg, container, lifetime)
        if refused is not None:
            return illegal(SET_LIFETIME, (), refused)
        assert container is not None and lifetime is not None, "lifetime_refusal requires both"

        def rewrite() -> None:
            change_lifetime(self.sdfg, container, lifetime)

        return self.program_rewrite(SET_LIFETIME, f"{container} has lifetime {lifetime}", rewrite)

    def complex_to_real(self) -> MoveResult:
        """Store every complex array as a real and an imaginary array, the program computing in real arithmetic and
        every complex product as real ones (:func:`~tactics.stages.layout.planar`). Before any other change than a
        relayout, a complex argument the judge takes an ``unzip`` of is passed as its two parts."""
        if not complex_arrays(self.sdfg):
            return illegal(COMPLEX_TO_REAL, (), Refused("the program holds no complex array.", Refusal.ARGUMENT))
        unlaid = self.unlaid if self.unlaid is not None else self.sdfg
        passed: list[Unzip] = []
        if self.bench is not None and self.relayout_refusal() is None:
            for op in complex_arguments(unlaid, self.layout):
                if self.undeliverable((*self.layout, *passed, op)) is None:
                    passed.append(op)
        try:
            split = planar(self.sdfg, passed)
        except ValueError as err:  # relayout's refusal, naming what has no split form
            return illegal(COMPLEX_TO_REAL, (), Refused(str(err), Refusal.ARGUMENT))

        def rewrite() -> None:
            if passed:
                self.unlaid, self.layout = unlaid, (*self.layout, *passed)
            self.sdfg = split

        parts = f"; the call passes {[op.array for op in passed]} as two arrays each" if passed else ""
        return self.program_rewrite(COMPLEX_TO_REAL, f"complex data stored as real parts{parts}", rewrite)

    def relayout_refusal(self) -> str | None:
        """Why no argument can be laid out or cast now, or None: the requests come first, before every other
        change."""
        # each request added one layout operation and one applied move, ahead of every other move: laying the
        # arguments out again from the program before the first one would drop the rest. complex-to-real adds one move
        # and as many operations as arguments it splits, so nothing follows it
        split = [move.kind for move in self.applied if move.kind == COMPLEX_TO_REAL]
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

    def relayout_local(self, operation: Mapping[str, object]) -> MoveResult:
        """Lay out arrays the program makes itself by ``operation``, in place: no caller sees them, so nothing is
        converted, the bench gets no request, and the move may come after any other."""
        try:
            op = local_operation(operation, self.sdfg)
            laid = locally_laid_out(self.sdfg, op)
        except ValueError as err:  # relayout's refusal, naming what it cannot lay out
            return illegal(RELAYOUT, (), Refused(str(err), Refusal.ARGUMENT))

        def rewrite() -> None:
            self.sdfg = laid

        return self.program_rewrite(RELAYOUT, f"relayout {op.action.value} (internal)", rewrite)

    def relayout(self, operation: Mapping[str, object]) -> MoveResult:
        """Lay one argument out by ``operation`` (one relayout operation, as the bench's ``requests`` take it) as a
        request (:meth:`request`). An operation on arrays the program makes itself lays them out in place instead, at
        any point (:meth:`relayout_local`)."""
        if names_locals(operation, self.sdfg):
            return self.relayout_local(operation)
        try:
            action = parse_operation(dict(operation), "operation").action
        except ValueError as err:
            return illegal(RELAYOUT, (), Refused(str(err), Refusal.ARGUMENT))
        return self.request(
            RELAYOUT, f"relayout {action.value}", lambda unlaid: layout_operation(operation, unlaid, self.distributed)
        )

    def request(
        self,
        kind: str,
        reason: str,
        operation: Callable[[dace.SDFG], Operation],
        warning: str | None = None,
    ) -> MoveResult:
        """Take the argument request ``operation`` builds on the program before its first one: that program is laid
        out again with every request so far and this one, so each names the digits the ones before it left, as the
        harness reads the list."""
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
        """Apply one fusion, fission or interchange to the tree rows ``labels`` name. Their labels retire, and the rows
        the move makes are named afresh. Inside a kernel (``scope``), a structured move rewrites its body before
        placement, which is placed again. A device move (``stage-loads-shared``) rewrites the body as placed, and a
        later placement drops it.

        :param kind: A key of :data:`~tactics.stages.moves.MOVE_SHAPES`.
        :param labels: Tree labels in the order the kind takes them: first then second for a fusion, outer then inner
            for an interchange, the map then the body block to cut after for ``subgraph-fission``.
        :param tile_sizes: For ``tile-doall``, one positive size per dimension of the kernel. For ``tile-for``, one. For
            ``skew-wavefront``, two extents.
        :param implementation: For ``set-library-implementation``, one :meth:`list_moves` offers for the row.
        :param max_iterations: For ``unroll-for`` and ``unroll-doall``, the largest trip count to unroll.
        :param config_values: For ``propagate-config``, the run-time values of scalar arguments and free symbols, a list
            per name. The program becomes a dispatch between the program specialized for each combination of them and
            the program as it was.
        :param symbol: For ``specialize-symbol``, the scalar argument or free symbol to fix.
        :param value: For ``specialize-symbol``, the one value ``symbol`` has on every call.
        :param scope: The kernel whose body holds the rows, as :meth:`list_kernels` names it. ``None``: the program.
        :param operation: For ``relayout``, one relayout operation on an argument (:meth:`relayout`).
        :param lanes: For ``vectorize-doall``, the lanes per vectorized dimension, innermost last.
        :param block: For ``stage-loads-shared`` and ``set-schedule-gpu`` on a kernel doall, the thread block, one size
            per dimension (at most three).
        :param isa: For ``vectorize-doall``, the ISA the tiles are for.
        :param force: For ``for-to-doall``, apply past a refused dependence check: the caller vouches for the arrays.
        :param schedule: For ``set-schedule-cpu``, the OpenMP schedule. ``chunk`` and ``threads`` go with it.
        :param container: For ``sink-invariant-code``, the temporary whose statements sink into the row. For
            ``lift-transient``, ``privatize-transient`` and ``set-lifetime``, the temporary.
        :param containers: For ``compress-indices`` and ``compress-indices-assumed``, the read-only integer arrays to
            narrow to ``dtype``. For ``exit-on-convergence``, the arrays watched, none for all the loop carries.
        :param tolerance: For ``exit-on-convergence``, the largest change of an element that counts as none.
        :param every: For ``exit-on-convergence``, compare in each every-th iteration.
        :param lifetime: For ``set-lifetime``: ``scope``, ``program`` or ``persistent``.
        :param depth: For ``set-pipeline-depth``, the stages of the loop's pipeline (2 or more).
        :param at: For ``split-doall``, the parameter to cut and the expression it is cut at, e.g. ``{"i": "2"}``.
        :param condition: For ``early-exit``, the test after each iteration that leaves the loop.
        :param because: For an assumed kind, the fact about the inputs the move rests on. :func:`stated_assumption`
            refuses the move without one and repeats it in the answer. A kind checked or assumed by its arguments
            needs one only when it is not proven.
        :returns: The outcome. Nothing but ``applied`` touches the program, and a move that raises leaves it as it was.
        :raises ValueError: ``kind`` is unknown or ``labels`` has the wrong count.
        """
        names = tuple(labels)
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
        if kind == ROLLBACK:
            return self.undo()
        if kind in RUN_ON_KINDS:
            return self.run_on(kind, names)
        sizes = chosen_sizes(kind, tile_sizes, lanes, block)
        if isinstance(sizes, Refused):
            return illegal(kind, names, sizes)
        tile_sizes = sizes
        undone = self.inverse_of_last(kind, names, scope, force)
        if undone is not None:
            return undone
        program = self.apply_program_kind(
            kind, names, scope, container, containers, dtype, operation, fp_mode, lifetime
        )
        if program is not None:
            return program
        refusal = self.where_refusal(kind, scope)
        if refusal is not None:
            return illegal(kind, names, refusal)
        if kind == SET_SCHEDULE_GPU:
            assert scope is not None, "scope_refusal requires one"
            return self.set_gpu_schedule(names, scope, tile_sizes, schedule, chunk)
        return self.commit_structured(
            Move(
                kind=kind,
                labels=names,
                tile_sizes=tuple(tile_sizes),
                implementation=implementation,
                max_iterations=max_iterations,
                config_values={name: list(values) for name, values in (config_values or {}).items()},
                symbol=symbol,
                value=value,
                scope=scope,
                isa=isa,
                force=force,
                schedule=schedule,
                chunk=chunk,
                threads=threads,
                container=container,
                depth=depth,
                at=dict(at or {}),
                condition=condition,
                containers=list(containers),
                tolerance=tolerance,
                every=every,
                because=because,
            )
        )

    def unknown_scope(self, kind: str, names: tuple[str, ...], scope: str | None) -> MoveResult | None:
        """``not-found`` when ``scope`` names no kernel of the program, else ``None``: a scoped move names its
        kernel."""
        if scope is not None and scope not in self.kernels():
            return illegal(kind, names, unknown_kernel((scope,), self.kernels()), MoveStatus.NOT_FOUND)
        return None

    def apply_program_kind(
        self,
        kind: str,
        names: tuple[str, ...],
        scope: str | None,
        container: str | None,
        containers: Sequence[str],
        dtype: str | None,
        operation: Mapping[str, object] | None,
        fp_mode: str | None,
        lifetime: str | None,
    ) -> MoveResult | None:
        """The program-wide ``kind`` on ``names``, or ``None`` when ``kind`` is none of them: a persistent run, a
        kernel's floating-point mode, an array's precision, index-set compression, or a relayout, each rewriting the
        whole program."""
        if kind == PERSISTENT_KERNEL:
            return self.make_persistent(names, scope)
        if kind == SET_FP_MODE:
            return self.set_fp_mode(scope, fp_mode)
        if kind == CHANGE_PRECISION:
            return self.change_precision(container, dtype)
        if kind in (COMPRESS_INDICES, COMPRESS_INDICES_ASSUMED):
            return self.compress_indices(kind, containers, dtype)
        if kind == RELAYOUT:
            return self.relayout(operation or {})
        if kind == COMPLEX_TO_REAL:
            return self.complex_to_real()
        if kind == PRIVATIZE_TRANSIENT:
            return self.privatize_transient(container)
        if kind == SET_LIFETIME:
            return self.set_lifetime(container, lifetime)
        return None

    def commit_structured(self, move: Move) -> MoveResult:
        """The rows ``move`` names rewritten by its kind inside its scope (the program when ``None``), brought back
        to canonical form, named afresh and recorded. A device move is kept per kernel for the next placement."""
        kind, names, scope = move.kind, move.labels, move.scope
        structured, device = self.move_programs(scope)
        target = device if kind in DEVICE_KINDS else structured
        rows = self.named_rows(kind, names, None if scope is None else tree_rows(target))
        if isinstance(rows, MoveResult):
            return rows
        config = (move.config_values or None, target, self.work_dir / "config")
        plan = plan_move(
            kind,
            rows,
            move.tile_sizes,
            move.implementation,
            move.max_iterations,
            *config,
            isa=move.isa,
            target=self.targets.canon_target,
            force=move.force,
            schedule=move.schedule,
            chunk=move.chunk,
            threads=move.threads,
            container=move.container,
            depth=move.depth,
            at=move.at or None,
            symbol=move.symbol,
            value=move.value,
            condition=move.condition,
            containers=move.containers,
            tolerance=move.tolerance,
            every=move.every,
            in_persistent=kind == SET_SCHEDULE_CPU and self.in_persistent_run(scope, rows[0][1], target),
        )
        if kind == SET_IMPLEMENTATION and isinstance(plan, Rewrite):
            node, state = cast(nodes.LibraryNode, rows[0][0]), rows[0][1]
            offered = implementations(node, self.targets.gpu, state is not None and in_doall(node, state))
            if move.implementation not in offered:
                plan = Refused(
                    f"{names[0]} takes one of {list(offered)} on this target; not {move.implementation!r}.",
                    Refusal.ARGUMENT,
                )
        if kind == EARLY_EXIT and scope is not None and isinstance(plan, Rewrite):
            plan = self.persistent_exit_refusal(scope, cast(LoopRegion, rows[0][0])) or plan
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
            self.device_moves = {**self.device_moves, scope: (*self.device_moves.get(scope, ()), made)}
        return done

    def persistent_exit_refusal(self, scope: str, loop: LoopRegion) -> Refused | None:
        """Why ``loop`` of kernel ``scope`` takes no early exit: it runs inside the kernel's persistent run or is
        pipelined, and neither takes a break."""
        held = {block for kernel, block in self.persistent if kernel == scope}
        held |= {
            label
            for move in self.device_moves.get(scope, ())
            if move.kind == SET_PIPELINE_DEPTH
            for label in move.labels
        }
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
        """:meth:`apply_move`'s change: commit ``plan`` on ``target`` (the program, or kernel ``scope``'s body), bring
        it back to canonical form, name its rows and record it."""
        labels_now = self.labels_in(scope, target)
        before = skeleton(self.sdfg)
        # a program that communicates keeps its own copy: an invariant the change breaks undoes it here, inside a
        # batch too (comm-nodes, section 4)
        checkpoint, kept = (self.saved(), len(self.history)) if before is not None else (None, 0)
        with self.atomic():
            made = plan.commit()
            if kind == INLINE_LIBRARY:
                # the expansion's maps join the program in canonical form, as rows the other moves take
                settle(cast(list[nodes.NestedSDFG], made), self.targets)
            if kind in (PROPAGATE_CONFIG, SPECIALIZE_SYMBOL):
                # a new program whose branches call nests; the inlining below makes their blocks rows
                target = cast(dace.SDFG, made)
                self.sdfg = target
            if kind not in DEVICE_KINDS:
                # a move may leave a nest at the top of a state (MapFission does), which only canonical form keeps
                # correct
                inline_top_level_nsdfgs(target)
                # the cleanup keeps the map-body form the move was listed and planned on
                move_cleanup(target, normalize_bodies=not self.finished)
                # a copy the move made, or one the cleanup left, is a lib_copy row
                explicit_copies(target)
                # an interchange that builds a nest leaves its outer memlets whole (#24); fusions and the schedule
                # inference read them
                narrow_nested_memlets(target)
            # setting an implementation changes a property of the row, not the row: its label stays
            consumed = () if kind == SET_IMPLEMENTATION else names
            if scope is None:
                self.unplaced = None
            else:
                self.namer.retire(consumed)
                normalize_labels(target, self.namer)
                consumed = ()
                if self.unplaced is not None and kind not in DEVICE_KINDS:
                    self.keep_valid_gpu_choices(scope)
                    self.lower_again()
            self.bump(consumed)
            # a move DaCe's own check let through may still build what its validation refuses: refused here, undone
            target.validate()
            broken = None if checkpoint is None else self.comm_refusal(before)
            if broken is not None:
                assert checkpoint is not None, "only a program that communicates is checked"
                self.restore(checkpoint)
                del self.history[kept:]
                return illegal(kind, names, Refused(f"{kind} would {broken}.", Refusal.EFFECTS))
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

    def comm_refusal(self, before: Skeleton | None) -> str | None:
        """Which invariant of a program that communicates the change just made breaks, as what it would do
        (``docs/design/comm-nodes.rst``, section 4): I1 the skeleton changes, I3 a row leaves its own state, I2 a block
        between a start and its wait touches what is in flight, I4 a kernel holds a row. ``None``: all four hold."""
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

    def call_refusal(self, kind: str, names: tuple[str, ...]) -> str | None:
        """Why a call of the built-in ``kind`` changes nothing: it is switched off. ``None`` when it may go on.

        :raises ValueError: ``kind`` is unknown or ``names`` has the wrong count."""
        shape = MOVE_SHAPES[check_kind(kind)]
        if kind in VARIADIC and not names:
            raise ValueError(f"{kind} takes one label or more; got none")
        if kind not in VARIADIC and len(names) != len(shape):
            raise ValueError(f"{kind} takes {len(shape)} label(s); got {len(names)}")
        off = switched_off(kind, self.disabled_moves)
        if off is None:
            return None
        what = (
            f"{kind} is switched off" if off == kind else f"{kind} belongs to the category {off}, which is switched off"
        )
        return Refused(f"{what} for this run.", Refusal.CATEGORY_OFF)

    def where_refusal(self, kind: str, scope: str | None) -> str | None:
        """Why ``kind`` does not apply where the call names (kernel ``scope``'s body, or the program): a move of the
        whole program inside a kernel, a schedule on the wrong device, or one that clashes with staging."""
        if scope is not None and MOVES[kind].reach is Reach.PROGRAM:
            return Refused(f"{kind} acts on the whole program, not a kernel's body: name no scope.", Refusal.ARGUMENT)
        refusal = self.scope_refusal(kind, scope)
        if refusal is not None or scope is None or (kind != SET_SCHEDULE_GPU and kind not in DEVICE_KINDS):
            return refusal
        return self.staging_refusal(kind, scope)

    def tune_move(
        self,
        kind: str,
        labels: Sequence[str],
        values: Sequence[Sequence[int]],
        inputs: dict[str, np.ndarray],
        reference: Reference | None,
        codegen: Codegen = Codegen.FIRST,
        scope: str | None = None,
    ) -> TuneResult:
        """Measure the program with the move ``kind`` on ``labels`` (in kernel ``scope``, as :meth:`apply_move`) at
        each of ``values`` (the sizes argument the kind takes: tile sizes, lanes, or a block), and as it
        stands: each value is applied, measured at the full size (as ``get_performance`` with measure full), and taken
        back. A value the move refuses, or whose program fails validation, is reported and the others still run. The
        fastest correct value that beats the program as it stands by more than :data:`GUARD_MARGIN` is then applied
        again and marked ``kept``. With none, the program ends as it was. Either way the labels are those a session
        that applies only the kept value hands out, and the rollback history is the agent's own.

        :raises RuntimeError: The kept value, which applied and was taken back, does not apply again."""
        names = tuple(labels)
        if kind not in TUNABLE or not 1 <= len(values) <= MAX_TUNED_VALUES:
            reason = f"tune_move takes one of {sorted(TUNABLE)} and 1 to {MAX_TUNED_VALUES} values of its sizes"
            return TuneResult(
                kind=kind, labels=names, values=[TunedValue(status=TunedValueStatus.ILLEGAL, reason=reason)]
            )
        now = self.performance(inputs, reference, codegen=codegen).structured
        tried = [TunedValue(status=TunedValueStatus.NOW, time_us=now.time_us, correct=now.correct, reason=now.error)]
        own_limit = size_limit(tried[0])
        # a trial is no change of the agent's: it neither takes a rollback away nor moves a label counter on
        history = list(self.history)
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
                before = self.saved()
                try:
                    result = self.apply_move(kind, names, scope=scope, **size_arguments(kind, sizes))
                except dace.sdfg.InvalidSDFGError as err:
                    self.restore(before)
                    self.history[:] = history
                    reason = f"the program fails validation: {err}"
                    tried.append(TunedValue(sizes=tuple(sizes), status=TunedValueStatus.ILLEGAL, reason=reason))
                    continue
                if result.status is not MoveStatus.APPLIED:
                    tried.append(
                        TunedValue(
                            sizes=tuple(sizes),
                            status=TunedValueStatus(result.status.name.lower()),
                            reason=result.reason,
                        )
                    )
                    continue
                limit = left if own_limit is None else min(own_limit, left)
                try:
                    with run_limit(limit):
                        report = self.performance(inputs, reference, codegen=codegen).structured
                finally:
                    self.restore(before)
                    self.history[:] = history
                    self.forget_stopped_verdicts(limit)
                tried.append(self.tuned_value(sizes, report, limit, tried[0], budget_bound=limit == left))
        best = fastest_beating(tried)
        if best is not None:
            result = self.apply_move(kind, names, scope=scope, **size_arguments(kind, tried[best].sizes))
            if result.status is not MoveStatus.APPLIED:
                raise RuntimeError(
                    f"tune_move: {kind} at {list(tried[best].sizes)} applied and was taken back, but does not apply "
                    f"again: {result.reason}"
                )
            tried[best] = tried[best].model_copy(update={"status": TunedValueStatus.KEPT})
        return TuneResult(kind=kind, labels=names, values=tried)

    def tuned_value(
        self, sizes: Sequence[int], report: ProgramReport, limit: float, now: TunedValue, *, budget_bound: bool
    ) -> TunedValue:
        """What one tuned size measured. A run its :func:`run_limit` cut is ``stopped`` and never ``failed``."""
        stopped = timeout_reached(report.error, limit)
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

    def forget_stopped_verdicts(self, limit: float) -> None:
        """Drop the kernel verdicts the :func:`run_limit` of ``limit`` seconds cut short: the builds are shared with
        every trial, and a later measurement under the full limit must check those kernels again and never read the
        timeout. Checkpoints hold their own copies of the builds, so their stale timeouts go too: a later ``undo`` must
        not resurrect a verdict this call dropped."""
        for build in [*self.builds.values(), *self.first_builds.values()]:
            if build.verdict is not None and timeout_reached(build.verdict.error, limit):
                build.verdict = None
        for checkpoint in self.history:
            for build in checkpoint.builds.values():
                if build.verdict is not None and timeout_reached(build.verdict.error, limit):
                    build.verdict = None

    def labels_in(self, scope: str | None, target: dace.SDFG) -> frozenset[str]:
        """The row labels of the program, or of the kernel body ``target`` a scope move rewrites."""
        return frozenset(self.row_index()) if scope is None else frozenset(tree_rows(target))

    def inverse_of_last(self, kind: str, names: tuple[str, ...], scope: str | None, force: bool) -> MoveResult | None:
        """``kind`` on ``names`` answered by :meth:`undo`, when it exactly takes back the last change: the inverse
        (:data:`~tactics.stages.categories.INVERSE`) of the last applied move, in its scope, on rows that move made, and
        on all the rows the inverse takes (a part of a listed inverse's rows is not the inverse), else ``None``. A sized
        inverse (a tile after an untile) is never one: its size makes another program."""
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

    def metrics(self, label: str) -> str:
        """Symbolic work and depth of a top-level map, a top-level loop or a kernel, by DaCe's analyses."""
        row = self.row_index().get(label)
        if row is None:
            return f"no tree row is labeled {label}."
        obj = row[0]
        if isinstance(obj, ExternalCall):
            return f"{label}: {sdfg_metrics(node_boundary(obj).standalone_sdfg).suffix()}"
        if not isinstance(obj, (nodes.MapEntry, LoopRegion)):
            return f"{label} is a {type(obj).__name__}; metrics cover top-level maps, top-level loops and kernels."
        try:
            return f"{label}: {scope_metrics(self.sdfg, obj).suffix()}"
        except TypeError as err:  # scope_metrics' own refusal: not a top-level map or loop
            return str(err)
        except WORK_DEPTH_FAILURES as err:
            return f"{label}: no metrics, work-depth analysis failed: {type(err).__name__}: {err}"

    @undone_on_failure
    def default_moves(self) -> str:
        """Stage 2 default: the wavefronts canonicalization left to the moves, then canonicalization's fusion stage and
        the stages after it, each unless its move (``skew-wavefront``, ``doall-fusion``) is switched off."""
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

    def end_moves(self) -> None:
        """The copies the moves took as ``lib_copy`` rows become copy edges again: a scope makes no kernel of one."""
        if implicit_copies(self.sdfg):
            self.bump()

    def keep_unscoped(self) -> None:
        """Keep the program for :meth:`rewind` while it has no kernel."""
        if not external_calls(self.sdfg):
            self.unscoped = copy.deepcopy(self.sdfg), copy.deepcopy(self.namer), list(self.applied), self.finished

    def rewind(self) -> str:
        """Back to the program before its first kernel, row labels and :attr:`applied` included, so the moves work on
        it again. The scopes, the placement and every kernel's code are dropped. Without a kept program this changes
        nothing."""
        if self.unscoped is not None:
            # a copy: a failure puts the kept program back through :meth:`atomic`
            sdfg, kept, applied, self.finished = copy.deepcopy(self.unscoped)
            self.namer = self.namer_back(kept, tree_rows(sdfg).keys())
            self.sdfg, self.applied = sdfg, applied
            self.program_version += 1  # stale_check rebuilds the check bundle on the clock, not the change's name
            self.unscoped, self.unplaced, self.focus = None, None, None
            self.kernels_done, self.kernel_times = OrderedSet([]), {}
            # the kernels are gone; a kernel's name comes from its row's label, which is back
            self.gpu_choices, self.device_moves = {}, {}
            self.bump()
        return self.describe()

    @undone_on_failure
    def default_scopes(self) -> list[KernelScope]:
        """Stage 3 default (:func:`~tactics.stages.scopes.default_units`): parallel maps, loops and conditionals of
        the program by its rules, large maps split first. Returns the new kernels."""
        self.end_moves()
        lowered = lower_default_scopes(self.sdfg, self.targets)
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
    def persist_temporaries(self, min_bytes: int = PERSISTENT_MIN_BYTES) -> MoveResult:
        """Option, any time after the moves: allocate each large temporary of the program once, at init, instead of on
        every call (:func:`~tactics.build.sdfg.make_persistent`). It changes no loop. It saves the page faults of
        fresh memory on each call. Needs :attr:`sizes`, to know which temporaries are large.

        :param min_bytes: Smallest temporary, in bytes at :attr:`sizes`, that is kept.
        :returns: ``applied`` with the names as ``reason``, or why nothing changed.
        """
        if not self.sizes:
            reason = Refused(
                "the sizes are not set, so no temporary's size is known; set Session.sizes first.", Refusal.ARGUMENT
            )
            return illegal("persist-temporaries", (), reason)
        names = make_persistent(self.sdfg, self.sizes, min_bytes)
        if not names:
            reason = Refused(
                f"no temporary of the program is a heap array of {min_bytes} bytes or more at these sizes.",
                Refusal.WRONG_ROW_KIND,
            )
            return illegal("persist-temporaries", (), reason)
        if self.unplaced is not None:
            make_persistent(self.unplaced, self.sizes, min_bytes)
        self.bump()
        return self.recorded(
            MoveResult(status=MoveStatus.APPLIED, kind="persist-temporaries", labels=(), reason=", ".join(names))
        )

    @undone_on_failure
    def set_scope(self, labels: Sequence[str]) -> MoveResult:
        """Make one kernel of the regions ``labels`` name: several top-level maps of one state, or a straight run of
        blocks of one control-flow region, at any depth. The kernel written in stage 5 fuses what no move could.

        :param labels: Tree labels of the maps, or of the blocks, as :meth:`describe` printed them.
        :returns: ``applied`` with the new kernel's name as ``reason``, or why nothing changed.
        """
        names = tuple(labels)
        self.end_moves()
        rows = self.named_rows("define-scope", names)
        if isinstance(rows, MoveResult):
            return rows
        unscoped = self.unscoped
        self.keep_unscoped()
        lowered = lower_group_to_external_call(self.sdfg, rows)
        if isinstance(lowered, str):
            self.unscoped = unscoped  # a refused scope is not journaled: it keeps nothing
            reason = lowered if isinstance(lowered, Refused) else Refused(lowered, Refusal.WRONG_ROW_KIND)
            return illegal("define-scope", names, reason)
        self.unplaced = None
        self.bump(names)
        return self.recorded(
            MoveResult(status=MoveStatus.APPLIED, kind="define-scope", labels=names, reason=lowered[0].name)
        )

    @undone_on_failure
    def unset_scope(self, name: str) -> MoveResult:
        """Inline the kernel ``name`` back into the program: the inverse of :meth:`set_scope`. A placement is
        dropped first, as a new :meth:`place` would. Its kernel source and tuning are dropped with the kernel.

        :returns: ``applied`` with ``name`` as ``reason``, or why nothing changed.
        """
        calls = self.kernels()
        if name not in calls:
            missing = self.unknown_scope("unset-scope", (name,), name)
            assert missing is not None, "an unknown scope is not found"
            return missing
        if calls[name].standalone_sdfg is None:
            reason = Refused(f"{name} keeps no SDFG of its nest to inline.", Refusal.WRONG_ROW_KIND)
            return illegal("unset-scope", (name,), reason)
        if self.unplaced is not None:
            self.sdfg, self.unplaced = copy.deepcopy(self.unplaced), None
        ext = self.kernel(name)
        assert ext.standalone_sdfg is not None, "placement keeps every kernel's nest"
        # a container the kernel keeps to itself (no connector) is an argument of its standalone SDFG only; an argument
        # carries its connector's name (``_out_x``, as the expansion copies the SDFG) or the data's (``x``)
        connectors = {*ext.in_connectors, *ext.out_connectors}
        connected = connectors | {data_name(conn) for conn in connectors}
        for array, desc in ext.standalone_sdfg.arrays.items():
            if array not in connected:
                desc.transient = True
        ext.expand(find_state_of_node(self.sdfg, ext), "DaceReference")
        inline_top_level_nsdfgs(self.sdfg)
        # its tuning goes with the kernel: a later kernel may take its name
        self.gpu_choices = {kernel: held for kernel, held in self.gpu_choices.items() if kernel != name}
        self.device_moves = {kernel: held for kernel, held in self.device_moves.items() if kernel != name}
        self.bump()
        return self.recorded(MoveResult(status=MoveStatus.APPLIED, kind="unset-scope", labels=(name,), reason=name))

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
    def place(self, devices: dict[str, str] | None = None) -> PlaceResult:
        """Run each kernel on a device. Kernels ``devices`` leaves out keep the default: parallel kernels on the GPU
        when it is a target, the rest on the CPU. A GPU kernel is offloaded inside its call, copying its arguments at
        its own boundary. :meth:`insert_copies` moves those copies into the program. A later call starts again from
        the program before the first placement.

        :param devices: Kernel name -> ``cpu`` or ``gpu``.
        """
        if self.unplaced is None:
            self.end_moves()
        chosen = default_devices(self.sdfg, self.targets) | (devices or {})
        if skeleton(self.sdfg) is not None:
            on_gpu = sorted(name for name, device in (devices or {}).items() if device != "cpu")
            if on_gpu:
                reason = f"a program that communicates runs on the CPU in this version; place {on_gpu[0]} on the cpu."
                return PlaceResult(status=MoveStatus.ILLEGAL, reason=reason)
            chosen = dict.fromkeys(chosen, "cpu")
        refusal = check_devices(self.sdfg, self.targets, chosen)
        if refusal is not None:
            return PlaceResult(status=MoveStatus.ILLEGAL, reason=refusal)
        interfaces, builds = kernel_interfaces(self.sdfg), self.builds
        if self.unplaced is not None:
            self.sdfg = copy.deepcopy(self.unplaced)
            self.kernel_deps = None
        moves = self.transfers(chosen)
        self.unplaced = copy.deepcopy(self.sdfg)
        return self.placed(place(self.sdfg, chosen), moves, interfaces, builds)

    @undone_on_failure
    def insert_copies(self) -> PlaceResult:
        """DaCe's offloading of the placed program: the GPU kernels' operands move to device memory and the host/device
        copies sit at the kernels' boundaries in the program, so adjacent GPU kernels share them."""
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
        set_gpu_choices(self.sdfg, self.gpu_choices)
        self.restage()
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
        set_gpu_choices(self.sdfg, self.gpu_choices)
        self.restage()

    def restage(self) -> None:
        """Make each GPU kernel's device moves again on its placed body, which a placement lowers afresh. A move the
        body no longer takes (its kernel left the GPU, or a move inside it changed its rows) is dropped."""
        devices = self.devices()
        kept: dict[str, tuple[Move, ...]] = {}
        for scope, moves in self.device_moves.items():
            if devices.get(scope) != "gpu":
                continue
            device = self.move_programs(scope)[1]
            for move in moves:
                rows = self.named_rows(move.kind, move.labels, tree_rows(device))
                if isinstance(rows, MoveResult):
                    continue
                plan = plan_move(
                    move.kind, rows, move.block, isa=move.isa, target=self.targets.canon_target, depth=move.depth
                )
                if isinstance(plan, Rewrite):
                    plan.commit()
                    normalize_labels(device, self.namer)
                    kept[scope] = (*kept.get(scope, ()), move)
        self.device_moves = kept

    def devices(self) -> dict[str, str]:
        """Every kernel's device."""
        return {ext.name: kernel_device(ext) for ext in external_calls(self.sdfg)}

    def transfers(self, devices: dict[str, str]) -> tuple[Transfer, ...] | None:
        """The transfers the kernel DAG implies for ``devices``, or ``None`` when its analysis refuses the program."""
        try:
            return tuple(transfers(self.kernel_graph(), devices))
        except UnsupportedProgram:
            return None

    def finalize_scope(self) -> PlaceResult:
        """The end of the scopes phase's work: what no run-on move placed gets its default device, and the GPU kernels'
        host/device copies move into the program (:meth:`default_placement`). From here the program is the one the
        later phases build, so a measurement is worth taking. The answer says so."""
        done = self.default_placement()
        result = done if done is not None else PlaceResult(status=MoveStatus.APPLIED, devices=self.devices())
        if result.status is not MoveStatus.APPLIED:
            return result
        reason = "every kernel is placed and its copies are in the program: get_performance now measures what you built"
        return result.model_copy(update={"reason": reason})

    def default_placement(self) -> PlaceResult | None:
        """Stage 4 default: :meth:`place` unless placed, then :meth:`insert_copies` while a GPU kernel copies inside
        its call. ``None`` when both are done."""
        done = self.place() if self.unplaced is None else None
        if "gpu" in self.devices().values() and not has_device_memory(self.sdfg):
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
        return frozenset(loop for kernel, loop in self.persistent if kernel == name)

    def check_schedule(self, kind: str) -> None:
        """Every schedule edit still applies to its kernel's scheduled body, and the body still passes
        :func:`check_happens_before`.

        :raises ValueError: Naming the move ``kind`` and the schedule edit it breaks."""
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

    def mode_of(self, name: str) -> str | None:
        """The floating-point mode ``set-fp-mode`` fixed for kernel ``name``, or ``None``: its sweep picks one."""
        return next((mode for kernel, mode in self.kernel_modes if kernel == name), None)

    def mode_variants(self, variants: Sequence[Variant], name: str) -> list[Variant]:
        """``variants`` in kernel ``name``'s floating-point mode (``set-fp-mode``), all of them when it is unset."""
        mode = self.mode_of(name)
        return [v for v in variants if mode is None or v.fp_mode == mode]

    def first_variant(self, device: str, name: str) -> Variant:
        variants = self.mode_variants(device_variants(device), name)
        if not variants:
            raise LookupError(f"no {device} toolchain on this machine")
        return variants[0]

    def bind(self, name: str, build: KernelBuild) -> None:
        """Link ``build`` into the kernel's ``ExternalCall``."""
        src = build.source
        runtime = kernel_runtime_libraries(src, build.variant.compiler)
        ext = self.kernel(name)
        if kernel_device(ext) == "gpu" and not has_device_memory(self.sdfg):
            raise ValueError(f"{name} takes device memory, which the program passes once insert_copies ran.")
        use_kernel_library(ext, build.archive, src, runtime)
        self.builds[name] = build
        self.measured = None
        self.kernel_times.pop(name, None)  # timed with the library just replaced

    def optimize_kernel(self, name: str) -> KernelLibrary:
        """Stage 5 default: render the kernel's CPF unit, build it with the first configuration stage 6 sweeps for
        its device, or through the agent's pass pipeline when one is set, and link it into the kernel's
        ``ExternalCall``."""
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
        """``src`` built as stage 5 builds it: through the agent's pass pipeline when one is set (CPU), else with the
        first configuration stage 6 sweeps for its device, into ``folder``."""
        if self.pipeline is not None and src.device == "cpu":
            return self.pipeline_build(name, src)
        variant = self.first_variant(src.device, name)
        with self.stopper.armed():
            return variant, build_kernel_library(src, variant.compiler, list(variant.flags), folder)

    def pipeline_build(self, name: str, src: KernelSource) -> tuple[Variant, Path]:
        """The kernel's unit built through the session's pass pipeline, in a folder of its own.

        :raises PipelineError: A step of the pipeline failed, with its output."""
        assert self.pipeline is not None, "a pipeline is set"
        ir, pipeline = self.pipeline
        compiler = shutil.which(PIPELINE_COMPILER) or PIPELINE_COMPILER
        out = self.work_dir / name / f"{ir}{len(list((self.work_dir / name).glob(f'{ir}*')))}"
        out.mkdir(parents=True)
        unit = out / src.unit.name
        shutil.copy(src.unit, unit)
        archive = out / f"lib{name}.a"
        with self.stopper.armed():
            PIPELINES[ir]([unit], compiler, pipeline, archive, [*src.link, *cpu_runtime_libraries(compiler)])
        return Variant(compiler, PIPELINE_FP_MODE, ir, (pipeline,), f"{ir}-pipeline"), archive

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
            return "done"
        build = self.builds.get(name)
        return "edited" if build is not None and build.written else "untouched"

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
        """The kernel's units as the one text :meth:`set_kernel_source` takes: the host unit, then, for a GPU kernel
        rendered in two, the marker line and the device unit."""
        return f"\n{DEVICE_UNIT_MARKER}\n".join(self.kernel_files(name).values())

    def kernel_contract(self, name: str) -> str:
        """What a written source of the kernel must keep, as the read-only ``<kernel>.contract.md``: its entry, its
        arguments, the tolerance its oracle grades at, and what may change."""
        from hpcagent_bench.precision import tolerance_band

        from tactics.build.grading import output_precision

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
        """Replace units of the kernel in focus by ``files`` (file name -> whole unit, and a unit left out keeps its
        text) and link them when they match its oracle (:meth:`set_kernel_source`). The answer adds the kernel's time
        before, measured now when no call measured it yet, and the kernels not done besides it.

        :param checked: False for a rebuild's repeat: built and linked unchecked, nothing timed.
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
        if verdict.unchecked:
            return KernelOutcome(kernel=name, status=KernelStatus.UNCHECKED, reason=verdict.unchecked)
        if not verdict.ok:
            reason = verdict.error or f"max rel err {verdict.md_rel:.3g} at {verdict.fp_mode}"
            return KernelOutcome(kernel=name, status=KernelStatus.WRONG, reason=reason)
        self.kernel_times[name] = verdict.time_us
        return KernelOutcome(kernel=name, status=KernelStatus.OK, time_us=verdict.time_us)

    def done_kernel(self) -> KernelDone:
        """Mark the kernel in focus done and clear the focus. The answer names the next kernel no source was written
        for.

        :raises ValueError: No kernel is in focus."""
        name = self.focused_kernel()
        self.kernels_done.add(name)
        self.focus = None
        remaining = self.unfinished_kernels(name)
        untouched = [kernel for kernel in remaining if self.kernel_progress(kernel) == "untouched"]
        return KernelDone(kernel=name, next=untouched[0] if untouched else None, remaining=remaining)

    def set_kernel_source(
        self, name: str, source: str, language: str, reps: int = TIMED_REPS, checked: bool = True
    ) -> KernelOutcome:
        """Build a kernel source with the kernel's entry, validate it against the kernel's Python oracle, and link it
        when it matches.

        :param source: A translation unit defining ``extern "C" void <name>(...)`` with the parameters, in order, of
            the default unit (:meth:`kernel_source` before any change). A GPU kernel may be two units, host then
            device, split by the line ``DEVICE_UNIT_MARKER``, as :meth:`kernel_source` returns it.
        :param language: ``cpp`` (C++ with OpenMP) for a CPU kernel. For a GPU kernel ``cuda`` or ``hip``, the
            dialect of this machine's GPU backend.
        :param checked: False for a rebuild's repeat: the source matched its oracle when it was written, so it is
            built and linked unchecked.
        :returns: The outcome. ``ok`` and ``unchecked`` change the kernel's library. ``unchecked`` had no oracle to
            match (:func:`~tactics.stages.kernel.measure_kernel`), so the whole program checks the kernel.
        """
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
        if not verdict.ok and not verdict.unchecked:
            reason = verdict.error or f"max rel err {verdict.md_rel:.3g} at {verdict.fp_mode}"
            return KernelOutcome(kernel=name, status=KernelStatus.WRONG, reason=reason)
        build = KernelBuild(src, variant, archive, verdict, written=True)
        with self.atomic():
            self.bind(name, build)
            self.recorded(MoveResult(status=MoveStatus.APPLIED, kind="write-kernel", labels=(name,), reason=""))
        if verdict.unchecked:
            return KernelOutcome(kernel=name, status=KernelStatus.UNCHECKED, reason=verdict.unchecked)
        return KernelOutcome(kernel=name, status=KernelStatus.OK, time_us=verdict.time_us)

    def set_pipeline(self, ir: str, pipeline: str) -> MoveResult:
        """Build every kernel through the agent's own pass ``pipeline`` from now on (``ir``: ``llvm`` for ``opt
        -passes``, ``mlir`` for ``polygeist-opt --pass-pipeline``): the LLVM and MLIR agents' one setting, undone by
        ``rollback``. The pipeline's syntax is checked now. Each build is checked by the reference at ``performance``
        and never proven."""
        kind = f"{ir}-pipeline"
        compiler = shutil.which(PIPELINE_COMPILER)
        reason = (
            f"ir is one of {sorted(PIPELINES)}"
            if ir not in PIPELINES
            else f"no {PIPELINE_COMPILER} on this machine"
            if compiler is None
            else pipeline_syntax_error(ir, compiler, pipeline)
        )
        if reason:
            refused = Refused(reason, Refusal.ARGUMENT)
            return illegal(kind, (), refused)

        def change() -> None:
            self.pipeline = (ir, pipeline)

        return self.program_change(kind, f"every kernel builds through {pipeline}", change)

    # The MLIR and LLVM agent (docs/design/mlir-llvm-agent.rst): passes as moves, kept as the "moves" pipeline

    def pass_program(self) -> PassProgram:
        """The MLIR and LLVM moves applied so far and the agent's phase."""
        if self.pipeline is not None and self.pipeline[0] == PASS_MOVES:
            return parsed(self.pipeline[1])
        return PassProgram()

    def pass_units(self, folder: Path) -> dict[str, Path]:
        """A copy in ``folder`` of each CPU kernel's CPF unit, as the moves start from it: made on a trial when the
        program has no kernels yet."""
        session = self
        if not self.kernels():
            session = self.trial()
            session.default_scopes()
        try:
            return {
                name: copied_unit(session.default_kernel(name).unit, folder / name)
                for name, ext in session.kernels().items()
                if kernel_device(ext) == "cpu"
            }
        finally:
            if session is not self:
                shutil.rmtree(session.work_dir, ignore_errors=True)

    def pass_ir(self, program: PassProgram, folder: Path) -> dict[str, str]:
        """Each CPU kernel's IR after ``program``'s moves, MLIR in the MLIR phase, LLVM after: built in ``folder``.

        :raises PipelineError: A step failed, with its output."""
        compiler = shutil.which(PIPELINE_COMPILER) or PIPELINE_COMPILER
        out: dict[str, str] = {}
        for name, copy_of in self.pass_units(folder).items():
            if program.phase == "mlir":
                out[name] = mlir_after(copy_of, compiler, program.of("mlir")).read_text()
            else:
                out[name] = ir_text(llvm_after(copy_of, compiler, program))
        return out

    def list_pass_moves(self) -> str:
        """The moves of the agent's phase this machine's tools run, with their arguments and the pass each runs."""
        compiler = shutil.which(PIPELINE_COMPILER) or PIPELINE_COMPILER
        phase = self.pass_program().phase
        lines = [f"phase {phase}"]
        for kind, spec in KINDS[phase].items():
            if not registered(compiler, phase, spec.passes):
                continue
            takes = [name for name, _ in spec.options] + [name for name, _ in spec.knobs if name]
            arguments = f" ({', '.join(takes)})" if takes else ""
            lines.append(f"{kind}{arguments}: {spec.passes}{'; ' + spec.help if spec.help else ''}")
        return "\n".join(lines)

    def apply_pass_move(self, kind: str, arguments: Mapping[str, object] | None = None) -> MoveResult:
        """Append the move ``kind`` of the agent's phase: refused when it changes no kernel's IR or a tool fails on
        it, with the tool's output. ``rollback`` takes the last move or phase switch back."""
        if kind == ROLLBACK:
            return self.undo()
        program = self.pass_program()
        move = made_move(program.phase, kind, dict(arguments or {}))
        if isinstance(move, str):
            return illegal(kind, (), Refused(move, Refusal.ARGUMENT))
        after = PassProgram(program.phase, (*program.moves, move))
        with tempfile.TemporaryDirectory(dir=self.work_dir) as scratch:
            try:
                before_ir = self.pass_ir(program, Path(scratch) / "before")
                after_ir = self.pass_ir(after, Path(scratch) / "after")
            except PipelineError as err:
                return illegal(kind, (), Refused(f"failed: {err}", Refusal.ARGUMENT))
        if before_ir == after_ir:
            return illegal(kind, (), Refused(f"no change: {move.text()} left every kernel as it was", Refusal.ARGUMENT))

        def change() -> None:
            self.pipeline = (PASS_MOVES, spec_text(after))

        return self.program_change(f"{program.phase}-{kind}", f"{move.text()} {' '.join(move.knobs())}".strip(), change)

    def advance_pass_phase(self) -> MoveResult:
        """From the MLIR moves to the LLVM moves. The MLIR moves are closed after it."""
        program = self.pass_program()
        if program.phase == "llvm":
            return illegal("advance-pass-phase", (), Refused("the LLVM phase is the last one", Refusal.ARGUMENT))

        def change() -> None:
            self.pipeline = (PASS_MOVES, spec_text(PassProgram("llvm", program.moves)))

        return self.program_change("advance-pass-phase", "LLVM moves from now on", change)

    def view_ir(self, loops: Sequence[str] = ()) -> str:
        """One row per loop of every CPU kernel after the moves so far: ``for``/``sfor``/``par`` rows of the MLIR
        phase with their bounds, ``loop`` rows of the LLVM phase with their header block and vector width. ``loops``
        names rows whose IR is printed too (the whole function in the LLVM phase)."""
        program = self.pass_program()
        compiler = shutil.which(PIPELINE_COMPILER) or PIPELINE_COMPILER
        parts = []
        with tempfile.TemporaryDirectory(dir=self.work_dir) as scratch:
            for name, ir in self.pass_ir(program, Path(scratch)).items():
                if program.phase == "mlir":
                    rows = mlir_outline(ir)
                else:
                    path = Path(scratch) / name / "view.ll"
                    path.write_text(ir)
                    rows = llvm_outline(path, sibling(compiler, "opt") or "opt")
                parts.append(f"{name} ({program.phase}):\n{outline_text(rows)}")
                if any(label in loops for label, _, _ in rows):
                    parts.append(ir)
        return "\n\n".join(parts)

    def kernel_verdict(self, name: str, src: KernelSource, archive: Path, reps: int, fp_mode: str) -> KernelVerdict:
        """``archive`` against the kernel's oracle, unchecked when the oracle has no value for a symbol it takes."""
        computed = computed_symbols(src, self.kernel_sizes(name))
        if computed:
            return unchecked_verdict(fp_mode, computed_symbols_reason(computed))
        unspelled = self.prepare_kernel(name).unspelled
        if unspelled:
            return unchecked_verdict(fp_mode, f"{unspelled}; the whole program checks it")
        return measure_kernel(archive, src, self.kernel_probe(name, src), reps, fp_mode)

    def prepare_kernel(self, name: str) -> Prepared:
        """The kernel's NumPy oracle, from the boundary its source was rendered from. Binding a library sets the node's
        ``abi_order`` to the built entry's parameters, which drop a symbol the body never reads, so the node's boundary
        would no longer take what validation passes."""
        if name not in self.prepared:
            self.prepared[name] = prepare(self.default_kernel(name).boundary, name)
        return self.prepared[name]

    def keep_bench_inputs(self, inputs: Mapping[str, np.ndarray]) -> None:
        """Keep the bench's data ``inputs`` for kernel probes. A draw at the same shapes replaces the one before."""
        key = tuple(sorted((name, np.shape(value)) for name, value in inputs.items()))
        self.bench_inputs[key] = {name: np.asarray(value) for name, value in inputs.items()}

    def kernel_probe(self, name: str, src: KernelSource) -> Probe:
        """What builds of the kernel are measured on. Without :attr:`check_sizes` the oracle runs at the kernel's sizes
        however long it takes."""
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
        """Build and time the kernel's current source under every configuration of its device, link the fastest
        correct one, and summarize the sweep. ``config`` is the winner's compiler, FP mode, cost model, flags, time.

        :param compilers: Toolchain names to keep (``gcc``, ``clang``, ``nvcc``, ``nvcc-13.1``, ``hipcc``, ...). Every
            one discovered for the kernel's device when ``None``.
        """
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
        """Build and link a kernel that has no build: stage 5's first configuration, or under ``codegen="sweep"``
        the winner of stage 6's sweep (one swept before for the same source and sizes is relinked and never swept again.
        A sweep without a correct winner falls back to the first configuration, and so does a kernel taking a symbol
        only the running program computes, or one without a NumPy oracle: nothing checks its variants)."""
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
        """Stage 5's default build, or the one made before for the same kernel body and sizes: a move changes few
        kernels, and rendering is most of a kernel's cost, so the key needs no rendering."""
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
        """:meth:`default_build` of every kernel in ``names`` without a build, the compilers running at once.

        Under ``codegen="first"`` without a pass pipeline, each kernel is looked up in :attr:`first_builds` and
        rendered one after another (Python), then every kernel not built before is compiled in a thread pool of
        :func:`build_workers` (the compiler runs outside the interpreter), then each is linked in the order of
        ``names``. The result is the serial one's: the same units, variants and archives, bound in the same order. A
        failed build raises once the kernels before it are linked. Any other codegen builds one after another."""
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
        """Every job's :func:`build_kernel_library`, at most :func:`build_workers` at once, all finished on return. A
        stop leaves the running compilers to finish in the background and starts no other, as a sweep does."""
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
        """Every row of the program by label: what it is and the kinds of the moves offered on it. Listed
        again only when :attr:`program_version` or anything in :meth:`listing_state` changed: on a large program the
        listing is most of a ``get_performance`` call."""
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
        """What :meth:`list_moves` reads of the session besides :attr:`program_version`. Each is replaced when it
        changes, never changed in place (a move changes the program in place, but :meth:`bump` drops the rows), so
        the same objects mean the same moves."""
        return (
            self.sdfg,
            self.targets,
            self.distributed,
            self.row_index(),
            self.unplaced,
            self.unlaid,
            self.gpu_choices,
            self.device_moves,
            self.kernel_modes,
            self.persistent,
            self.applied,
            self.authored,
            self.disabled_moves,
        )

    def feedback(self, reps: int = TIMED_REPS) -> str:
        """A few lines of hints for the next round, most important first, from every kernel's current library:
        its validation and time, and the compiler's vectorizer or register remarks."""
        return feedback.report(self.kernel_evidence(reps))

    def kernel_evidence(self, reps: int = TIMED_REPS) -> list[Evidence]:
        """Every kernel's validation, time and compiler remarks, building the default library where none is bound.

        The remarks compiles run at once, all finished before the first kernel is timed. The GPU kernels are measured
        one after another in one spawned interpreter (:func:`~tactics.build.isolation.one_spawned_child`): every
        kernel's library has its own path, and none is rebuilt while they are measured."""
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
        """The compiler remarks of every kernel in ``names`` whose build has none, at most :func:`build_workers`
        compilers at once: each is a separate compile of the kernel's units, like the builds of stage 5."""
        todo = [self.builds[name] for name in names if self.builds[name].remarks is None]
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
        """The program as a bench library submission, built on a :meth:`trial`: score and submit call this, so the
        program stays in its phase. On the copy a program without scopes gets the default scopes, one never placed on
        a GPU target the default placement, and every kernel without a build its default build
        (:meth:`default_build`), then the program is rendered in the bench C ABI and built, each kernel linked from
        its own archive. A sweep's winner is kept in :attr:`swept`, so an unchanged program is not swept again.

        :param out_dir: Where the library is built. ``<work_dir>/final`` when ``None``.
        """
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
        """A copy of this session in its own work directory, at the same stage, for defaults that must not stick.

        :param sizes: The sizes the copy measures at, where no time taken at the session's holds; the session's own
            when ``None``."""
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
        copied.kernel_modes, copied.pipeline, copied.persistent = self.kernel_modes, self.pipeline, self.persistent
        copied.schedule = self.schedule
        # the copied kernels link this session's libraries, so the trial measures them instead of rebuilding defaults
        copied.sources, copied.builds = dict(self.sources), dict(self.builds)
        if sizes is not None:
            copied.builds = {name: dataclasses.replace(build, verdict=None) for name, build in self.builds.items()}
        # a placement of the copy lowers the kernels afresh and sets these again
        copied.gpu_choices, copied.device_moves = self.gpu_choices, self.device_moves
        return copied

    def performance(
        self,
        inputs: dict[str, np.ndarray],
        reference: Reference | None = None,
        reps: int = TIMED_REPS,
        codegen: Codegen | None = None,
        sizes: Mapping[str, SymbolValue] | None = None,
    ) -> Performance:
        """Every phase's feedback at once (:mod:`~tactics.stages.performance`): on a :meth:`trial`, the default
        scopes when none is defined, the default placement when none is chosen and the default kernel builds, then
        the whole program (checked against ``reference`` when given), its offloading and each kernel are timed. Reused
        for the same arguments until the program changes.

        :param codegen: How the kernels without a build of their own are built for this measurement. The session's
            own ``codegen`` when ``None``.
        :param sizes: The sizes to measure at. The session's own when ``None`` (a half measure passes half of
            them)."""
        codegen = codegen if codegen is not None else self.codegen
        cached = self.measured
        # a cached measurement is reused only for the same inputs, reps and codegen: reps differ between measures, so a
        # half measure never reuses a full one's measurement, nor the reverse
        if (
            cached is not None
            and cached[2:4] == (reps, codegen)
            and arrays_equal(cached[0], inputs)
            and references_equal(cached[1], reference)
        ):
            return cached[4]
        with self.stopper.armed():
            origins = self.origins()  # the rows as the agent sees them, before the trial cuts them into kernels
            trial = self.trial(sizes)
            trial.codegen = codegen
            try:
                measured = trial.measure(inputs, reference, reps, origins, self.last_change())
            finally:
                # the trial's builds are measured; a long session would otherwise keep every one until it exits
                shutil.rmtree(trial.work_dir, ignore_errors=True)
        self.measured = inputs, reference, reps, codegen, measured
        return measured

    def whole_program_run(
        self, inputs: dict[str, np.ndarray], reference: Reference | None
    ) -> tuple[dict[str, str], tuple[Transfer, ...] | None, dict[str, np.ndarray], Reference | None]:
        """What a run of the whole program needs on this session, a self: the default scopes (a program without
        kernels) and placement (a GPU target), then each kernel's device, the transfers, and ``inputs`` and
        ``reference`` as the program's laid-out arguments."""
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
            self.sdfg, self.work_dir / "program", inputs, reference, self.sizes, 1, "gpu" in devices.values()
        )

    def correctness(
        self,
        inputs: dict[str, np.ndarray],
        reference: Reference | None,
        sizes: Mapping[str, SymbolValue],
    ) -> Performance:
        """Whether the whole program is correct at ``sizes``, without timing it: on a :meth:`trial`, the default
        scopes when none is defined, the default placement when none is chosen and the default kernel builds, then the
        program built and run once against ``reference``. The structured report carries the verdict but no time, and
        there are no kernel times or hints: a check says whether the program is right and says nothing about its
        speed."""
        with self.stopper.armed():
            trial = self.trial()
            # stage 5's first configuration, as check_numerics builds it: a check builds once, never sweeps
            trial.codegen = Codegen.FIRST
            trial.sizes = dict(sizes)
            try:
                devices, moves, run_inputs, run_reference = trial.whole_program_run(inputs, reference)
                trial.default_builds(ext.name for ext in external_calls(trial.sdfg))
                report = time_program(
                    trial.sdfg,
                    trial.work_dir / "program",
                    run_inputs,
                    run_reference,
                    trial.sizes,
                    1,
                    "gpu" in devices.values(),
                )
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
        """The feedback of :meth:`performance` on this session, a self. ``origins`` are the rows the hints name
        (:meth:`origins` of the session this is a trial of)."""
        devices, moves, inputs, reference = self.whole_program_run(inputs, reference)
        evidence = self.kernel_evidence(reps)
        program = time_program(
            self.sdfg, self.work_dir / "program", inputs, reference, self.sizes, reps, "gpu" in devices.values()
        )
        return Performance(
            structured=program,
            offloading=offload_report(self.sdfg, devices, moves, self.sizes),
            kernels=kernel_reports(evidence, devices),
            hints=feedback.report(evidence, origins, last=last),
        )
