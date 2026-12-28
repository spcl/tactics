# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The records of the answers an agent reads. The session builds them and the plugin's ``judge_answers.py`` parses them
back from the judge's JSON."""

import enum
import warnings
from typing import Any, Literal

import pydantic

from tactics.records import MoveStatus, Name, Record, Refusal, UnclassedRefusal, refusal_of


class Device(Name):
    """Where a kernel runs."""

    CPU = "cpu"
    GPU = "gpu"


class Reach(Name):
    """Where a move acts: on the whole program, inside or on one kernel, or either."""

    PROGRAM = "program"
    KERNEL = "kernel"
    BOTH = "both"


class Legality(Name):
    """Who vouches for a move: a Tactics check for every input, or a fact about the inputs that the agent states."""

    CHECKED = "checked"
    ASSUMED = "assumed"
    #: Tactics proves some applications, and the agent answers for the others.
    EITHER = "checked|assumed"


#: The cap an unroll is checked at when it is listed. The agent passes its own to apply it.
PROBE_UNROLL = 16


#: The stages ``set-pipeline-depth`` is listed with: two buffers, one loading while the other is read.
PROBE_PIPELINE_DEPTH = 2


#: The ISA ``vectorize-doall`` vectorizes for when none is given: the best one the host runs.
DEFAULT_ISA = "auto"


class MoveKind(Record):
    """One move kind as the agent reads it: rows, arguments, category, device, reach, legality, inverse, transformation
    and effect."""

    kind: str
    rows: tuple[str, ...]
    runs: str
    does: str
    #: A session without a GPU target lists no ``gpu`` move.
    device: Device | Literal["both"]
    reach: Reach
    args: tuple[str, ...] = ()
    category: str | None = None
    legality: Legality = Legality.CHECKED
    inverse: str | None = None

    def line(self) -> str:
        """``kind(rows) args [category] device=... reach=... checked|assumed inverse=...: does``. Empty parts and
        ``both`` are left out."""
        parts = [f"{self.kind}({','.join(self.rows)})", *self.args]
        if self.category:
            parts.append(f"[{self.category}]")
        parts.extend(
            f"{name}={value}" for name, value in (("device", self.device), ("reach", self.reach)) if value != "both"
        )
        parts.append(str(self.legality))
        if self.inverse:
            parts.append(f"inverse={self.inverse}")
        line = " ".join(parts)
        return f"{line}: {self.does}" if self.does else line


class Move(Record):
    """A legal move, exactly as :meth:`~tactics.session.Session.apply_move` takes it back."""

    kind: str
    labels: tuple[str, ...]
    #: For a tiling kind (``tile-doall``, ``tile-for``), the sizes it was checked at. The agent may pass its own.
    tile_sizes: tuple[int, ...] = ()
    #: For ``vectorize-doall``, the lanes per vectorized dimension it was checked at.
    lanes: tuple[int, ...] = ()
    #: For ``stage-loads-shared`` and ``set-schedule-gpu``, the thread block.
    block: tuple[int, ...] = ()
    #: For ``set-library-implementation``, the implementation it sets and the current one. For ``set-schedule-cpu``,
    #: ``current`` is the schedule now.
    implementation: str | None = None
    current: str | None = None
    #: For ``unroll-for`` and ``unroll-doall``, the cap it was checked at. The agent may pass its own.
    max_iterations: int = PROBE_UNROLL
    #: For ``set-pipeline-depth``, the stages it was checked at. The agent may pass its own.
    depth: int = PROBE_PIPELINE_DEPTH
    #: For ``propagate-config``, the values it specializes for. Listed without any, the agent passes them.
    config_values: dict[str, list[int | float]] = {}
    #: For ``specialize-symbol``, the argument or free symbol it fixes and its one value. Listed without them, the agent
    #: passes them.
    symbol: str | None = None
    value: int | float | None = None
    #: For ``early-exit``, the test the loop breaks on. Listed without one, the agent passes it.
    condition: str | None = None
    #: For ``exit-on-convergence``, the allowed change (``None``: none) and the iterations per comparison.
    #: ``containers`` empty means every carried array.
    tolerance: float | None = None
    every: int = 1
    #: For ``relayout``, the operation it applies. Listed with :func:`~tactics.stages.layout.transposes`.
    operation: dict[str, object] = {}
    #: For ``split-doall``, the parameter it cuts and where (``{"i": "N - 1"}``). Listed without one, the agent passes it.
    at: dict[str, str] = {}
    #: For ``vectorize-doall``, the ISA its tiles are for.
    isa: str = DEFAULT_ISA
    #: For ``for-to-doall``, whether it applies past a refused dependence check. A listed move never does.
    force: bool = False
    #: For ``set-schedule-cpu``, the OpenMP schedule (``static``, ``dynamic``, ``guided``, ``default``), its chunk,
    #: and the team size. ``None``: no clause.
    schedule: str | None = None
    chunk: int | None = None
    threads: int | None = None
    #: The temporary or array the move acts on, for example the one whose statements sink.
    container: str | None = None
    #: For ``set-fp-mode``, the floating-point mode every kernel is built in.
    fp_mode: str | None = None
    #: For ``compress-indices`` and ``compress-indices-assumed``, the arrays that are narrowed.
    containers: list[str] = []
    #: For ``change-precision``, ``compress-indices`` and ``compress-indices-assumed``, the element type the array takes.
    dtype: str | None = None
    #: For ``set-lifetime``, when ``container`` is allocated: ``scope``, ``program`` or ``persistent``.
    lifetime: str | None = None
    #: The kernel whose body the move rewrites. ``None`` for the program.
    scope: str | None = None
    #: For an assumed kind, the fact about the inputs the move rests on. A listed move leaves it to the agent.
    because: str = ""


class MoveResult(Record):
    """What a labeled call did. ``reason`` names what ran once ``applied``, else why nothing changed."""

    status: MoveStatus
    kind: str
    labels: tuple[str, ...]
    reason: str
    #: The kernel whose body the move rewrote. ``None`` for the program.
    scope: str | None = None
    #: Why nothing changed, as a class (:class:`~tactics.records.Refusal`). ``None`` once ``applied``.
    refusal: Refusal | None = None
    #: Whether the move was applied with ``force``, past a check that refused it.
    forced: bool = False
    #: Who answers for an applied move: ``checked`` or ``assumed``, never ``either``. ``None`` once refused.
    legality: Legality | None = None
    #: What the agent should know about an applied move. ``None`` without anything to say.
    warning: str | None = None
    #: The move as it was called, on :attr:`Session.applied <tactics.session.Session.applied>` alone: no answer has it.
    move: Move | None = pydantic.Field(default=None, exclude=True, repr=False)
    #: After an applied move, the subtree it rewrote (or the whole tree when the change reaches the top level).
    tree: str = ""

    @pydantic.model_validator(mode="before")
    @classmethod
    def classed(cls, data: Any) -> Any:
        """A refused result takes the class its reason carries, unless one is given."""
        if not isinstance(data, dict) or data.get("status") == MoveStatus.APPLIED or data.get("refusal") is not None:
            return data
        refusal = refusal_of(data.get("reason", ""))
        if refusal is Refusal.OTHER:
            warnings.warn(UnclassedRefusal(f"{data.get('kind')}: {data.get('reason')}"), stacklevel=2)
        return {**data, "refusal": refusal}


class TunedValueStatus(enum.StrEnum):
    """What a tried size of :func:`~tactics.tune.tune_move` came to, as words of the answer."""

    NOW = "now"
    MEASURED = "measured"
    KEPT = "kept"
    STOPPED = "stopped"
    FAILED = "failed"
    SKIPPED = "skipped"
    ILLEGAL = "illegal"
    NOT_FOUND = "not_found"
    APPLIED = "applied"


class TunedValue(Record):
    """One value that :func:`~tactics.tune.tune_move` tried: the time, or why it failed. Empty ``sizes``: the program as
    it stands."""

    sizes: tuple[int, ...] = ()
    status: TunedValueStatus
    time_us: float | None = None
    correct: bool | None = None
    reason: str = ""


class TuneResult(Record):
    """What :func:`~tactics.tune.tune_move` measured. The value marked ``kept`` is applied. With none, the
    program is as it was before the call."""

    kind: str
    labels: tuple[str, ...]
    values: list[TunedValue]
    #: After a kept value, the subtree it rewrote (or the whole tree), as :attr:`MoveResult.tree`.
    tree: str = ""


class BatchStatus(Name):
    """What a batch of moves did: all of them applied, or none."""

    APPLIED = "applied"
    REFUSED = "refused"


class BatchSubstep(Name):
    """The step of a batch that failed: applying a move, or checking the program it left."""

    APPLY = "apply"
    CHECK = "check"


class BatchResult(Record):
    """The result of ``apply_moves``: all ``applied``, or ``refused`` with the program unchanged. A refusal names
    ``failed_at`` (from 0), the substep (``apply`` or ``check``) and why. ``ValueError``, ``InvalidSDFGError`` and
    ``RuntimeError`` refuse the batch. Other exceptions roll it back and propagate. ``unchecked`` says why no check ran.
    """

    status: BatchStatus
    results: tuple[MoveResult, ...] = ()
    failed_at: int | None = None
    substep: BatchSubstep | None = None
    reason: str = ""
    unchecked: str = ""
    #: The refusal class of the refused move. ``None`` once ``applied`` or for a wrong program.
    refusal: Refusal | None = None
    #: Whether a move of the batch was applied with ``force``, past a check that refused it.
    forced: bool = False
    #: After an applied batch, the subtree it rewrote (or the whole tree), as :attr:`MoveResult.tree`.
    tree: str = ""


class StepStatus(Name):
    """Whether a phase tool moved the agent to another phase."""

    MOVED = "moved"
    REFUSED = "refused"


class PhaseStep(Record):
    """The result of a phase tool: ``moved`` into ``phase``, or ``refused`` with the reason. ``ran`` names the defaults
    run on the way, ``undone`` the phases taken back."""

    status: StepStatus
    phase: str
    reason: str = ""
    ran: tuple[str, ...] = ()
    undone: tuple[str, ...] = ()
    #: Compact summary of moves and kernels from the exited phase for context handoff.
    summary: str = ""


class Restored(Record):
    """The rollback of a program slower than the fastest one: the number of changes taken back. 0: out of reach of
    :data:`UNDO_DEPTH`."""

    fastest_us: float
    now_us: float
    rolled_back: int


class ProgramReport(Record):
    """The whole program at session sizes: time and whether the outputs match (``None``: not checked, see
    ``unchecked``). ``mismatched`` names wrong outputs, ``error`` a failed build or run."""

    time_us: float | None = None
    correct: bool | None = None
    mismatched: list[str] = []
    error: str = ""
    unchecked: str = ""
    mismatch_detail: str = ""
    #: The seconds the run had, when it ran past them. No answer has it.
    timeout_s: float | None = pydantic.Field(default=None, exclude=True, repr=False)


class TransferReport(Record):
    direction: str
    arg: str
    producer: str
    consumer: str
    #: ``None`` when ``arg`` is no array of the program.
    bytes: int | None


class OffloadReport(Record):
    devices: dict[str, Device]
    #: ``None`` when the dependency analysis refuses the program.
    transfers: list[TransferReport] | None
    #: ``None`` when a transfer has no byte count: a total that counted it as 0 would under-report the traffic.
    transfer_bytes: int | None


class KernelReport(Record):
    """One kernel against its oracle. ``correct`` is ``None`` when it cannot run alone (``error`` says why)."""

    name: str
    device: Device
    correct: bool | None
    time_us: float | None
    share: float | None
    error: str = ""


class Performance(Record):
    """Every phase's feedback: ``structured`` (whole program), ``offloading`` and ``kernels``, and ranked hints."""

    structured: ProgramReport
    offloading: OffloadReport
    kernels: list[KernelReport]
    hints: str
