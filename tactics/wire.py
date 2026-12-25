# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Every Tactics tool: its phase, its arguments and what the model is told. Pure pydantic: the judge's plugin route
(``plugin/tactics``), which lists the tools over MCP, and the standalone MCP server read this one table."""

import enum
import os
from collections.abc import Collection
from pathlib import Path
from typing import Any, Literal, NamedTuple

import pydantic
import yaml

from tactics.records import Name

__all__ = [
    "AGENT_PHASES_ENV",
    "CALL_REPORT",
    "EXAMPLES_MIN",
    "IDENTITY",
    "MCP_PATH",
    "MOVE_DEFAULTS",
    "ROUTE",
    "SCHEDULE_STREAMS",
    "STRESS_RUNS",
    "SYNC_MODE_ENV",
    "TOOLS",
    "TOOL_TEXTS_ENV",
    "TUNE_SIZES_MAX",
    "TUNE_SIZES_MIN",
    "Args",
    "Effect",
    "NoArgs",
    "Phase",
    "MeasureData",
    "ToolDef",
    "ToolText",
    "load_tool_texts",
    "mcp_tools",
    "tool_texts",
    "tool_texts_file",
]

#: The judge route every tool posts to, as ``/tactics/<tool>``.
ROUTE = "tactics"
#: The judge path, ``/tactics/mcp``, that serves the same tools over MCP (JSON-RPC in a POST body).
MCP_PATH = "mcp"

#: Body fields the transport adds to every request. Never a tool argument.
IDENTITY = frozenset(
    {
        "kernel",
        "rank",
        "episode_id",
        "optimizer",
        "tokens",
        "disabled_moves",
        "agent_phases",
        "tool_texts",
        "phase_guides",
        "catalogue",
        "requests_at",
        "packet_tools",
        "sync_mode",
    }
)
#: What ``http_json.post_judge`` adds to every body beside the identity. A route strips it before validation, never
#: validating it as a tool's argument.
CALL_REPORT = frozenset(
    {
        "fresh_input_tokens",
        "cached_input_tokens",
        "output_tokens",
        "thinking_tokens",
        "model_call_idx",
        "elapsed_ms",
        "start_source_hash",
    }
)
#: The packet setting naming the phases its agent runs, comma-separated. Unset, every phase. Like the disabled moves, a
#: packet's ``env`` reaches only the agent's side, so every call carries it to the judge, which fixes it at the first.
AGENT_PHASES_ENV = "TACTICS_AGENT_PHASES"
#: The packet setting choosing how streams and synchronization are made: ``auto`` (unset: DaCe's scheduler) or
#: ``manual`` (the agent's ``schedule`` phase). Every call carries it, and the judge fixes it at the first, as the phases.
SYNC_MODE_ENV = "TACTICS_SYNC_MODE"
#: Optional YAML file overriding MCP tool (and argument) descriptions served by ``tools/list``, relative
#: to the plugin's folder. The request carries the packet's value as ``_meta.tool_texts``, and the judge refuses a file
#: outside that folder (``plugin/tactics/mcp_endpoint.py``).
TOOL_TEXTS_ENV = "TACTICS_TOOL_TEXTS"

#: The pipeline stages ``set-pipeline-depth`` applies when ``depth`` is not given. Mirrors ``PROBE_PIPELINE_DEPTH``.
DEFAULT_PIPELINE_DEPTH = 2
#: The largest trip count an unroll applies with when ``max_iterations`` is not given. Mirrors ``PROBE_UNROLL``.
DEFAULT_UNROLL_CAP = 16
#: How many of the last changes ``rollback`` can take back, and the most moves one ``apply_moves`` takes. Mirrors
#: :data:`tactics.session.UNDO_DEPTH`.
ROLLBACK_WINDOW = 8
#: How many percent slower than the fastest measured program a program must be before ``get_performance`` rolls it back.
ROLLBACK_SLOWDOWN = 3
#: The fewest and most sizes one ``tune_move`` call tries. The most mirrors :data:`tactics.session.MAX_TUNED_VALUES`.
TUNE_SIZES_MIN = 1
TUNE_SIZES_MAX = 4
#: How many GPU streams the schedule phase assigns, 0 to this minus one. The manual mode builds with as many
#: concurrent streams (DaCe's ``compiler.cuda.max_concurrent_streams``).
SCHEDULE_STREAMS = 4
#: How often verify stress runs the program with a manual schedule. Each run must match the serial schedule bit
#: for bit.
STRESS_RUNS = 5
#: The fewest before/after program pairs a transformation request shows. Mirrors :data:`tactics.stages.requests.MIN_EXAMPLES`.
EXAMPLES_MIN = 3


class Phase(enum.StrEnum):
    """A tool's phase: the id of its ``phases.<id>`` in plugin.yaml, or any phase."""

    STRUCTURED = "structured"
    SCOPES = "scopes"
    SCHEDULE = "schedule"
    SCOPED = "scoped"
    KERNELS = "kernels"
    ANY = "any"


class VerifyMode(Name):
    """When ``apply_moves`` checks: after the last move, after every move, or not at all."""

    BATCH = "batch"
    EACH = "each"
    NONE = "none"


class Stage(Name):
    """The default a ``run_defaults`` runs. ``round`` is the rounds' own, no argument of the tool."""

    MOVES = "moves"
    FINISH = "finish"
    SCOPES = "scopes"
    PLACEMENT = "placement"
    ROUND = "round"


class StressMode(Name):
    """Whether a schedule move is stress-run besides the static check."""

    STRESS = "stress"
    NONE = "none"


class Args(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)


class NoArgs(Args):
    pass


class AdvancePhase(Args):
    no_requests: str | None = pydantic.Field(
        default=None,
        min_length=1,
        description="One line why no transformation was missing, when the run asks for requests before this step.",
    )


class GetWorkDepth(Args):
    labels: list[str] = pydantic.Field(
        default_factory=list, description="Rows to give work and depth for (loops, doalls, states). None: every row."
    )
    formula: bool = pydantic.Field(
        default=False, description="Give the formulas in the sizes instead of their values at this session's sizes."
    )


class ViewTree(Args):
    expand: list[str] = pydantic.Field(
        default_factory=list, description="State or doall labels to open, with everything below them."
    )
    collapse: list[str] = pydantic.Field(
        default_factory=list,
        description="Open state or doall labels to close, after expand: one inside an expanded row closes alone.",
    )
    c: list[str] = pydantic.Field(
        default_factory=list,
        description="Row labels whose leaf bodies print as C instead of Python (rows inside them too, unless set "
        "themselves): C shows C++ tasklets (vector intrinsics, inline assembly) as written. Read-only.",
    )
    python: list[str] = pydantic.Field(
        default_factory=list, description="Row labels whose leaf bodies print as Python again (the default)."
    )
    root: str | None = pydantic.Field(
        default=None,
        description="Show only this row and everything under it. None: the whole tree. A move's answer already "
        "carries the subtree it rewrote, so read the whole tree only when you lost track of it.",
    )


class KindFilter(Args):
    kind: str | None = pydantic.Field(default=None, description="Only moves of this kind.")


class ListMoves(KindFilter):
    scope: str | None = pydantic.Field(
        default=None,
        description="Only the moves inside this kernel, as list_kernels names it (the phase scoped). None: every move "
        "of the whole program in the phase structured, and of every kernel in the phase scoped.",
    )
    labels: list[str] | None = pydantic.Field(
        default=None,
        description="Only moves whose rows include every one of these tree labels, e.g. [map1] or [map1, map2].",
    )


class Labeled(Args):
    labels: list[str] = pydantic.Field(description="Tree labels as view_tree printed them.")


class TuneMove(Labeled):
    kind: Literal["tile-doall", "tile-for", "vectorize-doall"] = pydantic.Field(
        description="The move to try sizes of: tile sizes (tiling) or lanes (vectorize-doall)."
    )
    values: list[list[int]] = pydantic.Field(
        min_length=TUNE_SIZES_MIN,
        max_length=TUNE_SIZES_MAX,
        description="1 to 4 values of the kind's sizes, each as apply_move takes them, e.g. [[64], [128], [256]].",
    )
    scope: str | None = pydantic.Field(default=None, description="The kernel, as apply_move takes it.")


class ExamplePair(Args):
    before: str = pydantic.Field(
        description="A small program before the transformation: a Python module with one @dace.program, or C code."
    )
    after: str = pydantic.Field(description="The same program after it: same parameters, same results.")
    language: Literal["python", "c"] = pydantic.Field(
        default="python", description="python (checked by running both on random inputs) or c (checked to compile)."
    )


class RequestTransformation(Args):
    name: str = pydantic.Field(description="A short kind name for the transformation, e.g. split-reduction-by-sign.")
    description: str = pydantic.Field(description="What it does and when it is legal, in a few sentences.")
    rows: list[str] = pydantic.Field(description="The rows of the current tree it would apply to.")
    examples: list[ExamplePair] = pydantic.Field(
        min_length=EXAMPLES_MIN,
        description="At least 3 pairs of small programs of your own, each before and after the transformation.",
    )


class SetLlvmPasses(Args):
    passes: str = pydantic.Field(description="An opt -passes= pipeline, e.g. default<O3> or function(loop-mssa(licm)).")


class SetMlirPasses(Args):
    pipeline: str = pydantic.Field(
        description="A polygeist-opt --pass-pipeline=, e.g. builtin.module(func.func(affine-loop-tile{tile-size=32}),canonicalize)."
    )


class ViewIr(Args):
    loops: list[str] = pydantic.Field(
        default_factory=list, description="Rows of the outline whose IR to print too, e.g. for0 or loop1."
    )


class ApplyPassMove(Args):
    kind: str = pydantic.Field(description="A move list_pass_moves lists, or rollback to take the last change back.")
    arguments: dict[str, str | int | bool | list[int]] = pydantic.Field(
        default_factory=dict,
        description='The move\'s arguments as list_pass_moves names them, e.g. {"tile_sizes": [32, 32]}.',
    )


class InScope(Args):
    scope: str | None = pydantic.Field(
        default=None,
        description="The kernel whose body holds the rows, as list_kernels names it: every move of the phase scoped "
        "names one. None: the whole program (the phase structured), and run-on-cpu, run-on-gpu and their -persistent "
        "forms, whose labels are the kernels.",
    )


class ApplyMoves(Args):
    moves: list["ApplyMove"] = pydantic.Field(
        min_length=1,
        max_length=ROLLBACK_WINDOW,
        description=f"1 to {ROLLBACK_WINDOW} moves in order, each as apply_move takes it (labels as the tree has them "
        "then), so rollback reaches every one.",
    )
    verify: Literal[VerifyMode.BATCH, VerifyMode.EACH, VerifyMode.NONE] = pydantic.Field(
        default=VerifyMode.BATCH,
        description=(
            "How often the program is built and run against the reference at the small check sizes: batch (once, "
            "after the last move, and only if that is wrong, checks from the first prefix find the first wrong "
            "move), each (after every move), none (no check, get_performance checks later)."
        ),
    )


class ApplyMove(Labeled, InScope):
    kind: str = pydantic.Field(description="A move kind list_moves offered.")
    tile_sizes: list[int] = pydantic.Field(
        default_factory=list,
        description=(
            "tile-doall: one tile size per dimension, e.g. [32, 32]. tile-for: one size, e.g. [64]. skew-wavefront: "
            "two extents, along the loop and along the diagonal."
        ),
    )
    lanes: list[int] = pydantic.Field(
        default_factory=list,
        description="vectorize-doall: the lanes per vectorized dimension, innermost last, e.g. [8] (sve ignores them).",
    )
    block: list[int] = pydantic.Field(
        default_factory=list,
        description=(
            "stage-loads-shared, and set-schedule-gpu on a kernel doall: the thread block, one size per dimension "
            "(at most 3), e.g. [256] or [32, 8]."
        ),
    )
    implementation: str | None = pydantic.Field(
        default=None, description="set-library-implementation: one implementation list_moves offered for the row."
    )
    depth: int = pydantic.Field(
        default=DEFAULT_PIPELINE_DEPTH,
        description=(
            "set-pipeline-depth: the stages of the loop's pipeline, the buffers its tiles rotate through "
            f"({DEFAULT_PIPELINE_DEPTH}+)."
        ),
    )
    max_iterations: int = pydantic.Field(
        default=DEFAULT_UNROLL_CAP,
        description=(
            "unroll-for, unroll-doall: the largest trip count you accept to unroll. "
            f"list_moves checks {DEFAULT_UNROLL_CAP}."
        ),
    )
    config_values: dict[str, list[int | float]] = pydantic.Field(
        default_factory=dict,
        description="propagate-config (labels []): the values each scalar argument or free symbol takes at run time, "
        'a list per name, e.g. {"K": [3], "mode": [0, 1]}. The program runs the specialized body when the arguments '
        "equal one combination of them, else the original.",
    )
    symbol: str | None = pydantic.Field(
        default=None,
        description="specialize-symbol (labels []): the scalar argument or free symbol to fix.",
    )
    value: int | float | None = pydantic.Field(
        default=None,
        description="specialize-symbol: the one value symbol has on every call. No body runs for another value.",
    )
    isa: str = pydantic.Field(
        default="auto",
        description="vectorize-doall: the ISA of the tiles, one of auto, avx512, avx2, sve, neon, scalar.",
    )
    force: bool = pydantic.Field(
        default=False,
        description="for-to-doall: apply although the dependence check refused, because you know that no two "
        "iterations write one element (e.g. an index array is a permutation). DaCe's checks of conflicting writes and "
        "some of carried reads are waived. A break, continue or return in the body, a communication call, and a read "
        "DaCe ties to another iteration's write are still refused. The answer carries a warning, "
        "and a wrong program is yours to find.",
    )
    schedule: Literal["static", "dynamic", "guided", "default", "sequential"] | None = pydantic.Field(
        default=None,
        description="set-schedule-cpu (inside a CPU kernel): the OpenMP schedule of the doall (static, dynamic, "
        "guided, or default: DaCe chooses). set-schedule-gpu, on a doall directly inside a GPU kernel's doall: how the block's threads "
        "share it (sequential: each thread runs it whole, static: one iteration per thread, dynamic: a shared queue, "
        "guided: the shared queue, taking half of what is left of a range per round). "
        "dynamic or guided pays when iterations differ in cost (a triangular nest, sparse rows).",
    )
    chunk: int | None = pydantic.Field(
        default=None,
        description="set-schedule-cpu: the iterations a thread takes at a time, e.g. 16. None: OpenMP's default. "
        "set-schedule-gpu with dynamic or guided: the round widths (a block's or a warp's threads) a round takes at "
        "least, e.g. 2. None: a whole range.",
    )
    threads: int | None = pydantic.Field(
        default=None, description="set-schedule-cpu: the threads that run the doall. None: all of them."
    )
    container: str | None = pydantic.Field(
        default=None,
        description="sink-invariant-code: the temporary whose statements move into the loop or doall. "
        "change-precision: a float array, internal or an argument. "
        "lift-transient: the temporary of the doall's body. privatize-transient, set-lifetime (labels []): the "
        "temporary.",
    )
    containers: list[str] = pydantic.Field(
        default_factory=list,
        description="exit-on-convergence: the arrays watched, none for everything the loop carries. "
        "compress-indices and compress-indices-assumed (labels [], dtype): the read-only integer index "
        "arrays to narrow, all to dtype. compress-indices checks on the first call that every value fits and keeps "
        "the original body when one does not. That check runs again only when an array's extent changes, so an array "
        "of the same extent that holds new values later is not checked. compress-indices-assumed checks nothing and "
        "has no other body: a value that does not fit wraps, and because says why none does.",
    )
    lifetime: Literal["scope", "program", "persistent"] | None = pydantic.Field(
        default=None,
        description="set-lifetime (labels [], container): scope allocates it where it is used, program once per "
        "call, persistent once across calls.",
    )
    fp_mode: str | None = pydantic.Field(
        default=None, description="set-fp-mode (labels [], scope: the kernel): strict-ieee, contract-fma or fast-math."
    )
    dtype: str | None = pydantic.Field(
        default=None,
        description="change-precision (labels [], container): float64, float32 or float16 (float16 on a CPU target "
        "only). An argument is cast as a request of the bench: before any other change, and only where the setup "
        "allows it. The statements that read it compute in dtype. "
        "compress-indices and compress-indices-assumed (labels [], containers): uint8, uint16, int8 or int16.",
    )
    at: dict[str, str] = pydantic.Field(
        default_factory=dict,
        description='split-doall: the parameter to cut and where, e.g. {"i": "2"} or {"i": "N - 1"}. The doall over '
        "[lo, at) stays, and one over [at, hi] joins it in the same state.",
    )
    condition: str | None = pydantic.Field(
        default=None,
        description="early-exit: the test that leaves the loop, over scalars, symbols and array elements that have a "
        'value when an iteration ends, e.g. "err < bound" or "changed[0] == 0". One comparison per pair, and, or, '
        "not, + - * and abs, no division. It is tested after every iteration.",
    )
    tolerance: float | None = pydantic.Field(
        default=None,
        description="exit-on-convergence: the largest change of one element that counts as none. None: elements must "
        "be equal, which alone can be proven.",
    )
    every: int = pydantic.Field(
        default=1,
        description="exit-on-convergence: compare in each every-th iteration only. A comparison costs a copy and a "
        "sweep of the watched arrays.",
    )
    operation: dict[str, Any] = pydantic.Field(
        default_factory=dict,
        description="relayout (labels []): one layout operation of the bench's requests on an array argument, as relayout "
        'reads it, e.g. {"action": "permute", "array": "A", "order": ["i1", "i0"]} or {"action": "block", '
        '"array": "A", "digit": "i1", "factor": "8", "into": ["ib", "ii"]}. Digits are named i0, i1, ... before any '
        "operation renames them.",
    )
    because: str = pydantic.Field(
        default="",
        description="Required for an assumed move (list_move_kinds marks it), and for a checked|assumed one that is "
        "not proven: the fact about the inputs it rests on, which you assert. The answer repeats it as assumes: <because>.",
    )
    # list_moves' note on a listed move, so the move is sent back as listed; never passed to the session
    current: str | None = pydantic.Field(
        default=None,
        exclude=True,
        description="Ignored: the implementation or schedule list_moves said the row has now.",
    )


class ListScopeMoves(KindFilter, InScope):
    pass


#: The value each optional ``apply_move`` argument takes when not given. A listed move prints only the others.
MOVE_DEFAULTS: dict[str, object] = {
    name: field.get_default(call_default_factory=True)
    for name, field in ApplyMove.model_fields.items()
    if not field.is_required() and not field.exclude
}


class RunDefaults(Args):
    stage: Literal[Stage.MOVES, Stage.FINISH, Stage.SCOPES, Stage.PLACEMENT] = pydantic.Field(
        description="moves: default fusion and the stages after it. finish: the stages after your own moves. "
        "scopes: the default kernels (parallel maps, sequential and mixed loops whole). placement: fixes the kernels "
        "(what no scope covers gets its default scope) and puts parallel kernels on the GPU when it is a target."
    )


class UnsetScope(Args):
    name: str = pydantic.Field(description="The kernel to inline back, as list_kernels names it.")


class KernelName(Args):
    name: str = pydantic.Field(description="A kernel list_kernels named.")


class WriteKernel(Args):
    files: dict[str, str] = pydantic.Field(
        min_length=1,
        description="The focused kernel's units to replace, by the file names focus_kernel answered (not the "
        'contract): each the whole translation unit, the entry keeping its extern "C" name and parameters in order. '
        "A unit left out keeps its text.",
    )
    # What a rebuild's repeat passes: the source matched its oracle when written, so it builds unchecked.
    # Excluded, so only the journal's repeats carry it; an agent sending it is answered as if it had not.
    checked: bool = pydantic.Field(default=True, exclude=True)


#: How ``get_performance`` measures (the one spelling every layer reads): ``correctness``, ``half`` or ``full``.
MeasureData = Literal["correctness", "half", "full"]


class GetPerformance(Args):
    measure: MeasureData = pydantic.Field(
        default="correctness",
        description=(
            "correctness (default): build and run the program once at the small check sizes, answering only whether it "
            "is correct. half: correctness plus the whole-program, offloading and per-kernel times at half this "
            "run's sizes, refused with the bench's reason when it cannot scale this kernel down (the get_cpf answer "
            "says whether half is available for this kernel, and why not). full: the same at this run's sizes, as "
            "score grades it."
        ),
    )


class Effect(enum.StrEnum):
    """What a call does to the session, which the agent side lists as MCP annotations."""

    READ = "read"  # changes nothing
    ADD = "add"  # changes the program or a kernel; an inverse or another call undoes it
    REPLACE = "replace"  # overwrites earlier work (a kernel's source, a scope's kernel)


class GotoPhase(Args):
    phase: Literal["structured", "scopes", "schedule", "scoped", "kernels"] = pydantic.Field(
        description="An earlier phase to return to: structured, scopes, schedule, scoped or kernels (one the run gives "
        "the agent)."
    )


class ListScheduleMoves(Args):
    kind: Literal["assign-stream", "insert-sync", "remove-sync"] | None = pydantic.Field(
        default=None, description="Only moves of this kind."
    )
    scope: str | None = pydantic.Field(
        default=None, description="Only the moves of this kernel, as list_kernels names it."
    )


class ApplyScheduleMove(Args):
    kind: Literal["assign-stream", "insert-sync", "remove-sync", "rollback"] = pydantic.Field(
        description="A move list_schedule_moves listed, or rollback (labels []) to take the last change back."
    )
    labels: list[str] = pydantic.Field(
        description="One label list_schedule_moves printed: a doall (assign-stream), an edge "
        "(insert-sync) or a sync (remove-sync). None for rollback."
    )
    scope: str | None = pydantic.Field(default=None, description="The kernel the label belongs to. None for rollback.")
    stream: int | None = pydantic.Field(
        default=None,
        ge=0,
        lt=SCHEDULE_STREAMS,
        description=f"assign-stream: the GPU stream the doall and everything connected to it issue on (0 to "
        f"{SCHEDULE_STREAMS - 1}).",
    )
    sync: Literal["stream", "device", "grid"] | None = pydantic.Field(
        default=None,
        description="insert-sync: stream (the host waits for the edge's source stream), device (the host waits for "
        "the whole GPU) or grid (a barrier of every thread of a persistent kernel, on an edge inside it).",
    )
    because: str = pydantic.Field(
        default="",
        description="Required for every move but rollback: why the ordering stays correct, which you assert (the "
        "static check refuses only what it proves wrong). The answer repeats it as assumes: <because>.",
    )
    verify: Literal[StressMode.STRESS, StressMode.NONE] = pydantic.Field(
        default=StressMode.STRESS,
        description=f"stress (default): besides the static happens-before check, build the program, run it {STRESS_RUNS} "
        "times at the small check sizes and compare every output with the serial schedule, which runs twice: bit for bit "
        "when its two runs agree bit for bit, else within the task's oracle tolerance. The answer names the comparison. "
        "none: the static check only.",
    )


class ToolDef(NamedTuple):
    phases: frozenset[Phase]
    args: type[Args]
    description: str
    effect: Effect = Effect.ADD
    #: Whether the schema carries what apply_move's arguments mean. A tool that takes them again (apply_moves,
    #: apply_scope_move) points to apply_move instead, so each packet's tool list carries the texts once.
    move_texts: bool = True

    @property
    def label(self) -> str:
        """The phases as the tool's description and its record name them: ``structured|scoped``, or ``any``."""
        return "|".join(p.value for p in Phase if p in self.phases)


def phases(*names: Phase) -> frozenset[Phase]:
    return frozenset(names)


TOOLS: dict[str, ToolDef] = {
    "advance_phase": ToolDef(
        phases(Phase.ANY),
        AdvancePhase,
        "Leave this phase for the next one. The phases between run their defaults. The answer names the new phase and "
        "what ran on the way.",
    ),
    "undo_phase": ToolDef(
        phases(Phase.ANY),
        NoArgs,
        "Take this phase back completely, with the defaults run on the way into it, and return to the previous phase as "
        "you left it.",
        Effect.REPLACE,
    ),
    "return_to_phase": ToolDef(
        phases(Phase.ANY),
        GotoPhase,
        "Return to an earlier phase, taking every phase after it back (undo_phase until there), e.g. after a score.",
        Effect.REPLACE,
    ),
    "get_cpf": ToolDef(
        phases(Phase.ANY),
        NoArgs,
        "Start here: the program in canonical parallel form, as a labeled tree.",
        Effect.READ,
    ),
    "view_tree": ToolDef(
        phases(Phase.ANY),
        ViewTree,
        "Open states and doalls with everything below them, close some again, print bodies as C or Python, then show "
        "the tree, or one row's subtree (root). Changes only what is shown.",
        Effect.READ,
    ),
    "get_work_depth": ToolDef(
        phases(Phase.ANY),
        GetWorkDepth,
        "Work (operations) and depth (the longest dependent chain) of tree rows, at this session's sizes or as "
        "formulas: rank loops by them before choosing what to move. The tree does not print them.",
        Effect.READ,
    ),
    "list_move_kinds": ToolDef(
        phases(Phase.ANY),
        NoArgs,
        "Every move kind, user moves (authored) included, one line each: the tree rows it takes, its arguments, "
        "category, device, reach, checked or assumed, inverse, and what it does.",
        Effect.READ,
    ),
    "list_moves": ToolDef(
        phases(Phase.STRUCTURED, Phase.SCOPED),
        ListMoves,
        "Every legal move right now, of every kind list_move_kinds names: in the whole program (the phase structured) "
        "or in every kernel (the phase scoped). Pass scope, labels or kind to list only the moves of that kernel, on "
        "those rows or of that kind.",
        Effect.READ,
    ),
    "apply_moves": ToolDef(
        phases(Phase.STRUCTURED, Phase.SCOPED),
        ApplyMoves,
        "Apply several moves in order, all or nothing. Each move takes apply_move's arguments, as apply_move describes "
        "them. The program is checked by building and running it at the small check sizes against the reference: once "
        "for the batch by default (verify batch), after every move with verify each, or not at all with verify none. "
        "A check builds the whole program, which takes seconds on a CPU and a minute or more on a GPU, and holds the "
        "device. The first move refused or found wrong takes the whole batch back. The answer names it (failed_at), "
        "the substep (apply or check) and why. Labels change as moves apply: name each move's rows as the tree has "
        "them when it runs. To explore, use apply_move and check once with get_performance.",
        move_texts=False,
    ),
    "apply_move": ToolDef(
        phases(Phase.STRUCTURED, Phase.SCOPED),
        ApplyMove,
        "Apply one move as list_moves listed it (or with your own tile_sizes, lanes, block, max_iterations, "
        "config_values). It answers at once with the outcome and without a time: call get_performance after the moves "
        "you want to compare. It retires the labels of the rows it took. Its tree field is the subtree it rewrote "
        "under the rows around it (the rest of the tree you read is unchanged), or the whole tree when the change "
        f"reaches the top. kind rollback, labels [], takes the last change back (the last {ROLLBACK_WINDOW} can be). "
        "Prefer rollback over an inverse move: the exact inverse on rows the last move made is answered as rollback.",
    ),
    "tune_move": ToolDef(
        phases(Phase.STRUCTURED, Phase.SCOPED),
        TuneMove,
        "Try a tiling or vectorize-doall move at several sizes in one call. Each size is applied, "
        "timed at this run's full sizes (as get_performance with measure full: a build and a timed run per size, "
        "minutes on a GPU) and taken back. The fastest correct size more than "
        f"{ROLLBACK_SLOWDOWN}% faster than the program now is kept (status kept) and the answer carries the subtree it "
        "rewrote. If none is, the program stays as it was. A size the move refuses, or whose program fails "
        "validation, is illegal. A size far slower than the program now is stopped (status stopped), and sizes past "
        "the call's time budget are not measured (status skipped): call it again with those. Your rollbacks and the "
        "labels are as if you had applied only the kept size. Use it instead of tiling, untiling and tiling again.",
    ),
    "set_llvm_passes": ToolDef(
        phases(Phase.ANY),
        SetLlvmPasses,
        "Build every kernel through this LLVM pass pipeline (opt -passes= syntax): its C++ is lowered to IR without "
        "optimization, the pipeline runs, then only the back end. The syntax is checked now, and get_performance "
        "checks the results. A second call replaces the pipeline.",
    ),
    "set_mlir_passes": ToolDef(
        phases(Phase.ANY),
        SetMlirPasses,
        "Build every kernel through this MLIR pass pipeline (polygeist-opt --pass-pipeline= syntax) on the affine MLIR "
        "cgeist makes of its C++, then a fixed lowering to LLVM. The syntax is checked now, and get_performance checks "
        "the results. A second call replaces the pipeline.",
    ),
    "view_ir": ToolDef(
        phases(Phase.ANY),
        ViewIr,
        "One row per loop of every kernel after your pass moves: for<n> (affine), sfor<n> (scf) and par<n> (parallel) "
        "with their bounds in the MLIR phase, loop<n> with its header block and vec=W in the LLVM phase. loops names "
        "rows whose IR is printed too.",
        Effect.READ,
    ),
    "list_pass_moves": ToolDef(
        phases(Phase.ANY),
        NoArgs,
        "The pass moves of your phase (MLIR first, then LLVM), their arguments and the pass each runs.",
        Effect.READ,
    ),
    "apply_pass_move": ToolDef(
        phases(Phase.ANY),
        ApplyPassMove,
        "Append one pass move to every kernel's pipeline. Answers applied, or refused with no change (the IR came "
        "out identical) or failed (the tool's output). A refused move records nothing. kind rollback takes the last "
        "change back. get_performance checks and times the result.",
    ),
    "advance_pass_phase": ToolDef(
        phases(Phase.ANY),
        NoArgs,
        "From the MLIR moves to the LLVM moves, on the IR the fixed lowering writes. The MLIR moves are closed after "
        "it.",
    ),
    "request_transformation": ToolDef(
        phases(Phase.ANY),
        RequestTransformation,
        "If you think you need a transformation no move offers (list_moves on the rows found none), ask for it: "
        "explain what it does and when it is legal, and give at least 3 pairs of small programs of your own before and "
        "after it, in Python (one @dace.program each) or C, computing the same results. The request is checked and "
        "kept for a later round. It does not change this program.",
        Effect.READ,
    ),
    "run_defaults": ToolDef(
        phases(Phase.STRUCTURED, Phase.SCOPES),
        RunDefaults,
        "Finish one stage with Tactics' default heuristic. Call get_performance to time it.",
    ),
    "set_scope": ToolDef(
        phases(Phase.SCOPES),
        Labeled,
        "Make one kernel of several top-level doalls of one state, or of a straight run of blocks. Answers with the "
        "kernel's name.",
    ),
    "unset_scope": ToolDef(phases(Phase.SCOPES), UnsetScope, "Inline a kernel back into the program.", Effect.REPLACE),
    "list_scope_moves": ToolDef(
        phases(Phase.SCOPES),
        ListScopeMoves,
        "The moves of the scopes phase: run-on-cpu, run-on-gpu and their -persistent forms on every kernel and every "
        "run of consecutive kernels. With scope: the schedules and persistent runs inside that kernel.",
        Effect.READ,
    ),
    "apply_scope_move": ToolDef(
        phases(Phase.SCOPES),
        ApplyMove,
        "A move of the scopes phase, as list_scope_moves listed it, with apply_move's arguments as apply_move "
        "describes them. run-on-* places kernels (rollback takes it back). A schedule or persistent run names its "
        "kernel (scope). A placed kernel is placed again with the change.",
        move_texts=False,
    ),
    "finalize_scope": ToolDef(
        phases(Phase.SCOPES),
        NoArgs,
        "Finish the scopes: what no run-on move placed gets its default device, and the GPU kernels' host/device "
        "copies move into the program, so a value that stays on the GPU between kernels is copied once. Answers each "
        "kernel's device and the copies. Measure (get_performance) only after it.",
    ),
    "list_schedule_moves": ToolDef(
        phases(Phase.SCHEDULE),
        ListScheduleMoves,
        "The schedule move candidates, per kernel: assign-stream on a GPU doall, insert-sync on an edge whose ends may "
        "race, remove-sync on a sync. A persistent CPU kernel with a grid sync places every barrier itself, so each of its "
        "doalls ends without its implicit one (nowait). Each names the doall, edge or sync by a label of this listing, "
        "and says what it orders.",
        Effect.READ,
    ),
    "apply_schedule_move": ToolDef(
        phases(Phase.SCHEDULE),
        ApplyScheduleMove,
        "Apply one schedule move as list_schedule_moves listed it. Every move is checked statically: two accesses of "
        "one array on different streams, a host read after a GPU write, and two stages of a persistent kernel must be "
        "ordered by a sync, and a nowait doall may share an array only element by element with what follows it. A move "
        "that breaks this is refused, and the refusal names the edge. With verify stress the program also runs "
        f"{STRESS_RUNS} times against the serial schedule. Every move is assumed correct on your word: because "
        "(required and nonempty) says why the ordering holds, and the answer repeats it. kind rollback takes the last "
        "change back.",
    ),
    "list_kernels": ToolDef(
        phases(Phase.KERNELS),
        NoArgs,
        "Every kernel with its device, its arguments, its status (untouched, edited or done) and the last time "
        "write_kernel or time_kernel measured.",
        Effect.READ,
    ),
    "focus_kernel": ToolDef(
        phases(Phase.KERNELS),
        KernelName,
        "Make one kernel the only one you work on: answers its files, one per translation unit, and its read-only "
        "contract (entry, arguments, oracle tolerance, what may change). write_kernel, time_kernel and done_kernel "
        "act on the kernel in focus.",
    ),
    "write_kernel": ToolDef(
        phases(Phase.KERNELS),
        WriteKernel,
        "Replace units of the kernel in focus. They are built, checked against the kernel's oracle and linked only "
        "when they match (status unchecked: it has no oracle, so it is linked and the whole program checks it). "
        "Answers the kernel's time before and after, and the kernels not done yet.",
        Effect.REPLACE,
    ),
    "time_kernel": ToolDef(
        phases(Phase.KERNELS),
        NoArgs,
        "Time the kernel in focus as it stands, at this run's sizes, as write_kernel times a source. Changes nothing.",
        Effect.READ,
    ),
    "done_kernel": ToolDef(
        phases(Phase.KERNELS),
        NoArgs,
        "Mark the kernel in focus done and clear the focus. Answers the next kernel no source was written for.",
    ),
    "get_performance": ToolDef(
        phases(Phase.ANY),
        GetPerformance,
        "Check the program as it stands, or time it. By default (measure correctness) it is built and run once at the "
        "small check sizes, answering only whether it is correct. measure half adds the whole-program time, "
        "offloading and per-kernel times at half this run's sizes, refused with the bench's reason when it cannot "
        "scale this kernel down (the get_cpf answer states whether it is available for this kernel). measure full "
        "times them at this run's sizes, as score grades it. Work on the kernel with the largest share first. Kernels "
        "are built with one fixed configuration, so two measurements with the same measure and sizes compare. "
        "finalize's compiler sweep makes the graded library faster than any of them. A half call waits for a device "
        "slot but stays short. A full call takes minutes on the first one. Kernels a move left unchanged are not "
        "measured again, and an unchanged timed program answers at once. A correct program more than "
        f"{ROLLBACK_SLOWDOWN}% slower than the fastest one measured with the same measure is rolled back to that one "
        "(the answer says how many changes). Either measure's guard restores the program to its own fastest version, "
        "so no measured program is lost to a slower one measured the same way. Measure only when you want to keep the "
        "result. score grades full.",
    ),
    "applied_moves": ToolDef(
        phases(Phase.ANY),
        NoArgs,
        "Every change this program holds, in order: moves, defaults, scopes, kernels.",
        Effect.READ,
    ),
    "finalize": ToolDef(
        phases(Phase.ANY),
        NoArgs,
        "Build the program as one library in the bench C ABI.",
        # ADD, not READ: the library is written into the folder the judge and the agent share.
    ),
}

ApplyMoves.model_rebuild()


class ToolText(pydantic.BaseModel):
    """One entry of a ``TACTICS_TOOL_TEXTS`` TOML file as a table: the tool's description and descriptions of its
    arguments by name."""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True, strict=True)

    description: str | None = None
    args: dict[str, str] = pydantic.Field(default_factory=dict)


#: A ``TACTICS_TOOL_TEXTS`` file: per tool, a description string or a :class:`ToolText` table.
TOOL_TEXTS_FILE: pydantic.TypeAdapter[dict[str, str | ToolText]] = pydantic.TypeAdapter(dict[str, str | ToolText])


def load_tool_texts(path: Path) -> dict[str, ToolText]:
    """Read tool description overrides from ``path`` (YAML).

    :raises FileNotFoundError: ``path`` does not exist.
    :raises ValueError: The file names an unknown tool or holds an entry of another shape."""
    if not path.is_file():
        raise FileNotFoundError(f"{TOOL_TEXTS_ENV}: {path} does not exist")
    try:
        entries = TOOL_TEXTS_FILE.validate_python(yaml.safe_load(path.read_text(encoding="utf-8")))
    except pydantic.ValidationError as err:
        raise ValueError(f"{TOOL_TEXTS_ENV}: {path}: {err}") from err
    unknown = sorted(set(entries) - set(TOOLS))
    if unknown:
        raise ValueError(f"{TOOL_TEXTS_ENV}: unknown tool {unknown}; tools: {sorted(TOOLS)}")
    return {name: ToolText(description=entry) if isinstance(entry, str) else entry for name, entry in entries.items()}


def tool_texts_file() -> str:
    """The file :data:`TOOL_TEXTS_ENV` names in this process, ``""`` when unset."""
    return os.environ.get(TOOL_TEXTS_ENV, "").strip()


def tool_texts(configured: str) -> dict[str, ToolText]:
    """Tool description overrides of the file ``configured``, or empty when it is ``""``."""
    return load_tool_texts(Path(configured)) if configured else {}


def without_move_texts(schema: dict[str, Any]) -> dict[str, Any]:
    """``schema`` without the descriptions of :class:`ApplyMove`'s fields, wherever it holds them: at the top or in
    its ``$defs``."""
    for part in (schema, *schema.get("$defs", {}).values()):
        if part.get("title") == ApplyMove.__name__:
            part["properties"] = {
                name: {key: value for key, value in field.items() if key != "description"}
                for name, field in part["properties"].items()
            }
    return schema


def overridden_schema(name: str, tool: ToolDef, arg_texts: dict[str, str]) -> dict[str, Any]:
    """``tool.args`` JSON schema (without apply_move's argument texts unless ``tool.move_texts``) with any argument
    descriptions in ``arg_texts`` replaced."""
    schema = tool.args.model_json_schema()
    if not tool.move_texts:
        schema = without_move_texts(schema)
    if not arg_texts:
        return schema
    properties = schema.get("properties")
    if not isinstance(properties, dict):
        raise ValueError(f"{TOOL_TEXTS_ENV}: {name!r} has no arguments to override")
    unknown = sorted(set(arg_texts) - set(properties))
    if unknown:
        raise ValueError(f"{TOOL_TEXTS_ENV}: unknown arguments {unknown} for tool {name!r}")
    for arg, text in arg_texts.items():
        properties[arg] = {**properties[arg], "description": text}
    return schema


def mcp_tools(served: Collection[str], texts: str | None = None) -> list[dict[str, Any]]:
    """The tools of ``served`` as MCP lists them: the input schema from the arguments' pydantic model, the hints from
    the effect. Every call reaches only the caller's own session, so no tool is open-world. ``texts`` is the file of
    description overrides (``""``: none), by default the one this process's :data:`TOOL_TEXTS_ENV` names."""
    overrides = tool_texts(tool_texts_file() if texts is None else texts)
    listed: list[dict[str, Any]] = []
    for name, tool in TOOLS.items():
        if name not in served:
            continue
        override = overrides.get(name, ToolText())
        arg_texts = override.args
        description = tool.description if override.description is None else override.description
        listed.append(
            {
                "name": name,
                "description": f"[{tool.label}] {description}",
                "inputSchema": overridden_schema(name, tool, arg_texts),
                "annotations": {
                    "readOnlyHint": tool.effect is Effect.READ,
                    "destructiveHint": tool.effect is Effect.REPLACE,
                    "idempotentHint": tool.effect is Effect.READ,
                    "openWorldHint": False,
                },
            }
        )
    return listed
