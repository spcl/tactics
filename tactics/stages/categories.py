# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The move table: the categories, and per move kind its device, reach, backend and legality. A run switches
moves off by category or by kind, and the replay attribution sums a run's speedup by category."""

import enum
from collections import Counter
from collections.abc import Iterable
from typing import Self

import pydantic

from tactics.records import Record


class Category(enum.StrEnum):
    """What a move changes. :data:`CATEGORIES` says it per category."""

    ALGORITHMIC = "algorithmic"
    NUMERICS = "numerics"
    LAYOUT = "layout"
    LOCALITY = "locality"
    SCHEDULE = "schedule"
    MAPPING = "mapping"
    ISA = "isa"
    COMMUNICATION = "communication"


class MoveName(enum.StrEnum):
    """Every built-in move kind."""

    HOIST_INVARIANT_CODE = "hoist-invariant-code"
    SINK_INVARIANT_CODE = "sink-invariant-code"
    HOIST_INVARIANT_GUARD = "hoist-invariant-guard"
    SINK_INVARIANT_GUARD = "sink-invariant-guard"
    DROP_IMPLIED_GUARD = "drop-implied-guard"
    PROPAGATE_CONFIG = "propagate-config"
    SPECIALIZE_SYMBOL = "specialize-symbol"
    INLINE_LIBRARY = "inline-library"
    SET_LIBRARY_IMPLEMENTATION = "set-library-implementation"
    SET_FP_MODE = "set-fp-mode"
    CHANGE_PRECISION = "change-precision"
    RELAYOUT = "relayout"
    LIFT_TRANSIENT = "lift-transient"
    PRIVATIZE_TRANSIENT = "privatize-transient"
    SET_LIFETIME = "set-lifetime"
    COMPRESS_INDICES = "compress-indices"
    COMPRESS_INDICES_ASSUMED = "compress-indices-assumed"
    TILE_DOALL = "tile-doall"
    UNTILE_DOALL = "untile-doall"
    TILE_FOR = "tile-for"
    UNTILE_FOR = "untile-for"
    FOR_FUSION = "for-fusion"
    DOALL_FUSION = "doall-fusion"
    SNAPSHOT_READS = "snapshot-reads"
    FOR_FISSION = "for-fission"
    DOALL_FISSION = "doall-fission"
    SUBGRAPH_FISSION = "subgraph-fission"
    STAGE_LOADS_SHARED = "stage-loads-shared"
    INTERCHANGE_DOALL_DOALL = "interchange-doall-doall"
    INTERCHANGE_DOALL_FOR = "interchange-doall-for"
    INTERCHANGE_FOR_DOALL = "interchange-for-doall"
    SKEW_WAVEFRONT = "skew-wavefront"
    FOR_TO_DOALL = "for-to-doall"
    DOALL_TO_FOR = "doall-to-for"
    SPLIT_DOALL = "split-doall"
    LIB_BEFORE = "lib-before"
    LIB_AFTER = "lib-after"
    LIB_INTO = "lib-into"
    SET_PIPELINE_DEPTH = "set-pipeline-depth"
    RUN_ON_CPU = "run-on-cpu"
    RUN_ON_GPU = "run-on-gpu"
    RUN_ON_CPU_PERSISTENT = "run-on-cpu-persistent"
    RUN_ON_GPU_PERSISTENT = "run-on-gpu-persistent"
    PERSISTENT_KERNEL = "persistent-kernel"
    SET_SCHEDULE_CPU = "set-schedule-cpu"
    SET_SCHEDULE_GPU = "set-schedule-gpu"
    FLATTEN_DOALLS = "flatten-doalls"
    UNFLATTEN_DOALL = "unflatten-doall"
    VECTORIZE_DOALL = "vectorize-doall"
    UNROLL_FOR = "unroll-for"
    UNROLL_DOALL = "unroll-doall"
    COPY_TO_TMA = "copy-to-tma"
    SPLIT_BLOCKING = "split-blocking"
    ROLLBACK = "rollback"
    #: The ``schedule`` phase's kinds, applied by its own tool and no rows of the table.
    ASSIGN_STREAM = "assign-stream"
    INSERT_SYNC = "insert-sync"
    REMOVE_SYNC = "remove-sync"


class Backend(enum.StrEnum):
    """A GPU backend."""

    CUDA = "cuda"
    HIP = "hip"


class Device(enum.StrEnum):
    """The kind of hardware a move acts on. A session without a GPU target lists no ``gpu`` move."""

    CPU = "cpu"
    GPU = "gpu"
    BOTH = "both"


class Reach(enum.StrEnum):
    """Where a move acts: on the whole program, inside or on one kernel, or either."""

    PROGRAM = "program"
    KERNEL = "kernel"
    BOTH = "both"


class Legality(enum.StrEnum):
    """Who answers for a move's validity: Tactics' legality check (DaCe's ``can_be_applied``, a dependence analysis or
    a refusal rule) for every input, or a fact about the inputs the agent states and Tactics cannot check."""

    CHECKED = "checked"
    ASSUMED = "assumed"


class MoveTraits(Record):
    """Where one move kind acts and who answers for it."""

    kind: MoveName
    device: Device = Device.BOTH
    reach: Reach = Reach.BOTH
    #: The GPU backend that alone has the hardware. ``None``: every backend.
    backend: Backend | None = None
    legality: Legality = Legality.CHECKED
    #: Never switched off: ``rollback`` and the placement of kernels, which a run without moves still makes.
    always_on: bool = False

    @pydantic.model_validator(mode="after")
    def backend_is_a_gpus(self) -> Self:
        if self.backend is not None and self.device is not Device.GPU:
            raise ValueError(f"{self.kind}: only a gpu move names a backend")
        return self


class MoveCategory(Record):
    """One category and its moves."""

    name: Category
    #: What its moves change.
    changes: str
    moves: tuple[MoveTraits, ...]


class MoveTable(Record):
    """The categories, no category and no kind twice."""

    categories: tuple[MoveCategory, ...]

    @pydantic.model_validator(mode="after")
    def listed_once(self) -> Self:
        names = [category.name for category in self.categories]
        kinds = [move.kind for category in self.categories for move in category.moves]
        twice = sorted(str(item) for item, count in Counter([*names, *kinds]).items() if count > 1)
        if twice:
            raise ValueError(f"listed twice: {twice}")
        return self


#: The one table of moves, by category.
#: Kinds still to come: specialize-array, which waits for the bench's constant_inputs.
CATEGORIES: tuple[MoveCategory, ...] = MoveTable(
    categories=(
        MoveCategory(
            name=Category.ALGORITHMIC,
            changes="The amount of work",
            moves=(
                MoveTraits(kind=MoveName.HOIST_INVARIANT_CODE),
                MoveTraits(kind=MoveName.SINK_INVARIANT_CODE),
                MoveTraits(kind=MoveName.HOIST_INVARIANT_GUARD),
                MoveTraits(kind=MoveName.SINK_INVARIANT_GUARD),
                MoveTraits(kind=MoveName.DROP_IMPLIED_GUARD),
                # both dispatch at run time between the rewritten body and the program as it was (compress-indices too)
                MoveTraits(kind=MoveName.PROPAGATE_CONFIG, reach=Reach.PROGRAM),
                # one value and no body for any other: valid only if the argument has that value on every call
                MoveTraits(kind=MoveName.SPECIALIZE_SYMBOL, reach=Reach.PROGRAM, legality=Legality.ASSUMED),
                MoveTraits(kind=MoveName.INLINE_LIBRARY),
                MoveTraits(kind=MoveName.SET_LIBRARY_IMPLEMENTATION),
            ),
        ),
        MoveCategory(
            name=Category.NUMERICS,
            changes="Bytes per value and rounding",
            moves=(
                # the results change within rounding and nothing checks them when the move applies (only a later oracle
                # check at the check sizes does): staying within the task's tolerance is a fact about the inputs the
                # agent states
                MoveTraits(kind=MoveName.SET_FP_MODE, reach=Reach.KERNEL, legality=Legality.ASSUMED),
                MoveTraits(kind=MoveName.CHANGE_PRECISION, reach=Reach.PROGRAM, legality=Legality.ASSUMED),
            ),
        ),
        MoveCategory(
            name=Category.LAYOUT,
            changes="How data is stored",
            moves=(
                MoveTraits(kind=MoveName.RELAYOUT, reach=Reach.PROGRAM),
                MoveTraits(kind=MoveName.LIFT_TRANSIENT),
                MoveTraits(kind=MoveName.PRIVATIZE_TRANSIENT),
                MoveTraits(kind=MoveName.SET_LIFETIME),
                MoveTraits(kind=MoveName.COMPRESS_INDICES, reach=Reach.PROGRAM),
                # no check and no other body: that every index fits the narrow type is a fact the agent states
                MoveTraits(kind=MoveName.COMPRESS_INDICES_ASSUMED, reach=Reach.PROGRAM, legality=Legality.ASSUMED),
            ),
        ),
        MoveCategory(
            name=Category.LOCALITY,
            changes="Reuse and data movement",
            moves=(
                MoveTraits(kind=MoveName.TILE_DOALL),
                MoveTraits(kind=MoveName.UNTILE_DOALL),
                MoveTraits(kind=MoveName.TILE_FOR),
                MoveTraits(kind=MoveName.UNTILE_FOR),
                MoveTraits(kind=MoveName.FOR_FUSION),
                MoveTraits(kind=MoveName.DOALL_FUSION),
                MoveTraits(kind=MoveName.SNAPSHOT_READS),
                MoveTraits(kind=MoveName.FOR_FISSION),
                MoveTraits(kind=MoveName.DOALL_FISSION),
                MoveTraits(kind=MoveName.SUBGRAPH_FISSION),
                MoveTraits(kind=MoveName.STAGE_LOADS_SHARED, device=Device.GPU, reach=Reach.KERNEL),
            ),
        ),
        MoveCategory(
            name=Category.SCHEDULE,
            changes="The order of execution",
            moves=(
                MoveTraits(kind=MoveName.INTERCHANGE_DOALL_DOALL),
                MoveTraits(kind=MoveName.INTERCHANGE_DOALL_FOR),
                MoveTraits(kind=MoveName.INTERCHANGE_FOR_DOALL),
                MoveTraits(kind=MoveName.SKEW_WAVEFRONT),
                # force=true skips the write checks with a warning; the kind is checked without it
                MoveTraits(kind=MoveName.FOR_TO_DOALL),
                MoveTraits(kind=MoveName.DOALL_TO_FOR),
                MoveTraits(kind=MoveName.SPLIT_DOALL),
                MoveTraits(kind=MoveName.LIB_BEFORE),
                MoveTraits(kind=MoveName.LIB_AFTER),
                MoveTraits(kind=MoveName.LIB_INTO),
                MoveTraits(kind=MoveName.SET_PIPELINE_DEPTH, device=Device.GPU, reach=Reach.KERNEL),
            ),
        ),
        MoveCategory(
            name=Category.MAPPING,
            changes="How work lands on hardware units",
            moves=(
                MoveTraits(kind=MoveName.RUN_ON_CPU, device=Device.CPU, reach=Reach.KERNEL, always_on=True),
                MoveTraits(kind=MoveName.RUN_ON_GPU, device=Device.GPU, reach=Reach.KERNEL, always_on=True),
                MoveTraits(kind=MoveName.RUN_ON_CPU_PERSISTENT, device=Device.CPU, reach=Reach.KERNEL, always_on=True),
                MoveTraits(kind=MoveName.RUN_ON_GPU_PERSISTENT, device=Device.GPU, reach=Reach.KERNEL, always_on=True),
                MoveTraits(kind=MoveName.PERSISTENT_KERNEL, reach=Reach.KERNEL),
                MoveTraits(kind=MoveName.SET_SCHEDULE_CPU, device=Device.CPU, reach=Reach.KERNEL),
                MoveTraits(kind=MoveName.SET_SCHEDULE_GPU, device=Device.GPU, reach=Reach.KERNEL),
                MoveTraits(kind=MoveName.FLATTEN_DOALLS),
                MoveTraits(kind=MoveName.UNFLATTEN_DOALL),
            ),
        ),
        MoveCategory(
            name=Category.ISA,
            changes="Lowering to special instructions and units",
            moves=(
                # its ISAs are CPU ones
                MoveTraits(kind=MoveName.VECTORIZE_DOALL, device=Device.CPU),
                MoveTraits(kind=MoveName.UNROLL_FOR),
                MoveTraits(kind=MoveName.UNROLL_DOALL),
                # the TMA unit is NVIDIA's
                MoveTraits(kind=MoveName.COPY_TO_TMA, device=Device.GPU, reach=Reach.KERNEL, backend=Backend.CUDA),
            ),
        ),
        MoveCategory(
            name=Category.COMMUNICATION,
            changes="Bytes over the network",
            moves=(MoveTraits(kind=MoveName.SPLIT_BLOCKING),),
        ),
    )
).categories

#: Move kind -> its traits, ``rollback`` (of no category) included.
MOVES: dict[str, MoveTraits] = {
    **{move.kind: move for category in CATEGORIES for move in category.moves},
    MoveName.ROLLBACK: MoveTraits(kind=MoveName.ROLLBACK, always_on=True),
}
_CATEGORY_OF: dict[str, Category] = {move.kind: category.name for category in CATEGORIES for move in category.moves}

#: Move kind -> the kind that takes it back on the rows it made. Symmetric, and a kind may be its own inverse. Left
#: out, as no exact inverse: fusion and fission (a fission splits by groups, not where a fusion joined), and
#: hoist-invariant-code and sink-invariant-code (a hoist moves every invariant statement, a sink one temporary's).
INVERSE: dict[str, MoveName] = {
    MoveName.TILE_DOALL: MoveName.UNTILE_DOALL,
    MoveName.UNTILE_DOALL: MoveName.TILE_DOALL,
    MoveName.TILE_FOR: MoveName.UNTILE_FOR,
    MoveName.UNTILE_FOR: MoveName.TILE_FOR,
    MoveName.FLATTEN_DOALLS: MoveName.UNFLATTEN_DOALL,
    MoveName.UNFLATTEN_DOALL: MoveName.FLATTEN_DOALLS,
    MoveName.INTERCHANGE_FOR_DOALL: MoveName.INTERCHANGE_DOALL_FOR,
    MoveName.INTERCHANGE_DOALL_FOR: MoveName.INTERCHANGE_FOR_DOALL,
    MoveName.INTERCHANGE_DOALL_DOALL: MoveName.INTERCHANGE_DOALL_DOALL,
    MoveName.DOALL_TO_FOR: MoveName.FOR_TO_DOALL,
    MoveName.FOR_TO_DOALL: MoveName.DOALL_TO_FOR,
    MoveName.HOIST_INVARIANT_GUARD: MoveName.SINK_INVARIANT_GUARD,
    MoveName.LIFT_TRANSIENT: MoveName.PRIVATIZE_TRANSIENT,
    MoveName.PRIVATIZE_TRANSIENT: MoveName.LIFT_TRANSIENT,
    MoveName.SINK_INVARIANT_GUARD: MoveName.HOIST_INVARIANT_GUARD,
}

#: The name that switches off everything that can be.
ALL = "all"
#: The name of the moves of a user catalogue (``tactics.stages.authored``), whose kinds only a session knows.
AUTHORED = "authored"
#: What :data:`ALL` stands for.
GROUPS: tuple[str, ...] = (*(category.value for category in Category), AUTHORED)
#: Every name a run can switch off.
SWITCHABLE: tuple[str, ...] = (*GROUPS, *(kind for kind, row in MOVES.items() if not row.always_on))


def category_of(kind: str) -> Category | None:
    """The category of move ``kind``. ``None`` for ``rollback`` and for a name that is no built-in kind."""
    return _CATEGORY_OF.get(kind)


def partition_known(names: Iterable[str], valid: Iterable[str]) -> tuple[frozenset[str], list[str]]:
    """``names`` as a set, and the sorted names no collection in ``valid`` holds."""
    wanted = frozenset(names)
    return wanted, sorted(set(wanted) - set(valid))


def checked_moves(names: Iterable[str]) -> frozenset[str]:
    """``names`` as what a run switches off (:data:`SWITCHABLE`), :data:`ALL` expanded to :data:`GROUPS`.

    :raises ValueError: A name is no category and no move kind that can be switched off."""
    wanted, unknown = partition_known(names, (*SWITCHABLE, ALL))
    if unknown:
        raise ValueError(f"no move category or kind to switch off {unknown}; the names are {[*SWITCHABLE, ALL]}")
    return frozenset(GROUPS) if ALL in wanted else wanted


def switched_off(kind: str, disabled: frozenset[str]) -> str | None:
    """The name in ``disabled`` that switches the built-in ``kind`` off, its own or its category's, or ``None`` when
    the kind may run."""
    if MOVES[MoveName(kind)].always_on:
        return None
    return next((name for name in (kind, category_of(kind)) if name in disabled), None)
