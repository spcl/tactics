# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The move table: one row per move kind with its category, device, reach, backend and legality. A run switches
moves off by category or by kind, and the replay attribution sums a run's speedup by category."""

import enum
from collections.abc import Iterable
from dataclasses import dataclass


class Category(enum.StrEnum):
    """What a move changes."""

    #: The amount of work.
    ALGORITHMIC = "algorithmic"
    #: Bytes per value and rounding.
    NUMERICS = "numerics"
    #: How data is stored.
    LAYOUT = "layout"
    #: Reuse and data movement.
    LOCALITY = "locality"
    #: Order of execution.
    SCHEDULE = "schedule"
    #: How work lands on hardware units.
    MAPPING = "mapping"
    #: Lowering to special instructions and units.
    ISA = "isa"
    #: Bytes over the network.
    COMMUNICATION = "communication"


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


@dataclass(frozen=True, slots=True)
class MoveRow:
    """One row of :data:`MOVES`."""

    #: ``None`` for ``rollback``.
    category: Category | None
    device: Device = Device.BOTH
    reach: Reach = Reach.BOTH
    #: The GPU backend that alone has the hardware. ``None``: every backend.
    backend: str | None = None
    legality: Legality = Legality.CHECKED
    #: Never switched off: ``rollback`` and the placement of kernels, which a run without moves still makes.
    always_on: bool = False


#: Every move kind. A test keeps the keys those of the move kinds.
#: Kinds still to come: specialize-array, which waits for the bench's constant_inputs.
MOVES: dict[str, MoveRow] = {
    "hoist-invariant-code": MoveRow(Category.ALGORITHMIC),
    "sink-invariant-code": MoveRow(Category.ALGORITHMIC),
    "hoist-invariant-guard": MoveRow(Category.ALGORITHMIC),
    "sink-invariant-guard": MoveRow(Category.ALGORITHMIC),
    "drop-implied-guard": MoveRow(Category.ALGORITHMIC),
    # both dispatch at run time between the rewritten body and the program as it was (compress-indices too)
    "propagate-config": MoveRow(Category.ALGORITHMIC, reach=Reach.PROGRAM),
    # one value and no body for any other: valid only if the argument has that value on every call
    "specialize-symbol": MoveRow(Category.ALGORITHMIC, reach=Reach.PROGRAM, legality=Legality.ASSUMED),
    "inline-library": MoveRow(Category.ALGORITHMIC),
    "set-library-implementation": MoveRow(Category.ALGORITHMIC),
    # the results change within rounding and nothing checks them when the move applies (only a later oracle check at
    # the check sizes does): staying within the task's tolerance is a fact about the inputs the agent states
    "set-fp-mode": MoveRow(Category.NUMERICS, reach=Reach.KERNEL, legality=Legality.ASSUMED),
    "change-precision": MoveRow(Category.NUMERICS, reach=Reach.PROGRAM, legality=Legality.ASSUMED),
    "relayout": MoveRow(Category.LAYOUT, reach=Reach.PROGRAM),
    "lift-transient": MoveRow(Category.LAYOUT),
    "privatize-transient": MoveRow(Category.LAYOUT),
    "set-lifetime": MoveRow(Category.LAYOUT),
    "compress-indices": MoveRow(Category.LAYOUT, reach=Reach.PROGRAM),
    # no check and no other body: that every index fits the narrow type is a fact about the inputs the agent states
    "compress-indices-assumed": MoveRow(Category.LAYOUT, reach=Reach.PROGRAM, legality=Legality.ASSUMED),
    "tile-doall": MoveRow(Category.LOCALITY),
    "untile-doall": MoveRow(Category.LOCALITY),
    "tile-for": MoveRow(Category.LOCALITY),
    "untile-for": MoveRow(Category.LOCALITY),
    "for-fusion": MoveRow(Category.LOCALITY),
    "doall-fusion": MoveRow(Category.LOCALITY),
    "snapshot-reads": MoveRow(Category.LOCALITY),
    "for-fission": MoveRow(Category.LOCALITY),
    "doall-fission": MoveRow(Category.LOCALITY),
    "subgraph-fission": MoveRow(Category.LOCALITY),
    "stage-loads-shared": MoveRow(Category.LOCALITY, device=Device.GPU, reach=Reach.KERNEL),
    "interchange-doall-doall": MoveRow(Category.SCHEDULE),
    "interchange-doall-for": MoveRow(Category.SCHEDULE),
    "interchange-for-doall": MoveRow(Category.SCHEDULE),
    "skew-wavefront": MoveRow(Category.SCHEDULE),
    # force=true skips the write checks with a warning; the kind is checked without it
    "for-to-doall": MoveRow(Category.SCHEDULE),
    "doall-to-for": MoveRow(Category.SCHEDULE),
    "split-doall": MoveRow(Category.SCHEDULE),
    "lib-before": MoveRow(Category.SCHEDULE),
    "lib-after": MoveRow(Category.SCHEDULE),
    "lib-into": MoveRow(Category.SCHEDULE),
    "set-pipeline-depth": MoveRow(Category.SCHEDULE, device=Device.GPU, reach=Reach.KERNEL),
    "run-on-cpu": MoveRow(Category.MAPPING, device=Device.CPU, reach=Reach.KERNEL, always_on=True),
    "run-on-gpu": MoveRow(Category.MAPPING, device=Device.GPU, reach=Reach.KERNEL, always_on=True),
    "run-on-cpu-persistent": MoveRow(Category.MAPPING, device=Device.CPU, reach=Reach.KERNEL, always_on=True),
    "run-on-gpu-persistent": MoveRow(Category.MAPPING, device=Device.GPU, reach=Reach.KERNEL, always_on=True),
    "persistent-kernel": MoveRow(Category.MAPPING, reach=Reach.KERNEL),
    "set-schedule-cpu": MoveRow(Category.MAPPING, device=Device.CPU, reach=Reach.KERNEL),
    "set-schedule-gpu": MoveRow(Category.MAPPING, device=Device.GPU, reach=Reach.KERNEL),
    "flatten-doalls": MoveRow(Category.MAPPING),
    "unflatten-doall": MoveRow(Category.MAPPING),
    # its ISAs are CPU ones
    "vectorize-doall": MoveRow(Category.ISA, device=Device.CPU),
    "unroll-for": MoveRow(Category.ISA),
    "unroll-doall": MoveRow(Category.ISA),
    # the TMA unit is NVIDIA's
    "copy-to-tma": MoveRow(Category.ISA, device=Device.GPU, reach=Reach.KERNEL, backend="cuda"),
    "split-blocking": MoveRow(Category.COMMUNICATION),
    "rollback": MoveRow(None, always_on=True),
}

#: Move kind -> the kind that takes it back on the rows it made. Symmetric, and a kind may be its own inverse. Left
#: out, as no exact inverse: fusion and fission (a fission splits by groups, not where a fusion joined), and
#: hoist-invariant-code and sink-invariant-code (a hoist moves every invariant statement, a sink one temporary's).
INVERSE: dict[str, str] = {
    "tile-doall": "untile-doall",
    "untile-doall": "tile-doall",
    "tile-for": "untile-for",
    "untile-for": "tile-for",
    "flatten-doalls": "unflatten-doall",
    "unflatten-doall": "flatten-doalls",
    "interchange-for-doall": "interchange-doall-for",
    "interchange-doall-for": "interchange-for-doall",
    "interchange-doall-doall": "interchange-doall-doall",
    "doall-to-for": "for-to-doall",
    "for-to-doall": "doall-to-for",
    "hoist-invariant-guard": "sink-invariant-guard",
    "lift-transient": "privatize-transient",
    "privatize-transient": "lift-transient",
    "sink-invariant-guard": "hoist-invariant-guard",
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
    row = MOVES.get(kind)
    return None if row is None else row.category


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
    row = MOVES[kind]
    if row.always_on:
        return None
    return next((name for name in (kind, row.category) if name in disabled), None)
