# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Move families: fixed sets of move kinds a run can switch off as a whole, and the unit the replay attribution sums
a run's speedup by. The table is the single source; a test keeps it in step with the move kinds."""

import enum
from collections.abc import Iterable

#: Every family and its move kinds. ``rollback`` belongs to none and is never switched off.
FAMILIES: dict[str, frozenset[str]] = {
    "fusion": frozenset({"for-fusion", "doall-fusion", "snapshot-reads"}),
    "fission": frozenset({"for-fission", "doall-fission", "subgraph-fission", "split-doall"}),
    "interchange": frozenset({"interchange-doall-doall", "interchange-doall-for", "interchange-for-doall"}),
    "shape": frozenset({"flatten-doalls", "unflatten-doall", "doall-to-for", "for-to-doall"}),
    "tiling": frozenset({"tile-doall", "tile-for", "untile-doall", "untile-for"}),
    "hoisting": frozenset(
        {
            "hoist-invariant-code",
            "sink-invariant-code",
            "hoist-invariant-guard",
            "sink-invariant-guard",
            "drop-implied-guard",
        }
    ),
    "specialize": frozenset(
        {
            "propagate-config",
            "specialize-symbol",
            "compress-indices",
            "compress-indices-assumed",
            "unroll-for",
            "unroll-doall",
        }
    ),
    "library": frozenset(
        {"lib-before", "lib-after", "lib-into", "split-blocking", "inline-library", "set-library-implementation"}
    ),
    "layout": frozenset({"relayout", "lift-transient", "privatize-transient", "set-lifetime"}),
    "precision": frozenset({"set-fp-mode", "change-precision"}),
    "vectorize": frozenset({"vectorize-doall"}),
    "schedule": frozenset(
        {
            "set-schedule-cpu",
            "set-schedule-gpu",
            "stage-loads-shared",
            "copy-to-tma",
            "set-pipeline-depth",
            "persistent-kernel",
        }
    ),
    "wavefront": frozenset({"skew-wavefront"}),
    # the moves of the catalogue (``tactics.stages.authored``): their kinds are known only when a session loads it
    "authored": frozenset(),
}

#: The move kinds no family holds, which every run keeps: ``rollback``, and the placement of kernels (the ``run-on-*``
#: moves of the scopes phase), which a run without moves still makes.
FAMILY_FREE: frozenset[str] = frozenset(
    {"rollback", "run-on-cpu", "run-on-gpu", "run-on-cpu-persistent", "run-on-gpu-persistent"}
)

#: The move kinds that act only on a kernel placed on the GPU: a session without a GPU target lists none of them.
GPU_ONLY: frozenset[str] = frozenset(
    {
        "run-on-gpu",
        "run-on-gpu-persistent",
        "set-schedule-gpu",
        "stage-loads-shared",
        "copy-to-tma",
        "set-pipeline-depth",
    }
)

#: The GPU-only move kinds whose hardware exists on the CUDA backend alone: a HIP session offers none of them (the TMA
#: unit is NVIDIA's).
CUDA_ONLY: frozenset[str] = frozenset({"copy-to-tma"})


class Legality(enum.StrEnum):
    """Who answers for a move's validity: Tactics' legality check (DaCe's ``can_be_applied``, a dependence analysis or
    a refusal rule) for every input, or a fact about the inputs the agent states and Tactics cannot check."""

    CHECKED = "checked"
    ASSUMED = "assumed"


#: The legality label of every move kind; a test keeps the keys those of the move kinds. The moves of the ``authored``
#: family are assumed: a run tests them on examples, nothing checks them on the program.
#: Kinds still to come: specialize-array, which waits for the bench's constant_inputs.
LEGALITY: dict[str, Legality] = {
    "for-fusion": Legality.CHECKED,
    "doall-fusion": Legality.CHECKED,
    "snapshot-reads": Legality.CHECKED,
    "for-fission": Legality.CHECKED,
    "doall-fission": Legality.CHECKED,
    "subgraph-fission": Legality.CHECKED,
    "split-doall": Legality.CHECKED,
    "interchange-doall-doall": Legality.CHECKED,
    "interchange-doall-for": Legality.CHECKED,
    "interchange-for-doall": Legality.CHECKED,
    "flatten-doalls": Legality.CHECKED,
    "unflatten-doall": Legality.CHECKED,
    "doall-to-for": Legality.CHECKED,
    # force=true skips the write checks with a warning; the kind is checked without it
    "for-to-doall": Legality.CHECKED,
    "tile-doall": Legality.CHECKED,
    "tile-for": Legality.CHECKED,
    "untile-doall": Legality.CHECKED,
    "untile-for": Legality.CHECKED,
    "hoist-invariant-code": Legality.CHECKED,
    "sink-invariant-code": Legality.CHECKED,
    "hoist-invariant-guard": Legality.CHECKED,
    "sink-invariant-guard": Legality.CHECKED,
    "drop-implied-guard": Legality.CHECKED,
    # both dispatch at run time between the rewritten body and the program as it was
    "propagate-config": Legality.CHECKED,
    "compress-indices": Legality.CHECKED,
    # no check and no other body: that every index fits the narrow type is a fact about the inputs the agent states
    "compress-indices-assumed": Legality.ASSUMED,
    # one value and no body for any other: valid only if the argument has that value on every call
    "specialize-symbol": Legality.ASSUMED,
    "unroll-for": Legality.CHECKED,
    "unroll-doall": Legality.CHECKED,
    "lib-before": Legality.CHECKED,
    "lib-after": Legality.CHECKED,
    "lib-into": Legality.CHECKED,
    "split-blocking": Legality.CHECKED,
    "inline-library": Legality.CHECKED,
    "set-library-implementation": Legality.CHECKED,
    "relayout": Legality.CHECKED,
    "lift-transient": Legality.CHECKED,
    "privatize-transient": Legality.CHECKED,
    "set-lifetime": Legality.CHECKED,
    # the results change within rounding and nothing checks them when the move applies (only a later oracle check at
    # the check sizes does): staying within the task's tolerance is a fact about the inputs the agent states
    "set-fp-mode": Legality.ASSUMED,
    "change-precision": Legality.ASSUMED,
    "vectorize-doall": Legality.CHECKED,
    "set-schedule-cpu": Legality.CHECKED,
    "set-schedule-gpu": Legality.CHECKED,
    "stage-loads-shared": Legality.CHECKED,
    "copy-to-tma": Legality.CHECKED,
    "set-pipeline-depth": Legality.CHECKED,
    "persistent-kernel": Legality.CHECKED,
    "skew-wavefront": Legality.CHECKED,
    "rollback": Legality.CHECKED,
    "run-on-cpu": Legality.CHECKED,
    "run-on-gpu": Legality.CHECKED,
    "run-on-cpu-persistent": Legality.CHECKED,
    "run-on-gpu-persistent": Legality.CHECKED,
}

#: Move kind -> the kind that takes it back on the rows it made; symmetric, and a kind may be its own inverse. Left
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

#: The name that stands for every family.
ALL = "all"

#: The family of canonicalization's fusion stage, which the default moves run.
DEFAULT_MOVES_FAMILY = "fusion"
#: The family of the wavefront skew, which the default moves run before the fusion stage.
WAVEFRONT_FAMILY = "wavefront"


def family_of(kind: str) -> str | None:
    """The family of move ``kind``; ``None`` for one in no family (``rollback``)."""
    return next((name for name, kinds in FAMILIES.items() if kind in kinds), None)


def partition_known(names: Iterable[str], valid: Iterable[str]) -> tuple[frozenset[str], list[str]]:
    """``names`` as a set, and the sorted names no collection in ``valid`` holds."""
    wanted = frozenset(names)
    return wanted, sorted(set(wanted) - set(valid))


def checked_families(names: Iterable[str]) -> frozenset[str]:
    """``names`` as families, :data:`ALL` expanded.

    :raises ValueError: A name is no family."""
    wanted, unknown = partition_known(names, (*FAMILIES, ALL))
    if ALL in wanted:
        return frozenset(FAMILIES)
    if unknown:
        raise ValueError(f"no move family {unknown}; families are {[*FAMILIES, ALL]}")
    return wanted


def switched_off(kind: str, disabled: frozenset[str]) -> str | None:
    """The disabled family ``kind`` belongs to, or ``None`` when the kind may run."""
    family = family_of(kind)
    return family if family in disabled else None
