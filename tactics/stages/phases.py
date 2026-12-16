# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Ordered optimization phases owned by Tactics (``docs/phases.md``): ``structured``, ``scopes``, optional
``schedule`` (``TACTICS_SYNC_MODE=manual``), ``scoped``, and ``kernels``."""

import enum
from collections.abc import Iterable

from tactics.stages.families import partition_known


class PhaseName(enum.StrEnum):
    """A phase the agent can be in, in order."""

    STRUCTURED = "structured"
    SCOPES = "scopes"
    SCHEDULE = "schedule"
    SCOPED = "scoped"
    KERNELS = "kernels"


#: Every phase in order, ``schedule`` included.
PHASE_ORDER: tuple[PhaseName, ...] = tuple(PhaseName)
#: The phases of the automatic synchronization mode (``TACTICS_SYNC_MODE=auto``, the default): no ``schedule``.
AUTO_PHASE_ORDER: tuple[PhaseName, ...] = tuple(p for p in PHASE_ORDER if p is not PhaseName.SCHEDULE)


def phase_order(manual: bool) -> tuple[PhaseName, ...]:
    """The phases of a run in order: :data:`PHASE_ORDER` in the manual synchronization mode, else
    :data:`AUTO_PHASE_ORDER`."""
    return PHASE_ORDER if manual else AUTO_PHASE_ORDER


def checked_phases(names: Iterable[str], manual: bool = False) -> tuple[PhaseName, ...]:
    """``names`` as phases in their order; none named: every phase of the mode (:func:`phase_order`).

    :raises ValueError: A name is no phase, or names ``schedule`` outside the manual synchronization mode."""
    order = phase_order(manual)
    wanted, unknown = partition_known((str(name) for name in names), [phase.value for phase in PHASE_ORDER])
    if unknown:
        raise ValueError(f"no phase {unknown}; the phases are {[p.value for p in order]}")
    if not manual and PhaseName.SCHEDULE.value in wanted:
        raise ValueError("the phase schedule needs TACTICS_SYNC_MODE=manual; this run synchronizes automatically")
    return tuple(p for p in order if p.value in wanted) if wanted else order
