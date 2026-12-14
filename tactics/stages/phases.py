# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tactics' phases, owned by Tactics (``docs/phases.md``). Phase 1, the canonical parallel form, runs once
when the session starts and has no way back. The agent then works through four phases in order:

1. ``structured``: moves on the whole program (fusion, tiling, layouts, precision of arrays, ...);
2. ``scopes``: which parts of the program become kernels, and where they run;
3. ``schedule``: only with ``TACTICS_SYNC_MODE=manual``, the GPU streams and the synchronization of the kernels
   (:mod:`tactics.stages.schedule`);
4. ``scoped``: moves inside the kernels (schedules, vectorization, staging, library implementations, ...);
5. ``kernels``: each kernel's code and its compiler configuration.

A packet names the phases the agent runs; every other phase runs its default when the agent passes it.
``next_phase`` leaves a phase; ``prev_phase`` takes the current phase back completely, to the program as the agent
left the phase before; ``goto_phase`` does that until the phase named."""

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
