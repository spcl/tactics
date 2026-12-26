# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""What one run fixes for its session: the switched-off moves, the agent's phases, the synchronization mode, where
requests are asked and the folder of user moves."""

from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Self

import pydantic

from tactics.records import Record
from tactics.stages.categories import GROUPS, SWITCHABLE, Category, Group, MoveName, partition_known
from tactics.stages.phases import PhaseName, checked_phases
from tactics.stages.schedule import SyncMode


def names_in(sent: object) -> list[str]:
    """The names of one setting as sent, none when nothing was sent.

    :raises ValueError: It is no list."""
    if sent is None:
        return []
    if isinstance(sent, str) or not isinstance(sent, Iterable):
        raise ValueError(f"a packet setting is a list of names, got {sent!r}")
    return [str(name) for name in sent]


class RunSettings(Record):
    """One run's settings. Names are taken as their enum members, and an unknown one raises.

    :raises ValueError: A name in ``disabled`` cannot be switched off, one in ``phases`` or ``requests_at`` is no
        phase of the mode, or ``sync_mode`` is no mode."""

    #: What is switched off: categories, move kinds and the authored moves. ``all`` stands for every category and them.
    disabled: frozenset[Category | MoveName | Group] = frozenset()
    #: How streams and synchronization are made. ``manual`` adds the ``schedule`` phase. Empty: ``auto``.
    sync_mode: SyncMode = SyncMode.AUTO
    #: The phases the agent runs, in order. None named: every phase of the mode.
    phases: tuple[PhaseName, ...] = pydantic.Field(default=(), validate_default=True)
    #: The phase that ``advance_phase`` enters only after a transformation request, or a reason for none, in the phase
    #: before it. ``None``: never asked.
    requests_at: PhaseName | None = None
    #: The folder of user moves (``TACTICS_CATALOGUE``). ``None``: the judge's own (``catalogue_dir``).
    catalogue: Path | None = None

    @pydantic.field_validator("disabled", mode="before")
    @classmethod
    def switchable(cls, sent: object) -> frozenset[str]:
        by_name = {str(name): name for name in (*SWITCHABLE, Group.ALL)}
        wanted, unknown = partition_known(names_in(sent), by_name)
        if unknown:
            raise ValueError(f"no move category or kind to switch off {unknown}; the names are {list(by_name)}")
        return frozenset(GROUPS) if Group.ALL in wanted else frozenset(by_name[name] for name in wanted)

    @pydantic.field_validator("sync_mode", mode="before")
    @classmethod
    def known_mode(cls, name: str) -> str:
        if not name:
            return SyncMode.AUTO
        if name not in tuple(SyncMode):
            raise ValueError(f"TACTICS_SYNC_MODE is {name!r}; it takes {', '.join(SyncMode)}")
        return name

    @pydantic.field_validator("phases", mode="before")
    @classmethod
    def in_order(cls, sent: object, info: pydantic.ValidationInfo) -> tuple[PhaseName, ...]:
        return checked_phases(names_in(sent), info.data.get("sync_mode") is SyncMode.MANUAL)

    @pydantic.field_validator("requests_at", mode="before")
    @classmethod
    def phase_of_the_mode(cls, name: str | None, info: pydantic.ValidationInfo) -> PhaseName | None:
        if not name:
            return None
        (phase,) = checked_phases([name], info.data.get("sync_mode") is SyncMode.MANUAL)
        entered = info.data.get("phases", ())[1:]
        if phase not in entered:
            raise ValueError(
                f"requests_at is {phase}, which advance_phase never enters; it enters {[*map(str, entered)]}"
            )
        return phase

    @pydantic.field_validator("catalogue", mode="before")
    @classmethod
    def named(cls, folder: object) -> object:
        return folder or None

    @classmethod
    def parse(cls, fields: Mapping[str, object]) -> Self:
        """The settings a call carries: each field a list of names, those of one value at most one long.

        :raises ValueError: As the class, with the message alone, or a field is no list or names too much."""
        disabled = names_in(fields.get("disabled_moves"))
        modes = names_in(fields.get("sync_mode"))
        if len(modes) > 1:
            raise ValueError(f"TACTICS_SYNC_MODE names one mode, not {modes}")
        phases = names_in(fields.get("agent_phases"))
        single: dict[str, str] = {}
        for key in ("catalogue", "requests_at"):
            values = names_in(fields.get(key))
            if len(values) > 1:
                raise ValueError(f"{key} takes one value, got {values}")
            single[key] = values[0] if values else ""
        try:
            sent = {"disabled": disabled, "sync_mode": "".join(modes), "phases": phases, **single}
            return cls.model_validate(sent)
        except pydantic.ValidationError as err:
            raise ValueError(err.errors()[0]["msg"].removeprefix("Value error, ")) from err

    def for_bench(self) -> Self:
        """These settings with communication switched off too, unless the bench grades distributed."""
        from hpcagent_bench import config

        if config.current().mpi.grade_distributed:
            return self
        return self.model_copy(update={"disabled": self.disabled | {Category.COMMUNICATION}})
