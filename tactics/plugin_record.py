# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The plugin record of an episode (``docs/plugin-record.rst``): its shape, written by the judge route for an agent and
by the tuner columns for themselves. No bench import: each writer passes the bench's own ``keep``."""

import hashlib
from collections.abc import Callable, Sequence
from typing import Any

import pydantic

from tactics.run_settings import RunSettings

#: The record's file name in the episode's ``plugin_records`` folder, and the schema version of its shape.
PLUGIN = "tactics"
SCHEMA = 3

#: One change of the journal: the tool's name and its arguments (``[tool, arguments]`` in JSON).
JournalCall = tuple[str, dict[str, Any]]
#: A journal line as the judge route writes and reads it.
JOURNAL_LINE: pydantic.TypeAdapter[JournalCall] = pydantic.TypeAdapter(JournalCall)


class CallEntry(pydantic.BaseModel):
    """One call as the record counts it, without its arguments (``docs/plugin-record.rst``)."""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    tool: str
    kind: str | None = None
    category: str | None = None
    status: str
    refusal: str = ""
    forced: bool = False
    #: The forced moves in the program after the call. ``None`` when no session answered it.
    forced_moves: int | None
    phase: str = ""
    tokens: int | None = None


class LoggedCall(CallEntry):
    """A call as the call log holds it: with its place in the episode's calls."""

    index: int


class Final(pydantic.BaseModel):
    """What the finalized program has."""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    kernels: int


class EpisodeRecord(pydantic.BaseModel):
    """The record of an episode so far (``docs/plugin-record.rst``). ``reference`` says whether the reference column
    replayed reference moves, ``None`` for every other column. ``disabled_moves``, ``agent_phases`` and
    ``sync_mode`` are what the run fixed, as a call carries them (:meth:`~tactics.run_settings.RunSettings.parse`).
    ``truncated`` is written only when true."""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    kernel: str
    disabled_moves: list[str]
    agent_phases: list[str]
    sync_mode: list[str]
    reference: bool | None
    calls: list[LoggedCall]
    journal: list[JournalCall]
    first_write_kernel: int | None
    final: Final
    truncated: bool = False

    def data(self) -> pydantic.JsonValue:
        """The record as the bench keeps it."""
        dumped: pydantic.JsonValue = self.model_dump(mode="json", exclude=set() if self.truncated else {"truncated"})
        return dumped


def journal_entry(name: str, arguments: dict[str, Any]) -> JournalCall:
    """One change of the journal as the record holds it: each file of a written kernel as its SHA-256."""
    if "files" in arguments:
        files = {
            file: f"sha256:{hashlib.sha256(str(text).encode('utf-8')).hexdigest()}"
            for file, text in arguments["files"].items()
        }
        arguments = {**arguments, "files": files}
    return name, arguments


def episode_record(
    kernel: str,
    calls: Sequence[LoggedCall],
    journal: Sequence[JournalCall],
    kernels: int,
    settings: RunSettings,
    reference: bool | None = None,
) -> EpisodeRecord:
    """The record of an episode so far, which ran under ``settings``."""
    return EpisodeRecord(
        kernel=kernel,
        disabled_moves=sorted(map(str, settings.disabled)),
        agent_phases=[str(phase) for phase in settings.phases],
        sync_mode=[str(settings.sync_mode)],
        reference=reference,
        calls=list(calls),
        journal=list(journal),
        first_write_kernel=next((call.index for call in calls if call.tool == "write_kernel"), None),
        final=Final(kernels=kernels),
    )


def keep_capped(keep: Callable[[pydantic.JsonValue], object], record: EpisodeRecord) -> None:
    """``keep(record)``. Over the bench's cap, again without the calls that only read or measured, marked
    ``truncated``. The journal is never shortened, and every change stays, a refused one too.

    :raises ValueError: The record is over the cap even so."""
    try:
        keep(record.data())
    except ValueError:
        calls = [call for call in record.calls if call.status != "ok" or call.tool == "write_kernel"]
        keep(record.model_copy(update={"calls": calls, "truncated": True}).data())
