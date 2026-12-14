# Copyright 2021 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The plugin record of an episode (``docs/plugin-record.md``): its shape, written by the judge route for an agent and
by the tuner columns for themselves. No bench import: each writer passes the bench's own ``keep``."""

import hashlib
from collections.abc import Callable, Sequence
from typing import Any

import pydantic

#: The record's file name in the episode's ``plugin_records`` folder, and the schema version of its shape.
PLUGIN = "tactics"
#: 2 (2026-11-23): the same shape, but a journal's labels follow labels that only grow: after ``rewind`` a label the
#: kernel phase handed out is never handed out again. A version-1 journal replays with
#: ``Session.reissue_dropped_labels``.
SCHEMA = 2
#: The versions whose journals name labels as a rollback left them reissued.
REISSUING_SCHEMAS = frozenset({1})


#: One change of the journal: the tool's name and its arguments (``[tool, arguments]`` in JSON).
JournalCall = tuple[str, dict[str, Any]]
#: A journal line as the judge route writes and reads it.
JOURNAL_LINE: pydantic.TypeAdapter[JournalCall] = pydantic.TypeAdapter(JournalCall)


class CallEntry(pydantic.BaseModel):
    """One call as the record counts it, without its arguments (``docs/plugin-record.md``). A record written before a
    field existed lacks it: the field's default reads it."""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    tool: str
    kind: str | None = None
    family: str | None = None
    status: str
    refusal: str = ""
    forced: bool = False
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
    """The record of an episode so far (``docs/plugin-record.md``). ``reference`` says whether the reference column
    replayed reference moves, ``None`` for every other column. ``disabled_families`` are the move families the run
    switched off. ``truncated`` is written only when true."""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    kernel: str
    disabled_families: list[str]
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
    reference: bool | None = None,
    families: Sequence[str] = (),
) -> EpisodeRecord:
    """The record of an episode so far."""
    return EpisodeRecord(
        kernel=kernel,
        disabled_families=sorted(families),
        reference=reference,
        calls=list(calls),
        journal=list(journal),
        first_write_kernel=next((call.index for call in calls if call.tool == "write_kernel"), None),
        final=Final(kernels=kernels),
    )


def keep_capped(keep: Callable[[pydantic.JsonValue], object], record: EpisodeRecord) -> None:
    """``keep(record)``; over the bench's cap, again without the calls that changed nothing, marked ``truncated``. The
    journal is never shortened. The calls that changed something, applied or failed, stay: a truncated record still
    replays the program.

    :raises ValueError: The record is over the cap even so."""
    try:
        keep(record.data())
    except ValueError:
        calls = [call for call in record.calls if call.status != "ok"]
        keep(record.model_copy(update={"calls": calls, "truncated": True}).data())
