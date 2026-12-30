# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Render the answers of the judge tools as short lines from the records of :mod:`tactics.answer_models`. Everyone
except the agent keeps the records."""

import functools
import json
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

import pydantic
from hpcagent_bench_plugins.tactics.answers import failed, fields, plain, table, unset_measurement

from tactics.answer_models import (
    BatchResult,
    Device,
    Move,
    MoveKind,
    MoveResult,
    Performance,
    PhaseStep,
    Restored,
    StepStatus,
    TuneResult,
)
from tactics.records import Record

#: What a list with nothing in it reads as.
NONE = "none"

#: The fields a move line prints first, in this order, instead of as ``name=value``.
MOVE_HEAD = ("kind", "labels")
#: The fields a result line prints in its own places.
RESULT_HEAD = ("status", "kind", "labels", "reason", "warning", "tree", "legality")
#: Answer fields the agent does not need beside the text: the tool's own name, and ``ok`` when it is true.
WRAPPER_DROP = ("tool",)
#: The ``apply_moves`` fields its first line prints after the status, in this order.
BATCH_HEAD = ("failed_at", "substep")
#: What the sizes ``tune_move`` tried read as for the program as it stands, which it tried at no size.
AS_IT_STANDS = "now"
#: The ``tune_move`` value fields its table leads with.
TUNE_LEAD = ("sizes", "status")
#: The phase tools' fields printed in their own places; the others are ``name=value`` after the status.
PHASE_OWN = ("status", "phase", "reason", "summary")


def unset_argument(value: object) -> bool:
    """Whether a move argument says nothing: as :func:`unset_measurement`, and also ``False``, a flag left off."""
    return value is False or unset_measurement(value)


def value_text(value: object) -> str:
    """``value`` as one token: a string without spaces as is, anything else as compact JSON."""
    if isinstance(value, str) and value and not any(char.isspace() for char in value):
        return value
    return json.dumps(value, separators=(",", ":"))


def extras(record: Mapping[str, Any], skip: Collection[str], defaults: Mapping[str, object]) -> list[str]:
    """The other fields of ``record`` as sorted ``name=value``, without empty and default values."""
    return [
        f"{name}={value_text(value)}"
        for name, value in sorted(record.items())
        if name not in skip and not unset_argument(value) and not (name in defaults and defaults[name] == value)
    ]


class Answer[R](Record):
    """One tool answer: the ``result``, and ``performance`` after a timed call."""

    tool: str
    result: R
    performance: Performance | None = None


def parsed[A: Record](answer: Mapping[str, Any], model: type[A]) -> A | None:
    """``answer`` as a ``model``, or ``None`` for an error, which reaches the agent as it came.

    :raises pydantic.ValidationError: The answer does not fit."""
    return None if failed(answer) else model.model_validate(answer)


def shown(record: Record) -> dict[str, Any]:
    """The fields of ``record`` the judge sent, by name."""
    return record.model_dump(exclude_unset=True)


def move_line(move: Move, defaults: Mapping[str, object]) -> str:
    """A listed move as ``apply_move`` takes it back: its kind, its labels, then each argument it was checked with."""
    return " ".join([move.kind, *move.labels, *extras(shown(move), MOVE_HEAD, defaults)])


def shaped_line(status: str, fields: Sequence[str], reason: str, warning: str | None = None) -> str:
    """A record's line: its status, then ``fields``, then ``: reason`` and ``(warning: ...)``."""
    line = " ".join([status, *fields])
    if reason:
        line = f"{line}: {reason}"
    return f"{line} (warning: {warning})" if warning else line


def result_line(result: MoveResult) -> str:
    """What a move did: its status, kind and labels, the rest as ``name=value``, then its reason and any warning."""
    fields = [result.kind, *result.labels, *extras(shown(result), RESULT_HEAD, {})]
    return shaped_line(result.status, fields, result.reason, result.warning)


def lines[T](answer: dict[str, Any], model: type[Answer[list[T]]], line: Callable[[T], str]) -> dict[str, Any]:
    """``answer`` with its list of records as one ``line`` each."""
    got = parsed(answer, model)
    if got is None:
        return answer
    return {**wrapper(answer, ("result",)), "text": "\n".join(map(line, got.result)) or NONE}


def wrapper(answer: Mapping[str, Any], rendered: Collection[str]) -> dict[str, Any]:
    """The fields that stay beside the text: all but the ``rendered`` ones, the tool name and a true ``ok``."""
    return {
        name: value
        for name, value in answer.items()
        if name not in (*rendered, *WRAPPER_DROP) and value is not None and not (name == "ok" and value is True)
    }


def moves_answer(answer: dict[str, Any], defaults: Mapping[str, object]) -> dict[str, Any]:
    """``list_moves``' answer as one move per line."""
    return lines(answer, Answer[list[Move]], lambda move: move_line(move, defaults))


def results_answer(answer: dict[str, Any]) -> dict[str, Any]:
    """``applied_moves``' answer as one move result per line."""
    return lines(answer, Answer[list[MoveResult]], result_line)


def kinds_answer(answer: dict[str, Any]) -> dict[str, Any]:
    """``list_move_kinds``' answer as one kind per line."""
    return lines(answer, Answer[list[MoveKind]], MoveKind.line)


def performance_answer(answer: dict[str, Any]) -> dict[str, Any]:
    """The performance report: hints, a table of kernels, the program and, with a GPU, the data transfers."""
    got = parsed(answer, Answer[Restored | None])
    if got is None or got.performance is None:
        return answer
    performance = got.performance
    text = [performance.hints] if performance.hints else []
    if performance.kernels:
        text += table("kernels", [shown(kernel) for kernel in performance.kernels], ("name", "device"))
    text.append(" ".join(["program", *fields(shown(performance.structured))]))
    offloading = performance.offloading
    if Device.GPU in offloading.devices.values():
        text.append(" ".join(["offloading", *fields(shown(offloading), ("transfers",))]))
        if offloading.transfers:
            transfers = [shown(transfer) for transfer in offloading.transfers]
            text += table("transfers", transfers, ("arg", "direction"))
    return {**wrapper(answer, ("performance",)), "text": "\n".join(text)}


def batch_answer(answer: dict[str, Any]) -> dict[str, Any]:
    """The status, the failed move (from 0) and why, then one line per applied move."""
    got = parsed(answer, Answer[BatchResult])
    if got is None:
        return answer
    batch = got.result
    head = [
        f"{name}={plain(value)}" for name, value in shown(batch).items() if name in BATCH_HEAD and value is not None
    ]
    text = [shaped_line(batch.status, head, batch.reason)]
    if batch.unchecked:
        text.append(f"unchecked: {batch.unchecked}")
    text += map(result_line, batch.results)
    if batch.tree:
        text.append(batch.tree)
    return {**wrapper(answer, ("result",)), "text": "\n".join(text)}


def move_answer(answer: dict[str, Any]) -> dict[str, Any]:
    """The result line, then the rewritten subtree."""
    got = parsed(answer, Answer[MoveResult])
    if got is None:
        return answer
    text = [result_line(got.result), *([got.result.tree] if got.result.tree else [])]
    return {**wrapper(answer, ("result",)), "text": "\n".join(text)}


def tune_answer(answer: dict[str, Any]) -> dict[str, Any]:
    """The move, a table of the tried values (``now`` marks the program as it stands), then the rewritten subtree."""
    got = parsed(answer, Answer[TuneResult])
    if got is None:
        return answer
    tuned = got.result
    values = [{**shown(value), "sizes": value.sizes or AS_IT_STANDS} for value in tuned.values]
    text = [" ".join([tuned.kind, *tuned.labels]), *table("values", values, TUNE_LEAD)]
    if tuned.tree:
        text.append(tuned.tree)
    return {**wrapper(answer, ("result",)), "text": "\n".join(text)}


#: The last line of the step into the kernels phase, in a packet that offers ``request_transformation``.
MISSED_MOVE = (
    "Missed a move in the structured or scoped phases? Ask with request_transformation (3+ before/after pairs)."
)


def phase_answer(answer: dict[str, Any], asks: bool = False, guides: str = "") -> dict[str, Any]:
    """A phase answer: status, fields, summary and the guide of the new phase from ``guides``. With ``asks``, a step
    into the kernels phase ends with :data:`MISSED_MOVE`."""
    got = parsed(answer, Answer[PhaseStep])
    if got is None:
        return answer
    step = got.result
    line = f"{step.status} {step.phase}"
    text = [f"{line}: {step.reason}" if step.reason else line, *fields(shown(step), PHASE_OWN)]
    if step.summary:
        text.append(step.summary)
    if step.status is StepStatus.MOVED and (guide := guide_text(step.phase, guides)):
        text.append(guide)
    if asks and step.status is StepStatus.MOVED and step.phase == "kernels":
        text.append(MISSED_MOVE)
    return {**wrapper(answer, ("result",)), "text": "\n".join(text)}


#: The tools that list moves, rendered with :func:`moves_answer`, which takes the move arguments' defaults.
MOVE_LISTS = frozenset({"list_moves", "list_scope_moves"})
#: Tool -> how its answer reaches the agent, for the tools besides :data:`MOVE_LISTS` and :data:`PHASE_TOOLS`. Any
#: other tool answers as it came.
RENDERED: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "applied_moves": results_answer,
    "apply_moves": batch_answer,
    "apply_move": move_answer,
    "tune_move": tune_answer,
    "list_move_kinds": kinds_answer,
    "get_performance": performance_answer,
}


#: The plugin's own folder, which a packet's paths are relative to.
PLUGIN_ROOT = Path(__file__).resolve().parent
#: The guides of the phases, one file each; a phase tool's answer carries the guide of the phase it reached.
PHASE_GUIDES = PLUGIN_ROOT / "prompt" / "phases"
#: The packet setting naming a folder of ``<phase>.md`` files, shown in place of :data:`PHASE_GUIDES`. It
#: reaches the judge in every call's ``params._meta`` as ``phase_guides`` (plugin.yaml ``judge_mcp.meta``).
PHASE_GUIDES_ENV = "TACTICS_PHASE_GUIDES"
#: The tools that move between phases.
PHASE_TOOLS = frozenset({"advance_phase", "undo_phase", "return_to_phase"})


def phase_guides_dir(configured: str) -> Path:
    """The guide folder ``configured``, relative to the plugin folder, or :data:`PHASE_GUIDES` when empty.

    :raises ValueError: It lies outside the plugin's folder: a call names it, and the judge reads it.
    :raises FileNotFoundError: It is no folder."""
    if not configured:
        return PHASE_GUIDES
    directory = (PLUGIN_ROOT / configured).resolve()
    if not directory.is_relative_to(PLUGIN_ROOT):
        raise ValueError(f"the packet's {PHASE_GUIDES_ENV} {configured} is not below the plugin's folder")
    if not directory.is_dir():
        raise FileNotFoundError(f"{PHASE_GUIDES_ENV}: {directory} is not a directory")
    return directory


@functools.lru_cache
def guide_text(phase: str, guides: str = "") -> str | None:
    """The guide of ``phase`` from ``guides`` or the shipped folder. ``None`` when the shipped folder has none.

    :raises FileNotFoundError: The named folder has no guide of ``phase``. The shipped one never replaces it."""
    directory = phase_guides_dir(guides)
    guide = directory / f"{phase}.md"
    if guide.is_file():
        return guide.read_text(encoding="utf-8")
    if directory != PHASE_GUIDES:
        raise FileNotFoundError(f"{PHASE_GUIDES_ENV}: {directory} has no guide of the phase {phase} ({guide.name})")
    return None


def agent_answer(
    name: str, answer: dict[str, Any], defaults: Mapping[str, object], guides: str = "", asks: bool = False
) -> dict[str, Any]:
    """The answer of tool ``name`` as the agent reads it. ``guides`` names the guide folder and ``asks`` adds the
    missed-move question to ``advance_phase``.

    :raises ValueError: The answer does not fit the model of the tool."""
    try:
        if name in PHASE_TOOLS:
            return phase_answer(answer, asks and name == "advance_phase", guides)
        if name in MOVE_LISTS:
            return moves_answer(answer, defaults)
        render = RENDERED.get(name)
        return answer if render is None else render(answer)
    except pydantic.ValidationError as err:
        raise ValueError(f"{name}: the judge's answer does not fit its model: {err}") from err
