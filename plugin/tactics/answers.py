# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Render the answers of ``submit``, ``score`` and ``profile`` as short lines.

The agent image has no DaCe and no Tactics, so this module uses the standard library only. ``judge_answers.py`` renders
the other tools."""

import contextlib
import json
from collections.abc import Collection, Mapping, Sequence
from typing import Any

#: Significant digits a measured number keeps: timings repeat to about 1%, so more digits are noise.
DIGITS = 3
#: Below this absolute value a plain number keeps its exponent: ``1e-05`` reads better than ``0.00001``.
PLAIN_MIN = 1e-4
#: At or above this absolute value a plain number prints without an exponent: ``1e+15`` reads as digits.
PLAIN_MAX = 1e15
#: A duration prints in the largest unit it reaches at least one of.
UNIT_MIN = 1.0
#: The ``score`` fields its first line prints, in this order.
SCORE_HEAD = ("speedup", "correct", "build_ok", "timed_out")
#: Fields of a grade, and of its cells, that say how the judge grades. No answer carries them.
PROTOCOL = ("grading_protocol", "seed_nonce", "timing_reduction", "baseline_policy")
#: All of a grade that ``submit`` answers, whatever the judge sent.
VERDICT = ("correct", "request_id", "build_log", "judge_fault")
#: The ``score`` fields its line of other fields leaves out: printed in their own places, or not at all.
SCORE_OWN = (*SCORE_HEAD, *PROTOCOL, "detail", "cells")
#: Seconds per unit of a time field, by the suffix its name ends with.
TIME_UNITS = {"_ns": 1e-9, "_us": 1e-6, "_ms": 1e-3}
#: Fields that hold a map of times in a unit their name does not say.
TIME_MAPS = {"baselines": 1e-9}
#: The units a time is printed in, largest first: each with its size in seconds.
PRINTED_UNITS = (("s", 1.0), ("ms", 1e-3), ("us", 1e-6), ("ns", 1e-9))
#: ``score`` fields the agent already has: the task prompt names the kernel.
GIVEN = ("kernel",)
#: ``score``'s counts of hidden inputs, which say nothing when there were none.
HIDDEN = ("hidden_correct", "hidden_passed", "hidden_total")
#: Measured fields the bench sends as a JSON object inside a string (a cell's shape); only these are unpacked.
JSON_FIELDS = ("shape",)


def unset_measurement(value: object) -> bool:
    """Whether a measured field says nothing: unset, or an empty string or collection. False and 0 are measurements."""
    return value is None or value in ("", [], {}, ())


def number(value: float) -> str:
    """``value`` at :data:`DIGITS` significant digits, without an exponent where one is not needed."""
    text = f"{value:.{DIGITS}g}"
    return text if "e" not in text or abs(value) < PLAIN_MIN or abs(value) >= PLAIN_MAX else f"{float(text):.0f}"


def duration(seconds: float) -> str:
    """A time in its largest fitting unit at :data:`DIGITS` digits: ``0.893s`` reads ``893ms``."""
    for unit, size in PRINTED_UNITS:
        scaled = float(f"{seconds / size:.{DIGITS}g}")
        if abs(scaled) >= UNIT_MIN or unit == "ns":
            return f"{number(scaled)}{unit}"
    raise AssertionError("unreachable: the last unit always prints")


def plain(value: object) -> str:
    """A measured value without quotes: numbers rounded, a map as ``key:value,...``, a list as ``[a,b]``."""
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, float):
        return number(value)
    if isinstance(value, dict):
        return ",".join(f"{key}:{plain(item)}" for key, item in value.items())
    if isinstance(value, (list, tuple)):
        return f"[{','.join(map(plain, value))}]"
    return str(value)


def measured(name: str, value: object) -> tuple[str, str]:
    """The name and text of a measured field. A time loses the unit in its name and gains it in its value."""
    if name in JSON_FIELDS and isinstance(value, str):
        with contextlib.suppress(json.JSONDecodeError):
            value = json.loads(value)
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        for suffix, size in TIME_UNITS.items():
            if name.endswith(suffix):
                stem = name.removesuffix(suffix)
                return (stem if stem.endswith("time") else f"{stem}_time"), duration(float(value) * size)
    if name in TIME_MAPS and isinstance(value, dict):
        size = TIME_MAPS[name]
        return name, ",".join(f"{key}:{duration(float(item) * size)}" for key, item in value.items())
    return name, plain(value)


def fields(record: Mapping[str, Any], skip: Collection[str] = ()) -> list[str]:
    """The measured fields of ``record`` as sorted ``name=value``. A value with spaces gets its own line at the end."""
    pairs = [
        measured(name, value)
        for name, value in sorted(record.items())
        if name not in skip and not unset_measurement(value)
    ]
    inline = [f"{name}={text}" for name, text in pairs if not any(char.isspace() for char in text)]
    own = [f"{name}: {text}" for name, text in pairs if any(char.isspace() for char in text)]
    return [" ".join(inline), *own] if inline else own


def cell_text(text: str) -> str:
    """A table cell: a ``|`` in it would end the cell, so it reads ``/``."""
    return text.replace("|", "/")


def table(
    title: str, records: Sequence[Mapping[str, Any]], lead: tuple[str, ...], skip: Collection[str] = ()
) -> list[str]:
    """``records`` as a markdown table under ``title:``. A value all records share moves to the title. A missing value
    reads ``-``."""
    rows = [
        dict(
            measured(name, value) for name, value in record.items() if name not in skip and not unset_measurement(value)
        )
        for record in records
    ]
    names = {name for row in rows for name in row}
    shared = {
        name: rows[0][name]
        for name in sorted(names)
        if len(rows) > 1 and name not in lead and all(row.get(name) == rows[0].get(name) for row in rows)
    }
    columns = [name for name in lead if name in names] + sorted(names - set(lead) - set(shared))
    head = " ".join([f"{title}:", *(f"{name}={text}" for name, text in shared.items())])
    return [
        head,
        f"| {' | '.join(columns)} |",
        f"|{'|'.join(' --- ' for column in columns)}|",
        *(f"| {' | '.join(cell_text(row.get(name, '-')) for name in columns)} |" for row in rows),
    ]


def failed(answer: Mapping[str, Any]) -> bool:
    """Whether ``answer`` is an error, which always reaches the agent as it came."""
    return answer.get("ok") is False or ("error" in answer and not answer.get("text"))


def score_skip(answer: Mapping[str, Any]) -> tuple[str, ...]:
    """The ``score`` fields its other-fields line leaves out."""
    hidden = HIDDEN if not answer.get("hidden_total") else ()
    return (*SCORE_OWN, *GIVEN, *hidden)


def score_answer(answer: dict[str, Any]) -> dict[str, Any]:
    """The grade as lines: speedup and correctness, detail, other fields, then a table of cells. Protocol fields and
    zero hidden counts are left out."""
    if failed(answer) or not {"speedup", "cells"} & answer.keys():
        return answer
    text = [" ".join(f"{name}={plain(answer[name])}" for name in SCORE_HEAD if name in answer)]
    if answer.get("detail"):
        text.append(f"detail: {answer['detail']}")
    text += fields(answer, score_skip(answer))
    cells = answer.get("cells") or []
    if cells:
        # what the grade's own fields already say is left out of each cell
        same = {name for name in answer if all(name in cell and cell[name] == answer[name] for cell in cells)}
        text += table("cells", cells, ("label",), same | set(PROTOCOL))
    beside = {name: answer[name] for name in GIVEN if name in answer}
    return {**beside, "text": "\n".join(line for line in text if line)}


def submit_answer(answer: dict[str, Any]) -> dict[str, Any]:
    """The :data:`VERDICT` fields alone, even when the judge sends the whole grade."""
    if failed(answer) or "correct" not in answer:
        return answer
    return {name: answer[name] for name in VERDICT if name in answer}


def profile_answer(answer: dict[str, Any]) -> dict[str, Any]:
    """The scalar fields, then the ``text`` of the report. A run at ``ranks`` gives a table of runs. Structured copies
    are left out. Other answers pass unchanged."""
    runs = answer.get("runs")
    if failed(answer) or not (isinstance(answer.get("text"), str) or isinstance(runs, list)):
        return answer
    scalars = {
        name: value
        for name, value in answer.items()
        if name != "text" and name not in GIVEN and not isinstance(value, (dict, list))
    }
    body = table("runs", runs, ("ranks",)) if isinstance(runs, list) else [answer["text"]]
    return {"text": "\n".join([*fields(scalars), *body])}
