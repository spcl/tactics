# Copyright 2021 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Attribute episode speedup across moves and move categories by replaying a journal step by step (stopping at ``write_kernel``)::

python scripts/attribute_moves.py --journal journal.jsonl --kernel jacobi_2d --preset S --out attribution.json
python scripts/attribute_moves.py --db results.db --setup <setup> --episode <id> --kernel jacobi_2d --out out.json
"""

import argparse
import math
import pathlib
from collections import defaultdict
from collections.abc import Sequence
from typing import Any

import pydantic

from tactics.bench_data import Setup
from tactics.corpus.bench import CORPUS_DATATYPE
from tactics.plugin_record import JOURNAL_LINE, SCHEMA, EpisodeRecord, JournalCall
from tactics.run_settings import RunSettings
from tactics.server import FEEDBACK_CODEGEN, answer, applied, start
from tactics.session import Codegen, Session
from tactics.stages.categories import category_of
from tactics.stages.performance import Reference

#: What the calls from the first ``write_kernel`` on are summed as.
KERNEL_CODE = "kernel code"
#: The share of a call in no category (``run_defaults``, ``set_scope``, ``rollback``).
NO_CATEGORY = "other"


class AttributedCall(pydantic.BaseModel):
    """One replayed call: the program's time after it, whether its outputs are correct (``None``: nothing to compare
    with), and its speedup over the last program not found wrong. A call that leaves a wrong program has no speedup."""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    index: int
    tool: str
    kind: str | None
    category: str
    time_us: float
    correct: bool | None
    ratio: float | None


class Attribution(pydantic.BaseModel):
    """The replayed calls and the log-share per category; ``unreplayed`` counts the calls no source replays."""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    kernel: str
    preset: str
    rows: list[AttributedCall]
    log_share_per_category: dict[str, float]
    replayed: int
    unreplayed: dict[str, int]


def journal_from_file(path: pathlib.Path) -> list[JournalCall]:
    """The route's journal file: one ``[tool, arguments]`` per line."""
    return [JOURNAL_LINE.validate_json(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def record_from_db(db: pathlib.Path, setup: str, episode: str, kernel: str) -> EpisodeRecord:
    """The episode's newest plugin record."""
    # deferred: only this way of reading needs the bench's statistics
    from hpcagent_bench.stats import plugin_records

    kept = plugin_records.load(db, setup=setup, episode=episode, plugin="tactics")
    if not kept:
        raise SystemExit(f"no tactics record of {episode} in {db}")
    version = kept[-1].record.schema_version
    if version != SCHEMA:
        raise SystemExit(f"the record of {episode} has schema {version}, this script reads {SCHEMA}")
    record = EpisodeRecord.model_validate(kept[-1].record.data)
    if record.kernel != kernel:
        raise SystemExit(f"the record of {episode} is not of kernel {kernel}")
    return record


class Measured(pydantic.BaseModel):
    """A program's best time over its measurements, their spread (worst over best) and whether each was correct."""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    time_us: float
    spread: float
    correct: bool | None


def measured(session: Session, data: tuple[dict[str, Any], Reference | None], repeats: int) -> Measured:
    times: list[float] = []
    verdicts: list[bool | None] = []
    for _ in range(repeats):
        session.measured = None  # each repeat measures anew, never the cached measurement
        report = session.performance(*data, codegen=FEEDBACK_CODEGEN).structured
        if report.time_us is None:
            raise RuntimeError(f"the program did not run: {report.error}")
        times.append(report.time_us)
        verdicts.append(report.correct)
    correct = False if False in verdicts else None if None in verdicts else True
    return Measured(time_us=min(times), spread=max(times) / min(times), correct=correct)


def attribute(
    session: Session,
    data: tuple[dict[str, Any], Reference | None],
    journal: list[JournalCall],
    repeats: int,
    kernel: str,
    preset: str,
) -> Attribution:
    """One row per replayed call and the log-share per category; the baseline is the program before the first call. The
    next program that is not wrong takes the whole speedup since the last one, as the agent may have rolled the wrong
    move back.

    :raises RuntimeError: The baseline computes wrong outputs, or a call does not replay."""
    before = measured(session, data, repeats)
    if before.correct is False:
        raise RuntimeError("the program before the first call computes wrong outputs")
    rows: list[AttributedCall] = []
    shares: dict[str, float] = defaultdict(float)
    replayed = 0
    for index, (tool, arguments) in enumerate(journal):
        if tool == "write_kernel":
            break
        reply = answer(session, tool, arguments, data, timed=False)
        if not applied(tool, reply):
            raise RuntimeError(f"call {index} ({tool} {arguments}) does not replay: {reply.error or reply.result}")
        after = measured(session, data, repeats)
        kind = arguments.get("kind")
        category = (category_of(kind) if isinstance(kind, str) else None) or NO_CATEGORY
        counted = None
        if after.correct is not False:
            ratio, noise = before.time_us / after.time_us, max(before.spread, after.spread)
            counted = 1.0 if 1 / noise <= ratio <= noise else ratio
            shares[category] += math.log(counted)
            before = after
        rows.append(
            AttributedCall(
                index=index,
                tool=tool,
                kind=kind if isinstance(kind, str) else None,
                category=category,
                time_us=after.time_us,
                correct=after.correct,
                ratio=counted,
            )
        )
        replayed += 1
    # from the first written kernel on, the record holds no source to replay: those calls go unattributed, together
    unreplayed = {KERNEL_CODE: len(journal) - replayed} if replayed < len(journal) else {}
    return Attribution(
        kernel=kernel,
        preset=preset,
        rows=rows,
        log_share_per_category=dict(shares),
        replayed=replayed,
        unreplayed=unreplayed,
    )


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--journal", type=pathlib.Path, help="the route's journal file of the episode")
    source.add_argument("--db", type=pathlib.Path, help="a results DB holding the episode's plugin record")
    parser.add_argument("--setup", default="", help="with --db: the episode's setup")
    parser.add_argument("--episode", default="", help="with --db: the episode's label")
    parser.add_argument("--kernel", required=True, help="the bench kernel the episode ran")
    parser.add_argument("--preset", default="S", help="the size preset to measure at")
    parser.add_argument("--datatype", default=CORPUS_DATATYPE, help="the graded datatype")
    parser.add_argument("--gpu", action="store_true", help="the episode ran on the GPU")
    parser.add_argument("--repeats", type=int, default=2, help="measurements per prefix; their spread is the noise")
    parser.add_argument("--out", type=pathlib.Path, required=True, help="the JSON to write")
    for name, what in (
        ("disabled-moves", "what the run switched off"),
        ("agent-phases", "the phases its agent ran"),
        ("sync-mode", "how it synchronized"),
    ):
        parser.add_argument(f"--{name}", nargs="+", default=[], help=f"with --journal: {what}; a record holds it")
    args = parser.parse_args(argv)
    if args.journal is not None:
        journal, fixed = journal_from_file(args.journal), vars(args)
    else:
        record = record_from_db(args.db, args.setup, args.episode, args.kernel)
        journal, fixed = record.journal, record.model_dump()
    setup = Setup(
        kernel=args.kernel,
        preset=args.preset,
        datatype=args.datatype,
        gpu=args.gpu,
        settings=RunSettings.parse({name: fixed[name] for name in ("disabled_moves", "agent_phases", "sync_mode")}),
    )
    session, inputs, reference = start(setup, codegen=Codegen.FIRST)
    result = attribute(session, (inputs, reference), journal, args.repeats, args.kernel, args.preset)
    args.out.write_text(result.model_dump_json(indent=2), "utf-8")
    print(f"{result.replayed} of {len(journal)} calls replayed -> {args.out}")


if __name__ == "__main__":
    main()
