# Copyright 2021 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Attribute a finished run's speedup to its moves and their families by replay: the journal is replayed one call at
a time on the run's kernel, the program is measured after every prefix with the remaining phases on their defaults,
and each call's ratio to the prefix before it is its share, in the order the agent applied it. Builds only, no tokens.

    python scripts/attribute_moves.py --journal journal.jsonl --kernel jacobi_2d --preset S --out attribution.json
    python scripts/attribute_moves.py --db results.db --setup tactics-llr --episode <label> --kernel jacobi_2d \\
        --preset S --out attribution.json

The replay stops at the first ``write_kernel``: the record keeps a kernel's source as its hash, so every call from
there on is attributed together as ``kernel code``.
"""

import argparse
import math
import pathlib
from collections import defaultdict
from typing import Any

import pydantic

from tactics.build.grading import DEFAULT_DATATYPE
from tactics.plugin_record import JOURNAL_LINE, REISSUING_SCHEMAS, SCHEMA, EpisodeRecord, JournalCall
from tactics.server import FEEDBACK_CODEGEN, Setup, answer, applied, start
from tactics.session import Session
from tactics.stages.families import family_of
from tactics.stages.moves import journaled_arguments
from tactics.stages.performance import Reference

#: What the calls from the first ``write_kernel`` on are summed as.
KERNEL_CODE = "kernel code"
#: The share of a call in no family (``run_defaults``, ``set_scope``, ``rollback``).
NO_FAMILY = "other"


class AttributedCall(pydantic.BaseModel):
    """One replayed call: the program's time after it and its speedup over the program before it."""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    index: int
    tool: str
    kind: str | None
    family: str
    time_us: float
    ratio: float


class Attribution(pydantic.BaseModel):
    """The replayed calls and the log-share per family; ``unreplayed`` counts the calls no source replays."""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    kernel: str
    preset: str
    rows: list[AttributedCall]
    log_share_per_family: dict[str, float]
    replayed: int
    unreplayed: dict[str, int]


def journal_from_file(path: pathlib.Path) -> list[JournalCall]:
    """The route's journal file: one ``[tool, arguments]`` per line."""
    return [JOURNAL_LINE.validate_json(line) for line in path.read_text("utf-8").splitlines() if line.strip()]


def journal_from_db(db: pathlib.Path, setup: str, episode: str, kernel: str) -> tuple[list[JournalCall], int]:
    """The journal the episode's newest plugin record holds, and the record's schema version."""
    # deferred: only this way of reading needs the bench's statistics
    from hpcagent_bench.stats import plugin_records

    kept = plugin_records.load(db, setup=setup, episode=episode, plugin="tactics")
    if not kept:
        raise SystemExit(f"no tactics record of {episode} in {db}")
    record = EpisodeRecord.model_validate(kept[-1].record.data)
    if record.kernel != kernel:
        raise SystemExit(f"the record of {episode} is not of kernel {kernel}")
    return record.journal, kept[-1].record.schema_version


def measured(session: Session, data: tuple[dict[str, Any], Reference | None], repeats: int) -> tuple[float, float]:
    """The program's best time over ``repeats`` measurements, and their spread (worst over best)."""
    times = []
    for _ in range(repeats):
        session.measured = None  # each repeat measures anew, never the cached measurement
        report = session.performance(*data, codegen=FEEDBACK_CODEGEN).structured
        if report.time_us is None:
            raise RuntimeError(f"the program did not run: {report.error}")
        times.append(report.time_us)
    return min(times), max(times) / min(times)


def attribute(
    session: Session,
    data: tuple[dict[str, Any], Reference | None],
    journal: list[JournalCall],
    repeats: int,
    kernel: str,
    preset: str,
) -> Attribution:
    """One row per replayed call and the log-share per family; the baseline is the program before the first call."""
    before, spread_before = measured(session, data, repeats)
    rows: list[AttributedCall] = []
    shares: dict[str, float] = defaultdict(float)
    replayed = 0
    for index, (tool, arguments) in enumerate(journal):
        if tool == "write_kernel":
            break
        arguments = journaled_arguments(arguments)
        reply = answer(session, tool, arguments, data, timed=False)
        if not applied(reply):
            raise RuntimeError(f"call {index} ({tool} {arguments}) does not replay: {reply.error or reply.result}")
        after, spread_after = measured(session, data, repeats)
        ratio = before / after
        noise = max(spread_before, spread_after)
        kind = arguments.get("kind")
        family = (family_of(kind) if isinstance(kind, str) else None) or NO_FAMILY
        counted = 1.0 if 1 / noise <= ratio <= noise else ratio
        shares[family] += math.log(counted)
        rows.append(
            AttributedCall(
                index=index,
                tool=tool,
                kind=kind if isinstance(kind, str) else None,
                family=family,
                time_us=after,
                ratio=counted,
            )
        )
        before, spread_before = after, spread_after
        replayed += 1
    # from the first written kernel on, the record holds no source to replay: those calls go unattributed, together
    unreplayed = {KERNEL_CODE: len(journal) - replayed} if replayed < len(journal) else {}
    return Attribution(
        kernel=kernel,
        preset=preset,
        rows=rows,
        log_share_per_family=dict(shares),
        replayed=replayed,
        unreplayed=unreplayed,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--journal", type=pathlib.Path, help="the route's journal file of the episode")
    source.add_argument("--db", type=pathlib.Path, help="a results DB holding the episode's plugin record")
    parser.add_argument("--setup", default="", help="with --db: the episode's setup")
    parser.add_argument("--episode", default="", help="with --db: the episode's label")
    parser.add_argument("--kernel", required=True, help="the bench kernel the episode ran")
    parser.add_argument("--preset", default="S", help="the size preset to measure at")
    parser.add_argument("--datatype", default=DEFAULT_DATATYPE, help="the graded datatype")
    parser.add_argument("--gpu", action="store_true", help="the episode ran on the GPU")
    parser.add_argument("--repeats", type=int, default=2, help="measurements per prefix; their spread is the noise")
    parser.add_argument("--out", type=pathlib.Path, required=True, help="the JSON to write")
    parser.add_argument(
        "--schema",
        type=int,
        default=SCHEMA,
        help="with --journal: the plugin-record version the journal was written under (1 before 2026-11-23)",
    )
    args = parser.parse_args()
    if args.journal is not None:
        journal, schema = journal_from_file(args.journal), args.schema
    else:
        journal, schema = journal_from_db(args.db, args.setup, args.episode, args.kernel)
    session, inputs, reference = start(Setup(args.kernel, args.preset, args.datatype, args.gpu), codegen="first")
    # a version-1 journal names the labels rewind handed out again
    session.reissue_dropped_labels = schema in REISSUING_SCHEMAS
    result = attribute(session, (inputs, reference), journal, args.repeats, args.kernel, args.preset)
    args.out.write_text(result.model_dump_json(indent=2), "utf-8")
    print(f"{result.replayed} of {len(journal)} calls replayed -> {args.out}")


if __name__ == "__main__":
    main()
