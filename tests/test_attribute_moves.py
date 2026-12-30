# Copyright 2021 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``scripts/attribute_moves.py`` replays a journal one call at a time and names each call's category; it stops at the
first written kernel, whose source the record keeps only as a hash."""

import json
import pathlib
from types import SimpleNamespace
from typing import Any

import pytest
from helpers import load_script, run_script

from tactics.records import MoveStatus
from tactics.run_settings import RunSettings
from tactics.server import Reply
from tactics.session import PlaceResult

#: Two moves of two categories on jacobi_1d's canonical form as the route journals them, then a written kernel; each
#: replayed call builds and times the program, so the journal stays short.
JOURNAL = [
    ["apply_move", {"kind": "tile-for", "labels": ["for0"], "tile_sizes": [4]}],
    ["apply_move", {"kind": "vectorize-doall", "labels": ["doall6"], "lanes": [8]}],
    ["write_kernel", {"files": {"kernel_0.cpp": "sha256:00"}}],
]


@pytest.mark.e2e
def test_each_replayed_call_is_timed_and_named_by_category_up_to_the_first_written_kernel(
    tmp_path: pathlib.Path,
) -> None:
    journal, out = tmp_path / "journal.jsonl", tmp_path / "attribution.json"
    journal.write_text("".join(json.dumps(call) + "\n" for call in JOURNAL))

    run_script(
        "attribute_moves", "--journal", journal, "--kernel", "jacobi_1d", "--preset", "S",
        "--repeats", "1", "--out", out,
    )  # fmt: skip

    result = json.loads(out.read_text())
    assert [(row["index"], row["category"]) for row in result["rows"]] == [(0, "locality"), (1, "isa")]
    assert all(row["time_us"] > 0 and row["ratio"] > 0 for row in result["rows"])
    assert (result["replayed"], result["unreplayed"]) == (2, {"kernel code": 1})
    assert set(result["log_share_per_category"]) == {"locality", "isa"}


def measuring(reports: list[tuple[float, bool]]) -> Any:
    """A session stand-in whose programs measure as ``reports``, in turn."""

    def performance(*data: object, codegen: object) -> SimpleNamespace:
        time_us, correct = reports.pop(0)
        return SimpleNamespace(structured=SimpleNamespace(time_us=time_us, correct=correct, error=""))

    return SimpleNamespace(performance=performance, measured=None)


def test_a_step_that_computes_wrong_outputs_gets_no_speedup(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reproducer (never remove): a wrong program was timed and credited like a correct one."""
    sut = load_script("attribute_moves")
    moved = Reply(result=PlaceResult(status=MoveStatus.APPLIED))
    monkeypatch.setattr(sut, "answer", lambda *args, **options: moved)
    journal: list[tuple[str, dict[str, Any]]] = [
        ("apply_move", {"kind": kind, "labels": []}) for kind in ("tile-for", "vectorize-doall")
    ]

    done = sut.attribute(measuring([(100.0, True), (1.0, False), (50.0, True)]), ({}, None), journal, 1, "k", "S")

    assert [(row.correct, row.ratio) for row in done.rows] == [(False, None), (True, 2.0)]
    assert set(done.log_share_per_category) == {"isa"}
    with pytest.raises(RuntimeError, match="wrong outputs"):
        sut.attribute(measuring([(100.0, False)]), ({}, None), journal, 1, "k", "S")


def test_the_replay_session_runs_under_the_settings_of_the_run(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    """Reproducer (never remove): the replay started from the default settings, so a run whose agent began in a later
    phase was attributed against another program."""
    sut = load_script("attribute_moves")
    journal = tmp_path / "journal.jsonl"
    journal.write_text("")

    class Started(Exception):
        pass

    def start(setup: Any, codegen: object) -> None:
        raise Started(setup.settings)

    monkeypatch.setattr(sut, "start", start)
    run = ["--journal", str(journal), "--kernel", "k", "--out", str(tmp_path / "out.json")]
    with pytest.raises(Started) as started:
        sut.main([*run, "--disabled-moves", "all", "--agent-phases", "scopes", "kernels"])

    assert started.value.args[0] == RunSettings.parse(
        {"disabled_moves": ["all"], "agent_phases": ["scopes", "kernels"]}
    )
