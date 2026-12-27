# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""The journal a column without a model leaves in its plugin record."""

from pathlib import Path

import dace
from helpers import make_session

from tactics.records import MoveStatus
from tactics.server import answer
from tactics.wire import Stage
from tactics_bench import applied_journal

N = dace.symbol("N", dtype=dace.int64, positive=True)


@dace.program
def scaled_twice(a: dace.float64[N, N], b: dace.float64[N, N], c: dace.float64[N, N]) -> None:
    for i, j in dace.map[0:N, 0:N]:
        b[i, j] = 2.0 * a[i, j]
    for i, j in dace.map[0:N, 0:N]:
        c[i, j] = b[j, i] + 1.0


# Reproducer (never remove): the journal kept a move's kind and labels alone, so a tiling lost its sizes, and it called
# a scope change apply_move, which takes no such kind. No such record replayed.
def test_a_columns_journal_replays_to_the_program_it_made(tmp_path: Path) -> None:
    sut = make_session(scaled_twice, tmp_path / "made")
    first, second = (move.labels[0] for move in sut.list_moves("tile-doall"))
    assert sut.apply_move("tile-doall", [first], tile_sizes=[8, 16]).status is MoveStatus.APPLIED
    scoped = sut.set_scope([second])
    assert scoped.status is MoveStatus.APPLIED, scoped.reason
    sut.unset_scope(scoped.reason)
    sut.run_defaults(Stage.SCOPES)

    journal = applied_journal(sut)

    again = make_session(scaled_twice, tmp_path / "again")
    for tool, arguments in journal:
        reply = answer(again, tool, arguments, None, timed=False)
        assert not reply.error, f"{tool} {arguments}: {reply.error}"
    assert [tool for tool, _ in journal] == ["apply_move", "set_scope", "unset_scope", "run_defaults"]
    assert again.describe(bodies=True) == sut.describe(bodies=True)
