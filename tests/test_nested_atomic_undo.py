# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""A change made inside another atomic block keeps its own program for rollback. The server runs every changing tool
under one block, and ``tune_move`` and ``apply_moves`` change the program nested in it: before, every nested change
kept the outer block's program, and the change after an undo rewrote it in place."""

from pathlib import Path

import dace
from helpers import canonicalize_unfused

from tactics.answer_models import BatchStatus
from tactics.records import MoveStatus
from tactics.session import Session

N = dace.symbol("N", dace.int64, positive=True)


@dace.program
def two_doalls(x: dace.float64[N, N], y: dace.float64[N, N], z: dace.float64[N, N]) -> None:
    for i, j in dace.map[0:N, 0:N]:
        y[i, j] = 2.0 * x[i, j]
    for i, j in dace.map[0:N, 0:N]:
        z[i, j] = x[i, j] + 1.0


def session(tmp_path: Path) -> Session:
    sut = Session(two_doalls.to_sdfg(simplify=True), work_dir=str(tmp_path), sizes={"N": 32})
    canonicalize_unfused(sut)
    return sut


def doalls(sut: Session) -> list[str]:
    """The top-level doall rows, in label order."""
    rows = sut.row_index().items()
    return sorted(
        label
        for label, (obj, state) in rows
        if isinstance(obj, dace.nodes.MapEntry) and state is not None and state.entry_node(obj) is None
    )


def test_apply_and_undo_twice_in_one_block_ends_where_it_started(tmp_path: Path) -> None:
    sut = session(tmp_path)
    first = doalls(sut)[0]
    before = sut.sdfg.hash_sdfg()
    with sut.atomic():
        for sizes in ([4, 4], [8, 8], [16, 16]):
            assert sut.apply_move("tile-doall", [first], tile_sizes=sizes).status is MoveStatus.APPLIED, sizes
            sut.undo()
            assert first in sut.row_index(), f"{first} lost after undoing tile size {sizes}"
            assert sut.sdfg.hash_sdfg() == before, f"undo of tile size {sizes} left a changed program"


def test_rollback_after_a_batch_in_a_block_takes_back_its_last_move(tmp_path: Path) -> None:
    sut, only_first = session(tmp_path), session(tmp_path / "ref")
    first, second = doalls(sut)
    assert only_first.apply_move("tile-doall", [first], tile_sizes=[4, 4]).status is MoveStatus.APPLIED
    with sut.atomic():
        batch = sut.apply_moves(
            [
                {"kind": "tile-doall", "labels": [first], "tile_sizes": [4, 4]},
                {"kind": "tile-doall", "labels": [second], "tile_sizes": [4, 4]},
            ]
        )
    assert batch.status == BatchStatus.APPLIED, batch
    sut.undo()
    assert sut.sdfg.hash_sdfg() == only_first.sdfg.hash_sdfg(), "rollback did not take back exactly the last move"
