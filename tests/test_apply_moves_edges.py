# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests of ``apply_moves``' verification modes (spcl/tactics#128): a verify value the modes do not name,
a first wrong move under each mode, and a refused batch that scanned prefixes -- each must still check the program or
admit it went unchecked, and leave the session as it was.

Each names a scenario the tests of the fix itself do not carry."""

from pathlib import Path
from typing import Any, cast

import pytest
from test_apply_moves import check, counted_checks, fusions, session, tiles

from tactics.answer_models import BatchStatus, BatchSubstep
from tactics.wire import VerifyMode

#: A verify value that is none of batch, each or none, as a misconfigured or creative caller sends.
UNRECOGNIZED_VERIFY: tuple[str, ...] = ("sometimes", "BATCH", "Each", "NONE")
#: The number of moves a batch this file applies, chosen to leave prefixes to scan.
BATCH_MOVES = 2


# Reproducer: an unrecognized verify value checked nothing and the answer still said checked (spcl/tactics#128)
@pytest.mark.parametrize("bad", UNRECOGNIZED_VERIFY)
def test_an_unrecognized_verify_value_refuses_the_batch_and_applies_nothing(tmp_path: Path, bad: str) -> None:
    """The wire refuses a verify value it does not know, and the Session API does too: it must not read the value as
    ``none`` and hand on a program it never checked."""
    sut = session(tmp_path)
    before = sut.describe()

    done = sut.apply_moves(tiles(sut, BATCH_MOVES), check(), verify=cast(VerifyMode, bad))

    assert done.status == BatchStatus.REFUSED and f"not {bad!r}" in done.reason
    assert sut.describe() == before and sut.applied == []


# Reproducer: under verify each the very first move can be the wrong one (spcl/tactics#128)
def test_verify_each_names_the_first_wrong_move(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Under verify each the very first move can be the wrong one: the batch must refuse at it, not after."""
    sut = session(tmp_path)
    seen = counted_checks(sut, monkeypatch, wrong_from=0)

    done = sut.apply_moves(tiles(sut, 3), check(), verify=VerifyMode.EACH)

    assert (done.status, done.failed_at, done.substep) == (BatchStatus.REFUSED, 0, BatchSubstep.CHECK), (
        "the first wrong move is named"
    )
    assert seen == [1], "a check after the first move, the wrong one"


# Reproducer: a single-move batch has no prefix to scan, so the one move is the first wrong one (spcl/tactics#128)
def test_a_batch_of_one_wrong_move_names_it(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A single-move batch leaves no prefix to scan: the final program is the only thing checked, so the one move
    is the wrong one, and the answer must name it."""
    sut = session(tmp_path)
    seen = counted_checks(sut, monkeypatch, wrong_from=1)

    done = sut.apply_moves(tiles(sut, 1), check())

    assert (done.status, done.failed_at, done.substep) == (BatchStatus.REFUSED, 0, BatchSubstep.CHECK)
    assert seen == [1], "the whole program the one move left"


# Reproducer: a not-found label mid-batch under verify none is still refused and restored (spcl/tactics#128)
def test_a_not_found_label_mid_batch_is_refused_and_restores_even_unchecked(tmp_path: Path) -> None:
    """A batch that checks nothing (verify none) is still all or nothing: a move refused mid-batch must take back
    the moves that applied before it and leave the program as it was."""
    sut = session(tmp_path)
    before = sut.describe()
    moves: list[dict[str, Any]] = [tiles(sut, 1)[0], {"kind": "doall-fusion", "labels": ["no_such_row", "doall0"]}]

    done = sut.apply_moves(moves, check(), verify=VerifyMode.NONE)

    assert (done.status, done.failed_at, done.substep) == (BatchStatus.REFUSED, 1, BatchSubstep.APPLY)
    assert "no_such_row" in done.reason
    assert sut.describe() == before and sut.applied == []


# Reproducer: a refused batch that scanned prefixes must not spend the undo stack (spcl/tactics#128)
def test_a_refused_batch_keeps_the_undo_stack_usable(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A refused batch that scanned prefixes to name its first wrong move restores state after state; the change
    made before it must stay reachable by ``rollback`` afterwards, so the scan may not spend the undo stack."""
    sut = session(tmp_path)
    before = sut.describe()
    first = sut.apply_moves(fusions(sut), verify=VerifyMode.NONE)
    assert first.status == BatchStatus.APPLIED
    seen = counted_checks(sut, monkeypatch, wrong_from=1)

    refused = sut.apply_moves(tiles(sut, 2), check())

    assert refused.status == BatchStatus.REFUSED and refused.failed_at == 0, "the scanned prefix is named"
    sut.apply_move("rollback", [])
    assert sut.describe() == before, "the change before the refused batch comes back"
