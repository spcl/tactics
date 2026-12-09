# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Batch atomicity, unknown-scope answers, the rows-made-by-last-move marker and the verify-mode refusal."""

from pathlib import Path
from typing import Any, cast

import dace
import numpy as np
import pytest

from tactics.records import MoveStatus, Refusal
from tactics.session import VERIFY_MODES, Session, VerifyMode

N = dace.symbol("N", dtype=dace.int64)
SIZE = 16


@dace.program
def three_stages(A: dace.float64[N], C: dace.float64[N]) -> None:
    tmp = np.empty_like(A)
    other = np.empty_like(A)
    for i in dace.map[0:N]:
        tmp[i] = A[i] + 1.0
    for i in dace.map[0:N]:
        other[i] = tmp[i] * 2.0
    for i in dace.map[0:N]:
        C[i] = other[i] - 3.0


def session(tmp_path: Path) -> Session:
    sut = Session(three_stages.to_sdfg(simplify=True), work_dir=str(tmp_path), sizes={"N": SIZE})
    sut.canonicalize()
    return sut


def first_fusion(sut: Session) -> dict[str, Any]:
    """The first fusion offered, as an agent passes it to apply_moves."""
    first = sut.list_moves("doall-fusion")[0]
    return {"kind": first.kind, "labels": list(first.labels)}


# Reproducer: a raising move inside a batch leaked its prefix instead of refusing whole (all-or-nothing)
def test_a_batch_with_an_unknown_kind_refuses_whole_and_rolls_back_the_prefix(tmp_path: Path) -> None:
    sut = session(tmp_path)
    tree = sut.describe()

    done = sut.apply_moves([first_fusion(sut), {"kind": "no-such-move", "labels": []}])

    assert (done.status, done.failed_at, done.substep) == ("refused", 1, "apply")
    assert "unknown move kind" in done.reason
    assert sut.describe() == tree and sut.applied == []


# Reproducer: a raising move inside a batch leaked its prefix instead of refusing whole (all-or-nothing)
def test_a_batch_with_a_wrong_label_count_refuses_whole_and_rolls_back_the_prefix(tmp_path: Path) -> None:
    sut = session(tmp_path)
    tree = sut.describe()

    done = sut.apply_moves([first_fusion(sut), {"kind": "doall-fusion", "labels": ["doall0"]}])

    assert (done.status, done.failed_at, done.substep) == ("refused", 1, "apply")
    assert "takes 2 label" in done.reason
    assert sut.describe() == tree and sut.applied == []


# Reproducer: an unknown kernel scope raised KeyError instead of answering not-found (structured/device path)
def test_moves_with_an_unknown_scope_are_not_found(tmp_path: Path) -> None:
    sut = session(tmp_path)
    tree = sut.describe()

    structured = sut.apply_move("tile-doall", ["doall0"], scope="no_such_kernel")
    persistent = sut.apply_move("persistent-kernel", ["doall0"], scope="no_such_kernel")
    mode = sut.apply_move("set-fp-mode", [], fp_mode="fast-math", scope="no_such_kernel")

    assert structured.status is MoveStatus.NOT_FOUND and "no_such_kernel" in structured.reason
    assert persistent.status is MoveStatus.NOT_FOUND and "no_such_kernel" in persistent.reason
    assert mode.status is MoveStatus.NOT_FOUND and "no_such_kernel" in mode.reason
    assert sut.list_moves(scope="no_such_kernel") == []
    assert sut.describe() == tree and sut.applied == []


# Reproducer: a missing scope stayed an argument refusal while an unknown one answers not-found
def test_moves_without_a_scope_stay_argument_refusals(tmp_path: Path) -> None:
    sut = session(tmp_path)

    persistent = sut.apply_move("persistent-kernel", ["doall0"])
    mode = sut.apply_move("set-fp-mode", [], fp_mode="fast-math")

    assert (persistent.status, persistent.refusal) == (MoveStatus.ILLEGAL, Refusal.ARGUMENT)
    assert (mode.status, mode.refusal) == (MoveStatus.ILLEGAL, Refusal.ARGUMENT)


# Reproducer: a refused batch dropped the rows-made-by-last-move marker instead of restoring it
def test_a_refused_batch_restores_made_by_last(tmp_path: Path) -> None:
    sut = session(tmp_path)
    applied = sut.apply_moves([first_fusion(sut)], verify="none")
    assert applied.status == "applied"
    before = sut.made_by_last
    assert before[0] == len(sut.applied) - 1 and len(before[1]) > 0

    refused = sut.apply_moves([{"kind": "doall-fusion", "labels": ["no_such_row", "doall0"]}], verify="none")

    assert refused.status == "refused"
    assert sut.made_by_last == before


# Reproducer: a verify value outside batch/each/none silently skipped the numerical check while answering
# unchecked="" as though one ran (spcl/tactics#128)
@pytest.mark.parametrize("spelling", ["sometimes", "Batch", "eac", ""])
def test_a_verify_spelling_outside_the_modes_is_refused_not_silently_skipped(tmp_path: Path, spelling: str) -> None:
    sut = session(tmp_path)
    tree = sut.describe()

    done = sut.apply_moves([first_fusion(sut)], verify=cast(VerifyMode, spelling))

    assert done.status == "refused" and done.failed_at is None and done.substep == "apply"
    assert ", ".join(VERIFY_MODES) in done.reason and spelling in done.reason
    assert done.unchecked == "not checked (verify refused)"
    assert sut.describe() == tree and sut.applied == []
