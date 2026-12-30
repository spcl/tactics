# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""``apply_moves``: several moves in order, all or nothing. The program is built and run at the small check sizes
against the reference once for the batch (``verify="batch"``), after every move (``each``) or not at all (``none``).
A failed batch checks prefixes from the first to name the first wrong move. The first refusal or wrong program takes
the whole batch back; each applied move stays its own change for ``rollback``."""

from pathlib import Path
from typing import Any, cast

import dace
import numpy as np
import pytest
from helpers import doall_count, three_stages, unfused_session_of

from tactics.answer_models import BatchStatus, BatchSubstep, MoveResult, ProgramReport
from tactics.records import Refusal
from tactics.session import VERIFY_MODES, CheckData, Session
from tactics.stages.performance import Reference
from tactics.wire import UNDO_DEPTH, ApplyMoves, VerifyMode

N = dace.symbol("N", dtype=dace.int64)
SIZE = 16


def session(tmp_path: Path) -> Session:
    return unfused_session_of(three_stages, tmp_path, {"N": SIZE})


def check(offset: float = 0.0) -> CheckData:
    """The data at the check size; ``offset`` makes the reference wrong."""
    a = np.linspace(0.0, 1.0, SIZE)
    want = (a + 1.0) * 2.0 - 3.0 + offset
    return CheckData({"A": a, "C": np.zeros(SIZE)}, Reference({"C": want}, 1e-12, 1e-12), {"N": SIZE})


def fusions(sut: Session) -> list[dict[str, Any]]:
    """The first fusion offered, as an agent passes it to apply_moves."""
    first = sut.list_moves("doall-fusion")[0]
    return [{"kind": first.kind, "labels": list(first.labels)}]


def test_a_batch_applies_every_move_and_rollback_takes_back_the_last(tmp_path: Path) -> None:
    sut = session(tmp_path)
    before = doall_count(sut)
    (fusion,) = fusions(sut)
    untouched = next(m.labels[0] for m in sut.list_moves("tile-doall") if m.labels[0] not in fusion["labels"])
    tile = {"kind": "tile-doall", "labels": [untouched], "tile_sizes": [4]}

    done = sut.apply_moves([fusion, tile], check())

    assert (done.status, len(done.results), done.unchecked) == (BatchStatus.APPLIED, 2, "")
    assert doall_count(sut) == before - 1 + 1, "one fusion took a doall away, the tile added one"
    sut.apply_move("rollback", [])
    assert doall_count(sut) == before - 1, "rollback takes back the tile only"


def test_a_refused_move_names_its_index_and_takes_the_whole_batch_back(tmp_path: Path) -> None:
    sut = session(tmp_path)
    tree = sut.describe()
    (fusion,) = fusions(sut)

    done = sut.apply_moves([fusion, {"kind": "doall-fusion", "labels": ["no_such_row", "doall0"]}], check())

    assert (done.status, done.failed_at, done.substep) == (BatchStatus.REFUSED, 1, BatchSubstep.APPLY)
    assert "no_such_row" in done.reason
    assert sut.describe() == tree and sut.applied == []


def test_a_move_that_leaves_wrong_numbers_is_named_and_taken_back(tmp_path: Path) -> None:
    sut = session(tmp_path)
    tree = sut.describe()

    done = sut.apply_moves(fusions(sut), check(offset=1.0))

    assert (done.status, done.failed_at, done.substep) == (BatchStatus.REFUSED, 0, BatchSubstep.CHECK)
    assert "['C'] differ" in done.reason
    assert sut.describe() == tree


def test_without_a_reference_the_batch_applies_and_says_it_went_unchecked(tmp_path: Path) -> None:
    sut = session(tmp_path)
    data = check()

    done = sut.apply_moves(fusions(sut), CheckData(data.inputs, None, data.sizes))

    assert done.status == BatchStatus.APPLIED and "no reference" in done.unchecked


def tiles(sut: Session, count: int) -> list[dict[str, Any]]:
    """Tilings of ``count`` different doalls, each move adding one doall."""
    labels = list(dict.fromkeys(m.labels[0] for m in sut.list_moves("tile-doall")))[:count]
    assert len(labels) == count, "the program offers a tiling per doall"
    return [{"kind": "tile-doall", "labels": [label], "tile_sizes": [4]} for label in labels]


def counted_checks(sut: Session, monkeypatch: pytest.MonkeyPatch, wrong_from: int | None = None) -> list[int]:
    """Count the checks, each recorded as the number of doalls it saw; with ``wrong_from``, a program with at least
    that many more doalls than now is wrong (the moves before are right, the ones from it on are not)."""
    before, seen = doall_count(sut), []

    def fake(checked: Session, check: CheckData) -> str:
        seen.append(doall_count(checked) - before)
        return "the outputs ['C'] differ" if wrong_from is not None and seen[-1] >= wrong_from else ""

    monkeypatch.setattr(Session, "check_numerics", fake)  # a slotted session takes no instance attribute
    return seen


# Reproducer: a numerical batch check also ran every kernel's separate evidence measurement (spcl/tactics#128)
def test_a_numerical_check_runs_only_the_whole_program(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_kernel_evidence(checked: Session, reps: int) -> None:
        raise AssertionError("a lean whole-program check must not measure kernels separately")

    monkeypatch.setattr(Session, "kernel_evidence", no_kernel_evidence)

    assert session(tmp_path).check_numerics(check()) == ""


# Reproducer: a GPU apply_moves batch built the whole program after every move (spcl/tactics#128)
def test_a_right_batch_is_checked_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sut = session(tmp_path)
    seen = counted_checks(sut, monkeypatch)

    done = sut.apply_moves(tiles(sut, 3), check())

    assert done.status == BatchStatus.APPLIED
    assert seen == [3], "one check, of the program the batch leaves"


# Reproducer: a failed batch must retain all-or-nothing failure attribution (spcl/tactics#128)
def test_a_wrong_batch_names_its_first_wrong_move(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sut = session(tmp_path)
    tree = sut.describe()
    seen = counted_checks(sut, monkeypatch, wrong_from=2)

    done = sut.apply_moves(tiles(sut, 3), check())

    assert (done.status, done.failed_at, done.substep) == (BatchStatus.REFUSED, 1, BatchSubstep.CHECK)
    assert seen == [3, 1, 2], "the last program, then prefixes from the first"
    assert sut.describe() == tree and sut.applied == []


def test_a_repaired_wrong_prefix_does_not_hide_the_first_failure_of_a_wrong_batch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sut = session(tmp_path)
    sut.apply_moves(tiles(sut, 3), verify=VerifyMode.NONE)
    before = doall_count(sut)
    seen: list[int] = []

    def fake(checked: Session, check: CheckData) -> str:
        added = doall_count(checked) - before
        seen.append(added)
        return "the outputs ['C'] differ" if added in {1, 3, 4} else ""

    monkeypatch.setattr(Session, "check_numerics", fake)

    done = sut.apply_moves(tiles(sut, 4), check())

    assert (done.status, done.failed_at) == (BatchStatus.REFUSED, 0)
    assert seen == [4, 1], "the second prefix is correct, but the first was already wrong"


def test_a_correct_final_batch_is_accepted_without_checking_a_wrong_intermediate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sut = session(tmp_path)
    before = doall_count(sut)
    seen: list[int] = []

    def fake(checked: Session, check: CheckData) -> str:
        added = doall_count(checked) - before
        seen.append(added)
        return "the outputs ['C'] differ" if added == 1 else ""

    monkeypatch.setattr(Session, "check_numerics", fake)

    done = sut.apply_moves(tiles(sut, 3), check())

    assert done.status == BatchStatus.APPLIED and seen == [3]


# Reproducer: a refused batch replaced a saturated undo history instead of restoring it (spcl/tactics#128)
def test_a_refused_batch_restores_a_full_rollback_history(tmp_path: Path) -> None:
    sut = session(tmp_path)
    trees = [sut.describe()]
    for _ in range(UNDO_DEPTH):
        done = sut.apply_moves(tiles(sut, 1), verify=VerifyMode.NONE)
        assert done.status == BatchStatus.APPLIED
        trees.append(sut.describe())

    refused = sut.apply_moves(
        [tiles(sut, 1)[0], {"kind": "doall-fusion", "labels": ["no_such_row", "doall0"]}],
        check(),
    )

    assert refused.status == BatchStatus.REFUSED and sut.describe() == trees[-1]
    sut.apply_move("rollback", [])
    assert sut.describe() == trees[-2]


def test_verify_each_checks_after_every_move(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sut = session(tmp_path)
    seen = counted_checks(sut, monkeypatch, wrong_from=2)

    done = sut.apply_moves(tiles(sut, 3), check(), verify=VerifyMode.EACH)

    assert (done.status, done.failed_at) == (BatchStatus.REFUSED, 1)
    assert seen == [1, 2], "a check after each move, up to the first wrong one"


def test_verify_none_checks_nothing_and_says_so(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sut = session(tmp_path)
    seen = counted_checks(sut, monkeypatch, wrong_from=0)

    done = sut.apply_moves(tiles(sut, 2), check(), verify=VerifyMode.NONE)

    assert done.status == BatchStatus.APPLIED and seen == []
    assert "verify none" in done.unchecked


# Reproducer (never remove): a batch had no length cap, so moves past the undo depth were out of rollback's reach
def test_a_batch_longer_than_the_cap_is_refused(tmp_path: Path) -> None:
    sut = session(tmp_path)
    tree = sut.describe()
    too_long = [{"kind": "tile-doall", "labels": ["doall0"], "tile_sizes": [4]}] * (UNDO_DEPTH + 1)

    done = sut.apply_moves(too_long, verify=VerifyMode.NONE)

    assert (done.status, done.failed_at, done.refusal) == (BatchStatus.REFUSED, None, Refusal.ARGUMENT)
    assert f"at most {UNDO_DEPTH} moves" in done.reason
    assert sut.describe() == tree and sut.applied == []
    assert ApplyMoves.model_json_schema()["properties"]["moves"]["maxItems"] == UNDO_DEPTH


# Reproducer (never remove): a check that could not build the program rebuilt every prefix and blamed move 0
def test_a_batch_build_error_is_not_blamed_on_move_zero(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sut = session(tmp_path)
    tree = sut.describe()
    builds: list[int] = []

    def no_compiler(checked: Session, inputs: Any, reference: Any) -> ProgramReport:
        builds.append(doall_count(checked))
        return ProgramReport(error="c++: command not found")

    monkeypatch.setattr(Session, "check_program", no_compiler)

    done = sut.apply_moves(tiles(sut, 2), check())

    assert (done.status, done.failed_at, done.substep) == (BatchStatus.REFUSED, 1, BatchSubstep.CHECK)
    assert "could not build or run the program: c++: command not found" in done.reason
    assert len(builds) == 1, "no prefix is rebuilt to find a move to blame"
    assert sut.describe() == tree and sut.applied == []


# Reproducer (never remove): check_numerics raised RuntimeError on a failed build and apply_moves no longer caught it,
# so a batch whose check or move could not build raised out of the call instead of answering a refused batch.
def test_a_move_whose_build_fails_refuses_the_batch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sut = session(tmp_path)
    tree = sut.describe()
    moves = tiles(sut, 2)
    apply_move = Session.apply_move

    def failing_second(self: Session, **arguments: Any) -> Any:
        if arguments["labels"] == moves[1]["labels"]:
            raise RuntimeError("nvcc: build failed")
        return apply_move(self, **arguments)

    monkeypatch.setattr(Session, "apply_move", failing_second)

    done = sut.apply_moves(moves, check(), verify=VerifyMode.NONE)

    assert (done.status, done.failed_at, done.substep, done.refusal) == (
        BatchStatus.REFUSED,
        1,
        BatchSubstep.APPLY,
        Refusal.OTHER,
    )
    assert "nvcc: build failed" in done.reason
    assert sut.describe() == tree and sut.applied == []


def first_fusion(sut: Session) -> dict[str, Any]:
    """The first fusion offered, as an agent passes it to apply_moves."""
    first = sut.list_moves("doall-fusion")[0]
    return {"kind": first.kind, "labels": list(first.labels)}


# Reproducer: a raising move inside a batch leaked its prefix instead of refusing whole (all-or-nothing)
def test_a_batch_with_an_unknown_kind_refuses_whole_and_rolls_back_the_prefix(tmp_path: Path) -> None:
    sut = session(tmp_path)
    tree = sut.describe()

    done = sut.apply_moves([first_fusion(sut), {"kind": "no-such-move", "labels": []}])

    assert (done.status, done.failed_at, done.substep) == (BatchStatus.REFUSED, 1, BatchSubstep.APPLY)
    assert "unknown move kind" in done.reason
    assert sut.describe() == tree and sut.applied == []


# Reproducer: a raising move inside a batch leaked its prefix instead of refusing whole (all-or-nothing)
def test_a_batch_with_a_wrong_label_count_refuses_whole_and_rolls_back_the_prefix(tmp_path: Path) -> None:
    sut = session(tmp_path)
    tree = sut.describe()

    done = sut.apply_moves([first_fusion(sut), {"kind": "doall-fusion", "labels": ["doall0"]}])

    assert (done.status, done.failed_at, done.substep) == (BatchStatus.REFUSED, 1, BatchSubstep.APPLY)
    assert "takes 2 label" in done.reason
    assert sut.describe() == tree and sut.applied == []


# Reproducer: a refused batch dropped the rows-made-by-last-move marker instead of restoring it
def test_a_refused_batch_restores_made_by_last(tmp_path: Path) -> None:
    sut = session(tmp_path)
    applied = sut.apply_moves([first_fusion(sut)], verify=VerifyMode.NONE)
    assert applied.status == BatchStatus.APPLIED
    before = sut.made_by_last
    assert before[0] == len(sut.applied) - 1 and len(before[1]) > 0

    refused = sut.apply_moves([{"kind": "doall-fusion", "labels": ["no_such_row", "doall0"]}], verify=VerifyMode.NONE)

    assert refused.status == BatchStatus.REFUSED
    assert sut.made_by_last == before


# Reproducer: a verify value outside batch/each/none silently skipped the numerical check while answering
# unchecked="" as though one ran (spcl/tactics#128)
@pytest.mark.parametrize("spelling", ["sometimes", "Batch", "eac", ""])
def test_a_verify_spelling_outside_the_modes_is_refused_not_silently_skipped(tmp_path: Path, spelling: str) -> None:
    sut = session(tmp_path)
    tree = sut.describe()

    done = sut.apply_moves([first_fusion(sut)], verify=cast(VerifyMode, spelling))

    assert done.status == BatchStatus.REFUSED and done.failed_at is None and done.substep == BatchSubstep.APPLY
    assert ", ".join(VERIFY_MODES) in done.reason and spelling in done.reason
    assert done.unchecked == "not checked (verify refused)"
    assert sut.describe() == tree and sut.applied == []


# Reproducer: apply_moves swallowed every exception, hiding bugs as refusals
def test_an_unexpected_batch_failure_propagates_after_restore(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sut = session(tmp_path)
    tree = sut.describe()

    def boom(*args: Any, **kwargs: Any) -> MoveResult:
        raise AttributeError("boom")

    monkeypatch.setattr(Session, "apply_move", boom)
    with pytest.raises(AttributeError, match="boom"):
        sut.apply_moves([first_fusion(sut)])

    assert sut.describe() == tree and sut.applied == []


# Reproducer (never remove): apply_moves answered a TypeError bug as the agent's refusal; only ValueError and
# InvalidSDFGError are contract refusals, a bug fails as a crash (owner ruling D4)
def test_a_type_error_inside_a_batch_fails_as_a_crash_after_restore(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sut = session(tmp_path)
    tree = sut.describe()

    def bad(*args: Any, **kwargs: Any) -> MoveResult:
        raise TypeError("bad argument")

    monkeypatch.setattr(Session, "apply_move", bad)

    with pytest.raises(TypeError, match="bad argument"):
        sut.apply_moves([first_fusion(sut)])

    assert sut.describe() == tree and sut.applied == []
