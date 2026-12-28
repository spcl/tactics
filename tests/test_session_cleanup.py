# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""Batch atomicity, unknown-scope answers, the rows-made-by-last-move marker and the verify-mode refusal."""

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import dace
import numpy as np
import pytest
from helpers import canonicalize_unfused

from tactics.answer_models import BatchStatus, BatchSubstep, MoveResult, Performance, TunedValue, TunedValueStatus
from tactics.build.flags import FpMode
from tactics.ir.introspect import C
from tactics.records import MoveStatus, Refusal
from tactics.session import VERIFY_MODES, Session, arrays_equal, references_equal
from tactics.stages.kernel import failed_verdict
from tactics.stages.performance import Reference
from tactics.tune import forget_stopped_verdicts, stopped_reason
from tactics.wire import VerifyMode

#: Why the assumed precision moves of these tests keep results correct.
ROUNDING = "the outputs stay within the check tolerance"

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
    canonicalize_unfused(sut)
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


# Reproducer: an unknown kernel scope raised KeyError instead of answering not-found (structured/device path)
def test_moves_with_an_unknown_scope_are_not_found(tmp_path: Path) -> None:
    sut = session(tmp_path)
    tree = sut.describe()

    structured = sut.apply_move("tile-doall", ["doall0"], scope="no_such_kernel")
    persistent = sut.apply_move("persistent-kernel", ["doall0"], scope="no_such_kernel")
    mode = sut.apply_move("set-fp-mode", [], fp_mode="fast-math", scope="no_such_kernel", because=ROUNDING)

    assert structured.status is MoveStatus.NOT_FOUND and "no_such_kernel" in structured.reason
    assert persistent.status is MoveStatus.NOT_FOUND and "no_such_kernel" in persistent.reason
    assert mode.status is MoveStatus.NOT_FOUND and "no_such_kernel" in mode.reason
    with pytest.raises(ValueError, match="no_such_kernel"):
        sut.list_moves(scope="no_such_kernel")
    assert sut.describe() == tree and sut.applied == []


# Reproducer: a missing scope stayed an argument refusal while an unknown one answers not-found
def test_moves_without_a_scope_stay_argument_refusals(tmp_path: Path) -> None:
    sut = session(tmp_path)

    persistent = sut.apply_move("persistent-kernel", ["doall0"])
    mode = sut.apply_move("set-fp-mode", [], fp_mode="fast-math", because=ROUNDING)

    assert (persistent.status, persistent.refusal) == (MoveStatus.ILLEGAL, Refusal.ARGUMENT)
    assert (mode.status, mode.refusal) == (MoveStatus.ILLEGAL, Refusal.ARGUMENT)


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


# Reproducer: set_scope bypassed recorded() so rollback could not take it back (undo misbehaved)
def test_a_defined_scope_is_undone_by_rollback(tmp_path: Path) -> None:
    sut = session(tmp_path)
    tree = sut.describe()
    label = sut.list_moves("tile-doall")[0].labels[0]

    done = sut.set_scope([label])

    assert done.status is MoveStatus.APPLIED and len(sut.applied) == 1
    assert sut.undo().status is MoveStatus.APPLIED
    assert sut.describe() == tree and sut.applied == []


# Reproducer: stopped_reason asserted on a missing baseline time and crashed tune_move
def test_a_stopped_size_without_a_baseline_time_names_it() -> None:
    now = TunedValue(status=TunedValueStatus.NOW, correct=False)

    reason = stopped_reason(10.0, now, budget_bound=False)

    assert "no baseline time" in reason


# Reproducer: saved() shared KernelBuild objects so restore could not bring verdicts back
def test_a_saved_checkpoint_keeps_its_own_build_verdicts(tmp_path: Path) -> None:
    sut = session(tmp_path)
    cut = SimpleNamespace(verdict=failed_verdict(FpMode.STRICT_IEEE, "timeout after 10s (runaway kernel)", 10.0))
    sut.builds.update({"a": cut})  # type: ignore[dict-item]

    saved = sut.saved()

    assert saved.builds["a"] is not cast(Any, cut)
    cut.verdict = None
    assert saved.builds["a"].verdict is not None


# Reproducer: trial() shared the build and oracle caches so a check touched the session
def test_a_trial_leaves_the_session_caches_alone(tmp_path: Path) -> None:
    sut = session(tmp_path)
    sut.oracles_out_of_time.add("kernel_source")

    trial = sut.trial()

    assert trial.oracles_out_of_time == {"kernel_source"}
    assert trial.oracles_out_of_time is not sut.oracles_out_of_time
    assert trial.swept == sut.swept and trial.swept is not sut.swept
    assert trial.first_builds == sut.first_builds and trial.first_builds is not sut.first_builds
    assert trial.builds == sut.builds and trial.builds is not sut.builds
    trial.oracles_out_of_time.clear()
    assert sut.oracles_out_of_time == {"kernel_source"}


# Reproducer: a subset of the rows a move made undid the whole multi-row move
def test_only_an_exact_inverse_match_undoes_the_last_move(tmp_path: Path) -> None:
    sut = session(tmp_path)
    tree = sut.describe()
    move = sut.list_moves("tile-doall")[0]

    applied = sut.apply_move(move.kind, list(move.labels), tile_sizes=[4])

    assert applied.status is MoveStatus.APPLIED
    _, made = sut.made_by_last
    assert len(made) > 1
    assert sut.inverse_of_last("untile-doall", tuple(sorted(made)[:1]), None, False) is None
    undone = sut.inverse_of_last("untile-doall", tuple(sorted(made)), None, False)
    assert undone is not None and undone.status is MoveStatus.APPLIED
    assert sut.describe() == tree and sut.applied == []


# Reproducer: an append outside committed() kept the rows-made-by-last-move marker
def test_a_change_after_a_tile_clears_made_by_last(tmp_path: Path) -> None:
    sut = session(tmp_path)
    tile, other = sut.list_moves("tile-doall")[:2]
    assert tile.labels[0] != other.labels[0]
    assert sut.apply_move(tile.kind, list(tile.labels), tile_sizes=[4]).status is MoveStatus.APPLIED
    assert len(sut.made_by_last[1]) > 0

    scoped = sut.set_scope([other.labels[0]])

    assert scoped.status is MoveStatus.APPLIED
    assert sut.made_by_last == (-1, frozenset())


# Reproducer: run_on double-checkpointed and left journal skew plus a stale made_by_last
def test_run_on_records_one_change_and_clears_made_by_last(tmp_path: Path) -> None:
    sut = session(tmp_path)
    name = sut.set_scope([sut.list_moves("tile-doall")[0].labels[0]]).reason
    tile = sut.list_moves("tile-doall")[0]
    assert sut.apply_move(tile.kind, list(tile.labels), tile_sizes=[4]).status is MoveStatus.APPLIED
    before = len(sut.applied)

    done = sut.run_on("run-on-cpu", (name,))

    assert done.status is MoveStatus.APPLIED
    assert len(sut.applied) == before + 1 and sut.applied[-1].kind == "run-on-cpu"
    assert sut.made_by_last == (-1, frozenset())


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


# Reproducer: unknown-kernel answers disagreed in wording and list formatting
def test_unknown_kernel_answers_agree(tmp_path: Path) -> None:
    sut = session(tmp_path)
    missing = "no_such_kernel"

    scoped = sut.apply_move("tile-doall", ["doall0"], scope=missing)
    persistent = sut.apply_move("persistent-kernel", ["doall0"], scope=missing)
    mode = sut.apply_move("set-fp-mode", [], fp_mode="fast-math", scope=missing, because=ROUNDING)
    placed = sut.apply_move("run-on-cpu", [missing])
    unset = sut.unset_scope(missing)

    for done in (scoped, persistent, mode, placed, unset):
        assert done.status is MoveStatus.NOT_FOUND and missing in done.reason
    assert scoped.reason == persistent.reason == mode.reason == unset.reason
    assert "no kernel yet" in scoped.reason and "no kernel yet" in placed.reason


# Reproducer: restore() dropped the agent's view, so reopening after a rollback showed a closed tree
def test_restore_keeps_view_entries_made_after_the_checkpoint(tmp_path: Path) -> None:
    sut = session(tmp_path)
    first, second, *_ = sut.row_index()
    sut.expanded[first] = True
    sut.languages[first] = C

    saved = sut.saved()

    sut.expanded[second] = True
    sut.languages[second] = C
    sut.restore(saved)

    assert sut.expanded == {first: True, second: True} and sut.languages == {first: C, second: C}


# Reproducer: forget_stopped_verdicts prefix-matched "timeout after 10s" past its stamp
def test_forget_matches_the_full_limit_stamp(tmp_path: Path) -> None:
    sut = session(tmp_path)
    proper = SimpleNamespace(verdict=failed_verdict(FpMode.STRICT_IEEE, "timeout after 10s (runaway kernel)", 10.0))
    bare = SimpleNamespace(verdict=failed_verdict(FpMode.STRICT_IEEE, "timeout after 10sextra"))
    other = SimpleNamespace(verdict=failed_verdict(FpMode.STRICT_IEEE, "timeout after 100s (runaway kernel)", 100.0))
    sut.builds.update({"proper": proper, "bare": bare, "other": other})  # type: ignore[dict-item]

    forget_stopped_verdicts(sut, 10.0)

    assert proper.verdict is None
    assert bare.verdict is not None and other.verdict is not None


# Reproducer: performance() keyed its cache on dict identity so equal inputs remeasured
def test_performance_reuses_equal_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sut = session(tmp_path)
    sentinel = Performance.model_construct()
    calls: list[int] = []

    def fake(self: Session, *args: Any, **kwargs: Any) -> Performance:
        calls.append(1)
        return sentinel

    monkeypatch.setattr(Session, "measure", fake)
    inputs = {"A": np.zeros(SIZE), "C": np.zeros(SIZE)}
    reference = Reference({"C": np.zeros(SIZE)}, 1e-12, 1e-12)

    first = sut.performance(dict(inputs), reference)
    same = sut.performance(
        {name: values.copy() for name, values in inputs.items()},
        Reference({"C": np.zeros(SIZE)}, 1e-12, 1e-12),
    )

    assert first is sentinel and same is sentinel and calls == [1]
    assert arrays_equal(inputs, {name: values.copy() for name, values in inputs.items()})
    assert references_equal(reference, Reference({"C": np.zeros(SIZE)}, 1e-12, 1e-12))
