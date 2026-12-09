# Copyright 2021 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""tactics.replay and tactics.server cleanup: replayed move fields, data loading, scope trees."""

from tactics.corpus.bench import corpus_kernel, preset_sizes
from tactics.records import MoveStatus
from tactics.replay import AppliedMove, Script
from tactics.server import CALLS, needs_data
from tactics.session import Move, MoveResult, Session
from tactics.stages.canonicalize import Targets


def s231_session() -> Session:
    kernel = corpus_kernel("tsvc_2_s231")
    assert kernel is not None
    session = Session(kernel.to_sdfg(), Targets(gpu=False), sizes=preset_sizes(kernel, "S"))
    session.canonicalize()
    return session


# Reproducer: Script.apply dropped Move.lanes (with block, depth, at, fp_mode, dtype), so replaying a listed
# vectorize-doall passed lanes=() and was refused (tactics/replay.py AppliedMove).
def test_apply_replays_a_vectorize_move_with_its_lanes() -> None:
    script = Script(s231_session())
    move = script.pick("vectorize-doall", reads=["bb"], writes=["aa"])

    assert move.lanes == (8,)
    done = script.apply(move)

    assert done.lanes == (8,)
    assert script.applied == [done]


def test_every_move_field_but_current_replays() -> None:
    assert set(Move.model_fields) - {"current"} == set(AppliedMove.model_fields) - {"reason"}


# Reproducer: finalize loaded the bench data it never reads, and apply_moves with verify=none loaded it before
# checking verify (tactics/server.py serve).
def test_data_loads_only_for_calls_that_measure_or_check() -> None:
    assert needs_data("tune_move", {}, True)
    assert needs_data("get_performance", {}, True)
    assert needs_data("write_kernel", {}, True)
    assert needs_data("tune_kernel", {}, True)
    assert needs_data("apply_moves", {}, True)
    assert needs_data("apply_moves", {"verify": "each"}, True)
    assert not needs_data("apply_moves", {"verify": "none"}, True)
    assert not needs_data("finalize", {}, True)
    assert not needs_data("apply_move", {}, True)
    assert not needs_data("set_scope", {"labels": ["map_0"]}, True)


# Reproducer: apply_scope_move answers carried no tree while apply_move answers did (tactics/server.py CALLS).
def test_apply_scope_move_answers_carry_the_rewritten_subtree() -> None:
    session = s231_session()
    move = Script(session).pick("interchange-for-doall", reads=["bb"], writes=["aa"])

    answer = CALLS["apply_scope_move"](session, kind=move.kind, labels=list(move.labels))

    assert isinstance(answer, MoveResult) and answer.status is MoveStatus.APPLIED
    assert answer.tree != ""
