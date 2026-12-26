# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""What keeps the moves open and what closes them: the scopes that fix the kernels, and a finalize that leaves the
session where it was."""

from pathlib import Path

import dace
import numpy as np
import pytest
from dace.libraries.standard.nodes.external_call import external_calls
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion

from tactics.answer_models import MoveResult
from tactics.records import MoveStatus
from tactics.server import CALLS, Setup, answer, start
from tactics.session import Codegen, KernelOutcome, Session
from tactics.wire import Stage

N = dace.symbol("N", dtype=dace.int64)


@dace.program
def three_stages(A: dace.float64[N], C: dace.float64[N]) -> None:
    T = np.empty_like(A)
    U = np.empty_like(A)
    for i in dace.map[0:N]:
        T[i] = A[i] + 1.0
    for i in dace.map[0:N]:
        U[i] = T[i] * 2.0
    for i in dace.map[0:N]:
        C[i] = U[i] - 3.0


@dace.program
def sweeps(A: dace.float64[N]) -> None:
    for _ in range(3):
        for i in dace.map[0:N]:
            A[i] = A[i] + 1.0
        A[0] = A[0] * 2.0


def fresh() -> Session:
    return Session(three_stages.to_sdfg(simplify=True))


def doalls(session: Session) -> list[str]:
    session.describe()
    return [label for label, (obj, _) in session.row_index().items() if isinstance(obj, nodes.MapEntry)]


def test_placement_gives_what_no_scope_covers_its_default_scope() -> None:
    session = fresh()
    first, *rest = doalls(session)
    chosen = session.set_scope([first]).reason

    session.run_defaults(Stage.PLACEMENT)

    names = [ext.name for ext in external_calls(session.sdfg)]
    assert chosen in names and len(names) == 1 + len(rest)


def test_a_loop_holding_a_kernel_stays_in_the_program() -> None:
    session = Session(sweeps.to_sdfg(simplify=True))
    (doall,) = doalls(session)
    chosen = session.set_scope([doall]).reason

    made = session.default_scopes()

    assert made == [] and [ext.name for ext in external_calls(session.sdfg)] == [chosen]
    assert any(isinstance(block, LoopRegion) for block in session.sdfg.all_control_flow_regions())


def test_moves_on_the_program_and_their_defaults_are_refused_in_the_scopes_phase() -> None:
    session = fresh()
    move = session.list_moves()[0]
    session.next_phase()

    applied = answer(session, "apply_move", {"kind": move.kind, "labels": list(move.labels)}, None)
    defaults = answer(session, "run_defaults", {"stage": "moves"}, None)

    assert "phase scoped, structured" in applied.error
    assert "a stage of the phase structured" in defaults.error and "in the phase scopes" in defaults.error


def test_a_move_inside_a_kernel_stays_open_after_the_moves_close() -> None:
    session = fresh()
    CALLS["set_scope"](session, labels=[doalls(session)[0]])
    (kernel,) = [info.name for info in session.list_kernels()]
    move = session.list_moves("set-schedule-cpu", scope=kernel)[0]

    done = CALLS["apply_move"](session, kind=move.kind, labels=move.labels, scope=kernel, schedule="dynamic")

    assert isinstance(done, MoveResult) and done.status is MoveStatus.APPLIED


def test_placement_fixes_the_scopes() -> None:
    session = fresh()
    labels = doalls(session)
    CALLS["run_defaults"](session, stage="placement")
    name = external_calls(session.sdfg)[0].name

    with pytest.raises(ValueError, match="scopes are fixed"):
        CALLS["set_scope"](session, labels=labels[:1])
    with pytest.raises(ValueError, match="scopes are fixed"):
        CALLS["unset_scope"](session, name=name)


def test_a_kernel_change_takes_only_the_kernel_in_focus() -> None:
    session = fresh()
    CALLS["run_defaults"](session, stage="placement")
    first, *_ = [ext.name for ext in external_calls(session.sdfg)]

    with pytest.raises(ValueError, match="no kernel is in focus: call focus_kernel first"):
        CALLS["write_kernel"](session, files={"x.cpp": "x"})
    CALLS["focus_kernel"](session, name=first)

    written = CALLS["write_kernel"](session, files={"x.cpp": "x"})
    assert isinstance(written, KernelOutcome) and written.kernel == first


def test_a_focus_names_a_kernel() -> None:
    session = fresh()
    CALLS["run_defaults"](session, stage="placement")

    with pytest.raises(KeyError, match="no kernel is named 'map_0'"):
        CALLS["focus_kernel"](session, name="map_0")

    assert session.focus is None


def test_default_kernels_keep_their_row_names_through_placement() -> None:
    session = fresh()
    chosen, *others = doalls(session)
    session.set_scope([chosen])
    (scoped,) = [ext.name for ext in external_calls(session.sdfg)]

    session.run_defaults(Stage.PLACEMENT)
    placed = [ext.name for ext in external_calls(session.sdfg)]

    assert set(placed) == {scoped, *(f"extcall_{label}" for label in others)}


def test_each_default_that_changed_the_program_is_on_applied() -> None:
    session = fresh()
    session.run_defaults(Stage.SCOPES)
    session.run_defaults(Stage.PLACEMENT)
    assert [move.kind for move in session.applied] == ["defaults-scopes", "defaults-placement"]


def test_a_default_that_fails_halfway_leaves_the_session_as_it_was(monkeypatch: pytest.MonkeyPatch) -> None:
    session = fresh()
    kernels = [ext.name for ext in external_calls(session.sdfg)]
    placed, applied = session.unplaced is not None, list(session.applied)

    def fail(*_: object) -> None:
        raise RuntimeError("failed halfway")

    monkeypatch.setattr(Session, "place", fail)
    with pytest.raises(RuntimeError, match="failed halfway"):
        session.run_defaults(Stage.PLACEMENT)
    monkeypatch.undo()

    assert [ext.name for ext in external_calls(session.sdfg)] == kernels
    assert (session.unplaced is not None, session.applied) == (placed, applied)


@pytest.mark.integration
def test_finalizing_leaves_the_moves_open_and_the_program_unscoped(tmp_path: Path) -> None:
    session, _, _ = start(
        Setup(kernel="fuse_diamond", preset="S", datatype="float64", gpu=False, shared_root=str(tmp_path)),
        codegen=Codegen.FIRST,
    )
    moves = session.list_moves()

    final = session.finalize(tmp_path / "out")

    assert final.library.is_file()
    assert session.list_moves() == moves and not external_calls(session.sdfg)
