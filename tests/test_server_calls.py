# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""The calls of ``tactics.server``: what each one needs, whether it changed the program, and the phases it belongs to."""

import signal
from types import SimpleNamespace
from typing import Any, cast

import dace
import pytest
from dace.sdfg.state import LoopRegion
from helpers import applied_move, scatter

from tactics import server
from tactics.answer_models import BatchResult, BatchStatus, MoveResult, PhaseStep, Restored, StepStatus, TuneResult
from tactics.bench_data import Setup
from tactics.pass_phase import apply_pass_move, view_ir
from tactics.records import KernelStatus, MoveStatus, Refusal
from tactics.server import (
    CALLS,
    TOOL_DATA,
    TOOL_PHASES,
    Reply,
    applied,
    apply_moves_refusal,
    may_have_changed,
    needs_data,
    phase_refusal,
    run_defaults_refusal,
    serve,
    stale_check,
    timed_call,
    wants_check,
)
from tactics.session import KernelFocus, KernelOutcome, PlaceResult, Session
from tactics.stages.categories import MoveName
from tactics.stages.phases import PhaseName
from tactics.wire import TOOLS as wire_tools


# Reproducer: applied() defaulted unknown result types to APPLIED (tactics/server.py applied).
def test_applied_ignores_results_that_changed_nothing() -> None:
    assert may_have_changed(applied_move())
    assert may_have_changed(PlaceResult(status=MoveStatus.APPLIED))
    assert may_have_changed(KernelOutcome(kernel="k0", status=KernelStatus.OK))
    assert may_have_changed(KernelOutcome(kernel="k0", status=KernelStatus.UNCHECKED))
    assert may_have_changed(PhaseStep(status=StepStatus.MOVED, phase="structured"))
    assert may_have_changed(BatchResult(status=BatchStatus.APPLIED, results=()))
    assert not may_have_changed(
        MoveResult(status=MoveStatus.ILLEGAL, kind="fuse", labels=(), reason="no", refusal=Refusal.DEPENDENCE)
    )
    assert not may_have_changed(KernelOutcome(kernel="k0", status=KernelStatus.REFUSED, reason="no"))
    assert not may_have_changed(PhaseStep(status=StepStatus.REFUSED, phase="structured", reason="no"))
    assert not may_have_changed(BatchResult(status=BatchStatus.REFUSED, reason="no"))
    assert not may_have_changed("a tree")
    assert not may_have_changed(None)
    assert not may_have_changed([applied_move()])
    assert may_have_changed(TuneResult(kind="tile-doall", labels=(), values=[]))
    assert may_have_changed(Restored(fastest_us=1.0, now_us=2.0, rolled_back=0))
    assert applied("view_tree", Reply(result=applied_move()))
    assert not applied("view_tree", Reply(result=applied_move(), error="ValueError: gone"))
    assert not applied("view_tree", Reply(result="a tree"))
    assert applied("view_tree", Reply(result=KernelFocus(kernel="kernel_0", files={}, read_only=())))


# Reproducer: a dozen one-line CALLS forwarders hid the session calls they wrap (tactics/server.py CALLS).
def test_calls_point_at_the_session_calls() -> None:
    assert CALLS["view_ir"] is view_ir
    assert CALLS["apply_pass_move"] is apply_pass_move


# Reproducer: the verify gate was spelled out twice and drifted (tactics/server.py needs_data/serve).
def test_wants_check_is_the_one_verify_gate() -> None:
    assert wants_check("apply_moves", {}, True)
    assert wants_check("apply_moves", {"verify": "batch"}, True)
    assert wants_check("apply_moves", {"verify": "each"}, True)
    assert not wants_check("apply_moves", {"verify": "none"}, True)
    assert not wants_check("apply_moves", {}, False)
    assert not wants_check("list_moves", {}, True)
    assert not wants_check("finalize", {}, True)
    assert wants_check("apply_schedule_move", {"kind": "insert-sync"}, True)
    # Reproducer (never remove): a rollback loaded the check data first, and failed where no reference could be built.
    assert not wants_check("apply_schedule_move", {"kind": MoveName.ROLLBACK}, True)
    assert needs_data("apply_moves", {}, True)
    assert not needs_data("apply_moves", {"verify": "none"}, True)


# Reproducer: TIMED/MEASURING/TAKES_DATA were re-encoded by hand (tactics/server.py TOOL_DATA).
def test_tool_traits_derive_the_measuring_sets() -> None:
    assert {tool for tool, traits in TOOL_DATA.items() if "timed" in traits} == {
        "write_kernel",
        "get_performance",
    }
    assert {tool for tool, traits in TOOL_DATA.items() if "measuring" in traits} == {
        "write_kernel",
        "get_performance",
        "finalize",
        "tune_move",
        "apply_moves",
        "time_kernel",
        "apply_schedule_move",
    }
    assert {tool for tool, traits in TOOL_DATA.items() if "takes_data" in traits} == {"tune_move"}
    assert needs_data("time_kernel", {}, True), "time_kernel measures on the bench's data the session keeps"
    assert "apply_moves" not in {
        tool for tool, traits in TOOL_DATA.items() if "timed" in traits or "takes_data" in traits
    }


class ProgramStub(Session):
    """The least a check bundle keys on: the session's program clock."""

    def __init__(self, version: int) -> None:
        self.program_version = version


# Reproducer: a verify-batch after a retreat reused the check sizes of the program before it
# (tactics/server.py serve).
def test_stale_check_rebuilds_once_the_program_changed() -> None:
    staying = ProgramStub(7)
    assert stale_check(None, staying, None)
    assert stale_check(None, staying, 7)
    assert not stale_check(cast("Any", object()), staying, 7)
    assert stale_check(cast("Any", object()), staying, 8)
    assert stale_check(cast("Any", object()), ProgramStub(0), 8)


# Reproducer: two batches naming the same kind and labels shared one check bundle although the
# program changed between them (tactics/server.py stale_check keyed on the change's name).
def test_stale_check_rebuilds_when_only_the_parameters_changed() -> None:
    before = ProgramStub(3)
    after = ProgramStub(4)
    assert stale_check(cast("Any", object()), after, 3)


# Reproducer: assert vanished under python -O left a TypeError where the caller reads a LookupError
# (tactics/server.py timed_call).
def test_a_timed_call_without_its_data_is_a_lookup_error() -> None:
    session = cast("Session", None)
    with pytest.raises(LookupError, match="tune_move measures"):
        timed_call(session, "tune_move", {}, None)
    with pytest.raises(LookupError, match="get_performance is timed"):
        timed_call(session, "get_performance", {}, None)


# Reproducer: TOOL_PHASES restated the wire table's phases (tactics/server.py TOOL_PHASES).
def test_tool_phases_come_from_the_wire_table() -> None:
    assert TOOL_PHASES == {name: tool.phases for name, tool in wire_tools.items() if tool.phases}
    assert TOOL_PHASES == {
        "list_moves": frozenset({PhaseName.STRUCTURED, PhaseName.SCOPED}),
        "apply_move": frozenset({PhaseName.STRUCTURED, PhaseName.SCOPED}),
        "apply_moves": frozenset({PhaseName.STRUCTURED, PhaseName.SCOPED}),
        "tune_move": frozenset({PhaseName.STRUCTURED, PhaseName.SCOPED}),
        "run_defaults": frozenset({PhaseName.STRUCTURED, PhaseName.SCOPES}),
        "set_scope": frozenset({PhaseName.SCOPES}),
        "unset_scope": frozenset({PhaseName.SCOPES}),
        "list_scope_moves": frozenset({PhaseName.SCOPES}),
        "apply_scope_move": frozenset({PhaseName.SCOPES}),
        "finalize_scope": frozenset({PhaseName.SCOPES}),
        "list_schedule_moves": frozenset({PhaseName.SCHEDULE}),
        "apply_schedule_move": frozenset({PhaseName.SCHEDULE}),
        "list_kernels": frozenset({PhaseName.KERNELS}),
        "focus_kernel": frozenset({PhaseName.KERNELS}),
        "write_kernel": frozenset({PhaseName.KERNELS}),
        "time_kernel": frozenset({PhaseName.KERNELS}),
        "done_kernel": frozenset({PhaseName.KERNELS}),
    }


def structured_session() -> Session:
    import dace
    from dace.sdfg import nodes

    N = dace.symbol("N", dtype=dace.int64)

    @dace.program
    def three_stages(A: dace.float64[N], C: dace.float64[N]) -> None:
        T = dace.define_local([N], dtype=dace.float64)
        for i in dace.map[0:N]:
            T[i] = A[i] + 1.0
        for i in dace.map[0:N]:
            C[i] = T[i] * 2.0

    session = Session(three_stages.to_sdfg(simplify=True))
    session.canonicalize()
    session.enter_first_phase()
    assert any(isinstance(obj, nodes.MapEntry) for _, (obj, _) in session.row_index().items())
    return session


# Reproducer: phase_refusal grew past review shape with its batch and stage branches inline
# (tactics/server.py apply_moves_refusal/run_defaults_refusal).
def test_the_phase_helpers_refuse_batches_stages_and_scopes() -> None:
    session = structured_session()
    assert "phase scopes" in str(phase_refusal(session, "set_scope", {"labels": ["doall0"]}))
    assert "scoped" in str(phase_refusal(session, "list_moves", {"scope": "anything"}))
    assert "a stage of the phase scopes" in str(run_defaults_refusal(session, "placement"))
    assert run_defaults_refusal(session, "moves") is None
    assert "not a stage" in str(run_defaults_refusal(session, "round"))
    assert apply_moves_refusal(session, [{"kind": "doall-fusion", "labels": ["doall0"]}]) is None
    scoped = apply_moves_refusal(session, [{"kind": "tile-doall", "labels": ["doall0"], "scope": "k0"}])
    assert str(scoped).startswith("move 0: ")


N = dace.symbol("N", dtype=dace.int64)


def test_every_reply_counts_the_forced_moves_the_program_still_has(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reproducer (never remove): run_statistics guessed from the calls which forced moves a rollback took back, and
    missed kept tunes, written kernels, automatic rollbacks and batches. The session counts them."""
    session = Session(scatter.to_sdfg(simplify=True))
    loop = next(label for label, (row, _) in session.row_index().items() if isinstance(row, LoopRegion))
    move = {"kind": "for-to-doall", "labels": [loop]}
    calls = [
        ("apply_move", {**move, "force": True}, None, True),
        ("view_tree", {}, None, True),
        ("apply_move", {"kind": "rollback", "labels": []}, None, True),
    ]
    sent: list[Reply] = []

    def recv() -> object:
        if not calls:
            raise EOFError
        return calls.pop(0)

    monkeypatch.setattr(server, "started_session", lambda setup: session)
    monkeypatch.setattr(server, "pin", lambda *args: None)
    monkeypatch.setattr(signal, "signal", lambda *args: None)
    pipe = cast(Any, SimpleNamespace(recv=recv, send=sent.append))
    serve(pipe, Setup(kernel="k0", preset="S", datatype="float64", gpu=False))

    assert [(reply.error, reply.forced_moves) for reply in sent] == [("", None), ("", 1), ("", 1), ("", 0)]


# Reproducer: finalize loaded the bench data it never reads, and apply_moves with verify=none loaded it before
# checking verify (tactics/server.py serve).
def test_data_loads_only_for_calls_that_measure_or_check() -> None:
    assert needs_data("tune_move", {}, True)
    assert needs_data("get_performance", {}, True)
    assert needs_data("write_kernel", {}, True)
    assert needs_data("apply_moves", {}, True)
    assert needs_data("apply_moves", {"verify": "each"}, True)
    assert not needs_data("apply_moves", {"verify": "none"}, True)
    assert not needs_data("finalize", {}, True)
    assert not needs_data("apply_move", {}, True)
    assert not needs_data("set_scope", {"labels": ["map_0"]}, True)
