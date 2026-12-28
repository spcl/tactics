# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""Tactics' own phases: ``next_phase`` runs the defaults of the phases between, ``prev_phase`` takes the current
phase back completely, ``goto_phase`` returns to an earlier one, and every tool works only in its phases."""

import dace
import numpy as np
from dace.libraries.standard.nodes.external_call import external_calls
from dace.sdfg import nodes
from helpers import canonicalize_unfused

from tactics.answer_models import StepStatus
from tactics.run_settings import RunSettings
from tactics.server import answer
from tactics.session import Session
from tactics.wire import ApplyMoves, ListMoves

N = dace.symbol("N", dtype=dace.int64)


@dace.program
def three_stages(A: dace.float64[N], C: dace.float64[N]) -> None:
    T = np.empty_like(A)
    for i in dace.map[0:N]:
        T[i] = A[i] + 1.0
    for i in dace.map[0:N]:
        C[i] = T[i] * 2.0


def fresh(agent_phases: tuple[str, ...] = ()) -> Session:
    sut = Session(three_stages.to_sdfg(simplify=True), settings=RunSettings.model_validate({"phases": agent_phases}))
    canonicalize_unfused(sut)
    sut.enter_first_phase()
    return sut


def doalls(sut: Session) -> list[str]:
    sut.describe()
    return [label for label, (obj, _) in sut.row_index().items() if isinstance(obj, nodes.MapEntry)]


def test_prev_phase_takes_back_the_scopes_and_the_placement_the_way_in_ran() -> None:
    sut = fresh()
    structured_tree = sut.describe()
    sut.next_phase()
    sut.set_scope([doalls(sut)[0]])
    scoped_kernels = {ext.name for ext in external_calls(sut.sdfg)}

    into_scoped = sut.next_phase()
    back_to_scopes = sut.prev_phase()
    kernels_as_left = {ext.name for ext in external_calls(sut.sdfg)}
    unplaced_as_left = sut.unplaced is None
    back_to_structured = sut.prev_phase()

    assert (into_scoped.status, into_scoped.phase) == (StepStatus.MOVED, "scoped")
    assert any(ran.startswith("placement") for ran in into_scoped.ran), "leaving scopes places every kernel"
    assert (back_to_scopes.phase, back_to_scopes.undone) == ("scopes", ("scoped",))
    assert kernels_as_left == scoped_kernels and unplaced_as_left, "the scopes as the agent left them, not placed"
    assert back_to_structured.phase == "structured"
    assert not external_calls(sut.sdfg) and sut.describe() == structured_tree


def test_goto_phase_returns_to_an_earlier_phase_and_refuses_a_later_one() -> None:
    sut = fresh()
    tree = sut.describe()
    for _ in range(3):
        sut.next_phase()
    last = sut.next_phase()

    later = sut.goto_phase("kernels")
    back = sut.goto_phase("structured")

    assert (last.status, last.phase) == (StepStatus.REFUSED, "kernels")
    assert later.status == StepStatus.REFUSED
    assert (back.status, back.undone) == (StepStatus.MOVED, ("kernels", "scoped", "scopes"))
    assert sut.describe() == tree


def test_a_packet_without_the_structured_phase_starts_in_scopes_after_the_default_moves() -> None:
    sut = fresh(("scopes", "kernels"))

    first = sut.prev_phase()
    step = sut.next_phase()

    assert (first.status, first.phase) == (StepStatus.REFUSED, "scopes"), "the agent's first phase has no way back"
    assert (step.phase, step.ran) == (
        "kernels",
        ("placement: every kernel placed", "scoped: no move inside the kernels"),
    )


def test_a_tool_of_another_phase_is_refused_and_moves_inside_a_kernel_wait_for_the_scoped_phase() -> None:
    sut = fresh()

    early_scope = answer(sut, "set_scope", {"labels": [doalls(sut)[0]]}, None)
    scoped_move = answer(sut, "list_moves", {"scope": "anything"}, None)
    sut.next_phase()
    late_move = answer(sut, "apply_move", {"kind": "doall-fusion", "labels": doalls(sut)[:2]}, None)

    assert "phase scopes" in early_scope.error and "structured" in early_scope.error
    assert "scoped" in scoped_move.error
    assert "phase scoped, structured" in late_move.error and "in the phase scopes" in late_move.error


# Reproducer (never remove): the guide of the scoped phase says list_moves takes a scope. The tool refused the argument,
# and without it the phase refused the call, so an agent could list no move inside a kernel.
def test_the_scoped_phase_lists_the_moves_of_one_kernel_or_of_every_kernel() -> None:
    sut = fresh()
    sut.next_phase()
    kernels = [sut.set_scope([label]).reason for label in doalls(sut)[:2]]
    sut.next_phase()

    def listed(**arguments: object) -> list[tuple[str | None, str, tuple[str, ...]]]:
        done = answer(sut, "list_moves", ListMoves.model_validate(arguments).model_dump(), None)
        assert not done.error, done.error
        return [(move.scope, move.kind, move.labels) for move in done.result]

    each = [listed(scope=kernel) for kernel in kernels]

    assert all(each) and [{scope for scope, _, _ in moves} for moves in each] == [{kernel} for kernel in kernels]
    everywhere = listed()
    assert set(everywhere) >= {move for moves in each for move in moves}
    assert {scope for scope, _, _ in everywhere} == set(sut.kernels())
    assert "name it (scope)" in answer(sut, "list_moves", {"labels": ["doall0"]}, None).error


# Reproducer (never remove): ApplyMove had no scope field, so apply_moves could not name a kernel in the scoped phase
def test_apply_moves_through_the_wire_takes_a_scope_in_the_scoped_phase() -> None:
    sut = fresh()
    sut.next_phase()
    kernel = sut.set_scope([doalls(sut)[0]]).reason
    sut.next_phase()
    (tile, *_) = sut.list_moves("tile-doall", scope=kernel)
    move = {"kind": tile.kind, "labels": list(tile.labels), "scope": kernel, "tile_sizes": [4]}

    done = answer(sut, "apply_moves", ApplyMoves.model_validate({"moves": [move], "verify": "none"}).model_dump(), None)

    assert not done.error and done.result.status == "applied"
    assert done.result.results[0].scope == kernel


def test_a_default_stage_of_a_later_phase_names_its_phase_and_the_way_there() -> None:
    """``run_defaults placement`` in the structured phase: the refusal says where the stage belongs and how to get
    there, as every other phase refusal does."""
    sut = fresh()

    refused = answer(sut, "run_defaults", {"stage": "placement"}, None)

    assert "a stage of the phase scopes" in refused.error and "in the phase structured" in refused.error
    assert "advance_phase" in refused.error


def test_leaving_a_phase_summarizes_its_moves_and_the_kernels() -> None:
    sut = fresh()
    (move, *_) = sut.list_moves("doall-fusion")
    sut.apply_move(move.kind, move.labels)

    left_structured = sut.next_phase()
    left_scopes = sut.next_phase()

    assert left_structured.summary.splitlines()[:2] == [
        "structured: 1 move(s) applied",
        f"  doall-fusion {' '.join(move.labels)}",
    ]
    assert left_scopes.summary.startswith("scopes: 0 move(s) applied")
    assert "kernels: " in left_scopes.summary and " on cpu" in left_scopes.summary


# Reproducer (never remove): the agent-phase filter only hid kinds from list_move_kinds and list_moves, so in a
# structured-only session apply_move, apply_moves and tune_move still ran run-on-cpu and persistent-kernel.
def test_a_kind_of_a_phase_the_agent_does_not_run_is_refused_by_every_move_tool() -> None:
    structured = fresh(("structured",))
    everything = fresh()
    label = doalls(structured)[0]

    for kind in ("run-on-cpu", "persistent-kernel"):
        move = {"kind": kind, "labels": [label]}
        for tool, arguments in (
            ("apply_move", move),
            ("apply_moves", {"moves": [move], "verify": "none"}),
            ("tune_move", {**move, "values": [[4]]}),
        ):
            refused = answer(structured, tool, arguments, None)
            assert kind in refused.error and "structured" in refused.error and "scopes" in refused.error, (tool, kind)
            assert "this agent runs" not in (answer(everything, tool, arguments, None).error or "")


# Reproducer (never remove): an agent without the scoped phase that called apply_scope_move with a kernel kind was
# sent to the phase scoped, which it never runs (tactics/server.py phase_refusal, 0.2.2 review).
def test_apply_scope_move_names_the_agents_phases_when_it_never_runs_the_scoped_phase() -> None:
    arguments = {"kind": "vectorize-doall", "scope": "K"}
    without_scoped = fresh(("structured", "scopes"))
    without_scoped.next_phase()
    everything = fresh()
    everything.next_phase()

    refused = answer(without_scoped, "apply_scope_move", arguments, None).error

    assert refused is not None and "this agent runs the phases structured, scopes" in refused
    assert "belongs to the phase scoped" in (answer(everything, "apply_scope_move", arguments, None).error or "")
