# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""For-loop tiling moves: tile a sequential loop at the agent's size and untile it back; each leaves a program that
computes the same."""

import re
from pathlib import Path

import dace
import numpy as np
import pytest
from dace.libraries.standard.nodes.external_call import external_calls
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.canonicalize.untile_loops import UntileLoops
from helpers import structure

from tactics.answer_models import Move
from tactics.ir.introspect import Row
from tactics.records import MoveStatus, Refusal, Refused
from tactics.session import Session
from tactics.stages.moves import plan_move, plan_tile_for, plan_untile_for
from tactics.stages.rewrite import Rewrite

#: Why the assumed precision moves of these tests keep results correct.
ROUNDING = "the outputs stay within the check tolerance"

N = dace.symbol("N", dtype=dace.int64)
SIZE = 21  # not a multiple of the tile, so the last tile is partial


@dace.program
def running_sum(a: dace.float64[N], b: dace.float64[N]) -> None:
    for i in range(1, N):
        a[i] = a[i - 1] + b[i]


def session(tmp_path: Path) -> Session:
    return Session(running_sum.to_sdfg(simplify=True), work_dir=str(tmp_path), sizes={"N": SIZE})


def loop_labels(sut: Session) -> list[str]:
    return re.findall(r"\b(for\d+)\b", sut.describe())


def loop_count(sut: Session) -> int:
    return sum(isinstance(r, LoopRegion) for r in sut.sdfg.all_control_flow_regions(recursive=True))


def computes_running_sum(sut: Session) -> None:
    a, b = np.zeros(SIZE), np.arange(SIZE, dtype=np.float64)
    sut.sdfg(a=a, b=b, N=SIZE)
    expected = np.concatenate([[0.0], np.cumsum(b[1:])])
    np.testing.assert_allclose(a, expected, rtol=0, atol=0)


def test_a_tiled_for_loop_holds_a_loop_over_one_tile_and_untiling_gives_one_loop_back(tmp_path: Path) -> None:
    sut = session(tmp_path)
    (loop,) = loop_labels(sut)

    tiled = sut.apply_move("tile-for", [loop], tile_sizes=[8])

    assert tiled.status is MoveStatus.APPLIED, tiled
    assert loop_count(sut) == 2
    computes_running_sum(sut)
    (move,) = sut.list_moves("untile-for")
    untiled = sut.apply_move("untile-for", list(move.labels))
    assert untiled.status is MoveStatus.APPLIED, untiled
    assert loop_count(sut) == 1
    computes_running_sum(sut)


@dace.program
def column_steps(a: dace.float64[N, N], b: dace.float64[N, N]) -> None:
    for j in range(1, N):
        for i in dace.map[0:N]:
            a[j, i] = a[j - 1, i] + b[j, i]


def test_untiling_around_a_kernel_renames_the_iterator_inside_it_and_the_kernel_still_builds(tmp_path: Path) -> None:
    sut = Session(column_steps.to_sdfg(simplify=True), work_dir=str(tmp_path), sizes={"N": SIZE})
    sut.canonicalize()
    sut.default_scopes()
    (loop,) = loop_labels(sut)
    (old,) = [r.loop_variable for r in sut.sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)]

    assert sut.apply_move("tile-for", [loop], tile_sizes=[8]).status is MoveStatus.APPLIED
    # a change between: an untile right after its tile is answered by rollback, which keeps the old iterator
    (kernel,) = [ext.name for ext in external_calls(sut.sdfg)]
    assert (
        sut.apply_move("set-fp-mode", [], fp_mode="strict-ieee", scope=kernel, because=ROUNDING).status
        is MoveStatus.APPLIED
    )
    (move,) = sut.list_moves("untile-for")
    assert sut.apply_move("untile-for", list(move.labels)).status is MoveStatus.APPLIED

    (ext,) = external_calls(sut.sdfg)
    (new,) = [r.loop_variable for r in sut.sdfg.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)]
    assert new != old and new in ext.abi_order and old not in ext.abi_order
    assert new in ext.standalone_sdfg.symbols and old not in ext.standalone_sdfg.symbols
    sut.prepare_kernel(ext.name)
    sut.default_build(ext.name)
    assert ext.name in sut.builds


def test_a_for_tile_is_one_size_of_at_least_two(tmp_path: Path) -> None:
    sut = session(tmp_path)
    (loop,) = loop_labels(sut)

    result = sut.apply_move("tile-for", [loop], tile_sizes=[8, 8])

    assert result.status is MoveStatus.ILLEGAL
    assert "one size of at least 2" in result.reason


def test_an_untiled_for_loop_offers_no_untiling(tmp_path: Path) -> None:
    sut = session(tmp_path)

    assert sut.list_moves("untile-for") == []


def test_untile_for_refuses_rather_than_report_a_change_it_did_not_make(tmp_path: Path) -> None:
    sut = Session(running_sum.to_sdfg(simplify=True), work_dir=str(tmp_path), sizes={"N": SIZE})
    (tile,) = sut.list_moves("tile-for")
    assert sut.apply_move("tile-for", tile.labels, tile_sizes=[8]).status is MoveStatus.APPLIED
    (tiles,) = [
        r
        for r in sut.sdfg.all_control_flow_regions(recursive=True)
        if isinstance(r, LoopRegion) and any(isinstance(b, LoopRegion) for b in r.nodes())
    ]
    move = plan_move(Move(kind="untile-for", labels=()), [Row(tiles)])
    assert isinstance(move, Rewrite), move
    move.commit()

    refused = move.commit()

    assert isinstance(refused, Refused) and "no longer untiles" in refused, refused


WIDTH = 8


@dace.program
def counted(A: dace.float64[WIDTH]) -> None:
    for i in range(WIDTH):
        A[i] += 1.0


def tile_loop_setup() -> tuple[dace.SDFG, Row]:
    """A `for` loop over `counted`, used both to pin the tile-size refusal and to tile once for untile tests."""
    sdfg = counted.to_sdfg(simplify=True)
    (loop,) = [b for b in sdfg.nodes() if isinstance(b, LoopRegion)]
    row = Row(loop)
    return sdfg, row


def test_a_loop_tile_size_must_tile() -> None:
    _, row = tile_loop_setup()

    refused = plan_tile_for(row, ())

    assert isinstance(refused, Refused)
    assert refused.refusal is Refusal.ARGUMENT


def tiled_loop() -> tuple[dace.SDFG, Row, Rewrite]:
    """The tile loop of `counted` tiled once, with its `untile-for` plan: the commit path under test."""
    sdfg, _ = tile_loop_setup()
    (loop,) = [b for b in sdfg.nodes() if isinstance(b, LoopRegion)]
    tiled = plan_tile_for(Row(loop), (4,))
    assert isinstance(tiled, Rewrite)
    tiled.commit()
    probed = [
        (row, plan)
        for region in sdfg.all_control_flow_regions(recursive=True)
        if isinstance(region, LoopRegion)
        for row in [Row(region)]
        for plan in [plan_untile_for(row)]
    ]
    (row, plan) = next((row, plan) for row, plan in probed if isinstance(plan, Rewrite))
    return sdfg, row, plan


# Reproducer (item 6): `plan_untile_for` probed on a parentless copy, then the commit raised when the program
# refused; the refusal is now an answer, and the program is untouched.
def test_an_untile_refused_in_place_is_a_refusal(monkeypatch: pytest.MonkeyPatch) -> None:
    sdfg, _, plan = tiled_loop()
    before = structure(sdfg)

    def refused_in_place(self: UntileLoops, loop: object, sdfg: dace.SDFG) -> bool:
        return False

    monkeypatch.setattr(UntileLoops, "untile_loop", refused_in_place)
    result = plan.commit()

    assert isinstance(result, Refused)
    assert structure(sdfg) == before
