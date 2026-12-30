# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""Doall tiling moves: tile a doall at the agent's sizes and untile it back, collapse nested doalls into one
parallel space and expand it again; each leaves a program that computes the same."""

import copy
import re
from pathlib import Path

import dace
import numpy as np
import pytest
from dace.sdfg import nodes
from helpers import one_map

from tactics.ir.introspect import Row
from tactics.records import MoveStatus, Refusal, Refused
from tactics.session import Session
from tactics.stages.moves import plan_tile_doall
from tactics.stages.rewrite import Rewrite

N = dace.symbol("N", dtype=dace.int64)
SIZE = 40  # not a multiple of the tile, so the last tile is partial


@dace.program
def scale_add(a: dace.float64[N, N], b: dace.float64[N, N]) -> None:
    for i, j in dace.map[0:N, 0:N]:
        b[i, j] = 2.0 * a[i, j] + 1.0


def session(tmp_path: Path) -> Session:
    return Session(scale_add.to_sdfg(simplify=True), work_dir=str(tmp_path), sizes={"N": SIZE})


def doall_labels(sut: Session) -> list[str]:
    states = re.findall(r"\b(state\d+)\b", sut.describe())
    sut.expand(states)
    return re.findall(r"\b(doall\d+)\b", sut.describe())


def maps(sut: Session) -> list[list[str]]:
    return [n.map.params for n, _ in sut.sdfg.all_nodes_recursive() if isinstance(n, nodes.MapEntry)]


def computes_scale_add(sut: Session) -> None:
    rng = np.random.default_rng(5)
    a, b = rng.random((SIZE, SIZE)), np.zeros((SIZE, SIZE))
    sut.sdfg(a=a, b=b, N=SIZE)
    np.testing.assert_allclose(b, 2.0 * a + 1.0, rtol=0, atol=0)


def test_a_doall_offers_tiling_and_expansion(tmp_path: Path) -> None:
    sut = session(tmp_path)
    (doall,) = doall_labels(sut)

    kinds = {move.kind for move in sut.list_moves() if move.labels[:1] == (doall,)}

    assert {"tile-doall", "unflatten-doall"} <= kinds


def test_a_tiled_doall_steps_over_tiles_and_untiling_restores_one_doall(tmp_path: Path) -> None:
    sut = session(tmp_path)
    (doall,) = doall_labels(sut)

    tiled = sut.apply_move("tile-doall", [doall], tile_sizes=[8, 16])

    assert tiled.status is MoveStatus.APPLIED, tiled
    assert len(maps(sut)) == 2, maps(sut)
    computes_scale_add(sut)
    (pair,) = sut.list_moves("untile-doall")
    untiled = sut.apply_move("untile-doall", list(pair.labels))
    assert untiled.status is MoveStatus.APPLIED, untiled
    assert len(maps(sut)) == 1, maps(sut)
    computes_scale_add(sut)


def test_tile_sizes_must_name_every_dimension(tmp_path: Path) -> None:
    sut = session(tmp_path)
    (doall,) = doall_labels(sut)

    result = sut.apply_move("tile-doall", [doall], tile_sizes=[8])

    assert result.status is MoveStatus.ILLEGAL
    assert "one positive size each" in result.reason


def test_tile_sizes_of_one_everywhere_tile_nothing_and_are_refused(tmp_path: Path) -> None:
    sut = session(tmp_path)
    (doall,) = doall_labels(sut)

    result = sut.apply_move("tile-doall", [doall], tile_sizes=[1, 1])

    assert result.status is MoveStatus.ILLEGAL
    assert len(maps(sut)) == 1


def test_a_listed_tiling_applies_as_listed(tmp_path: Path) -> None:
    sut = session(tmp_path)
    (doall,) = doall_labels(sut)
    (move,) = [m for m in sut.list_moves("tile-doall") if m.labels == (doall,)]

    result = sut.apply_move(move.kind, move.labels, move.tile_sizes)

    assert move.tile_sizes == (32, 32)
    assert result.status is MoveStatus.APPLIED, result
    assert len(maps(sut)) == 2
    computes_scale_add(sut)


def test_an_expanded_doall_collapses_back_into_one_parallel_space(tmp_path: Path) -> None:
    sut = session(tmp_path)
    (doall,) = doall_labels(sut)

    expanded = sut.apply_move("unflatten-doall", [doall])

    assert expanded.status is MoveStatus.APPLIED, expanded
    assert sorted(len(params) for params in maps(sut)) == [1, 1]
    computes_scale_add(sut)
    (pair,) = sut.list_moves("flatten-doalls")
    collapsed = sut.apply_move("flatten-doalls", list(pair.labels))
    assert collapsed.status is MoveStatus.APPLIED, collapsed
    assert [len(params) for params in maps(sut)] == [2]
    computes_scale_add(sut)


def written_twice() -> dace.SDFG:
    """doall i: doall j, whose exit hands two halves of ``A`` on through two access nodes."""
    sdfg = dace.SDFG("written_twice")
    sdfg.add_array("A", [4, 6], dace.float64)
    state = sdfg.add_state()
    outer, outer_exit = state.add_map("outer", {"i": "0:4"})
    inner, inner_exit = state.add_map("inner", {"j": "0:3"})
    body = state.add_tasklet("body", {}, {"x", "y"}, "x = 1.0; y = 2.0")
    state.add_nedge(outer, inner, dace.Memlet())
    state.add_nedge(inner, body, dace.Memlet())
    after = state.add_write("A")
    for half, (out, first) in enumerate((("x", 0), ("y", 3))):
        node = state.add_access("A")
        for exit_node in (inner_exit, outer_exit):
            exit_node.add_in_connector(f"IN_{half}")
            exit_node.add_out_connector(f"OUT_{half}")
        state.add_edge(body, out, inner_exit, f"IN_{half}", dace.Memlet(f"A[i, j + {first}]"))
        state.add_edge(inner_exit, f"OUT_{half}", node, None, dace.Memlet(f"A[i, {first}:{first + 3}]"))
        state.add_edge(node, None, outer_exit, f"IN_{half}", dace.Memlet(f"A[i, {first}:{first + 3}]"))
        state.add_edge(outer_exit, f"OUT_{half}", after, None, dace.Memlet(f"A[0:4, {first}:{first + 3}]"))
    sdfg.validate()
    return sdfg


# Reproducer (never remove): the outer edges were kept by array name, so flattening lost one of the two and left an
# invalid program.
def test_two_doalls_that_hand_one_array_on_through_two_nodes_stay_nested(tmp_path: Path) -> None:
    sut = Session(written_twice(), work_dir=str(tmp_path))
    labels = doall_labels(sut)

    refused = sut.apply_move("flatten-doalls", labels)

    assert len(labels) == 2 and refused.status is MoveStatus.ILLEGAL, refused
    assert refused.refusal is Refusal.DEPENDENCE, refused
    sut.sdfg.validate()


def filled_then_summed(filled: str) -> dace.SDFG:
    """``out[i, j] = sum of a[i, j, :]`` over a doall in a doall, as fusing the zero fill into the sum leaves it: both
    writes pass an access node between the exits, one node for both (``together``) or one each
    (``apart``), the fill's also ordered before the exit by an empty memlet (``ordered``)."""
    sdfg = dace.SDFG("filled_then_summed")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_array("a", [N, N, 3], dace.float64)
    sdfg.add_array("out", [N, N], dace.float64)
    state = sdfg.add_state()
    outer, outer_exit = state.add_map("rows", {"i": "0:N"})
    inner, inner_exit = state.add_map("cells", {"j": "0:N"})
    terms, terms_exit = state.add_map("terms", {"n": "0:3"})
    fill = state.add_tasklet("fill", {}, {"o"}, "o = 0.0")
    term = state.add_tasklet("term", {"x"}, {"o"}, "o = x")
    state.add_nedge(inner, fill, dace.Memlet())
    state.add_nedge(fill, terms, dace.Memlet())
    state.add_memlet_path(
        state.add_read("a"), outer, inner, terms, term, dst_conn="x", memlet=dace.Memlet("a[i, j, n]")
    )
    summed = state.add_access("out")
    zeros = summed if filled == "together" else state.add_access("out")
    if filled == "ordered":
        state.add_nedge(zeros, outer_exit, dace.Memlet())
    state.add_memlet_path(fill, inner_exit, zeros, src_conn="o", memlet=dace.Memlet("out[i, j]"))
    plus = "lambda x, y: x + y"
    state.add_memlet_path(term, terms_exit, inner_exit, summed, src_conn="o", memlet=dace.Memlet("out[i, j]", wcr=plus))
    state.add_memlet_path(summed, outer_exit, state.add_write("out"), memlet=dace.Memlet("out[i, 0:N]"))
    sdfg.validate()
    return sdfg


# Reproducer (never remove): MapCollapse refuses an access node between the exits, so 12 GPU kernels of
# icon_velocity_tendencies ran one thread per level, each over 94752 cells (1332 ms at preset L).
@pytest.mark.parametrize("filled", ["together", "apart", "ordered"])
def test_a_nest_that_hands_its_output_on_through_an_access_node_flattens(filled: str) -> None:
    sut = Session(filled_then_summed(filled), sizes={"N": 6})
    (pair,) = sut.list_moves("flatten-doalls")
    a = np.random.default_rng(0).random((6, 6, 3))

    result = sut.apply_move("flatten-doalls", list(pair.labels))

    assert result.status is MoveStatus.APPLIED, result
    assert sorted(len(params) for params in maps(sut)) == [1, 2]
    out = np.full((6, 6), 7.0)
    copy.deepcopy(sut.sdfg)(a=a, out=out, N=6)
    np.testing.assert_allclose(out, a.sum(axis=2))


def test_a_planned_tile_names_every_dimension() -> None:
    _, state, entry = one_map()
    row = Row(entry, state)

    refused = plan_tile_doall(row, (4, 4))

    assert isinstance(refused, Refused)
    assert refused.refusal is Refusal.ARGUMENT
    assert isinstance(plan_tile_doall(row, (4,)), Rewrite)
