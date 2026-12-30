# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""Authored moves: a catalogue folder of DaCe pattern transformations that sessions load as ``authored``.
A session offers an authored move where DaCe's matcher finds it, applies it, and rolls it back like any move."""

from pathlib import Path

import dace
import numpy as np
import pytest
from dace.transformation.dataflow import MapExpansion
from helpers import doall_count

from tactics.answer_models import BatchStatus
from tactics.records import MoveStatus, Refusal
from tactics.run_settings import RunSettings
from tactics.server import CALLS
from tactics.session import CheckData, Session
from tactics.stages.authored import AuthoredMove, CatalogueError, apply_authored, load_catalogue, matches
from tactics.stages.performance import Reference

N = dace.symbol("N", dtype=dace.int64)
SIZE = 16
EXPAND = """
from dace.transformation.dataflow import MapExpansion

TRANSFORMATION = MapExpansion
ROWS = ("map_entry",)
TEXT = "a doall over several dimensions becomes one doall per dimension, nested"
"""


@dace.program
def grid(a: dace.float64[N, N], b: dace.float64[N, N], c: dace.float64[N]) -> None:
    for i, j in dace.map[0:N, 0:N]:
        b[i, j] = a[i, j] * 2.0
    for i in dace.map[0:N]:
        c[i] = a[i, 0] + 1.0


def catalogue(tmp_path: Path, entries: dict[str, str]) -> Path:
    folder = tmp_path / "catalogue"
    for kind, source in entries.items():
        (folder / kind).mkdir(parents=True)
        (folder / kind / "move.py").write_text(source)
    return folder


def session(tmp_path: Path, disabled: tuple[str, ...] = ()) -> Session:
    moves = load_catalogue(catalogue(tmp_path, {"expand-doall": EXPAND}))
    sut = Session(
        grid.to_sdfg(simplify=True),
        work_dir=str(tmp_path),
        sizes={"N": SIZE},
        catalogue=moves,
        settings=RunSettings.model_validate({"disabled": disabled}),
    )
    sut.canonicalize()
    return sut


def test_an_authored_move_is_offered_where_it_matches_applies_and_rolls_back(tmp_path: Path) -> None:
    sut = session(tmp_path)
    tree, before = sut.describe(), doall_count(sut)

    (move,) = sut.list_moves("expand-doall")
    done = sut.apply_move("expand-doall", list(move.labels))

    assert done.status is MoveStatus.APPLIED
    assert doall_count(sut) == before + 1, "the two-dimensional doall became two nested doalls"
    sut.apply_move("rollback", [])
    assert sut.describe() == tree and doall_count(sut) == before


def test_the_kinds_listing_names_an_authored_move_and_its_row(tmp_path: Path) -> None:
    sut = session(tmp_path)

    listed = CALLS["list_move_kinds"](sut)
    assert isinstance(listed, list)
    kinds = {kind.kind: kind for kind in listed}

    assert kinds["expand-doall"].rows == ("doall",) and kinds["expand-doall"].runs == "MapExpansion"


def test_a_row_the_transformation_rejects_and_switched_off_authored_moves_are_refused(tmp_path: Path) -> None:
    sut = session(tmp_path)
    (offered,) = sut.list_moves("expand-doall")
    one_dimensional = next(
        label
        for label, (obj, _) in sut.row_index().items()
        if isinstance(obj, dace.nodes.MapEntry) and label != offered.labels[0]
    )
    off = session(tmp_path / "off", disabled=("authored",))

    rejected = sut.apply_move("expand-doall", [one_dimensional])
    switched = off.apply_move("expand-doall", list(offered.labels))

    assert (rejected.status, rejected.refusal) == (MoveStatus.ILLEGAL, Refusal.WRONG_ROW_KIND)
    assert (switched.status, switched.refusal) == (MoveStatus.ILLEGAL, Refusal.CATEGORY_OFF)
    assert off.list_moves("expand-doall") == []


def test_a_catalogue_entry_without_its_fields_does_not_load(tmp_path: Path) -> None:
    folder = catalogue(tmp_path, {"broken": "TRANSFORMATION = None\n"})

    with pytest.raises(CatalogueError, match="broken"):
        load_catalogue(folder)


def grid_check() -> CheckData:
    """The data at the check size and what ``grid`` computes from it."""
    a = np.arange(SIZE * SIZE, dtype=np.float64).reshape(SIZE, SIZE) / SIZE
    reference = Reference({"b": a * 2.0, "c": a[:, 0] + 1.0}, 1e-12, 1e-12)
    return CheckData({"a": a, "b": np.zeros((SIZE, SIZE)), "c": np.zeros(SIZE)}, reference, {"N": SIZE})


def test_user_move_applies_and_checks(tmp_path: Path) -> None:
    sut = session(tmp_path)
    (move,) = sut.list_moves("expand-doall")

    done = sut.apply_moves([{"kind": "expand-doall", "labels": list(move.labels)}], check=grid_check())

    assert (done.status, done.reason, done.unchecked) == (BatchStatus.APPLIED, "", ""), (
        "applied and checked against the oracle"
    )
    assert doall_count(sut) == doall_count(session(tmp_path / "fresh")) + 1


def test_broken_user_move_names_the_entry(tmp_path: Path) -> None:
    folder = catalogue(tmp_path, {"expand-doall": EXPAND, "half-written": "from dace import nothing_here\n"})

    with pytest.raises(CatalogueError, match=r"half-written: move.py does not run: ImportError"):
        load_catalogue(folder)


# Reproducer (never remove): on a placed program an authored move inside a kernel answered applied and changed nothing:
# it rewrote the program kept from before the placement, which was then dropped (0.2.4).
def test_an_authored_move_inside_a_placed_kernel_changes_that_kernel(tmp_path: Path) -> None:
    sut = session(tmp_path)
    (doall,) = sut.list_moves("expand-doall")
    scope = sut.set_scope(list(doall.labels)).reason
    sut.place({scope: "cpu"})
    body = sut.kernel(scope).standalone_sdfg
    before = sum(isinstance(n, dace.nodes.MapEntry) for n, _ in body.all_nodes_recursive())
    (move,) = sut.list_moves("expand-doall", scope=scope)

    done = sut.apply_move("expand-doall", move.labels, scope=scope)

    assert done.status is MoveStatus.APPLIED, done
    body = sut.kernel(scope).standalone_sdfg
    assert sum(isinstance(n, dace.nodes.MapEntry) for n, _ in body.all_nodes_recursive()) == before + 1


@pytest.mark.parametrize("taken", ["tile-doall", "define-scope", "unset-scope", "write-kernel"])
def test_an_entry_named_like_a_built_in_move_does_not_load(tmp_path: Path, taken: str) -> None:
    """Reproducer (never remove): the entry replaced the built-in, even one the run had switched off. One named
    like a scope change made every such change count as the agent's own code."""
    with pytest.raises(CatalogueError, match=f"{taken}: a built-in move has this name"):
        load_catalogue(catalogue(tmp_path, {taken: EXPAND}))


def test_a_catalogue_that_is_no_folder_is_an_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reproducer (never remove): a mistyped TACTICS_CATALOGUE dropped every authored move without a word."""
    monkeypatch.setenv("TACTICS_CATALOGUE", str(tmp_path / "mistyped"))

    with pytest.raises(CatalogueError, match="mistyped"):
        Session(grid.to_sdfg(simplify=True), work_dir=str(tmp_path))


@dace.program
def doubled_grid(a: dace.float64[N, N], b: dace.float64[N, N]) -> None:
    for i, j in dace.map[0:N, 0:N]:
        b[i, j] = a[i, j] * 2.0


def expand_move() -> AuthoredMove:
    return AuthoredMove("expand-doall", MapExpansion, ("map_entry",), "a doall becomes one doall per dimension")


# Reproducer: apply_authored indexed rows[0] with no guard (stages review, authored.py).
def test_apply_authored_with_no_rows_is_refused() -> None:
    sdfg = doubled_grid.to_sdfg(simplify=True)

    assert apply_authored(sdfg, expand_move(), []) == "expand-doall takes 1 rows, not 0."


# Reproducer: apply_authored resolved the owner from rows[0] only (stages review, authored.py).
def test_apply_authored_across_two_sdfgs_is_refused() -> None:
    sdfg = dace.SDFG("twoowners")
    sdfg.add_array("A", [8], dace.float64)
    sdfg.add_array("B", [8], dace.float64)
    state = sdfg.add_state("s", is_start_block=True)
    (top, _) = state.add_map("top", {"i": "0:8"})
    inner = dace.SDFG("inner")
    inner.add_array("T", [8], dace.float64, transient=True)
    istate = inner.add_state("body", is_start_block=True)
    (sub, _) = istate.add_map("sub", {"i": "0:8"})
    state.add_nested_sdfg(inner, {"T"}, {"T"})
    move = AuthoredMove("pair", MapExpansion, ("map_entry", "other"), "two rows")

    refused = apply_authored(sdfg, move, [top, sub])

    assert isinstance(refused, str) and "different SDFGs" in refused


# Reproducer: matches never called can_be_applied despite its docstring (stages review, authored.py).
def test_matches_skips_sites_can_be_applied_rejects(monkeypatch: pytest.MonkeyPatch) -> None:
    sdfg = doubled_grid.to_sdfg(simplify=True)
    move = expand_move()

    assert list(matches(sdfg, move)), "the 2-D map is a site before the filter"

    monkeypatch.setattr(MapExpansion, "can_be_applied_to", classmethod(lambda cls, *a, **k: False))

    assert list(matches(sdfg, move)) == []
