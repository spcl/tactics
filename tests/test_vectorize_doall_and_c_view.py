# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations take sizes (dace.float64[N, 2]), which are not classes.
# pyright: reportGeneralTypeIssues=false
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""``vectorize-doall`` vectorizes the one doall it names; ``view_tree`` prints bodies as Python or as C, which
shows a vectorized body's tile functions. Printing never changes the program."""

from pathlib import Path
from typing import Any, NoReturn

import dace
import numpy as np
import pytest
from dace.libraries.tileops.dispatch import widest_function_isa
from dace.sdfg import nodes
from helpers import canonical_session_of, doall_labels, wide

from tactics.ir.emit_c import body_c
from tactics.records import MoveStatus
from tactics.session import Codegen, Session
from tactics.stages import vectorize as vectorize_module
from tactics.stages.categories import MoveName
from tactics.stages.performance import Reference
from tactics.stages.vectorize import DEFAULT_LANES, tile_lanes, vectorize_config, vectorize_refusal

N = dace.symbol("N", dace.int64, positive=True)
SIZE = 37  # not a multiple of the lanes: the masked remainder tile runs too


@dace.program
def axpy_then_reverse(x: dace.float64[N], y: dace.float64[N], z: dace.float64[N]) -> None:
    for i in dace.map[0:N]:
        y[i] = 2.0 * x[i] + y[i]
    for i in dace.map[0:N]:
        z[i] = y[N - 1 - i] * 3.0


T = dace.symbol("T", dace.int64, positive=True)


@dace.program
def accumulate_steps(x: dace.float64[N], y: dace.float64[N]) -> None:
    for _ in range(T):
        for i in dace.map[0:N]:
            y[i] = 2.0 * x[i] + y[i]


M = dace.symbol("M", dace.int64, positive=True)


@dace.program
def scale_rows(x: dace.float64[N], A: dace.float64[N, M]) -> None:
    for i in dace.map[0:N]:
        s = x[i] * 2.0
        for j in dace.map[0:M]:
            A[i, j] = s + A[i, j]


@dace.program
def absolute(x: dace.float64[N], y: dace.float64[N]) -> None:
    for i in dace.map[0:N]:
        if x[i] > 0:
            y[i] = x[i]
        else:
            y[i] = -x[i]


def session(tmp_path: Path) -> Session:
    return canonical_session_of(axpy_then_reverse, tmp_path, {"N": SIZE})


def state_of(sut: Session, label: str) -> str:
    """The label of the state that holds the doall ``label``."""
    state = sut.row_index()[label][1]
    assert state is not None
    return str(state.label)


def param(sut: Session, label: str) -> str:
    entry = sut.row_index()[label][0]
    assert isinstance(entry, dace.nodes.MapEntry)
    return str(entry.map.params[0])


def doall_writing(sut: Session, name: str) -> str:
    """The label of the top-level doall that writes ``name``."""
    for label, (obj, state) in sut.row_index().items():
        if isinstance(obj, dace.nodes.MapEntry) and state is not None and state.entry_node(obj) is None:
            if name in {e.data.data for e in state.out_edges(state.exit_node(obj))}:
                return label
    raise AssertionError(f"no top-level doall writes {name}")


def tile_call(node: dace.nodes.Node) -> bool:
    """Whether ``node`` is a C++ tasklet calling a tile function: what a vectorized body is made of."""
    return (
        isinstance(node, dace.nodes.Tasklet) and node.language is dace.Language.CPP and "tile_" in node.code.as_string
    )


def tile_calls(sdfg: dace.SDFG) -> int:
    return sum(tile_call(n) for n, _ in sdfg.all_nodes_recursive())


def correct(sut: Session) -> bool:
    x, y = np.arange(1.0, SIZE + 1), np.full(SIZE, 0.5)
    y_out = 2.0 * x + y
    expected = Reference({"y": y_out, "z": 3.0 * y_out[::-1]}, 1e-14, 0.0)
    report = sut.performance({"x": x, "y": y, "z": np.zeros(SIZE)}, expected, codegen=Codegen.FIRST)
    assert report.structured.error == "", report.structured
    return report.structured.correct is True


def test_vectorizing_one_doall_tiles_it_and_leaves_the_other_scalar(tmp_path: Path) -> None:
    sut = session(tmp_path)
    axpy, reverse = doall_writing(sut, "y"), doall_writing(sut, "z")
    listed = {m.labels[0]: m.lanes for m in sut.list_moves(MoveName.VECTORIZE_DOALL)}
    assert listed == {axpy: (DEFAULT_LANES,), reverse: (DEFAULT_LANES,)}

    result = sut.apply_move(MoveName.VECTORIZE_DOALL, [axpy], lanes=[4], isa="scalar")

    assert (result.status, result.reason) == (MoveStatus.APPLIED, "VectorizeMap"), result
    assert tile_calls(sut.sdfg) > 0
    obj, state = sut.row_index()[reverse]
    assert state is not None
    assert isinstance(obj, dace.nodes.MapEntry) and obj.map.range.ranges[0][2] == 1, "the other doall was tiled"
    assert not any(tile_call(n) for n in state.scope_subgraph(obj).nodes())
    assert correct(sut)


def test_an_unknown_isa_or_lane_count_is_refused_and_changes_nothing(tmp_path: Path) -> None:
    sut = session(tmp_path)
    axpy = doall_writing(sut, "y")

    wrong_isa = sut.apply_move(MoveName.VECTORIZE_DOALL, [axpy], lanes=[4], isa="mmx")
    no_lanes = sut.apply_move(MoveName.VECTORIZE_DOALL, [axpy], lanes=[], isa="avx2")

    assert wrong_isa.status is MoveStatus.ILLEGAL and "avx512" in wrong_isa.reason, wrong_isa
    assert no_lanes.status is MoveStatus.ILLEGAL and "lanes" in no_lanes.reason, no_lanes
    assert tile_calls(sut.sdfg) == 0


def test_lanes_passed_as_tile_sizes_are_refused_naming_the_argument_the_move_takes(tmp_path: Path) -> None:
    sut = session(tmp_path)
    axpy = doall_writing(sut, "y")

    result = sut.apply_move(MoveName.VECTORIZE_DOALL, [axpy], tile_sizes=[4], isa="scalar")

    assert result.status is MoveStatus.ILLEGAL, result
    assert "takes its sizes as lanes, not tile_sizes" in result.reason
    assert tile_calls(sut.sdfg) == 0


def test_the_lanes_are_the_given_ones() -> None:
    assert tile_lanes([8, 2]) == (8, 2)


def test_auto_targets_the_widest_isa_whose_tiles_a_standalone_kernel_renders() -> None:
    config = vectorize_config("auto", [8])
    # DaCe's own AUTO picks SVE on an SVE host, whose tiles call the runtime header that CPF refuses
    assert not isinstance(config, str), config
    assert config.target_isa is widest_function_isa(), config


def test_sve_is_refused_since_its_tiles_need_the_dace_runtime() -> None:
    refused = vectorize_config("sve", [8])
    assert isinstance(refused, str) and "neon" in refused, refused


def test_the_c_view_prints_a_scalar_body_with_its_accesses(tmp_path: Path) -> None:
    sut = session(tmp_path)
    axpy = doall_writing(sut, "y")
    i = param(sut, axpy)
    before = sut.sdfg.hash_sdfg()

    tree = sut.view(expand=[state_of(sut, axpy), axpy], c=[state_of(sut, axpy)])

    assert f"y[{i}] = (tmp0[0] + y[{i}]);" in tree, tree
    assert "auto " not in tree, tree
    assert sut.sdfg.hash_sdfg() == before, "printing changed the program"
    assert f"y[{i}] = (tmp0[0] + y[{i}]);" not in sut.view(python=[state_of(sut, axpy)])


def test_the_c_view_shows_a_vectorized_body_as_tile_functions(tmp_path: Path) -> None:
    sut = session(tmp_path)
    axpy = doall_writing(sut, "y")
    sut.apply_move(MoveName.VECTORIZE_DOALL, [axpy], lanes=[4], isa="scalar")
    state = state_of(sut, doall_writing(sut, "z"))

    c_tree, python_tree = sut.view(expand=[state, *doall_labels(sut)], c=[state]), sut.view(python=[state])

    assert "tile_load" in c_tree and "tile_store" in c_tree and "<not emitted" not in c_tree, c_tree
    assert "<not emitted" in python_tree, "the Python view spells no C++ tasklet"


def test_a_row_inside_a_c_row_keeps_its_own_language(tmp_path: Path) -> None:
    sut = session(tmp_path)
    axpy, reverse = doall_writing(sut, "y"), doall_writing(sut, "z")
    i, j = param(sut, axpy), param(sut, reverse)
    state = state_of(sut, axpy)

    tree = sut.view(expand=[state, axpy, reverse], c=[state], python=[reverse])

    assert f"y[{i}] = (tmp0[0] + y[{i}]);" in tree, tree
    assert f"z[{j}] = (y[" not in tree and f"z[{j}] = y[N - {j} - 1] * 3.0" in tree, tree
    refused = sut.set_language(["nowhere"], "c")
    assert refused.startswith("illegal") and "nowhere" in refused


def test_a_doall_nested_in_another_prints_its_state_once_and_its_accumulation_in_c(tmp_path: Path) -> None:
    sut = Session(accumulate_steps.to_sdfg(simplify=True), work_dir=str(tmp_path), sizes={"N": SIZE, "T": 3})
    sut.canonicalize()
    states = [label for label, (obj, _) in sut.row_index().items() if isinstance(obj, dace.SDFGState)]

    tree = sut.view(expand=[*states, *doall_labels(sut)], c=states)

    rows = [line.split("- ", 1)[1].split()[0] for line in tree.splitlines() if "- " in line and ": " not in line]
    assert len(rows) == len(set(rows)), tree
    assert any("+= tmp" in line for line in tree.splitlines()), tree


def test_rollback_restores_the_body_language_the_program_had(tmp_path: Path) -> None:
    sut = session(tmp_path)
    axpy = doall_writing(sut, "y")
    state = state_of(sut, axpy)
    sut.set_language([state], "c")
    sut.apply_move(MoveName.VECTORIZE_DOALL, [axpy], lanes=[4], isa="scalar")
    sut.set_language([state], "python")

    sut.apply_move("rollback", [])

    assert sut.languages == {state: "c"}
    assert tile_calls(sut.sdfg) == 0


def doall_with_a_branching_body() -> tuple[dace.SDFGState, dace.nodes.MapEntry]:
    """A doall whose nested body leaves its first state by one of two edges, each assigning ``k`` its own value."""
    inner = dace.SDFG("branching_body")
    inner.add_symbol("i", dace.int64)
    inner.add_symbol("k", dace.int64)
    first = inner.add_state("first", is_start_block=True)
    above, below = inner.add_state("above"), inner.add_state("below")
    inner.add_edge(first, above, dace.InterstateEdge(condition="i > 2", assignments={"k": "1"}))
    inner.add_edge(first, below, dace.InterstateEdge(condition="i <= 2", assignments={"k": "2"}))
    outer = dace.SDFG("branching")
    state = outer.add_state()
    entry, exit_ = state.add_map("branch", {"i": "0:4"})
    nest = state.add_nested_sdfg(inner, set(), set(), symbol_mapping={"i": "i"})
    state.add_nedge(entry, nest, dace.Memlet())
    state.add_nedge(nest, exit_, dace.Memlet())
    return state, entry


def test_the_c_view_assigns_on_a_conditional_edge_only_under_its_condition() -> None:
    state, entry = doall_with_a_branching_body()

    lines = [line.strip() for line in body_c(state, entry)]

    assert lines.count("k = 1;") == 1 and lines.count("k = 2;") == 1, lines
    assert lines[lines.index("k = 1;") - 1] == "if ((i > 2)) {", lines
    assert lines[lines.index("k = 2;") - 1] == "if ((i <= 2)) {", lines


def test_a_doall_inside_another_is_refused_and_the_program_is_unchanged(tmp_path: Path) -> None:
    sut = Session(scale_rows.to_sdfg(simplify=True), work_dir=str(tmp_path), sizes={"N": 7, "M": 5})
    sut.canonicalize()
    (inner,) = [
        label
        for label, (obj, state) in sut.row_index().items()
        if isinstance(obj, dace.nodes.MapEntry) and state is not None and state.entry_node(obj) is not None
    ]
    before = sut.sdfg.hash_sdfg()

    result = sut.apply_move(MoveName.VECTORIZE_DOALL, [inner], lanes=[4], isa="scalar")

    assert result.status is MoveStatus.ILLEGAL and "inside another doall" in result.reason, result
    assert inner not in {m.labels[0] for m in sut.list_moves(MoveName.VECTORIZE_DOALL)}
    assert sut.sdfg.hash_sdfg() == before and tile_calls(sut.sdfg) == 0


def test_a_doall_whose_body_branches_vectorizes_and_stays_correct(tmp_path: Path) -> None:
    sut = Session(absolute.to_sdfg(simplify=True), work_dir=str(tmp_path), sizes={"N": SIZE})
    sut.canonicalize()
    doall = doall_writing(sut, "y")

    result = sut.apply_move(MoveName.VECTORIZE_DOALL, [doall], lanes=[4], isa="scalar")

    assert (result.status, result.reason) == (MoveStatus.APPLIED, "VectorizeMap"), result
    assert tile_calls(sut.sdfg) > 0
    x = np.linspace(-1.0, 1.0, SIZE)
    report = sut.performance(
        {"x": x, "y": np.zeros(SIZE)}, Reference({"y": np.abs(x)}, 0.0, 0.0), codegen=Codegen.FIRST
    )
    assert report.structured.error == "" and report.structured.correct is True, report.structured


@dace.program
def five_species(out: dace.float64[5], x: dace.float64[5]) -> None:
    for i in dace.map[0:5]:
        out[i] = x[i] * 2.0


def test_a_doall_shorter_than_a_vector_is_not_offered_and_is_refused(tmp_path: Path) -> None:
    """cloudsc's loop over its 5 species, kept by canonicalization: 5 iterations fill no vector of 8 lanes, so the
    listing offers no vectorize-doall there and a vectorize-doall asked for anyway is refused, not attempted."""
    sut = Session(five_species.to_sdfg(simplify=True), work_dir=str(tmp_path), sizes={"N": SIZE})
    sut.canonicalize()
    (doall,) = doall_labels(sut)

    offered = sut.list_moves(MoveName.VECTORIZE_DOALL)
    done = sut.apply_move(MoveName.VECTORIZE_DOALL, [doall], lanes=[DEFAULT_LANES])

    assert offered == []
    assert done.status is MoveStatus.ILLEGAL and "fewer than 8 lanes" in str(done.reason)


#: Size of the maps and arrays the C-emitter tests build.
TEST_SIZE = 10


# Reproducer (never remove): the C view of such a body raised, and so did every later view of the program.
def test_a_body_c_cannot_show_is_named_in_the_tree(tmp_path: Path) -> None:
    inner = dace.SDFG("inner_continue")
    inner.add_array("y", [1], dace.float64)
    loop = dace.sdfg.state.LoopRegion("again", inner)
    loop.loop_variable = "k"
    loop.init_statement = dace.properties.CodeBlock("k = 0")
    loop.loop_condition = dace.properties.CodeBlock("k < 10")
    loop.update_statement = dace.properties.CodeBlock("k = k + 1")
    loop.inverted = True
    inner.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    write = body.add_tasklet("one", {}, {"out"}, "out = 1.0")
    body.add_edge(write, "out", body.add_write("y"), None, dace.Memlet("y[0]"))
    loop.add_edge(body, loop.add_continue("cont"), dace.InterstateEdge())
    outer = dace.SDFG("outer_continue")
    outer.add_array("y", [TEST_SIZE], dace.float64)
    state = outer.add_state()
    entry, exit_node = state.add_map("fill", {"i": f"0:{TEST_SIZE}"})
    nest = state.add_nested_sdfg(inner, {}, {"y"})
    state.add_nedge(entry, nest, dace.Memlet())
    state.add_memlet_path(nest, exit_node, state.add_write("y"), src_conn="y", memlet=dace.Memlet("y[i]"))
    sut = Session(outer, work_dir=str(tmp_path))
    rows = {id(row): label for label, (row, _) in sut.row_index().items()}

    assert "<not emitted: do-while loop for0 holds a continue" in sut.view(
        expand=[rows[id(state)], rows[id(entry)]], c=[rows[id(entry)]]
    )


# Reproducer: vectorize caught CRASHES on the trial (stages review, vectorize.py).
def test_vectorize_refusal_propagates_non_vectorizer_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args: Any, **kwargs: Any) -> NoReturn:
        raise RuntimeError("boom")

    monkeypatch.setattr(vectorize_module, "VectorizeMap", boom)
    config = vectorize_config("auto", [8])
    assert not isinstance(config, str)
    sdfg = wide.to_sdfg(simplify=True)
    (state,) = sdfg.states()
    (entry,) = [n for n in state.nodes() if isinstance(n, nodes.MapEntry)]

    with pytest.raises(RuntimeError, match="boom"):
        vectorize_refusal(state, entry, config)


# Reproducer: vectorize refusals stay refusals (stages review, vectorize.py).
def test_vectorize_refusal_keeps_narrow_refusals(monkeypatch: pytest.MonkeyPatch) -> None:
    def nope(*args: Any, **kwargs: Any) -> NoReturn:
        raise ValueError("nope")

    monkeypatch.setattr(vectorize_module, "VectorizeMap", nope)
    config = vectorize_config("auto", [8])
    assert not isinstance(config, str)
    sdfg = wide.to_sdfg(simplify=True)
    (state,) = sdfg.states()
    (entry,) = [n for n in state.nodes() if isinstance(n, nodes.MapEntry)]

    refused = vectorize_refusal(state, entry, config)

    assert refused is not None and "blocked by VectorizeMap" in refused and "nope" in refused
