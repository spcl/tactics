# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The storage moves: ``lift-transient`` moves a doall body's temporary out to the program, ``privatize-transient``
moves it back, and ``set-lifetime`` sets when a temporary is allocated. Each is listed only where its check accepts
it, applies, rolls back, and replays from the journal to the same program."""

import copy
from pathlib import Path

import dace
import numpy as np
import pytest
from dace.sdfg import nodes
from dace.transformation.passes.lift_transients import lift_transients
from helpers import content_of

from tactics.records import MoveStatus
from tactics.server import answer, applied
from tactics.session import Session
from tactics.stages.categories import MoveName
from tactics.wire import Stage

ROWS, COLS = 5, 4
SIZES = {"N": ROWS, "K": COLS}
NO_DATA: tuple[dict[str, np.ndarray], None] = ({}, None)


def elementwise(state: dace.SDFGState, src: str, src_index: str, dst: str, code: str, dst_index: str = "k") -> None:
    """``dst[dst_index] = f(src[src_index])`` for ``k`` in ``0:K``, as one doall with a Python statement."""
    state.add_mapped_tasklet(
        f"{dst}_from_{src}",
        {"k": "0:K"},
        {"x": dace.Memlet(f"{src}[{src_index}]")},
        f"y = {code}",
        {"y": dace.Memlet(f"{dst}[{dst_index}]")},
        external_edges=True,
    )


def transient_in_a_doall_body(read_first: bool = False) -> dace.SDFG:
    """``doall i: {tmp = 2 * A[i]; B[i] = reversed(tmp) + 1}`` with ``tmp[K]`` the body's own temporary;
    ``read_first`` reads ``tmp`` before writing it, so its value would cross from one call of the body to the next."""
    body = dace.SDFG("row_body")
    for name in ("N", "K", "i"):
        body.add_symbol(name, dace.int64)
    body.add_array("a", ["N", "K"], dace.float64)
    body.add_array("b", ["N", "K"], dace.float64)
    body.add_array("tmp", ["K"], dace.float64, transient=True)
    first = body.add_state("first", is_start_block=True)
    second = body.add_state_after(first, "second")
    fill, flip = (second, first) if read_first else (first, second)
    elementwise(fill, "a", "i, k", "tmp", "x * 2.0")
    elementwise(flip, "tmp", "K - 1 - k", "b", "x + 1.0", "i, k")

    sdfg = dace.SDFG("rows_through_a_temporary" + ("_read_first" if read_first else ""))
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("K", dace.int64)
    sdfg.add_array("A", ["N", "K"], dace.float64)
    sdfg.add_array("B", ["N", "K"], dace.float64)
    state = sdfg.add_state("rows", is_start_block=True)
    entry, exit_ = state.add_map("rows", {"i": "0:N"})
    nest = state.add_nested_sdfg(body, {"a"}, {"b"}, {"N": "N", "K": "K", "i": "i"})
    state.add_memlet_path(state.add_read("A"), entry, nest, dst_conn="a", memlet=dace.Memlet("A[0:N, 0:K]"))
    state.add_memlet_path(nest, exit_, state.add_write("B"), src_conn="b", memlet=dace.Memlet("B[0:N, 0:K]"))
    sdfg.validate()
    return sdfg


def transient_lifted_out_of_a_doall_body() -> dace.SDFG:
    """:func:`transient_in_a_doall_body` with ``tmp[K, N]`` already lifted to the program, as the input of
    ``privatize-transient``."""
    sdfg = transient_in_a_doall_body()
    lift_transients(sdfg)
    sdfg.validate()
    return sdfg


def branching_row_body(name: str) -> dace.SDFG:
    """``tmp = 2 * a[i] + s; b[i] = (reversed(tmp) + 1) if i is even else (tmp - 1)``: a body with a branch, so the
    stages after fusion keep it nested."""
    body = dace.SDFG(name)
    for symbol in ("N", "K", "i"):
        body.add_symbol(symbol, dace.int64)
    body.add_array("a", ["N", "K"], dace.float64)
    body.add_array("s", [1], dace.float64)
    body.add_array("b", ["N", "K"], dace.float64)
    body.add_array("tmp", ["K"], dace.float64, transient=True)
    fill = body.add_state("fill", is_start_block=True)
    even, odd, done = body.add_state("even"), body.add_state("odd"), body.add_state("done")
    body.add_edge(fill, even, dace.InterstateEdge(condition="i % 2 == 0"))
    body.add_edge(fill, odd, dace.InterstateEdge(condition="i % 2 != 0"))
    body.add_edge(even, done, dace.InterstateEdge())
    body.add_edge(odd, done, dace.InterstateEdge())
    fill.add_mapped_tasklet(
        "tmp_from_a",
        {"k": "0:K"},
        {"x": dace.Memlet("a[i, k]"), "w": dace.Memlet("s[0]")},
        "y = x * 2.0 + w",
        {"y": dace.Memlet("tmp[k]")},
        external_edges=True,
    )
    elementwise(even, "tmp", "K - 1 - k", "b", "x + 1.0", "i, k")
    elementwise(odd, "tmp", "k", "b", "x - 1.0", "i, k")
    return body


def two_doalls_with_a_scalar_prelude_and_a_body_temporary() -> dace.SDFG:
    """``doall i: {s = A[i, 0] + 1; branching body A -> B}`` then the same from ``B`` to ``D``: after the default
    moves each doall holds its prelude beside a nested body, which declares ``tmp``."""
    sdfg = dace.SDFG("two_doalls_with_a_scalar_prelude")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("K", dace.int64)
    for name in ("A", "B", "D"):
        sdfg.add_array(name, ["N", "K"], dace.float64)
    state = sdfg.add_state("rows", is_start_block=True)
    middle = state.add_access("B")
    for tag, source, target in (("first", state.add_read("A"), middle), ("second", middle, state.add_write("D"))):
        entry, exit_ = state.add_map(f"rows_{tag}", {"i": "0:N"})
        nest = state.add_nested_sdfg(
            branching_row_body(f"row_body_{tag}"),
            {"a": None, "s": None},
            {"b": None},
            {"N": "N", "K": "K", "i": "i"},
        )
        scalar = sdfg.add_scalar(f"s_{tag}", dace.float64, transient=True)[0]
        prelude = state.add_tasklet(f"prelude_{tag}", {"x": None}, {"y": None}, "y = x + 1.0")
        held = state.add_access(scalar)
        state.add_memlet_path(source, entry, prelude, dst_conn="x", memlet=dace.Memlet(f"{source.data}[i, 0]"))
        state.add_memlet_path(source, entry, nest, dst_conn="a", memlet=dace.Memlet(f"{source.data}[0:N, 0:K]"))
        state.add_edge(prelude, "y", held, None, dace.Memlet(f"{scalar}[0]"))
        state.add_edge(held, None, nest, "s", dace.Memlet(f"{scalar}[0]"))
        state.add_memlet_path(nest, exit_, target, src_conn="b", memlet=dace.Memlet(f"{target.data}[0:N, 0:K]"))
    sdfg.validate()
    return sdfg


def temporary_sized_by_an_assigned_symbol() -> dace.SDFG:
    """``M = N + 1; tmp[M]`` allocated once per call: no program-wide lifetime fits a shape that ``M`` sizes."""
    sdfg = dace.SDFG("temporary_sized_by_an_assigned_symbol")
    sdfg.add_symbol("N", dace.int64)
    sdfg.add_symbol("M", dace.int64)
    sdfg.add_array("A", ["N"], dace.float64)
    sdfg.add_array("tmp", ["M"], dace.float64, transient=True, lifetime=dace.AllocationLifetime.SDFG)
    start = sdfg.add_state("start", is_start_block=True)
    use = sdfg.add_state("use")
    sdfg.add_edge(start, use, dace.InterstateEdge(assignments={"M": "N + 1"}))
    use.add_mapped_tasklet(
        "fill",
        {"i": "0:N"},
        {"x": dace.Memlet("A[i]")},
        "y = x",
        {"y": dace.Memlet("tmp[i]")},
        external_edges=True,
    )
    sdfg.validate()
    return sdfg


def session_of(sdfg: dace.SDFG, tmp_path: Path) -> Session:
    return Session(sdfg, work_dir=str(tmp_path), sizes={"N": ROWS, "K": COLS})


def lifted(tmp_path: Path, read_first: bool = False) -> Session:
    """A session of :func:`transient_in_a_doall_body` with ``tmp`` lifted by its listed move."""
    if read_first:
        with pytest.warns(UserWarning, match='uninitialized transient "tmp"'):
            sdfg = transient_in_a_doall_body(read_first)
    else:
        sdfg = transient_in_a_doall_body(read_first)
    sut = session_of(sdfg, tmp_path)
    (move,) = sut.list_moves(MoveName.LIFT_TRANSIENT)
    result = sut.apply_move(MoveName.LIFT_TRANSIENT, move.labels, container=move.container)
    assert result.status is MoveStatus.APPLIED, result
    return sut


def nests_owning_tmp(sdfg: dace.SDFG) -> list[tuple[object, ...]]:
    """The shape of ``tmp`` in every nest that declares it as its own temporary."""
    return [
        tuple(nested.arrays["tmp"].shape)
        for nested in sdfg.all_sdfgs_recursive()
        if nested.parent is not None and "tmp" in nested.arrays and nested.arrays["tmp"].transient
    ]


def tasklets(sdfg: dace.SDFG) -> list[nodes.Tasklet]:
    return [node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, nodes.Tasklet)]


def test_lift_transient_is_listed_on_the_doall_with_the_body_temporary() -> None:
    sut = Session(transient_in_a_doall_body(), sizes={"N": ROWS, "K": COLS})

    listed = sut.list_moves(MoveName.LIFT_TRANSIENT)

    assert [(move.labels, move.container) for move in listed] == [(("doall0",), "tmp")]


# Reproducer (never remove): a view in the body of any doall made list_moves raise, so qe_vexx_k offered no move at all.
def test_a_view_of_a_body_temporary_is_not_lifted_and_hides_no_move(tmp_path: Path) -> None:
    sdfg = transient_in_a_doall_body()
    (body,) = [nested for nested in sdfg.all_sdfgs_recursive() if nested is not sdfg]
    body.add_view("seen", ["K"], dace.float64)
    (flip,) = [state for state in body.states() if state.label == "second"]
    (tmp,) = [node for node in flip.data_nodes() if node.data == "tmp"]
    (read,) = flip.out_edges(tmp)
    view = flip.add_access("seen")
    flip.remove_edge(read)
    flip.add_edge(view, None, read.dst, read.dst_conn, dace.Memlet(data="seen", subset=read.data.subset))
    flip.add_edge(tmp, None, view, "views", dace.Memlet("tmp[0:K]"))
    for edge in flip.out_edges(read.dst):
        if edge.data.data == "tmp":
            edge.data.data = "seen"
    sdfg.validate()
    sut = Session(sdfg, work_dir=str(tmp_path), sizes=SIZES)

    assert [(move.labels, move.container) for move in sut.list_moves(MoveName.LIFT_TRANSIENT)] == [(("doall0",), "tmp")]
    refused = sut.apply_move(MoveName.LIFT_TRANSIENT, ["doall0"], container="seen")
    assert refused.status is MoveStatus.ILLEGAL and "declares the temporary array 'seen'" in refused.reason


def test_a_lifted_temporary_holds_one_slab_per_iteration_and_the_results_stay(tmp_path: Path) -> None:
    rng = np.random.default_rng(0)
    a = rng.standard_normal((ROWS, COLS))
    expected = 2.0 * a[:, ::-1] + 1.0

    sut = lifted(tmp_path)
    out = np.zeros_like(a)
    sut.sdfg(A=a, B=out, N=ROWS, K=COLS)

    desc = sut.sdfg.arrays["tmp"]
    # a one-dimensional array is Fortran-packed too, so the pass appends the doall's dimension
    assert desc.transient and [str(d) for d in desc.shape] == ["K", "N"]
    assert desc.lifetime == dace.AllocationLifetime.SDFG
    assert nests_owning_tmp(sut.sdfg) == [], "the body reads the slab it is passed"
    np.testing.assert_allclose(out, expected)


def test_after_the_default_moves_each_lift_leaves_the_other_doalls_body_temporaries_listed(tmp_path: Path) -> None:
    # Reproducer (never remove): the cleanup after a lift re-nested every map body the stages after fusion had
    # flattened, so the other doall's nest left its doall and its lift was no longer listed (bench VT: 1 of 12
    # lifts applied, ault 937666).
    sut = Session(two_doalls_with_a_scalar_prelude_and_a_body_temporary(), work_dir=str(tmp_path), sizes=SIZES)
    sut.run_defaults(Stage.MOVES)
    reference = copy.deepcopy(sut.sdfg)
    listed = sut.list_moves(MoveName.LIFT_TRANSIENT)

    results = []
    while remaining := sut.list_moves(MoveName.LIFT_TRANSIENT):
        results.append(sut.apply_move(MoveName.LIFT_TRANSIENT, remaining[0].labels, container=remaining[0].container))

    assert len(listed) == 2
    assert [result.status for result in results] == [MoveStatus.APPLIED] * 2, results
    a = np.random.default_rng(2).standard_normal((ROWS, COLS))
    expected, out = np.zeros_like(a), np.zeros_like(a)
    reference(A=a, B=np.zeros_like(a), D=expected, N=ROWS, K=COLS)
    sut.sdfg(A=a, B=np.zeros_like(a), D=out, N=ROWS, K=COLS)
    np.testing.assert_array_equal(out, expected)


def test_privatize_transient_moves_a_lifted_temporary_back_into_the_body(tmp_path: Path) -> None:
    sut = lifted(tmp_path)
    (move,) = sut.list_moves(MoveName.PRIVATIZE_TRANSIENT)

    result = sut.apply_move(MoveName.PRIVATIZE_TRANSIENT, (), container=move.container)

    assert result.status is MoveStatus.APPLIED, result
    assert move.container == "tmp" and "tmp" not in sut.sdfg.arrays
    assert nests_owning_tmp(sut.sdfg) == [(dace.symbol("K"),)]
    a = np.random.default_rng(1).standard_normal((ROWS, COLS))
    out = np.zeros_like(a)
    sut.sdfg(A=a, B=out, N=ROWS, K=COLS)
    np.testing.assert_array_equal(out, 2.0 * a[:, ::-1] + 1.0)


def test_privatize_refuses_a_temporary_whose_value_crosses_calls_of_the_body(tmp_path: Path) -> None:
    sut = lifted(tmp_path, read_first=True)

    listed = sut.list_moves(MoveName.PRIVATIZE_TRANSIENT)
    result = sut.apply_move(MoveName.PRIVATIZE_TRANSIENT, (), container="tmp")

    assert listed == []
    assert result.status is MoveStatus.ILLEGAL
    assert "carry values between calls" in result.reason


def test_set_lifetime_refuses_a_program_lifetime_for_a_shape_an_assigned_symbol_sizes(tmp_path: Path) -> None:
    sut = Session(temporary_sized_by_an_assigned_symbol(), work_dir=str(tmp_path), sizes={"N": ROWS})

    listed = {(move.container, move.lifetime) for move in sut.list_moves(MoveName.SET_LIFETIME)}
    refused = sut.apply_move(MoveName.SET_LIFETIME, (), container="tmp", lifetime="persistent")
    scoped = sut.apply_move(MoveName.SET_LIFETIME, (), container="tmp", lifetime="scope")

    assert listed == {("tmp", "scope")}
    assert refused.status is MoveStatus.ILLEGAL and "'M'" in refused.reason and "assigned" in refused.reason
    assert scoped.status is MoveStatus.APPLIED, scoped
    assert sut.sdfg.arrays["tmp"].lifetime == dace.AllocationLifetime.Automatic


def test_set_lifetime_refuses_the_lifetime_the_array_has(tmp_path: Path) -> None:
    sut = lifted(tmp_path)

    listed = {move.lifetime for move in sut.list_moves(MoveName.SET_LIFETIME) if move.container == "tmp"}
    same = sut.apply_move(MoveName.SET_LIFETIME, (), container="tmp", lifetime="program")

    assert listed == {"scope", "persistent"}
    assert same.status is MoveStatus.ILLEGAL and "already has lifetime" in same.reason


def test_each_storage_move_rolls_back_to_the_program_before_it(tmp_path: Path) -> None:
    sut = session_of(transient_in_a_doall_body(), tmp_path)
    start = content_of(sut.sdfg)
    (move,) = sut.list_moves(MoveName.LIFT_TRANSIENT)
    sut.apply_move(MoveName.LIFT_TRANSIENT, move.labels, container="tmp")
    after_lift = content_of(sut.sdfg)

    sut.apply_move(MoveName.SET_LIFETIME, (), container="tmp", lifetime="persistent")
    sut.apply_move(MoveName.ROLLBACK, ())
    back_to_lift = content_of(sut.sdfg)
    sut.apply_move(MoveName.ROLLBACK, ())

    assert back_to_lift == after_lift
    assert content_of(sut.sdfg) == start


def test_the_storage_moves_add_no_tasklet_and_leave_every_tasklet_python(tmp_path: Path) -> None:
    sut = session_of(transient_in_a_doall_body(), tmp_path)
    before = len(tasklets(sut.sdfg))

    (move,) = sut.list_moves(MoveName.LIFT_TRANSIENT)
    sut.apply_move(MoveName.LIFT_TRANSIENT, move.labels, container="tmp")
    sut.apply_move(MoveName.SET_LIFETIME, (), container="tmp", lifetime="persistent")
    sut.apply_move(MoveName.SET_LIFETIME, (), container="tmp", lifetime="scope")
    sut.apply_move(MoveName.PRIVATIZE_TRANSIENT, (), container="tmp")

    assert len(tasklets(sut.sdfg)) == before
    assert {t.language for t in tasklets(sut.sdfg)} == {dace.Language.Python}


def test_a_journal_of_storage_moves_replays_to_the_same_program(tmp_path: Path) -> None:
    sut = session_of(transient_in_a_doall_body(), tmp_path / "made")
    (move,) = sut.list_moves(MoveName.LIFT_TRANSIENT)
    calls = [
        {"kind": MoveName.LIFT_TRANSIENT, "labels": list(move.labels), "container": "tmp"},
        {"kind": MoveName.SET_LIFETIME, "labels": [], "container": "tmp", "lifetime": "persistent"},
        {"kind": MoveName.SET_LIFETIME, "labels": [], "container": "tmp", "lifetime": "scope"},
        {"kind": MoveName.PRIVATIZE_TRANSIENT, "labels": [], "container": "tmp"},
    ]
    replayed = session_of(transient_in_a_doall_body(), tmp_path / "replayed")

    made = [answer(sut, "apply_move", call, NO_DATA, timed=False) for call in calls]
    again = [answer(replayed, "apply_move", call, NO_DATA, timed=False) for call in calls]

    assert all(applied("apply_move", reply) for reply in made + again), made + again
    assert content_of(replayed.sdfg) == content_of(sut.sdfg)
    assert [m.kind for m in replayed.applied] == [call["kind"] for call in calls]
