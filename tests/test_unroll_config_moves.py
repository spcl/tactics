# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations take sizes (dace.float64[N, 2]), which are not classes.
# pyright: reportGeneralTypeIssues=false
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""Unrolling moves (a loop or an outermost doall of a constant trip count, up to the agent's cap) and
``propagate-config``, which specializes the program for argument values behind a dispatch on them."""

from pathlib import Path

import dace
import numpy as np
import sympy
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, LoopRegion
from helpers import make_session

from tactics.answer_models import Move
from tactics.ir.names import is_copy
from tactics.records import MoveStatus
from tactics.replay import Script
from tactics.session import Session
from tactics.stages.moves import config_names, constant
from tactics.wire import Stage

N = dace.symbol("N", dtype=dace.int64)
K = dace.symbol("K", dtype=dace.int64)
SIZE = 6


@dace.program
def short_scan(a: dace.float64[8]) -> None:
    for k in range(1, 4):
        a[k] = a[k - 1] + a[k]


@dace.program
def long_scan(a: dace.float64[24]) -> None:
    for k in range(1, 20):
        a[k] = a[k - 1] + a[k]


@dace.program
def sized_scan(a: dace.float64[N]) -> None:
    for k in range(1, N):
        a[k] = a[k - 1] + a[k]


@dace.program
def short_scale(a: dace.float64[4], b: dace.float64[4]) -> None:
    for i in dace.map[0:4]:
        b[i] = 2.0 * a[i]


@dace.program
def long_scale(a: dace.float64[20], b: dace.float64[20]) -> None:
    for i in dace.map[0:20]:
        b[i] = 2.0 * a[i]


@dace.program
def sized_scale(a: dace.float64[N], b: dace.float64[N]) -> None:
    for i in dace.map[0:N]:
        b[i] = 2.0 * a[i]


@dace.program
def scale_then_shift(a: dace.float64[4], b: dace.float64[4]) -> None:
    tmp = np.empty_like(a)
    for i in dace.map[0:4]:
        tmp[i] = 2.0 * a[i]
    for i in dace.map[0:4]:
        b[i] = b[i] + tmp[i]


@dace.program
def repeat(a: dace.float64[N]) -> None:
    for k in range(K):
        for i in dace.map[0:N]:
            a[i] = a[i] * 0.5 + 1.0


@dace.program
def scaled(a: dace.float64[N], s: dace.float64) -> None:
    for i in dace.map[0:N]:
        a[i] = a[i] * s + 1.0


def labels_of(sut: Session, kind: type) -> list[str]:
    return [label for label, (obj, _) in sut.row_index().items() if isinstance(obj, kind)]


def count(sdfg: dace.SDFG, kind: type) -> int:
    return sum(isinstance(n, kind) for n, _ in sdfg.all_nodes_recursive())


def statements(sdfg: dace.SDFG) -> int:
    """The tasklets that compute: a copy is one whether a ``CopyLibraryNode`` or its one-element tasklet."""
    return sum(isinstance(n, nodes.Tasklet) and not is_copy(n) for n, _ in sdfg.all_nodes_recursive())


def loops(sdfg: dace.SDFG) -> list[LoopRegion]:
    return [b for b in sdfg.all_control_flow_blocks(recursive=True) if isinstance(b, LoopRegion)]


def conditionals(sdfg: dace.SDFG) -> list[ConditionalBlock]:
    return [b for b in sdfg.all_control_flow_blocks(recursive=True) if isinstance(b, ConditionalBlock)]


def repeated(a: np.ndarray, steps: int) -> np.ndarray:
    for _ in range(steps):
        a = a * 0.5 + 1.0
    return a


# unroll-for


def test_a_constant_loop_unrolls_into_one_body_copy_per_iteration(tmp_path: Path) -> None:
    sut = make_session(short_scan, tmp_path)
    body = statements(sut.sdfg)
    (loop,) = labels_of(sut, LoopRegion)

    result = sut.apply_move("unroll-for", [loop])

    assert (result.status, result.reason) == (MoveStatus.APPLIED, "LoopUnroll"), result
    assert loops(sut.sdfg) == []
    assert body > 0 and statements(sut.sdfg) == 3 * body
    a = np.random.default_rng(0).random(8)
    expected = a.copy()
    expected[:4] = np.cumsum(a[:4])
    sut.sdfg(a=a)
    np.testing.assert_allclose(a, expected, rtol=1e-14)


def test_a_loop_longer_than_the_cap_is_refused_and_unrolls_under_a_larger_cap(tmp_path: Path) -> None:
    sut = make_session(long_scan, tmp_path)
    (loop,) = labels_of(sut, LoopRegion)

    refused = sut.apply_move("unroll-for", [loop])

    assert refused.status is MoveStatus.ILLEGAL and "19 iterations" in refused.reason, refused
    assert sut.list_moves("unroll-for") == []
    assert sut.apply_move("unroll-for", [loop], max_iterations=19).status is MoveStatus.APPLIED
    assert loops(sut.sdfg) == []


def test_a_loop_of_symbolic_trip_count_is_refused(tmp_path: Path) -> None:
    sut = make_session(sized_scan, tmp_path)
    (loop,) = labels_of(sut, LoopRegion)

    result = sut.apply_move("unroll-for", [loop], max_iterations=1000)

    assert result.status is MoveStatus.ILLEGAL and "no constant trip count" in result.reason, result
    assert len(loops(sut.sdfg)) == 1


# unroll-doall


def test_a_constant_doall_unrolls_into_one_body_copy_per_iteration(tmp_path: Path) -> None:
    sut = make_session(short_scale, tmp_path)
    body = statements(sut.sdfg)
    (doall,) = labels_of(sut, nodes.MapEntry)

    result = sut.apply_move("unroll-doall", [doall])

    assert (result.status, result.reason) == (MoveStatus.APPLIED, "MapUnroll"), result
    assert count(sut.sdfg, nodes.MapEntry) == 0
    # each copy stores its element through a one-element copy, which statements() does not count
    assert body > 0 and statements(sut.sdfg) == 4 * body
    a, b = np.random.default_rng(1).random(4), np.zeros(4)
    sut.sdfg(a=a, b=b)
    np.testing.assert_allclose(b, 2.0 * a, rtol=0, atol=0)


def test_a_doall_longer_than_the_cap_is_refused_and_unrolls_under_a_larger_cap(tmp_path: Path) -> None:
    sut = make_session(long_scale, tmp_path)
    (doall,) = labels_of(sut, nodes.MapEntry)

    refused = sut.apply_move("unroll-doall", [doall])

    assert refused.status is MoveStatus.ILLEGAL and "20 iterations" in refused.reason, refused
    assert sut.list_moves("unroll-doall") == []
    assert sut.apply_move("unroll-doall", [doall], max_iterations=20).status is MoveStatus.APPLIED
    assert count(sut.sdfg, nodes.MapEntry) == 0


def test_a_doall_of_symbolic_range_is_refused(tmp_path: Path) -> None:
    sut = make_session(sized_scale, tmp_path)
    (doall,) = labels_of(sut, nodes.MapEntry)

    result = sut.apply_move("unroll-doall", [doall], max_iterations=1000)

    assert result.status is MoveStatus.ILLEGAL and "no constant trip count" in result.reason, result
    assert count(sut.sdfg, nodes.MapEntry) == 1


def test_a_doall_linked_to_another_computation_of_its_state_is_refused(tmp_path: Path) -> None:
    sut = make_session(scale_then_shift, tmp_path)
    first, _ = labels_of(sut, nodes.MapEntry)

    result = sut.apply_move("unroll-doall", [first])

    assert result.status is MoveStatus.ILLEGAL and "shares arrays" in result.reason, result
    assert count(sut.sdfg, nodes.MapEntry) == 2


# propagate-config


def test_propagate_config_is_offered_on_no_row_only_when_there_is_a_value_to_give(tmp_path: Path) -> None:
    offered = make_session(repeat, tmp_path / "a").list_moves("propagate-config")
    fixed = make_session(short_scan, tmp_path / "b").list_moves("propagate-config")

    assert [(move.kind, move.labels) for move in offered] == [("propagate-config", ())]
    assert fixed == []


def test_propagate_config_dispatches_to_a_specialized_body_whose_constant_loop_then_unrolls(tmp_path: Path) -> None:
    sut = make_session(repeat, tmp_path)

    result = sut.apply_move("propagate-config", [], config_values={"K": [3]})

    assert (result.status, result.reason) == (MoveStatus.APPLIED, "ConfigPropagation"), result
    (dispatch,) = conditionals(sut.sdfg)
    assert len(dispatch.branches) == 2 and dispatch.branches[1][0] is None  # the generic program is the else
    both = loops(sut.sdfg)
    assert len(both) == 2 and all(loop.sdfg is sut.sdfg for loop in both)  # inlined: rows of the tree
    (unroll,) = sut.list_moves("unroll-for")  # the specialized loop; the generic one runs K times
    assert sut.apply_move(unroll.kind, unroll.labels).status is MoveStatus.APPLIED
    assert len(loops(sut.sdfg)) == 1
    a = np.random.default_rng(2).random(SIZE)
    for steps in (3, 5):
        b = a.copy()
        sut.sdfg(a=b, N=SIZE, K=steps)
        np.testing.assert_allclose(b, repeated(a, steps), rtol=1e-14, err_msg=f"K={steps}")


def test_propagate_config_with_several_values_dispatches_on_each_and_runs_the_original_for_any_other(
    tmp_path: Path,
) -> None:
    sut = make_session(repeat, tmp_path)

    result = sut.apply_move("propagate-config", [], config_values={"K": [2, 3]})

    assert (result.status, result.reason) == (MoveStatus.APPLIED, "ConfigPropagation"), result
    (dispatch,) = conditionals(sut.sdfg)
    assert len(dispatch.branches) == 3 and dispatch.branches[2][0] is None  # one body per value, then the original
    a = np.random.default_rng(3).random(SIZE)
    for steps in (2, 3, 5):
        b = a.copy()
        sut.sdfg(a=b, N=SIZE, K=steps)
        np.testing.assert_allclose(b, repeated(a, steps), rtol=1e-14, err_msg=f"K={steps}")


# specialize-symbol


def test_specialize_symbol_is_refused_without_because_and_changes_nothing(tmp_path: Path) -> None:
    sut = make_session(repeat, tmp_path)

    result = sut.apply_move("specialize-symbol", [], symbol="K", value=3)

    assert result.status is MoveStatus.ILLEGAL and "because" in result.reason, result
    assert "K" in config_names(sut.sdfg)


def test_specialize_symbol_fixes_a_symbol_without_a_dispatch_and_its_loop_unrolls(tmp_path: Path) -> None:
    sut = make_session(repeat, tmp_path)
    assert [(m.kind, m.labels) for m in sut.list_moves("specialize-symbol")] == [("specialize-symbol", ())]

    result = sut.apply_move("specialize-symbol", [], symbol="K", value=3, because="K is 3 on every call")

    assert result.status is MoveStatus.APPLIED and result.warning is not None, result
    assert result.warning.startswith("assumes: K is 3 on every call"), result
    assert conditionals(sut.sdfg) == []  # no original body kept
    (unroll,) = sut.list_moves("unroll-for")
    assert sut.apply_move(unroll.kind, unroll.labels).status is MoveStatus.APPLIED
    a = np.random.default_rng(4).random(SIZE)
    b = a.copy()
    sut.sdfg(a=b, N=SIZE, K=3)
    np.testing.assert_allclose(b, repeated(a, 3), rtol=1e-14)


def test_specialize_symbol_fixes_a_scalar_argument(tmp_path: Path) -> None:
    sut = make_session(scaled, tmp_path)

    result = sut.apply_move("specialize-symbol", [], symbol="s", value=0.5, because="s is 0.5 on every call")

    assert result.status is MoveStatus.APPLIED, result
    a = np.random.default_rng(5).random(SIZE)
    b = a.copy()
    sut.sdfg(a=b, N=SIZE, s=0.5)
    np.testing.assert_allclose(b, a * 0.5 + 1.0, rtol=1e-14)


def test_specialize_symbol_refuses_a_missing_name_or_value_an_array_the_program_writes_and_kernels(
    tmp_path: Path,
) -> None:
    sut = make_session(repeat, tmp_path)
    cases: dict[str, dict[str, object]] = {
        "takes symbol and value": {"symbol": "K"},
        "'Q' names no argument": {"symbol": "Q", "value": 1},
        "blocked by specialize_variant": {"symbol": "a", "value": 1.0},  # an array the program writes
    }

    for reason, arguments in cases.items():
        result = sut.apply_move("specialize-symbol", [], because="tested", **arguments)  # type: ignore[arg-type]
        assert result.status is MoveStatus.ILLEGAL and reason in result.reason, (arguments, result)
    sut.run_defaults(Stage.SCOPES)
    closed = sut.apply_move("specialize-symbol", [], symbol="K", value=3, because="tested")
    assert closed.status is MoveStatus.ILLEGAL and "has kernels" in closed.reason, closed
    assert sut.list_moves("specialize-symbol") == []


def test_propagate_config_keeps_the_signature_and_the_codegen_flags(tmp_path: Path) -> None:
    sut = make_session(repeat, tmp_path)
    sut.canonicalize()
    names, sections = list(sut.sdfg.arg_names), sut.sdfg.openmp_sections
    assert sections is False, "canonicalization no longer switches openmp_sections off; this test pins nothing"

    sut.apply_move("propagate-config", [], config_values={"K": [3]})

    assert (sut.sdfg.arg_names, sut.sdfg.openmp_sections) == (names, sections)


def test_propagate_config_without_values_with_unknown_names_or_values_dace_refuses_is_illegal(tmp_path: Path) -> None:
    sut = make_session(repeat, tmp_path)

    cases: dict[str, dict[str, list[int | float]]] = {
        "pass config_values": {},
        "['Q'] name no argument": {"Q": [1]},
        "list no value": {"K": []},
        "blocked by ConfigPropagation": {"a": [1.0]},  # an array the program writes
    }

    for reason, values in cases.items():
        result = sut.apply_move("propagate-config", [], config_values=values)
        assert result.status is MoveStatus.ILLEGAL and reason in result.reason, (values, result)
    assert conditionals(sut.sdfg) == []


def test_propagate_config_is_closed_once_the_program_has_kernels(tmp_path: Path) -> None:
    sut = make_session(repeat, tmp_path)
    sut.run_defaults(Stage.SCOPES)

    result = sut.apply_move("propagate-config", [], config_values={"K": [3]})

    assert result.status is MoveStatus.ILLEGAL and "has kernels" in result.reason, result
    assert sut.list_moves("propagate-config") == []


def test_undo_takes_propagate_config_back_to_the_program_before_it(tmp_path: Path) -> None:
    sut = make_session(repeat, tmp_path)
    sut.apply_move("propagate-config", [], config_values={"K": [3]})
    assert len(conditionals(sut.sdfg)) == 1

    sut.undo()

    assert conditionals(sut.sdfg) == [] and len(loops(sut.sdfg)) == 1


def test_a_script_unrolls_with_the_cap_its_move_carries_and_records_it(tmp_path: Path) -> None:
    sut = Script(make_session(long_scan, tmp_path))
    (label,) = labels_of(sut.session, LoopRegion)

    done = sut.apply(Move(kind="unroll-for", labels=(label,), max_iterations=19))

    assert done.max_iterations == 19
    assert not labels_of(sut.session, LoopRegion)


# Reproducer (item 14): `constant` only caught `TypeError`, so an unevaluable constant escaped as `ValueError`.
def test_constant_returns_none_for_an_unevaluable_expression() -> None:
    assert constant(float("nan"), dace.SDFG("constants")) is None


def test_constant_evaluates_known_values() -> None:
    sdfg = dace.SDFG("constants")

    assert constant(sympy.sympify("2 + 2"), sdfg) == 4
