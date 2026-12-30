# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""The bench's requests: ``relayout`` lays an argument out and ``change-precision`` casts one. The program works on
it as requested, is timed on data as the harness passes it, and hands the operations to the bench."""

import json
from pathlib import Path

import dace
import numpy as np
import pytest
from bench_run import SetConfig
from helpers import canonical_session, canonical_session_of
from relayout.ops import Permute, Requests, UnzipComplex, ZipComplex
from relayout.requests import parse_operation, requests_json

from tactics.answer_models import MoveResult
from tactics.records import MoveStatus, Refusal
from tactics.session import Codegen, Session
from tactics.stages.categories import Category, MoveName
from tactics.stages.finalize import BenchTarget, Final
from tactics.stages.layout import (
    argument_layouts,
    argument_operation,
    complex_arguments,
    judge_refusal,
    layout_operation,
    local_operation,
    logical_outputs,
    requests_of,
    unzipped,
)
from tactics.stages.performance import Reference
from tactics.stages.precision import mixed_products

N = dace.symbol("N", dace.int64, positive=True)
M = dace.symbol("M", dace.int64, positive=True)
SIZES = {"N": 6, "M": 5}
PERMUTE_A = {"action": "permute", "array": "A", "order": ["i1", "i0"]}
CAST_A = {"action": "cast", "array": "A", "to": "fp32"}
ROUNDING = "the outputs stay within the check tolerance"


@dace.program
def scaled_transpose(A: dace.float64[N, M], B: dace.float64[M, N]) -> None:  # noqa: N803
    for i, j in dace.map[0:M, 0:N]:
        B[i, j] = 2.0 * A[j, i]


@pytest.mark.parametrize(
    ("requests", "written"),
    [
        (Requests(), {}),
        (Requests(operations=(Permute(array="A", order=("i1", "i0")),)), {"operations": [PERMUTE_A]}),
    ],
)
def test_the_json_of_an_assembled_program_holds_its_requests_as_relayout_reads_them(
    requests: Requests, written: dict[str, object]
) -> None:
    sut = Final(library=Path("lib.so"), workspace_bytes="0", source="", link=(), kernels={}, requests=requests)

    assert sut.model_dump(mode="json")["requests"] == written
    assert f'"requests":{json.dumps(written, separators=(",", ":"))}' in sut.model_dump_json()


def session(tmp_path: Path) -> Session:
    return canonical_session_of(scaled_transpose, tmp_path, SIZES)


def extents(sut: Session, name: str) -> list[int]:
    return [int(dace.symbolic.evaluate(e, SIZES)) for e in sut.sdfg.arrays[name].shape]


def correct(sut: Session) -> bool:
    """Whether the program, fed and read back as the harness does, computes ``B = 2 A^T``."""
    a = np.arange(30.0).reshape(6, 5)
    report = sut.performance(
        {"A": a, "B": np.zeros((5, 6))}, Reference({"B": 2.0 * a.T}, 0.0, 0.0), codegen=Codegen.FIRST
    )
    assert report.structured.error == "", report.structured
    return report.structured.correct is True


def test_a_permuted_argument_is_taken_laid_out_and_the_program_stays_correct(tmp_path: Path) -> None:
    sut = session(tmp_path)

    result = sut.apply_move(MoveName.RELAYOUT, [], operation=PERMUTE_A)

    assert (result.status, result.reason) == (MoveStatus.APPLIED, "relayout permute"), result
    assert extents(sut, "A") == [5, 6]
    assert requests_json(requests_of(sut.layout, {})) == {"operations": [PERMUTE_A]}
    assert correct(sut)


def test_a_laid_out_output_is_read_back_into_its_logical_shape(tmp_path: Path) -> None:
    sut = session(tmp_path)
    pad = {"action": "pad", "array": "B", "digit": "i1", "amount": 3}

    result = sut.apply_move(MoveName.RELAYOUT, [], operation=pad)

    assert result.status is MoveStatus.APPLIED, result
    assert extents(sut, "B") == [5, 9]
    assert correct(sut)


def test_a_block_after_the_permute_names_the_digits_the_permute_left(tmp_path: Path) -> None:
    sut = session(tmp_path)
    block = {"action": "block", "array": "A", "digit": "i0", "factor": 4, "into": ["ib", "ii"]}

    sut.apply_move(MoveName.RELAYOUT, [], operation=PERMUTE_A)
    result = sut.apply_move(MoveName.RELAYOUT, [], operation=block)

    assert result.status is MoveStatus.APPLIED, result
    # i0 (N = 6, cut into 2 blocks of 4 with dead cells) is the inner axis after the permute: M, then the blocks
    assert extents(sut, "A") == [5, 2, 4]
    assert requests_json(requests_of(sut.layout, {})) == {"operations": [PERMUTE_A, block]}
    assert correct(sut)


def cast_argument(sut: Session, name: str, dtype: str = "float32") -> MoveResult:
    return sut.apply_move("change-precision", [], container=name, dtype=dtype, because=ROUNDING)


def graded_at(sut: Session, rtol: float) -> bool:
    """Whether the program computes ``B = 2 A^T`` within ``rtol`` on values no float32 holds."""
    a = np.arange(1.0, 31.0).reshape(6, 5) / 3.0
    report = sut.performance(
        {"A": a, "B": np.zeros((5, 6))}, Reference({"B": 2.0 * a.T}, rtol, 0.0), codegen=Codegen.FIRST
    )
    assert report.structured.error == "", report.structured
    return report.structured.correct is True


def test_a_cast_argument_is_taken_at_its_new_precision_and_graded_at_the_declared_one(tmp_path: Path) -> None:
    sut = session(tmp_path)

    result = cast_argument(sut, "A")

    assert result.status is MoveStatus.APPLIED, result
    assert sut.sdfg.arrays["A"].dtype == dace.float32
    assert requests_json(requests_of(sut.layout, {})) == {"operations": [CAST_A]}
    assert graded_at(sut, 1e-6)
    assert not graded_at(sut, 1e-12)


# A cast output is read back into float64 before the grade: the bench picks the band by the output's type, so a float32
# one would be graded looser than the judge grades it.
def test_a_cast_output_is_read_back_at_its_declared_type(tmp_path: Path) -> None:
    sut = session(tmp_path)
    cast_argument(sut, "B")
    layouts = argument_layouts(sut.unlaid, sut.layout)

    (read,) = logical_outputs({"B": np.ones(30, np.float32)}, layouts, SIZES, {}).values()

    assert read.dtype == np.float64 and read.shape == (5, 6)


def test_a_cast_and_a_permute_of_one_argument_keep_the_order_the_agent_gave(tmp_path: Path) -> None:
    sut = session(tmp_path)

    cast_argument(sut, "A")
    result = sut.apply_move(MoveName.RELAYOUT, [], operation=PERMUTE_A)

    assert result.status is MoveStatus.APPLIED, result
    assert sut.sdfg.arrays["A"].dtype == dace.float32 and extents(sut, "A") == [5, 6]
    assert requests_json(requests_of(sut.layout, {})) == {"operations": [CAST_A, PERMUTE_A]}
    assert graded_at(sut, 1e-6)


def test_relayout_takes_no_cast_and_names_the_move_that_does(tmp_path: Path) -> None:
    sut = session(tmp_path)

    refused = sut.apply_move(MoveName.RELAYOUT, [], operation=CAST_A)

    assert refused.status is MoveStatus.ILLEGAL and "change-precision" in refused.reason, refused
    assert sut.layout == ()


# Numerics switched off hides and refuses a cast, though the layout moves stay.
def test_without_numerics_an_argument_takes_a_layout_and_no_cast(tmp_path: Path) -> None:
    sut = session(tmp_path)
    sut.disabled_moves = frozenset({Category.NUMERICS})

    refused = cast_argument(sut, "A")
    through_relayout = sut.apply_move(MoveName.RELAYOUT, [], operation=CAST_A)

    assert refused.status is MoveStatus.ILLEGAL and refused.refusal is Refusal.CATEGORY_OFF, refused
    assert through_relayout.status is MoveStatus.ILLEGAL, through_relayout
    assert sut.list_moves("change-precision") == []
    assert sut.apply_move(MoveName.RELAYOUT, [], operation=PERMUTE_A).status is MoveStatus.APPLIED


def test_relayout_is_listed_until_another_move_and_refused_after_it(tmp_path: Path) -> None:
    sut = session(tmp_path)
    assert [(m.labels, m.operation) for m in sut.list_moves(MoveName.RELAYOUT)] == [((), PERMUTE_A)]
    (other, *_) = sut.list_moves("unflatten-doall")
    sut.apply_move(other.kind, other.labels)

    refused = sut.apply_move(MoveName.RELAYOUT, [], operation=PERMUTE_A)

    assert sut.list_moves(MoveName.RELAYOUT) == []
    assert refused.status is MoveStatus.ILLEGAL and "before any other change" in refused.reason, refused
    assert sut.layout == ()


def test_an_operation_on_no_argument_is_refused_with_the_arguments(tmp_path: Path) -> None:
    sut = session(tmp_path)

    refused = sut.apply_move(
        MoveName.RELAYOUT, [], operation={"action": "permute", "array": "T", "order": ["i1", "i0"]}
    )

    assert refused.status is MoveStatus.ILLEGAL and "['A', 'B']" in refused.reason, refused
    assert sut.layout == () and sut.unlaid is None


def test_rollback_takes_the_layout_back_with_the_program(tmp_path: Path) -> None:
    sut = session(tmp_path)
    sut.apply_move(MoveName.RELAYOUT, [], operation=PERMUTE_A)

    sut.apply_move("rollback", [])

    assert sut.layout == ()
    assert extents(sut, "A") == [6, 5]
    assert correct(sut)


@dace.program
def scale(x: dace.float64[N], y: dace.float64[N]) -> None:
    for i in dace.map[0:N]:
        y[i] = 2.0 * x[i]


def test_the_listed_relayout_applies_as_listed_and_none_is_listed_without_a_two_dimensional_argument(
    tmp_path: Path,
) -> None:
    sut = session(tmp_path)
    flat = Session(scale.to_sdfg(simplify=True), work_dir=str(tmp_path / "flat"), sizes=SIZES)
    flat.canonicalize()
    (listed,) = sut.list_moves(MoveName.RELAYOUT)

    result = sut.apply_move(MoveName.RELAYOUT, list(listed.labels), operation=listed.operation)

    assert result.status is MoveStatus.APPLIED, result
    assert flat.list_moves(MoveName.RELAYOUT) == []


@pytest.mark.parametrize(
    ("settings", "kernel", "array", "refusal"),
    [
        ({"requests.allow": ["layout"]}, "atax", "A", "does not allow precision requests"),
        ({"requests.allow": ["cast"], "requests.precisions": ["fp16"]}, "atax", "A", "allows casts to"),
        ({"requests.allow": ["cast"], "requests.precisions": ["fp32"]}, "distribution_search", "x", "fp64 only"),
        (
            {"requests.allow": ["cast"], "requests.precisions": ["fp32"]},
            "indirect_gather_3nbr",
            "idx",
            "not a floating dense array",
        ),
    ],
)
def test_a_cast_the_judge_would_refuse_is_neither_applied_nor_listed(
    tmp_path: Path, run_config: SetConfig, settings: dict[str, object], kernel: str, array: str, refusal: str
) -> None:
    sdfg = dace.SDFG("arguments")
    sdfg.add_array(array, [N], dace.float64)
    state = sdfg.add_state()
    state.add_nedge(
        state.add_read(array),
        state.add_write(sdfg.add_transient("t", [N], dace.float64)[0]),
        dace.Memlet(f"{array}[0:N]"),
    )
    sut = Session(sdfg, work_dir=str(tmp_path), sizes=SIZES)
    sut.bench = BenchTarget(kernel, "float64", gpu=False, names={})
    run_config(settings)

    refused = cast_argument(sut, array)

    assert refused.status is MoveStatus.ILLEGAL and refusal in refused.reason, refused
    assert sut.layout == () and sut.list_moves("change-precision") == []


# Reproducer (never remove): a cast of atax's matrix left a product of two types, which get_performance failed to build.
def test_a_cast_that_mixes_the_types_of_a_product_says_which_call_to_inline() -> None:
    sut = canonical_session("atax", "S")

    result = cast_argument(sut, "A")

    assert result.status is MoveStatus.APPLIED and result.warning is not None, result
    assert "does not build before inline-library" in result.warning
    assert all(label in result.warning for label in mixed_products(sut.sdfg))


# Reproducer (never remove): relayout applied where the setup allows no layout request, so the agent learned it at
# score, and after a phase change no rollback was left: that episode could not submit any more.
def test_a_layout_the_judge_would_refuse_is_neither_applied_nor_listed(tmp_path: Path, run_config: SetConfig) -> None:
    sut = session(tmp_path)
    sut.bench = BenchTarget("gemm", "float64", gpu=False, names={})

    run_config({"requests.allow": []})
    refused = sut.apply_move(MoveName.RELAYOUT, [], operation=PERMUTE_A)
    listed = sut.list_moves(MoveName.RELAYOUT)
    run_config({"requests.allow": ["layout"]})
    allowed = sut.apply_move(MoveName.RELAYOUT, [], operation=PERMUTE_A)

    assert refused.status is MoveStatus.ILLEGAL and "does not allow layout requests" in refused.reason, refused
    assert listed == []
    assert allowed.status is MoveStatus.APPLIED and len(sut.layout) == 1, allowed


# Reproducer (never remove): the request named the program's argument, and the judge knows only the bench's name.
@pytest.mark.parametrize(
    ("kernel", "array", "names", "refusal"),
    [
        ("mlp", "__input", {"__input": "input"}, None),
        ("mlp", "__input", {}, "no array '__input'"),
        ("indirect_gather_3nbr", "idx", {}, "index array"),
    ],
)
def test_the_judge_s_own_check_reads_the_request_by_the_bench_s_names(
    run_config: SetConfig, kernel: str, array: str, names: dict[str, str], refusal: str | None
) -> None:
    run_config({"requests.allow": ["layout"]})
    sdfg = dace.SDFG("arguments")
    sdfg.add_array(array, [N, M], dace.float64)
    operation = layout_operation(parse_operation({**PERMUTE_A, "array": array}, "operation"), sdfg)

    found = judge_refusal(BenchTarget(kernel, "float64", gpu=False, names=names), (operation,))

    assert found is None if refusal is None else found is not None and refusal in found, found
    assert requests_json(requests_of((operation,), names)) == {
        "operations": [{**PERMUTE_A, "array": names.get(array, array)}]
    }


def complex_program() -> dace.SDFG:
    sdfg = dace.SDFG("complex_arguments")
    for name, dtype in (("Z", dace.complex128), ("A", dace.float64), ("P_re", dace.float64), ("P_im", dace.float64)):
        sdfg.add_array(name, [6, 5], dtype)
    return sdfg


@pytest.mark.parametrize("arrays", [("Z",), None])
def test_a_split_complex_argument_is_passed_as_parts_and_has_no_layout(arrays: tuple[str, ...] | None) -> None:
    """Reproducer (never remove): relayout 0.8.0 lists the arrays of unzip_complex as named, and 0.7.0 does not. The
    first raised KeyError here, the second offered Z a second time."""
    program, split = complex_program(), UnzipComplex(arrays=arrays)
    permute = Permute(array="A", order=("i1", "i0"))

    assert argument_operation(split, program) is split
    assert complex_arguments(program, (split,)) == []
    assert set(argument_layouts(program, (split, permute))) == {"A"}
    if arrays is not None:
        assert unzipped((split,)) == {"Z": ("Z_re", "Z_im")}
    else:
        with pytest.raises(ValueError, match="has to name its arrays"):
            unzipped((split,))


@pytest.mark.parametrize("arrays", [("P",), None])
def test_joined_arguments_are_named_by_their_parts_and_have_no_layout(arrays: tuple[str, ...] | None) -> None:
    """Reproducer (never remove): relayout 0.8.0 names the complex array zip_complex makes, which is no argument."""
    program, join = complex_program(), ZipComplex(arrays=arrays)

    assert argument_operation(join, program) is join
    with pytest.raises(ValueError, match="P_im"):
        argument_operation(join, program, frozenset({"P_im"}))
    with pytest.raises(ValueError, match="zip_complex joins arguments"):
        argument_layouts(program, (join,))


# Reproducer: layout twins and operation checks were duplicated (stages review, layout.py).
def test_layout_operations_refuse_what_their_actions_exclude() -> None:
    program = dace.SDFG("p")
    zipped = parse_operation({"action": "zip", "arrays": ["a", "b"], "into": "z"}, "operation")
    cast_t = parse_operation({"action": "cast", "array": "t", "to": "fp32"}, "operation")

    with pytest.raises(ValueError, match="takes one of"):
        layout_operation(zipped, program)
    with pytest.raises(ValueError, match="on an internal array"):
        local_operation(cast_t)
