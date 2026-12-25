# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""``relayout``: the agent lays an argument out with one operation of the bench's requests; the program works on it
laid out, is timed on data laid out as the harness lays it out, and hands the operations to the bench."""

import json
from pathlib import Path

import dace
import numpy as np
import pytest
from bench_run import SetConfig
from relayout.ops import Permute, Requests
from relayout.requests import requests_json

from tactics.records import MoveStatus
from tactics.session import Codegen, Session
from tactics.stages.finalize import BenchTarget, Final
from tactics.stages.layout import RELAYOUT, judge_refusal, layout_operation, layout_refusal, requests_of
from tactics.stages.performance import Reference

N = dace.symbol("N", dace.int64, positive=True)
M = dace.symbol("M", dace.int64, positive=True)
SIZES = {"N": 6, "M": 5}
PERMUTE_A = {"action": "permute", "array": "A", "order": ["i1", "i0"]}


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
    sut = Session(scaled_transpose.to_sdfg(simplify=True), work_dir=str(tmp_path), sizes=SIZES)
    sut.canonicalize()
    return sut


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

    result = sut.apply_move(RELAYOUT, [], operation=PERMUTE_A)

    assert (result.status, result.reason) == (MoveStatus.APPLIED, "relayout permute"), result
    assert extents(sut, "A") == [5, 6]
    assert requests_json(requests_of(sut.layout, {})) == {"operations": [PERMUTE_A]}
    assert correct(sut)


def test_a_laid_out_output_is_read_back_into_its_logical_shape(tmp_path: Path) -> None:
    sut = session(tmp_path)
    pad = {"action": "pad", "array": "B", "digit": "i1", "amount": 3}

    result = sut.apply_move(RELAYOUT, [], operation=pad)

    assert result.status is MoveStatus.APPLIED, result
    assert extents(sut, "B") == [5, 9]
    assert correct(sut)


def test_a_block_after_the_permute_names_the_digits_the_permute_left(tmp_path: Path) -> None:
    sut = session(tmp_path)
    block = {"action": "block", "array": "A", "digit": "i0", "factor": 4, "into": ["ib", "ii"]}

    sut.apply_move(RELAYOUT, [], operation=PERMUTE_A)
    result = sut.apply_move(RELAYOUT, [], operation=block)

    assert result.status is MoveStatus.APPLIED, result
    # i0 (N = 6, cut into 2 blocks of 4 with dead cells) is the inner axis after the permute: M, then the blocks
    assert extents(sut, "A") == [5, 2, 4]
    assert requests_json(requests_of(sut.layout, {})) == {"operations": [PERMUTE_A, block]}
    assert correct(sut)


def test_a_cast_argument_is_taken_at_its_new_precision_and_refused_at_finalize(tmp_path: Path) -> None:
    sut = session(tmp_path)
    cast = {"action": "cast", "array": "A", "to": "fp32"}

    result = sut.apply_move(RELAYOUT, [], operation=cast)

    assert result.status is MoveStatus.APPLIED, result
    assert sut.sdfg.arrays["A"].dtype == dace.float32
    a = np.arange(30.0).reshape(6, 5)
    report = sut.performance(
        {"A": a, "B": np.zeros((5, 6))}, Reference({"B": 2.0 * a.T}, 1e-6, 0.0), codegen=Codegen.FIRST
    )
    assert report.structured.error == "" and report.structured.correct is True, report.structured
    refusal = layout_refusal(sut.layout)
    assert refusal is not None and "cast" in refusal


def test_relayout_is_listed_until_another_move_and_refused_after_it(tmp_path: Path) -> None:
    sut = session(tmp_path)
    assert [(m.labels, m.operation) for m in sut.list_moves(RELAYOUT)] == [((), PERMUTE_A)]
    (other, *_) = sut.list_moves("unflatten-doall")
    sut.apply_move(other.kind, other.labels)

    refused = sut.apply_move(RELAYOUT, [], operation=PERMUTE_A)

    assert sut.list_moves(RELAYOUT) == []
    assert refused.status is MoveStatus.ILLEGAL and "before any other change" in refused.reason, refused
    assert sut.layout == ()


def test_an_operation_on_no_argument_is_refused_with_the_arguments(tmp_path: Path) -> None:
    sut = session(tmp_path)

    refused = sut.apply_move(RELAYOUT, [], operation={"action": "permute", "array": "T", "order": ["i1", "i0"]})

    assert refused.status is MoveStatus.ILLEGAL and "['A', 'B']" in refused.reason, refused
    assert sut.layout == () and sut.unlaid is None


def test_rollback_takes_the_layout_back_with_the_program(tmp_path: Path) -> None:
    sut = session(tmp_path)
    sut.apply_move(RELAYOUT, [], operation=PERMUTE_A)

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
    (listed,) = sut.list_moves(RELAYOUT)

    result = sut.apply_move(RELAYOUT, list(listed.labels), operation=listed.operation)

    assert result.status is MoveStatus.APPLIED, result
    assert flat.list_moves(RELAYOUT) == []


# Reproducer (never remove): relayout applied where the setup allows no layout request, so the agent learned it at
# score, and after a phase change no rollback was left: that episode could not submit any more.
def test_a_layout_the_judge_would_refuse_is_neither_applied_nor_listed(tmp_path: Path, run_config: SetConfig) -> None:
    sut = session(tmp_path)
    sut.bench = BenchTarget("gemm", "float64", gpu=False, names={})

    run_config({"requests.allow": []})
    refused = sut.apply_move(RELAYOUT, [], operation=PERMUTE_A)
    listed = sut.list_moves(RELAYOUT)
    run_config({"requests.allow": ["layout", "cast"], "requests.precisions": ["fp32"]})
    cast = sut.apply_move(RELAYOUT, [], operation={"action": "cast", "array": "A", "to": "fp32"})
    allowed = sut.apply_move(RELAYOUT, [], operation=PERMUTE_A)

    assert refused.status is MoveStatus.ILLEGAL and "does not allow layout requests" in refused.reason, refused
    assert listed == []
    assert cast.status is MoveStatus.ILLEGAL and "element type" in cast.reason, cast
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
    operation = layout_operation({**PERMUTE_A, "array": array}, sdfg)

    found = judge_refusal(BenchTarget(kernel, "float64", gpu=False, names=names), (operation,))

    assert found is None if refusal is None else found is not None and refusal in found, found
    assert requests_json(requests_of((operation,), names)) == {
        "operations": [{**PERMUTE_A, "array": names.get(array, array)}]
    }
