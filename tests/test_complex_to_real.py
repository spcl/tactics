# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""``complex-to-real``: every complex array stored as a real and an imaginary array, the program computing the same."""

import re
from pathlib import Path

import dace
import numpy as np
import pytest
from bench_run import SetConfig
from relayout.ops import Unzip

from tactics.records import MoveStatus
from tactics.session import Codegen, Session
from tactics.stages.finalize import BenchTarget
from tactics.stages.layout import COMPLEX_TO_REAL
from tactics.stages.performance import Reference

M = dace.symbol("M", dace.int64, positive=True)
N = dace.symbol("N", dace.int64, positive=True)
K = dace.symbol("K", dace.int64, positive=True)
SIZES = {"M": 3, "K": 4, "N": 5}


@dace.program
def products(  # noqa: N803
    A: dace.complex128[M, K],
    B: dace.complex128[N, K],
    R: dace.float64[K, N],
    C: dace.complex128[M, N],
    D: dace.complex128[M, N],
) -> None:
    C[:] = A @ np.transpose(np.conj(B))
    D[:] = A @ R


@dace.program
def elementwise(  # noqa: N803
    A: dace.complex128[M, N], B: dace.complex128[M, N], E: dace.float64[M, N], total: dace.complex128[1]
) -> None:
    for i in dace.map[0:M]:
        for j in range(N):
            z = np.conj(A[i, j]) / (B[i, j] + 2.0)
            B[i, j] = np.exp(z) + z
            E[i, j] = abs(z) + z.real - z.imag
    for i, j in dace.map[0:M, 0:N]:
        total[0] += B[i, j]


@dace.program
def largest(A: dace.complex128[N], B: dace.complex128[N], out: dace.float64[1]) -> None:  # noqa: N803
    B[:] = np.fft.fft(A)
    out[0] = 0.0


def session(program: object, tmp_path: Path, name: str = "") -> Session:
    sdfg = program.to_sdfg(simplify=True)  # type: ignore[attr-defined]
    sut = Session(sdfg, work_dir=str(tmp_path / name), sizes=SIZES)
    sut.canonicalize()
    return sut


def draw(shape: tuple[int, ...], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.random(shape) - 0.5 + 1j * (rng.random(shape) - 0.5)


def product_data() -> tuple[dict[str, np.ndarray], Reference]:
    a, b, r = draw((3, 4), 1), draw((5, 4), 2), np.real(draw((4, 5), 3)).copy()
    inputs = {"A": a, "B": b, "R": r, "C": np.zeros((3, 5), complex), "D": np.zeros((3, 5), complex)}
    return inputs, Reference({"C": a @ b.conj().T, "D": a @ r}, 1e-12, 1e-12)


def elementwise_data() -> tuple[dict[str, np.ndarray], Reference]:
    a, b = draw((3, 5), 4), draw((3, 5), 5)
    z = a.conj() / (b + 2.0)
    out = np.exp(z) + z
    inputs = {"A": a, "B": b, "E": np.zeros((3, 5)), "total": np.full(1, 1 - 1j)}
    expected = {"B": out, "E": np.abs(z) + np.real(z) - np.imag(z), "total": np.full(1, 1 - 1j + out.sum())}
    return inputs, Reference(expected, 1e-12, 1e-12)


def assert_correct(sut: Session, inputs: dict[str, np.ndarray], reference: Reference) -> None:
    report = sut.performance(inputs, reference, codegen=Codegen.FIRST)
    assert report.structured.error == "" and report.structured.correct is True, report.structured


def complex_containers(sut: Session) -> list[str]:
    return [
        name
        for sdfg in sut.sdfg.all_sdfgs_recursive()
        for name, desc in sdfg.arrays.items()
        if desc.dtype in (dace.complex64, dace.complex128)
    ]


@pytest.mark.parametrize(("program", "data"), [(products, product_data), (elementwise, elementwise_data)])
def test_complex_data_becomes_real_parts_and_the_program_stays_correct(program: object, data, tmp_path: Path) -> None:
    sut = session(program, tmp_path)
    arguments = set(sut.sdfg.arglist())
    assert [m.kind for m in sut.list_moves(COMPLEX_TO_REAL)] == [COMPLEX_TO_REAL]

    result = sut.apply_move(COMPLEX_TO_REAL, [])

    assert (result.status, result.reason) == (MoveStatus.APPLIED, "complex data stored as real parts"), result
    # no bench: the call keeps its arguments, which the program copies into their parts and back
    assert set(sut.sdfg.arglist()) == arguments and sut.layout == ()
    assert set(complex_containers(sut)) <= arguments
    assert_correct(sut, *data())


def test_what_has_no_split_form_is_refused_by_name_and_nothing_changes(tmp_path: Path) -> None:
    sut = session(largest, tmp_path)
    before = sut.sdfg.hash_sdfg()

    refused = sut.apply_move(COMPLEX_TO_REAL, [])

    assert refused.status is MoveStatus.ILLEGAL and "(FFT)" in refused.reason, refused
    assert sut.sdfg.hash_sdfg() == before and sut.applied == []


def test_rollback_brings_the_complex_program_back(tmp_path: Path) -> None:
    sut = session(products, tmp_path)
    before = sorted(complex_containers(sut))
    sut.apply_move(COMPLEX_TO_REAL, [])

    sut.apply_move("rollback", [])

    assert sorted(complex_containers(sut)) == before
    assert_correct(sut, *product_data())


def test_arguments_the_judge_takes_an_unzip_of_are_passed_as_two_arrays(tmp_path: Path, run_config: SetConfig) -> None:
    run_config({"requests.allow": ["layout"]})
    sut = session(products, tmp_path)
    # a kernel whose setup the judge checks the request against, with arguments of the same names
    sut.bench = BenchTarget("omen_batched_gemm", "float64", gpu=False, names={"A": "Gb", "B": "Hb", "C": "out"})

    result = sut.apply_move(COMPLEX_TO_REAL, [])

    assert result.status is MoveStatus.APPLIED, result
    assert {Unzip("A", ("A_re", "A_im")), Unzip("B", ("B_re", "B_im")), Unzip("C", ("C_re", "C_im"))} <= set(
        sut.layout
    )
    assert {"A_re", "A_im", "B_re", "B_im", "C_re", "C_im", "R"} <= set(sut.sdfg.arglist())
    assert_correct(sut, *product_data())
