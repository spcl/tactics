# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""``complex-to-real``: every complex array stored as a real and an imaginary array, the program computing the same."""

from collections.abc import Callable
from pathlib import Path

import dace
import numpy as np
import pytest
from bench_run import SetConfig
from dace.frontend.python.parser import DaceProgram
from helpers import canonical_session_of
from relayout.ops import Unzip

from tactics.records import MoveStatus
from tactics.session import Codegen, Session
from tactics.stages.categories import MoveName
from tactics.stages.finalize import BenchTarget
from tactics.stages.layout import logical_outputs
from tactics.stages.performance import Reference

M = dace.symbol("M", dace.int64, positive=True)
N = dace.symbol("N", dace.int64, positive=True)
K = dace.symbol("K", dace.int64, positive=True)
SIZES = {"M": 3, "K": 4, "N": 5}


@dace.program
def products(  # noqa: N803
    A: dace.complex128[M, K],
    B: dace.complex128[K, N],
    R: dace.float64[K, N],
    C: dace.complex128[M, N],
    D: dace.complex128[M, N],
) -> None:
    C[:] = A @ np.conj(B)
    D[:] = A @ R


@dace.program
def elementwise(  # noqa: N803
    A: dace.complex128[M, N], B: dace.complex128[M, N], E: dace.float64[M, N], total: dace.complex128[M]
) -> None:
    for i in dace.map[0:M]:
        for j in range(N):
            z = np.conj(A[i, j]) / (B[i, j] + 2.0)
            B[i, j] = np.exp(z) + z
            E[i, j] = abs(z) + z.real - z.imag
    for i, j in dace.map[0:M, 0:N]:
        total[0] += B[i, j]


@dace.program
def spectrum(A: dace.complex128[N], B: dace.complex128[N]) -> None:  # noqa: N803
    B[:] = np.fft.fft(A)


def draw(shape: tuple[int, ...], seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.random(shape) - 0.5 + 1j * (rng.random(shape) - 0.5)


def product_data() -> tuple[dict[str, np.ndarray], Reference]:
    a, b, r = draw((3, 4), 1), draw((4, 5), 2), np.real(draw((4, 5), 3)).copy()
    inputs = {"A": a, "B": b, "R": r, "C": np.zeros((3, 5), complex), "D": np.zeros((3, 5), complex)}
    return inputs, Reference({"C": a @ b.conj(), "D": a @ r}, 1e-12, 1e-12)


def elementwise_data() -> tuple[dict[str, np.ndarray], Reference]:
    a, b = draw((3, 5), 4), draw((3, 5), 5)
    z = a.conj() / (b + 2.0)
    out = np.exp(z) + z
    total = np.full(3, 1 - 1j)
    inputs = {"A": a, "B": b, "E": np.zeros((3, 5)), "total": total}
    summed = total.copy()
    summed[0] += out.sum()
    expected = {"B": out, "E": np.abs(z) + np.real(z) - np.imag(z), "total": summed}
    return inputs, Reference(expected, 1e-12, 1e-12)


def assert_correct(sut: Session, inputs: dict[str, np.ndarray], reference: Reference) -> None:
    # the products as DaCe's own loops: OpenBLAS brings a thread pool, which every later test of the process would meet
    while calls := sut.list_moves("inline-library"):
        inlined = sut.apply_move("inline-library", calls[0].labels)
        assert inlined.status is MoveStatus.APPLIED, inlined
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
def test_complex_data_becomes_real_parts_and_the_program_stays_correct(
    program: DaceProgram, data: Callable[[], tuple[dict[str, np.ndarray], Reference]], tmp_path: Path
) -> None:
    sut = canonical_session_of(program, tmp_path, SIZES)
    arguments = set(sut.sdfg.arglist())
    assert [m.kind for m in sut.list_moves(MoveName.COMPLEX_TO_REAL)] == [MoveName.COMPLEX_TO_REAL]

    result = sut.apply_move(MoveName.COMPLEX_TO_REAL, [])

    assert (result.status, result.reason) == (MoveStatus.APPLIED, "complex data stored as real parts"), result
    # no bench: the call keeps its arguments, which the program copies into their parts and back
    assert set(sut.sdfg.arglist()) == arguments and sut.layout == ()
    assert set(complex_containers(sut)) <= arguments
    assert_correct(sut, *data())


def test_what_has_no_split_form_is_refused_by_name_and_nothing_changes(tmp_path: Path) -> None:
    sut = canonical_session_of(spectrum, tmp_path, SIZES)
    before = sut.sdfg.hash_sdfg()

    refused = sut.apply_move(MoveName.COMPLEX_TO_REAL, [])

    assert refused.status is MoveStatus.ILLEGAL and "(FFT)" in refused.reason, refused
    assert sut.sdfg.hash_sdfg() == before and sut.applied == []


def test_rollback_brings_the_complex_program_back(tmp_path: Path) -> None:
    sut = canonical_session_of(products, tmp_path, SIZES)
    before = sorted(complex_containers(sut))
    sut.apply_move(MoveName.COMPLEX_TO_REAL, [])

    sut.apply_move("rollback", [])

    assert sorted(complex_containers(sut)) == before
    assert_correct(sut, *product_data())


def bench_session(tmp_path: Path) -> Session:
    """A session of :func:`products` the judge checks requests for as a bench kernel with arguments of those types."""
    sut = canonical_session_of(products, tmp_path, SIZES)
    sut.bench = BenchTarget("omen_batched_gemm", "float64", gpu=False, names={"A": "Gb", "B": "Hb", "C": "out"})
    return sut


def test_arguments_the_judge_takes_an_unzip_of_are_passed_as_two_arrays(tmp_path: Path, run_config: SetConfig) -> None:
    run_config({"requests.allow": ["layout"]})
    sut = bench_session(tmp_path)

    result = sut.apply_move(MoveName.COMPLEX_TO_REAL, [])

    assert result.status is MoveStatus.APPLIED, result
    split = {Unzip(name, (f"{name}_re", f"{name}_im")) for name in ("A", "B", "C")}
    assert split <= set(sut.layout)
    assert {"A_re", "A_im", "B_re", "B_im", "C_re", "C_im", "R"} <= set(sut.sdfg.arglist())
    assert_correct(sut, *product_data())
    refused = sut.apply_move(
        MoveName.RELAYOUT, [], operation={"action": "permute", "array": "R", "order": ["i1", "i0"]}
    )
    assert refused.status is MoveStatus.ILLEGAL and "complex-to-real" in refused.reason, refused


def test_arguments_stay_complex_where_the_setup_allows_no_layout_request(tmp_path: Path, run_config: SetConfig) -> None:
    run_config({"requests.allow": []})
    sut = bench_session(tmp_path)

    result = sut.apply_move(MoveName.COMPLEX_TO_REAL, [])

    assert result.status is MoveStatus.APPLIED, result
    assert sut.layout == () and {"A", "B", "C", "D"} <= set(sut.sdfg.arglist())
    assert_correct(sut, *product_data())


# Reproducer (never remove): real + 1j * imag made NaN of the real part where the imaginary part is infinite.
def test_joined_parts_keep_an_infinite_part() -> None:
    parts = {"C_re": np.array([1.0, np.inf]), "C_im": np.array([np.inf, 2.0])}

    joined = logical_outputs(parts, {}, {}, {"C": ("C_re", "C_im")})["C"]

    assert joined.dtype == np.complex128
    assert np.real(joined).tolist() == [1.0, np.inf] and np.imag(joined).tolist() == [np.inf, 2.0]
