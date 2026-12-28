# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""Integer and bool inputs of the arena: an index array filled with zeros turns a gather into one repeated read, and
a kernel that indexes wrongly then matches its oracle. ``make_inputs`` fills an integer array as the bench does,
with subscripts its manifests keep in bounds, and a bool array with both truth values."""

from pathlib import Path

import dace
import numpy as np
import pytest
from dace.transformation.passes.canonicalize.pipeline import canonicalize
from helpers import corpus_kernel, extract_nest_to_sdfg, parallel_top_level_maps, validate_kernel
from test_kernel_stage import lowered_kernel

from tactics.build import arena
from tactics.build.arena import INPUT_HIGH, make_inputs, positive_definite, run_oracle
from tactics.corpus.bench import CorpusKernel, preset_sizes
from tactics.corpus.translate import prepare
from tactics.ir.extract import Boundary
from tactics.stages.kernel import build_kernel_library, schedule_kernel

#: (kernel, index array). Every one is a gather/scatter whose index array is the whole point of the test;
#: loop_level_reasoning is a superset of TSVC-2, so these are TSVC kernels.
GATHER_KERNELS = ["tsvc_2_vag", "tsvc_2_s4113", "tsvc_2_s353", "reroll_gather"]
INDEX_ARRAY = "ip"
N = dace.symbol("N")


# These kernels are named constants of the corpus this repo pins, and every one is a gather/scatter whose
# index array is the whole point of the test. A missing kernel or a nest-less kernel is therefore a broken
# corpus or a broken splitter -- a failure to surface, never a skip to hide behind. (A skip here would also
# fail CI, which runs the unit set under TACTICS_CI_NO_SKIP=1.)
def first_nest(kernel: CorpusKernel) -> Boundary:
    sdfg = kernel.to_sdfg(simplify=True)
    canonicalize(sdfg, target="cpu")
    refs = parallel_top_level_maps(sdfg)
    assert refs, f"{kernel.short_name}: the splitter found no compute nest -- this kernel has one"
    return extract_nest_to_sdfg(refs[0][0], refs[0][1], name=kernel.short_name.rsplit("/", 1)[-1])


@pytest.mark.parametrize("key", GATHER_KERNELS)
def test_an_index_array_takes_many_values_and_stays_in_bounds(key: str) -> None:
    """Every subscript lies inside every vector the nest reads (a length-1 array is a scalar, never subscripted),
    and the oracle runs on them: NumPy raises on an index past the end."""
    kernel = corpus_kernel(key)
    boundary = first_nest(kernel)
    sizes = preset_sizes(kernel, "S")
    inputs = make_inputs(boundary, sizes, seed=0)
    ip = inputs[INDEX_ARRAY]
    assert ip.size > 1 and len(np.unique(ip)) > 1
    extent = min(a.shape[0] for name, a in inputs.items() if name != INDEX_ARRAY and a.size > 1)
    assert 0 <= ip.min() and ip.max() < extent, (ip.min(), ip.max(), extent)
    run_oracle(prepare(boundary, "k"), boundary, inputs, {s: sizes[s] for s in boundary.symbols})


@dace.program
def masked_copy(m: dace.bool[N], x: dace.float64[N], y: dace.float64[N]) -> None:
    for i in dace.map[0:N]:
        y[i] = x[i] if m[i] else 0.0


def test_a_bool_input_takes_both_truth_values() -> None:
    _, _, boundary = lowered_kernel(masked_copy)
    mask = make_inputs(boundary, {"N": 64}, seed=0)["m"]
    assert mask.dtype == np.bool_ and mask.any() and not mask.all()


@dace.program
def conjugated(x: dace.complex128[N], y: dace.complex128[N]) -> None:
    for i in dace.map[0:N]:
        y[i] = np.conj(x[i])


def test_a_complex_input_has_an_imaginary_part_and_stays_in_the_bound_of_a_real_one() -> None:
    """Reproducer (never remove): every random complex input was real, so a kernel that lost a conjugate matched its
    oracle."""
    _, _, boundary = lowered_kernel(conjugated)
    x = make_inputs(boundary, {"N": 64}, seed=0)["x"]
    assert np.all(np.imag(x) != 0) and not np.array_equal(x.conj(), x)
    assert np.abs(x).max() < INPUT_HIGH


def test_a_complex_factorization_input_is_hermitian_positive_definite() -> None:
    drawn = np.random.default_rng(0)
    matrix = positive_definite(drawn.random((6, 6)) + 1j * drawn.random((6, 6)))
    np.testing.assert_allclose(matrix, matrix.conj().T)
    np.linalg.cholesky(matrix)


@dace.program
def gather(x: dace.float64[N], idx: dace.int64[N], out: dace.float64[N]) -> None:
    for i in dace.map[0:N]:
        out[i] = x[idx[i]]


E = dace.symbol("E")


@dace.program
def edge_gather(x: dace.float64[N], src: dace.int64[E], out: dace.float64[E]) -> None:
    for e in dace.map[0:E]:
        out[e] = x[src[e]]


def test_an_index_array_longer_than_the_array_it_subscripts_stays_in_its_bounds() -> None:
    """spcl/tactics#136: a permutation of ``src``'s own length subscripts past the end of the shorter ``x``; the fill
    keeps every subscript below ``x``'s extent, and the oracle runs."""
    _, ext, boundary = lowered_kernel(edge_gather)
    sizes = {"N": 40, "E": 400}
    inputs = make_inputs(boundary, sizes, seed=0)
    src = inputs["src"]
    assert 0 <= src.min() and src.max() < sizes["N"] and len(np.unique(src)) > 1
    run_oracle(prepare(boundary, ext.name), boundary, inputs, {s: sizes[s] for s in boundary.symbols})


R = dace.symbol("R")


@dace.program
def csr_row_sums(row_offsets: dace.int64[R + 1], values: dace.float64[E], out: dace.float64[R]) -> None:
    for r in dace.map[0:R]:
        acc = 0.0
        for k in range(row_offsets[r], row_offsets[r + 1]):
            acc += values[k]
        out[r] = acc


# Reproducer: a kernel's probe drew a CSR row_offsets as a shuffle, whose ranges run backwards and past values, so
# minife's CG crashed (signal 11) instead of being checked (tactics/build/arena.py make_inputs, spcl/tactics#136).
def test_an_input_the_bench_drew_is_the_benchs_array() -> None:
    _, ext, boundary = lowered_kernel(csr_row_sums)
    sizes = {"R": 4, "E": 6}
    offsets = np.array([0, 1, 3, 3, 6], dtype=np.int64)
    bench: list[dict[str, np.ndarray]] = [
        {"row_offsets": offsets, "values": np.arange(1.0, 7.0)},
        {"row_offsets": np.zeros(9, dtype=np.int64)},
    ]
    inputs = make_inputs(boundary, sizes, seed=0, bench=bench)
    np.testing.assert_array_equal(inputs["row_offsets"], offsets)
    assert inputs["row_offsets"] is not offsets, "the kernel may write its input: the probe takes a copy"
    oracle = run_oracle(prepare(boundary, ext.name), boundary, inputs, {s: sizes[s] for s in boundary.symbols})
    np.testing.assert_array_equal(oracle["out"], [1.0, 5.0, 0.0, 15.0])


@dace.program
def hoisted_gather(x: dace.float64[N], idx: dace.int64[N], out: dace.float64[N]) -> None:
    for i in dace.map[0:N]:
        out[i] = x[idx[0]]


@pytest.mark.e2e
def test_a_gather_that_hoists_its_index_load_fails_validation(tmp_path: Path) -> None:
    """A gather miscompiled to read ``x[idx[0]]`` agrees with ``x[idx[i]]`` on all-zero indices; it must not
    match the gather's oracle, while the right gather still does."""
    _, ext, boundary = lowered_kernel(gather)
    oracle = prepare(boundary, ext.name)
    for program, ok in ((gather, True), (hoisted_gather, False)):
        _, wrong_ext, wrong_boundary = lowered_kernel(program)
        src = schedule_kernel(wrong_ext, wrong_boundary, tmp_path / program.name / "gen")
        archive = build_kernel_library(src, "g++", None, tmp_path / program.name / "lib")
        verdict = validate_kernel(archive, src, oracle, {"N": 1037}, reps=1)
        assert verdict.error == "", verdict.error
        assert verdict.ok is ok, (program.name, verdict)


def test_bool_true_prob_names_the_old_magic_half() -> None:
    assert arena.BOOL_TRUE_PROB == 0.5
