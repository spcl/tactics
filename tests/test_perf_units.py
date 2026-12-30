# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Compile-free unit tests for the build/arena plumbing: signature parsing and FP-precision x cost-model
flag composition -- pure logic on synthetic inputs, so no compiler needed.
"""

import ctypes
from pathlib import Path
from typing import Any, Literal, Self, cast

import numpy as np
import pytest
from helpers import signature_order

from tactics.build import arena, flags, toolchain
from tactics.build.flags import CostModel, FpMode
from tactics.build.toolchain import CType, Family, Toolchain
from tactics.ir.extract import Boundary


# emitted-source signature order
def test_signature_order_c_and_fortran_multiline() -> None:
    csrc = "void s000_fp64(double* a, double* out, int64_t N) {"
    assert signature_order(csrc, "s000_fp64", "c") == ["a", "out", "N"]
    # a long Fortran arg list wraps with `&` continuations; they must be stripped, not become arg names.
    ftn = "subroutine s1115_fp64(aa, &\n  & bb_slice, cc, &\n  & LEN_2D) bind(c, name='s1115_fp64')\n"
    assert signature_order(ftn, "s1115_fp64", "fortran") == ["aa", "bb_slice", "cc", "LEN_2D"]


def test_abi_order_pointer_star_stripped() -> None:
    assert signature_order("void k_fp64(double *a, double* b, int64_t N) {", "k_fp64") == ["a", "b", "N"]


def test_cost_flags_no_vec_and_cheap_collapse() -> None:
    assert flags.cost_flags(Family.GNU, CostModel.NO_VEC) == ["-fno-tree-vectorize"]
    assert flags.cost_flags(Family.LLVM, CostModel.NO_VEC) == ["-fno-vectorize", "-fno-slp-vectorize"]
    assert flags.cost_flags(Family.GNU, CostModel.CHEAP) == ["-fvect-cost-model=cheap"]
    assert flags.cost_flags(Family.LLVM, CostModel.CHEAP) == []  # clang has no cheap knob -> collapses to default
    assert flags.cost_flags(Family.GNU, CostModel.DEFAULT) == []


def test_flag_matrix_atol_covers_every_level() -> None:
    gnu = {(cell.fp_mode, cell.cost_model): cell.flags for cell in flags.flag_matrix(Family.GNU)}
    assert len(gnu) == len(FpMode) * len(flags.COST_MODELS)
    fast = flags.fp_flags(Family.GNU, FpMode.FAST_MATH)
    assert gnu[FpMode.FAST_MATH, CostModel.NO_VEC] == (*flags.BASE_FLAGS, *fast, "-fno-tree-vectorize")
    # clang has no cheap knob: its cheap cells repeat the default ones and are dropped
    llvm = flags.flag_matrix(Family.LLVM)
    assert len(llvm) == len(FpMode) * 2 and all(cell.cost_model != CostModel.CHEAP for cell in llvm)


def toolchain_labelled(label: str, cxx: str) -> Toolchain:
    return Toolchain(name=label, cxx=cxx)


def test_toolchain_fp_family_maps_labels_to_fp_families() -> None:
    assert toolchain_labelled("gcc", "gcc").fp_family == "gnu"
    assert toolchain_labelled("clang", "clang").fp_family == "llvm"
    assert toolchain_labelled("intel", "icx").fp_family == "intel"
    assert toolchain_labelled("unknown", "some-cc").fp_family == "gnu"  # safe default


# call_native on the caller's buffers (copy_inputs=False)
class CountingArray(np.ndarray):
    """An ndarray that counts its own .copy() calls, so a test can assert call_native did not snapshot."""

    copies = 0

    def copy(self, order: Literal["K", "A", "C", "F"] | None = "C") -> Self:
        self.copies += 1
        return super().copy(order)


class FakeBoundary:
    """Both halves of :class:`tactics.ir.extract.Boundary` that call_native reads. ``inputs`` is not optional
    padding: their intersection with ``outputs`` is what call_native restores between timed reps, so a fixture
    carrying only ``outputs`` cannot express an in-place kernel at all."""

    def __init__(self, outputs: list[str], inputs: list[str] | tuple[()] = ()) -> None:
        self.outputs = outputs
        self.inputs = list(inputs)


class FakeKernel:
    """Stands in for the ctypes entry: records calls, and accepts the argtypes/restype the binder sets."""

    def __init__(self) -> None:
        self.calls = 0
        self.argtypes = None
        self.restype = None

    def __call__(self, *args: object) -> None:
        self.calls += 1


def fake_boundary(outputs: list[str], inputs: list[str] | tuple[()] = ()) -> Boundary:
    """A :class:`FakeBoundary` where call_native takes a :class:`Boundary`."""
    return cast(Boundary, FakeBoundary(outputs, inputs))


def call_native_on_stub(
    monkeypatch: pytest.MonkeyPatch, reps: int, read_write: bool = False, fn: FakeKernel | None = None, **kw: Any
) -> tuple[dict[str, np.ndarray] | None, float, CountingArray, FakeKernel]:
    """Drive arena.call_native on the caller's buffers against a stubbed .so: the ABI marshalling is real, only the
    compiled entry is faked. ``read_write`` marks ``a`` as an in-place buffer, whose per-rep restore decides what
    the timing measures."""
    fn = fn if fn is not None else FakeKernel()
    monkeypatch.setattr(toolchain, "cdll_key", lambda so: (str(so), 0))
    monkeypatch.setattr(toolchain, "cached_cdll", lambda key: {"k_fp64": fn})
    buf = np.zeros(4, dtype=np.float64).view(CountingArray)
    inputs: dict[str, np.ndarray] = {"a": buf}
    argtypes: list[CType] = [ctypes.POINTER(ctypes.c_double), ctypes.c_int64]
    boundary = fake_boundary(["a"], inputs=["a"] if read_write else [])
    out, us = arena.call_native(
        Path("stub.so"),
        "k_fp64",
        ["a", "LEN_1D"],
        argtypes,
        boundary,
        inputs,
        {"LEN_1D": 4},
        reps,
        copy_inputs=False,
        **kw,
    )
    return out, us, buf, fn


def test_call_native_skips_the_output_snapshot_when_not_requested(monkeypatch: pytest.MonkeyPatch) -> None:
    # The timing path discards the outputs; at XL one output is GBs, so the snapshot must not be built.
    out, _, buf, fn = call_native_on_stub(monkeypatch, reps=3, copy_outputs=False)
    assert out is None
    assert buf.copies == 0
    assert fn.calls == 5  # correctness + warm + reps


# Reproducer: poisson_cg_3d's XL kernel check retained a full output snapshot (spcl/tactics#126)
def test_call_native_shows_the_correctness_outputs_in_place_before_any_timed_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #126: a kernel check compared a snapshot of its outputs, as big as the outputs, kept through the timed
    calls; it now compares them in place before the first timed call, and holds no snapshot."""
    fn = FakeKernel()
    seen: list[tuple[int, list[str]]] = []
    out, _, buf, _ = call_native_on_stub(
        monkeypatch, reps=3, fn=fn, copy_outputs=False, on_outputs=lambda outs: seen.append((fn.calls, sorted(outs)))
    )
    assert out is None and buf.copies == 0, "no snapshot of the outputs"
    assert seen == [(1, ["a"])], "seen once, after the correctness call and before the warm and timed calls"
    assert fn.calls == 5


def test_call_native_snapshots_outputs_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    # The validate path still needs the post-correctness-run values, snapshotted before timing mutates them.
    out, _, buf, _ = call_native_on_stub(monkeypatch, reps=1)
    assert out is not None and set(out) == {"a"} and buf.copies == 1


def test_call_native_restores_an_in_place_buffer_before_every_timed_rep(monkeypatch: pytest.MonkeyPatch) -> None:
    """An array that is both read and written must start each timed rep from the same values. Without the
    restore an in-place kernel times ``a * b**k`` -- denormal arithmetic by a handful of reps -- and the
    ranking compares how fast candidates decayed."""
    restored: list[np.ndarray] = []
    fn = FakeKernel()
    monkeypatch.setattr(toolchain, "cdll_key", lambda so: (str(so), 0))
    monkeypatch.setattr(toolchain, "cached_cdll", lambda key: {"k_fp64": fn})
    buf = np.zeros(4, dtype=np.float64)

    class Recorder(np.ndarray):
        """Records what the restore writes back, so the assertion is on values, not on a copy count."""

        def __setitem__(self, key: Any, value: Any) -> None:  # noqa: ANN401 -- ndarray's own index and value
            restored.append(np.asarray(value).copy())
            super().__setitem__(key, value)

    inputs: dict[str, np.ndarray] = {"a": buf.view(Recorder)}
    inputs["a"][...] = 0.25  # the pristine values the restore must reinstate
    restored.clear()
    arena.call_native(
        Path("stub.so"),
        "k_fp64",
        ["a", "LEN_1D"],
        [ctypes.POINTER(ctypes.c_double), ctypes.c_int64],
        fake_boundary(["a"], inputs=["a"]),
        inputs,
        {"LEN_1D": 4},
        reps=3,
        copy_inputs=False,
    )
    # 4 = one per rep, plus one before the warm call so the call the CPU trains its caches and predictors
    # on starts from the same state the timed reps do.
    assert len(restored) == 4, f"expected one restore per rep plus the warm call, saw {len(restored)}"
    for values in restored:
        np.testing.assert_array_equal(values, np.full(4, 0.25))


def test_call_native_does_not_restore_a_write_only_buffer(monkeypatch: pytest.MonkeyPatch) -> None:
    """A fully-overwritten output cannot accumulate, so it must not be snapshotted: at the profiling preset
    a blanket copy of every output doubles the forked child's peak RSS for nothing."""
    _, _, buf, _ = call_native_on_stub(monkeypatch, reps=3, copy_outputs=False)
    assert buf.copies == 0


# the rewind primitive, shared by every timing loop in the repo
def test_accumulating_outputs_is_the_read_write_intersection() -> None:
    """Read-only and write-only buffers are both excluded: the first is never written, the second holds
    nothing that survives into the next rep. Only the intersection can feed on its own output."""
    buffers = {n: np.zeros(2) for n in ("rw", "wo", "ro")}
    boundary = fake_boundary(["rw", "wo"], inputs=["rw", "ro"])
    assert arena.accumulating_outputs(boundary, buffers) == ["rw"]
    # A buffer the caller never allocated cannot be rewound; naming it must not KeyError mid-loop.
    assert arena.accumulating_outputs(fake_boundary(["absent"], inputs=["absent"]), buffers) == []


def test_rewind_restores_values_taken_before_the_kernel_ran() -> None:
    a = np.full(4, 0.25)
    snapshot = arena.rewind_snapshot(fake_boundary(["a"], inputs=["a"]), {"a": a})
    a *= 0.5  # stand in for an in-place kernel consuming its own output
    arena.rewind(snapshot)
    np.testing.assert_array_equal(a, np.full(4, 0.25))


def test_rewind_snapshot_writes_through_to_the_bound_buffer() -> None:
    """The pairs must hold the live array, not a copy of it: every timing path binds its ctypes pointers
    once, before the rep loop, so a rewind into a detached array would restore nothing the kernel reads."""
    a = np.full(4, 0.25)
    snapshot = arena.rewind_snapshot(fake_boundary(["a"], inputs=["a"]), {"a": a})
    assert snapshot[0][0] is a


def test_toolchain_fp_family_only_ever_names_a_real_fp_family() -> None:
    """`Toolchain.fp_family` feeds `flags.flag_matrix`, which indexes the FP tables by family. A toolchain
    it maps to a family those tables do not have would decline every cell."""
    for label, cc in (("gcc", "gcc"), ("clang", "clang"), ("intel", "icx"), ("future", "fcc")):
        assert toolchain_labelled(label, cc).fp_family in flags.FP, label


def test_the_two_family_vocabularies_stay_apart() -> None:
    """toolchain.compiler_family classifies an executable for its OpenMP ABI; Toolchain.fp_family classifies a
    toolchain for the FP tables. They are not interchangeable, and this pins the exact disagreement that makes
    that true, so a future 'simplification' that collapses them fails here instead of in a sweep."""
    from tactics.build.toolchain import compiler_family

    assert compiler_family("icx") == "llvm"  # an Intel compiler classified llvm: the ABI, not the FP family
    assert toolchain_labelled("intel", "icx").fp_family == "intel"


# Reproducer (never remove): a library with no file was opened by its bare name, which the loader's search path may
# answer with another library.
def test_a_library_without_a_file_is_an_error() -> None:
    with pytest.raises(FileNotFoundError):
        toolchain.entry("libm.so.6", "cos", [ctypes.c_double])


# Reproducer: signature reused the non-greedy pattern raw_signature warns about (toolchain.py)
def test_signature_reads_multiline_params() -> None:
    assert toolchain.signature("init_state(float alpha,\n  int n)", "init_state") == "float alpha,\n  int n"
