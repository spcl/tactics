# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""The ``numerics`` moves: ``set-fp-mode`` fixes the floating-point flags of one kernel's build, and
``change-precision`` stores an array in another floating-point type, an argument by a ``cast`` request. Both are undone
by ``rollback``."""

import copy
from pathlib import Path

import dace
import numpy as np
import pytest
from dace.libraries.standard.nodes.external_call import external_calls
from dace.memlet import Memlet
from helpers import canonicalize_unfused, unfused_session_of
from relayout.ops import Precision

from tactics.answer_models import Device
from tactics.records import MoveStatus, Refusal
from tactics.session import Codegen, Session
from tactics.stages.canonicalize import Targets
from tactics.stages.performance import Reference
from tactics.stages.precision import nested_arrays, set_precision, use_refusal

#: Why the assumed precision moves of these tests keep results correct.
ROUNDING = "the outputs stay within the check tolerance"

N = dace.symbol("N", dtype=dace.int64)
SIZE = 64


@dace.program
def staged(a: dace.float64[N], b: dace.float64[N]) -> None:
    t = np.empty_like(a)
    for i in dace.map[0:N]:
        t[i] = a[i] * 3.0
    for i in dace.map[0:N]:
        b[i] = t[i] + 1.0


def session(tmp_path: Path) -> Session:
    return unfused_session_of(staged, tmp_path, {"N": SIZE})


def internal(sut: Session) -> str:
    (name,) = [name for name, desc in sut.sdfg.arrays.items() if desc.transient and isinstance(desc, dace.data.Array)]
    return str(name)


def test_set_fp_mode_builds_one_kernel_in_that_mode_until_rollback(tmp_path: Path) -> None:
    sut = session(tmp_path)
    sut.default_scopes()
    first, second = sorted(ext.name for ext in external_calls(sut.sdfg))
    offered = [move.fp_mode for move in sut.list_moves("set-fp-mode", scope=first)]

    done = sut.apply_move("set-fp-mode", [], fp_mode="fast-math", scope=first, because=ROUNDING)

    assert offered == ["strict-ieee", "contract-fma", "fast-math"]
    assert done.status is MoveStatus.APPLIED and done.warning
    assert sut.first_variant(Device.CPU, first).fp_mode == "fast-math"
    assert sut.mode_of(second) is None, "the other kernel's sweep still picks its mode"
    assert [move.fp_mode for move in sut.list_moves("set-fp-mode", scope=first)] == ["strict-ieee", "contract-fma"]
    sut.apply_move("rollback", [])
    assert sut.mode_of(first) is None


def test_a_mode_the_target_does_not_build_and_a_program_without_kernels_are_refused(tmp_path: Path) -> None:
    sut = session(tmp_path)

    unscoped = sut.apply_move("set-fp-mode", [], fp_mode="fast-math", because=ROUNDING)
    sut.default_scopes()
    kernel = min(ext.name for ext in external_calls(sut.sdfg))
    loose = sut.apply_move("set-fp-mode", [], fp_mode="loose", scope=kernel, because=ROUNDING)

    assert sut.list_moves("set-fp-mode") == [], "set-fp-mode is offered inside a kernel only"
    assert (unscoped.status, unscoped.refusal) == (MoveStatus.ILLEGAL, Refusal.ARGUMENT)
    assert (loose.status, loose.refusal) == (MoveStatus.ILLEGAL, Refusal.ARGUMENT)
    assert sut.mode_of(kernel) is None


def test_change_precision_stores_an_internal_array_in_float32_and_the_program_computes_in_it(tmp_path: Path) -> None:
    sut = session(tmp_path)
    name = internal(sut)
    listed = [(move.container, move.dtype) for move in sut.list_moves("change-precision")]

    done = sut.apply_move("change-precision", [], container=name, dtype="float32", because=ROUNDING)

    assert sorted(listed) == sorted([(name, "float32"), ("a", "float32"), ("b", "float32")])
    assert done.status is MoveStatus.APPLIED
    assert sut.sdfg.arrays[name].dtype == dace.float32
    a = np.linspace(0.1, 1.7, SIZE)
    b = np.zeros(SIZE)
    sut.sdfg.compile()(a=a, b=b, N=SIZE)
    assert np.array_equal(b, np.float32(a * 3.0).astype(np.float64) + 1.0), "t holds float32 values"
    sut.apply_move("rollback", [])
    assert sut.sdfg.arrays[name].dtype == dace.float64


def test_an_assumed_move_without_because_is_refused_and_leaves_the_program_as_it_was(tmp_path: Path) -> None:
    sut = session(tmp_path)
    name = internal(sut)
    before = sut.sdfg.hash_sdfg()

    refused = sut.apply_move("change-precision", [], container=name, dtype="float32", because="  ")

    assert (refused.status, refused.refusal) == (MoveStatus.ILLEGAL, Refusal.ARGUMENT)
    assert "assumed move" in refused.reason and "because" in refused.reason
    assert sut.sdfg.hash_sdfg() == before and sut.applied == []


def test_an_applied_assumed_move_repeats_its_assumption(tmp_path: Path) -> None:
    sut = session(tmp_path)

    done = sut.apply_move("change-precision", [], container=internal(sut), dtype="float32", because=ROUNDING)

    assert done.status is MoveStatus.APPLIED
    assert done.warning is not None and done.warning.startswith(f"assumes: {ROUNDING}")


def test_change_precision_refuses_an_argument_after_another_move_an_unknown_array_and_a_second_change(
    tmp_path: Path,
) -> None:
    sut = session(tmp_path)
    name = internal(sut)
    sut.apply_move("change-precision", [], container=name, dtype="float32", because=ROUNDING)

    argument = sut.apply_move("change-precision", [], container="a", dtype="float32", because=ROUNDING)
    unknown = sut.apply_move("change-precision", [], container="zz", dtype="float32", because=ROUNDING)
    again = sut.apply_move("change-precision", [], container=name, dtype="float32", because=ROUNDING)

    assert all(r.status is MoveStatus.ILLEGAL and r.refusal is Refusal.ARGUMENT for r in (argument, unknown, again))
    assert "before any other change" in argument.reason, argument
    assert [move.container for move in sut.list_moves("change-precision")] == [], "a and b come before other changes"


@pytest.mark.parametrize("dtype", ["bfloat16", "float8_e4m3fn", "float8_e5m2"])
def test_a_storage_only_type_is_refused_with_the_reason(tmp_path: Path, dtype: str) -> None:
    sut = session(tmp_path)

    refused = sut.apply_move("change-precision", [], container="a", dtype=dtype, because=ROUNDING)

    assert refused.status is MoveStatus.ILLEGAL and "cannot compute in" in refused.reason, refused
    assert sut.layout == ()


def test_a_gpu_target_takes_no_float16(tmp_path: Path) -> None:
    sut = session(tmp_path)
    sut.targets = Targets(gpu=True)

    refused = sut.apply_move("change-precision", [], container="a", dtype="float16", because=ROUNDING)

    assert refused.status is MoveStatus.ILLEGAL and "no float16" in refused.reason, refused


# Reproducer (never remove): a kernel declared a half as _Float16 and the program called it with dace::float16, so no
# program with a float16 array built. An argument's cast also retypes the temporary its statements write.
@pytest.mark.parametrize("cast", ["a", "t"])
def test_a_program_with_a_float16_array_builds_and_computes_in_it(tmp_path: Path, cast: str) -> None:
    sut = session(tmp_path)
    name = internal(sut)
    a = np.linspace(0.1, 1.7, SIZE)
    want = Reference({"b": a * 3.0 + 1.0}, 2e-3, 0.0)

    done = sut.apply_move(
        "change-precision", [], container="a" if cast == "a" else name, dtype="float16", because=ROUNDING
    )
    report = sut.performance({"a": a, "b": np.zeros(SIZE)}, want, codegen=Codegen.FIRST).structured

    assert done.status is MoveStatus.APPLIED, done
    assert sut.sdfg.arrays[name].dtype == dace.float16
    assert report.error == "" and report.correct is True, report


@pytest.mark.parametrize("dtype", ["float16", "float32"])
def test_a_kernel_that_reads_a_lowered_temporary_is_checked_in_double(tmp_path: Path, dtype: str) -> None:
    """Reproducer (never remove): the oracle added ``1.0`` in the temporary's type where C adds in double, so a right
    kernel was reported wrong."""
    sut = session(tmp_path)
    sut.apply_move("change-precision", [], container=internal(sut), dtype=dtype, because=ROUNDING)
    a = np.linspace(0.1, 1.7, SIZE)
    want = Reference({"b": a * 3.0 + 1.0}, 2e-3, 0.0)

    report = sut.performance({"a": a, "b": np.zeros(SIZE)}, want, codegen=Codegen.FIRST)

    assert [(kernel.correct, kernel.error) for kernel in report.kernels] == [(True, ""), (True, "")]


@dace.program
def tenth_added(a: dace.float64[N], b: dace.float64[N]) -> None:
    t = np.empty((N,), dtype=np.float64)
    for i in dace.map[0:N]:
        t[i] = a[i] * 3.0
    for i in dace.map[0:N]:
        b[i] = t[i] * t[i] + 0.1


# Reproducer (never remove): a statement that read a half computed in halves, its literals rounded to a half too. The
# program lost digits everywhere, a kernel only on a CPU with half arithmetic (the CI runner, no laptop).
@pytest.mark.parametrize("cast", ["a", "t"])
def test_a_half_is_only_stored_as_one_and_computed_in_float(tmp_path: Path, cast: str) -> None:
    sut = Session(tenth_added.to_sdfg(simplify=True), work_dir=str(tmp_path), sizes={"N": SIZE})
    canonicalize_unfused(sut)
    name = internal(sut)
    a, b = np.linspace(0.1, 1.7, SIZE), np.zeros(SIZE)
    sut.apply_move("change-precision", [], container="a" if cast == "a" else name, dtype="float16", because=ROUNDING)
    program = copy.deepcopy(sut.sdfg)
    sut.default_scopes()

    stored = a.astype(np.float16) if cast == "a" else a
    program(a=stored, b=b, N=SIZE)
    kernels = "".join(sut.default_kernel(ext.name).unit.read_text() for ext in external_calls(sut.sdfg))

    t = (stored.astype(np.float64) * 3.0).astype(np.float16).astype(np.float32)
    want = np.float64(t * t) + 0.1
    if cast == "a":  # an argument's cast stores the temporaries its statements write as halves too
        want = np.float64((np.float64((t * t).astype(np.float16)) + 0.1).astype(np.float16))
    np.testing.assert_allclose(b, want, rtol=1e-6, atol=0)
    assert "_Float16" in kernels
    assert f"float({name}[" in kernels
    assert "_Float16(0.1" not in kernels and "_Float16(3.0" not in kernels


@dace.program
def running_sum(a: dace.float64[N], b: dace.float64[N]) -> None:
    b[0] = a[0]
    for i in range(1, N):
        b[i] = b[i - 1] + a[i]


# Reproducer (never remove): casting an argument of a scan, which takes one element type, raised DaCe's validation
# error out of the move.
def test_a_cast_a_library_node_cannot_take_is_refused_and_changes_nothing(tmp_path: Path) -> None:
    sut = Session(running_sum.to_sdfg(simplify=True), work_dir=str(tmp_path), sizes={"N": SIZE})
    sut.canonicalize()
    before = sut.sdfg.hash_sdfg()

    refused = sut.apply_move("change-precision", [], container="a", dtype="float32", because=ROUNDING)

    assert refused.status is MoveStatus.ILLEGAL and "Scan" in refused.reason, refused
    assert sut.sdfg.hash_sdfg() == before and sut.layout == ()


@dace.program
def copied(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]) -> None:
    t = np.empty_like(a)
    for i in dace.map[0:N]:
        t[i] = a[i] * 3.0
    b[:] = t
    for i in dace.map[0:N]:
        c[i] = t[i] + 1.0


def test_an_array_copied_to_another_array_keeps_its_type(tmp_path: Path) -> None:
    sut = Session(copied.to_sdfg(simplify=True), work_dir=str(tmp_path), sizes={"N": SIZE})
    canonicalize_unfused(sut)
    (name,) = [n for n, d in sut.sdfg.arrays.items() if d.transient and isinstance(d, dace.data.Array)]

    refused = sut.apply_move("change-precision", [], container=name, dtype="float32", because=ROUNDING)

    assert refused.status is MoveStatus.ILLEGAL and "copied to or read by" in refused.reason
    assert name not in [move.container for move in sut.list_moves("change-precision")]


# Reproducer: two hand-rolled nest walks in precision (stages review, precision.py).
def test_set_precision_reaches_arrays_passed_into_nests() -> None:
    inner = dace.SDFG("inner")
    inner.add_array("t", [4], dace.float64, transient=True)
    istate = inner.add_state("body", is_start_block=True)
    task = istate.add_tasklet("neg", {"a"}, {"b"}, "b = -a")
    istate.add_edge(istate.add_read("t"), None, task, "a", Memlet(data="t", subset="0:4"))
    istate.add_edge(task, "b", istate.add_write("t"), None, Memlet(data="t", subset="0:4"))
    outer = dace.SDFG("outer")
    outer.add_array("t", [4], dace.float64, transient=True)
    ostate = outer.add_state("top", is_start_block=True)
    nested = ostate.add_nested_sdfg(inner, {"t": None}, {"t": None})
    ostate.add_edge(ostate.add_read("t"), None, nested, "t", Memlet(data="t", subset="0:4"))
    ostate.add_edge(nested, "t", ostate.add_write("t"), None, Memlet(data="t", subset="0:4"))

    assert use_refusal(outer, "t") == ""
    assert list(nested_arrays(outer, "t")) == [(inner, "t")]

    set_precision(outer, "t", Precision.FP32)

    assert outer.arrays["t"].dtype == dace.float32
    assert inner.arrays["t"].dtype == dace.float32
