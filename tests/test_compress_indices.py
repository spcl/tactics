# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""``compress-indices`` (a first-call range check picks the narrowed or the original body) and
``compress-indices-assumed`` (the narrowed body only)."""

from __future__ import annotations

from pathlib import Path

import dace
import numpy as np
import pytest

from tactics import Session
from tactics.records import MoveStatus, Refusal
from tactics.stages.compress_indices import (
    bounds_of_dtype,
    compress_index_arrays,
    index_candidates,
    narrow_index_arrays,
)
from tactics.stages.moves import COMPRESS_INDICES, COMPRESS_INDICES_ASSUMED

N = dace.symbol("N")
M = dace.symbol("M")
FIT = "every index is below 256"


@dace.program
def gather(field: dace.float64[M], idx: dace.int32[N], out: dace.float64[N]) -> None:
    for i in dace.map[0:N]:
        out[i] = field[idx[i]] * 2.0


def run(compiled: dace.CompiledSDFG, idx: np.ndarray) -> np.ndarray:
    """The program's result on ``idx``, over a field of 512 distinct values."""
    field = np.arange(512, dtype=np.float64) + 0.5
    out = np.zeros(len(idx), dtype=np.float64)
    compiled(field=field, idx=idx, out=out, N=len(idx), M=len(field))
    return out


def reference(idx: np.ndarray) -> np.ndarray:
    return (np.arange(512, dtype=np.float64) + 0.5)[idx] * 2.0


def compressed(narrow: str = "uint8") -> dace.CompiledSDFG:
    sdfg = gather.to_sdfg(simplify=True)
    assert compress_index_arrays(sdfg, ["idx"], getattr(dace, narrow)) == 1
    sdfg.validate()
    return sdfg.compile()


def test_in_range_indices_run_the_narrowed_body_with_bitwise_equal_results() -> None:
    idx = np.arange(32, dtype=np.int32)[::-1].copy()

    out = run(compressed(), idx)

    assert out.tobytes() == reference(idx).tobytes()


# Reproducer (never remove): an index outside the narrow range ended the program or was rescanned on every call
# (compress_indices.py append_abort_check and add_runtime_range_check, tracker T-CI)
def test_out_of_range_indices_on_the_first_call_run_the_original_body_and_do_not_abort() -> None:
    idx = np.array([300, 7, 450, 0, 255, 256, 3, 511], dtype=np.int32)

    out = run(compressed(), idx)

    assert out.tobytes() == reference(idx).tobytes()


def test_the_range_check_runs_once_and_a_same_extent_array_with_new_values_is_not_checked_again() -> None:
    compiled = compressed()
    first = np.arange(8, dtype=np.int32)
    later = np.array([300, 301, 302, 303, 304, 305, 306, 307], dtype=np.int32)

    assert run(compiled, first).tobytes() == reference(first).tobytes()
    wrapped = run(compiled, later)

    assert wrapped.tobytes() == reference(later % 256).tobytes(), "the narrowed body ran without a new check"


def test_a_changed_extent_runs_the_range_check_again() -> None:
    compiled = compressed()
    first = np.arange(8, dtype=np.int32)
    longer = np.array([300, 2, 450, 5, 511, 6, 1, 0, 9, 8, 7, 6, 5, 4, 3, 2], dtype=np.int32)

    assert run(compiled, first).tobytes() == reference(first).tobytes()
    assert run(compiled, longer).tobytes() == reference(longer).tobytes()
    assert run(compiled, longer).tobytes() == reference(longer).tobytes(), "the original body stays chosen"


def test_the_assumed_body_reads_the_narrowed_array_with_no_check() -> None:
    sdfg = gather.to_sdfg(simplify=True)
    assert narrow_index_arrays(sdfg, ["idx"], dace.uint8) == 1
    sdfg.validate()
    compiled = sdfg.compile()
    fits = np.arange(16, dtype=np.int32)
    over = np.array([300, 1, 2, 3], dtype=np.int32)

    assert run(compiled, fits).tobytes() == reference(fits).tobytes()
    assert run(compiled, over).tobytes() == reference(over % 256).tobytes(), "no check, no other body: the value wraps"


def session(tmp_path: Path) -> Session:
    return Session(gather.to_sdfg(simplify=True), work_dir=str(tmp_path), sizes={"N": 8, "M": 512})


def test_both_kinds_are_listed_with_every_index_array_and_applied_then_rolled_back(tmp_path: Path) -> None:
    sut = session(tmp_path)
    assert index_candidates(sut.sdfg) == ["idx"]

    listed = [(move.kind, move.containers, move.dtype) for move in sut.list_moves()]
    checked = sut.apply_move(COMPRESS_INDICES, [], containers=["idx"], dtype="uint16")
    assert "idx_uint16" in sut.sdfg.arrays
    sut.apply_move("rollback", [])
    assumed = sut.apply_move(COMPRESS_INDICES_ASSUMED, [], containers=["idx"], dtype="uint16", because=FIT)

    assert (COMPRESS_INDICES, ["idx"], "uint16") in listed and (COMPRESS_INDICES_ASSUMED, ["idx"], "uint16") in listed
    assert checked.status is MoveStatus.APPLIED and checked.warning is None
    assert assumed.status is MoveStatus.APPLIED and assumed.warning == f"assumes: {FIT}"
    sut.apply_move("rollback", [])
    assert "idx_uint16" not in sut.sdfg.arrays


@pytest.mark.parametrize("because", ["", "   "])
def test_the_assumed_kind_without_because_is_refused_before_anything_changes(tmp_path: Path, because: str) -> None:
    sut = session(tmp_path)
    before = sut.sdfg.hash_sdfg()

    refused = sut.apply_move(COMPRESS_INDICES_ASSUMED, [], containers=["idx"], dtype="uint8", because=because)

    assert (refused.status, refused.refusal) == (MoveStatus.ILLEGAL, Refusal.ARGUMENT)
    assert "because" in refused.reason
    assert sut.sdfg.hash_sdfg() == before and sut.applied == []


@pytest.mark.parametrize("kind", [COMPRESS_INDICES, COMPRESS_INDICES_ASSUMED])
def test_a_float_array_is_refused_with_the_reason(tmp_path: Path, kind: str) -> None:
    sut = session(tmp_path)
    before = sut.sdfg.hash_sdfg()

    refused = sut.apply_move(kind, [], containers=["idx", "field"], dtype="uint16", because=FIT)

    assert (refused.status, refused.refusal) == (MoveStatus.ILLEGAL, Refusal.ARGUMENT)
    assert "'field' holds float64, not integers" in refused.reason and "integer index arrays only" in refused.reason
    assert sut.sdfg.hash_sdfg() == before


# Reproducer (never remove): a dtype outside the narrow table fell back to numpy's range instead of raising (tactics/stages/compress_indices.py bounds_of_dtype, 0.3.0 review)
def test_a_dtype_outside_the_narrow_table_raises() -> None:
    with pytest.raises(ValueError, match="not a narrow index dtype"):
        bounds_of_dtype(dace.int32)
