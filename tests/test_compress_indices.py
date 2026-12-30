# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""``compress-indices`` (a first-call range check picks the narrowed or the original body) and
``compress-indices-assumed`` (the narrowed body only)."""

from __future__ import annotations

import copy
import re
from collections.abc import Callable
from pathlib import Path

import dace
import numpy as np
import pytest
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, LoopRegion
from helpers import dace_gpu_backend, summing_doall

from tactics import Session
from tactics.records import MoveStatus, Refusal
from tactics.stages.canonicalize import Targets
from tactics.stages.categories import MoveName
from tactics.stages.compress_indices import (
    bounds_of_dtype,
    compress_index_arrays,
    compression_refusal,
    index_candidates,
    narrow_index_arrays,
)

N = dace.symbol("N")
M = dace.symbol("M")
FIT = "every index is below 256"
CONSTANT = "the mesh is fixed, so every call passes the same index array"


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
    return np.asarray((np.arange(512, dtype=np.float64) + 0.5)[idx] * 2.0)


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
    checked = sut.apply_move(MoveName.COMPRESS_INDICES, [], containers=["idx"], dtype="uint16", because=CONSTANT)
    assert "idx_uint16" in sut.sdfg.arrays
    sut.apply_move("rollback", [])
    assumed = sut.apply_move(MoveName.COMPRESS_INDICES_ASSUMED, [], containers=["idx"], dtype="uint16", because=FIT)

    assert (MoveName.COMPRESS_INDICES, ["idx"], "uint16") in listed and (
        MoveName.COMPRESS_INDICES_ASSUMED,
        ["idx"],
        "uint16",
    ) in listed
    assert checked.status is MoveStatus.APPLIED and checked.warning == f"assumes: {CONSTANT}"
    assert assumed.status is MoveStatus.APPLIED and assumed.warning == f"assumes: {FIT}"
    sut.apply_move("rollback", [])
    assert "idx_uint16" not in sut.sdfg.arrays


@pytest.mark.parametrize("kind", [MoveName.COMPRESS_INDICES, MoveName.COMPRESS_INDICES_ASSUMED])
@pytest.mark.parametrize("because", ["", "   "])
def test_either_kind_without_because_is_refused_before_anything_changes(
    tmp_path: Path, because: str, kind: MoveName
) -> None:
    sut = session(tmp_path)
    before = sut.sdfg.hash_sdfg()

    refused = sut.apply_move(kind, [], containers=["idx"], dtype="uint8", because=because)

    assert (refused.status, refused.refusal) == (MoveStatus.ILLEGAL, Refusal.ARGUMENT)
    assert "because" in refused.reason
    assert sut.sdfg.hash_sdfg() == before and sut.applied == []


@pytest.mark.parametrize("kind", [MoveName.COMPRESS_INDICES, MoveName.COMPRESS_INDICES_ASSUMED])
def test_a_float_array_is_refused_with_the_reason(tmp_path: Path, kind: str) -> None:
    sut = session(tmp_path)
    before = sut.sdfg.hash_sdfg()

    refused = sut.apply_move(kind, [], containers=["idx", "field"], dtype="uint16", because=FIT)

    assert (refused.status, refused.refusal) == (MoveStatus.ILLEGAL, Refusal.ARGUMENT)
    assert "'field' holds float64, not integers" in refused.reason and "integer index arrays only" in refused.reason
    assert sut.sdfg.hash_sdfg() == before


# Reproducer (never remove): compress-indices refusals joined clauses with semicolons, which agent-facing text never has
# (tactics/stages/compress_indices.py compression_refusal, 0.3.0 review)
@pytest.mark.parametrize(
    ("containers", "dtype"),
    [(["nothing"], "uint8"), (["field"], "uint8"), (["out"], "uint8"), (["idx"], "int64"), ([], "uint8")],
)
def test_every_refusal_reads_without_a_semicolon(containers: list[str], dtype: str) -> None:
    refused = compression_refusal(gather.to_sdfg(simplify=True), containers, dtype)

    assert refused is not None
    assert ";" not in refused


# Reproducer (never remove): a dtype outside the narrow table fell back to numpy's range instead of raising (tactics/stages/compress_indices.py bounds_of_dtype, 0.3.0 review)
def test_a_dtype_outside_the_narrow_table_raises() -> None:
    with pytest.raises(ValueError, match="not a narrow index dtype"):
        bounds_of_dtype(dace.int32)


def nested_with_a_local_named_idx() -> dace.SDFG:
    """``out = idx + 1000``, through a nested SDFG that holds a local array of its own named ``idx``."""
    sdfg = dace.SDFG("nested_local_idx")
    sdfg.add_array("idx", [8], dace.int32)
    sdfg.add_array("out", [8], dace.int32)
    inner = dace.SDFG("inner")
    inner.add_array("src", [8], dace.int32)
    inner.add_array("dst", [8], dace.int32)
    inner.add_transient("idx", [8], dace.int32)
    body = inner.add_state()
    local = body.add_access("idx")
    body.add_mapped_tasklet(
        "plus", {"i": "0:8"}, {"a": dace.Memlet("src[i]")}, "b = a + 1000", {"b": dace.Memlet("idx[i]")},
        output_nodes={"idx": local}, external_edges=True,
    )  # fmt: skip
    body.add_mapped_tasklet(
        "copy", {"i": "0:8"}, {"a": dace.Memlet("idx[i]")}, "b = a", {"b": dace.Memlet("dst[i]")},
        input_nodes={"idx": local}, external_edges=True,
    )  # fmt: skip
    state = sdfg.add_state()
    call = state.add_nested_sdfg(inner, {"src"}, {"dst"})
    state.add_edge(state.add_read("idx"), None, call, "src", dace.Memlet("idx[0:8]"))
    state.add_edge(call, "dst", state.add_write("out"), None, dace.Memlet("out[0:8]"))
    return sdfg


# Reproducer (never remove): a nested SDFG's own array that shares the name of a narrowed array was renamed and
# narrowed with it, so its values wrapped (compress_indices.py rename_in_region, word-boundary text patch)
@pytest.mark.parametrize("narrow", [compress_index_arrays, narrow_index_arrays])
def test_a_nested_array_named_like_a_narrowed_one_keeps_its_name_and_type(
    narrow: Callable[[dace.SDFG, list[str], dace.dtypes.typeclass], int],
) -> None:
    sdfg = nested_with_a_local_named_idx()
    assert narrow(sdfg, ["idx"], dace.uint8) == 1
    sdfg.validate()
    idx = np.arange(8, dtype=np.int32)
    out = np.zeros(8, dtype=np.int32)

    sdfg(idx=idx, out=out)

    assert out.tolist() == (idx + 1000).tolist()


@dace.program
def control(idx: dace.int32[N], out: dace.float64[N]) -> None:
    for i in range(idx[0]):
        if idx[1] > 2:
            out[i] = out[i] + idx[i]
    k = idx[2]
    if idx[3] > 1:
        for j in range(k):
            out[j] = out[j] + idx[j + 1]
    for m in dace.map[0:N]:
        out[m] = out[m] + idx[m]


def reads_of(sdfg: dace.SDFG, name: str) -> dict[str, int]:
    """How many interstate assignments, conditions, loop headers, guards and memlets of ``sdfg`` name ``name``."""
    word = re.compile(rf"\b{name}\b")
    found: dict[str, int] = dict.fromkeys(("assignment", "loop", "guard", "memlet", "access"), 0)
    for edge in sdfg.all_interstate_edges():
        found["assignment"] += sum(bool(word.search(str(v))) for v in edge.data.assignments.values())
        found["assignment"] += bool(word.search(edge.data.condition.as_string))
    for block in sdfg.all_control_flow_blocks():
        if isinstance(block, ConditionalBlock):
            found["guard"] += sum(bool(word.search(c.as_string)) for c, _ in block.branches if c is not None)
        if isinstance(block, LoopRegion):
            header = (block.init_statement, block.loop_condition, block.update_statement)
            found["loop"] += sum(bool(word.search(c.as_string)) for c in header if c is not None)
    for state in (st for st in sdfg.states() if not st.label.startswith("_convert_to")):
        found["access"] += sum(isinstance(n, dace.nodes.AccessNode) and n.data == name for n in state.nodes())
        found["memlet"] += sum(e.data.data == name for e in state.edges())
    return found


def read_the_array_directly(sdfg: dace.SDFG) -> None:
    """Put the array into every loop condition and guard, in place of the symbol the frontend loaded it into."""
    loaded = {
        key: str(value)
        for edge in sdfg.all_interstate_edges()
        for key, value in edge.data.assignments.items()
        if str(value).startswith("idx[")
    }

    def direct(code: CodeBlock) -> CodeBlock:
        text = code.as_string
        for key, value in loaded.items():
            text = re.sub(rf"\b{key}\b", value, text)
        return CodeBlock(text)

    for block in sdfg.all_control_flow_blocks():
        if isinstance(block, LoopRegion):
            block.loop_condition = direct(block.loop_condition)
        if isinstance(block, ConditionalBlock):
            block.branches[:] = [(None if c is None else direct(c), body) for c, body in block.branches]


def test_the_narrowed_body_reads_only_the_narrowed_array_in_every_place_an_array_is_named() -> None:
    sdfg = control.to_sdfg(simplify=True)
    read_the_array_directly(sdfg)
    unnarrowed = copy.deepcopy(sdfg)
    before = reads_of(sdfg, "idx")
    assert all(before.values()), f"the program must name idx in every kind of place: {before}"

    assert narrow_index_arrays(sdfg, ["idx"], dace.uint8) == 1
    sdfg.validate()
    idx = np.array([3, 5, 1, 4, 0, 0, 0, 0], dtype=np.int32)
    narrowed_out, expected = np.zeros(8), np.zeros(8)
    unnarrowed(idx=idx.copy(), out=expected, N=8)
    sdfg(idx=idx.copy(), out=narrowed_out, N=8)

    assert reads_of(sdfg, "idx") == dict.fromkeys(before, 0)
    assert all(reads_of(sdfg, "idx_uint8").values())
    assert narrowed_out.tolist() == expected.tolist()


def kernels_session(tmp_path: Path, gpu: bool = False) -> Session:
    sut = Session(gather.to_sdfg(simplify=True), Targets(gpu=gpu), work_dir=str(tmp_path), sizes={"N": 8, "M": 512})
    sut.canonicalize()
    sut.describe()
    return sut


# Reproducer (never remove): compress-indices applied to a program that already had kernels (offloaded, on a GPU
# target) rewrote host arrays the device kernels do not read, and the program faulted on the device (compress_indices.py
# compression_refusal, GPU session probe on ault25)
def test_a_program_that_already_has_kernels_is_refused_with_the_way_back(tmp_path: Path) -> None:
    sut = kernels_session(tmp_path)
    sut.default_scopes()
    before = sut.sdfg.hash_sdfg()

    refused = sut.apply_move(MoveName.COMPRESS_INDICES, [], containers=["idx"], dtype="uint8", because=CONSTANT)

    assert (refused.status, refused.refusal) == (MoveStatus.ILLEGAL, Refusal.WRONG_ROW_KIND)
    assert "already has kernels" in refused.reason and "return_to_phase" in refused.reason
    assert sut.sdfg.hash_sdfg() == before


def test_an_array_that_lives_on_the_device_is_no_candidate() -> None:
    sdfg = gather.to_sdfg(simplify=True)
    assert index_candidates(sdfg) == ["idx"]
    sdfg.arrays["idx"].storage = dace.StorageType.GPU_Global

    assert index_candidates(sdfg) == []


@pytest.mark.gpu
# DaCe picks the block of a kernel that is not built yet, and says so
@pytest.mark.filterwarnings("ignore:No .gpu_block_size. property specified:UserWarning:dace")
def test_the_narrowed_body_runs_on_the_gpu_and_the_range_check_picks_the_body(tmp_path: Path) -> None:
    with dace_gpu_backend("cuda"):
        sut = kernels_session(tmp_path, gpu=True)
        assert (
            sut.apply_move(MoveName.COMPRESS_INDICES, [], containers=["idx"], dtype="uint8", because=CONSTANT).status
            is MoveStatus.APPLIED
        )
        kernels = sut.default_scopes()
        assert [k.name for k in kernels if k.parallel], kernels
        placed = sut.apply_move("run-on-gpu", [k.name for k in kernels if k.parallel])
        sut.finalize_scope()
        assert placed.status is MoveStatus.APPLIED, placed
        assert "gpu" in sut.devices().values(), (kernels, sut.devices())
        fits = np.arange(8, dtype=np.int32)[::-1].copy()
        over = np.array([300, 7, 450, 0, 255, 256, 3, 511], dtype=np.int32)

        assert run(sut.sdfg, fits).tobytes() == reference(fits).tobytes()
        assert run(sut.sdfg, over).tobytes() == reference(over).tobytes()


# Reproducer (never remove): an array already named like the narrow copy was taken for it and overwritten.
def test_a_narrowed_index_array_leaves_an_array_of_the_same_name_alone() -> None:
    sdfg = dace.SDFG("narrowed")
    sdfg.add_array("idx", [8], dace.int64)
    sdfg.add_array("idx_int16", [2], dace.int16)
    sdfg.add_array("sink", [8], dace.int64)
    state = sdfg.add_state(is_start_block=True)
    summing_doall(state, "use", {"x": state.add_read("idx")}, "sink")

    narrow_index_arrays(sdfg, ["idx"], dace.int16)

    sdfg.validate()
    accessed = {n.data for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.AccessNode)}
    assert "idx_int16" not in accessed
    assert not sdfg.arrays["idx_int16"].transient and sdfg.arrays["idx_int16"].shape == (2,)
