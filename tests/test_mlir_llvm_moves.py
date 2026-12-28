# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""The MLIR and LLVM agent (docs/design/mlir-llvm-agent.rst): compiler passes applied one at a time as named moves,
with the loops after each move; a move that changes nothing or fails is refused, and rollback takes a move back."""

import re
from pathlib import Path

import dace
import numpy as np
import pytest

from tactics.build.pass_moves import PassMove, ir_text, made_move, mlir_outline
from tactics.build.pipelines import PipelineError, PipelineIr
from tactics.pass_phase import advance_pass_phase, apply_pass_move, list_pass_moves, view_ir
from tactics.records import MoveStatus, Refusal
from tactics.session import Session
from tactics.stages.performance import Reference

N = dace.symbol("N", dtype=dace.int64)
SIZE = 32

#: The affine MLIR cgeist writes for a 2D loop nest after a 2D tiling, cut to its loops.
TILED_MLIR = """func.func @kernel(%arg0: memref<?xf64>) {
  affine.for %arg1 = 0 to 32 step 8 {
    affine.for %arg2 = 0 to 32 step 8 {
      affine.for %arg3 = #map(%arg1) to #map1(%arg1) {
        affine.for %arg4 = #map(%arg2) to #map1(%arg2) {
          %0 = affine.load %arg0[%arg3 * 32 + %arg4] : memref<?xf64>
        }
      }
    }
  }
  scf.parallel (%i) = (%c0) to (%c4) step (%c1) {
    scf.yield
  }
  return
}
"""


@dace.program
def smooth(a: dace.float64[N, N], b: dace.float64[N, N]) -> None:
    for i, j in dace.map[1 : N - 1, 1 : N - 1]:
        b[i, j] = 0.25 * (a[i - 1, j] + a[i + 1, j] + a[i, j - 1] + a[i, j + 1])


def session(tmp_path: Path) -> Session:
    sut = Session(smooth.to_sdfg(simplify=True), work_dir=str(tmp_path), sizes={"N": SIZE})
    sut.canonicalize()
    return sut


def data() -> tuple[dict[str, np.ndarray], Reference]:
    a = np.arange(SIZE * SIZE, dtype=np.float64).reshape(SIZE, SIZE) % 7.0
    b = np.zeros((SIZE, SIZE))
    expected = b.copy()
    expected[1:-1, 1:-1] = 0.25 * (a[:-2, 1:-1] + a[2:, 1:-1] + a[1:-1, :-2] + a[1:-1, 2:])
    return {"a": a, "b": b}, Reference({"b": expected}, 0.0, 0.0)


def rows(outline: str) -> list[str]:
    """The loop labels of an outline view_ir printed."""
    return re.findall(r"^\s*((?:for|sfor|par|loop)\d+):", outline, re.MULTILINE)


def test_the_mlir_outline_lists_every_loop_in_preorder_with_its_depth_and_bounds() -> None:
    outline = mlir_outline(TILED_MLIR)

    assert [(label, depth) for label, depth, _ in outline] == [
        ("for0", 0),
        ("for1", 1),
        ("for2", 2),
        ("for3", 3),
        ("par0", 0),
    ]
    assert outline[0][2] == "%arg1 = 0 to 32 step 8"


def test_an_argument_the_move_does_not_take_is_refused_with_the_ones_it_takes() -> None:
    refused = made_move(PipelineIr.MLIR, "tile", {"factor": 4})

    assert refused == "tile takes ['tile_sizes']; not ['factor']."


def test_an_argument_that_would_close_the_option_and_append_a_pass_is_refused() -> None:
    # Reproducer (never remove): a string argument went into the option text as it was, so a brace ended the option
    # and the agent appended any pass it liked, outside the named moves.
    refused = made_move(PipelineIr.MLIR, "fuse", {"mode": "greedy},affine-loop-tile{tile-sizes=1"})

    assert isinstance(refused, str) and refused.startswith("fuse refuses its arguments: an argument is one word")


def test_the_ir_of_two_folders_compares_equal_without_the_module_id_opt_writes(tmp_path: Path) -> None:
    body = 'source_filename = "LLVMDialectModule"\ndefine void @f() {\n  ret void\n}\n'
    for folder in ("before", "after"):
        (tmp_path / folder).mkdir()
        (tmp_path / folder / "unit.ll").write_text(f"; ModuleID = '{tmp_path / folder / 'unit.ll'}'\n{body}")

    assert ir_text(tmp_path / "before" / "unit.ll") == ir_text(tmp_path / "after" / "unit.ll") == body


def test_a_list_argument_fills_its_pass_option_and_a_knob_its_opt_flag() -> None:
    tile = made_move(PipelineIr.MLIR, "tile", {"tile_sizes": [8, 16]})
    vectorize = made_move(PipelineIr.LLVM, "vectorize", {"width": 4, "interleave": 2})
    distribute = made_move(PipelineIr.LLVM, "distribute", {})

    assert isinstance(tile, PassMove) and tile.text() == "affine-loop-tile{tile-sizes=8,16}"
    assert isinstance(vectorize, PassMove) and vectorize.text() == "loop-vectorize"
    assert vectorize.knobs() == ["-force-vector-width=4", "-force-vector-interleave=2"]
    assert isinstance(distribute, PassMove) and distribute.knobs() == ["-enable-loop-distribute"]


# Reproducer (never remove): without clang the list was "phase mlir" alone, as if the phase had no move
# (tactics/pass_phase.py list_pass_moves, 0.3.0 review).
def test_listing_the_pass_moves_without_clang_raises(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sut = Session(smooth.to_sdfg(simplify=True), work_dir=str(tmp_path / "work"), sizes={"N": SIZE})
    monkeypatch.setenv("PATH", str(tmp_path))

    with pytest.raises(PipelineError, match=r"no clang\+\+ on this machine"):
        list_pass_moves(sut)


@pytest.mark.vendor  # Polygeist (cgeist, polygeist-opt) is in the AMD judge image, not on CI
def test_a_tiling_gives_four_loops_and_the_program_stays_correct(tmp_path: Path) -> None:
    sut = session(tmp_path)
    assert rows(view_ir(sut)) == ["for0", "for1"]

    done = apply_pass_move(sut, "tile", {"tile_sizes": [8, 8]})

    assert done.status is MoveStatus.APPLIED
    assert rows(view_ir(sut)) == ["for0", "for1", "for2", "for3"]
    assert sut.performance(*data()).structured.correct is True


@pytest.mark.vendor  # Polygeist (cgeist, polygeist-opt) is in the AMD judge image, not on CI
def test_a_move_that_changes_no_kernel_is_refused_and_records_nothing(tmp_path: Path) -> None:
    sut = session(tmp_path)
    apply_pass_move(sut, "tile", {"tile_sizes": [8, 8]})
    before = sut.pipeline

    refused = apply_pass_move(sut, "peel")  # peels scf.for loops; cgeist raised every loop to affine.for

    assert (refused.status, refused.refusal) == (MoveStatus.ILLEGAL, Refusal.ARGUMENT)
    assert refused.reason.startswith("no change")
    assert sut.pipeline == before


@pytest.mark.vendor  # Polygeist (cgeist, polygeist-opt) is in the AMD judge image, not on CI
def test_an_llvm_move_that_changes_no_kernel_is_refused_and_records_nothing(tmp_path: Path) -> None:
    # Reproducer (never remove): opt names the file it read in a ModuleID line, the before and after builds read
    # files of different folders, so every LLVM move came out changed and a no-op was recorded as applied.
    sut = session(tmp_path)
    advance_pass_phase(sut)
    apply_pass_move(sut, "hoist-invariant")
    before = sut.pipeline

    refused = apply_pass_move(sut, "hoist-invariant")  # a second licm finds nothing the first left

    assert refused.status is MoveStatus.ILLEGAL and refused.reason.startswith("no change")
    assert sut.pipeline == before


@pytest.mark.vendor  # Polygeist (cgeist, polygeist-opt) is in the AMD judge image, not on CI
def test_rollback_after_two_moves_gives_back_the_loops_after_the_first(tmp_path: Path) -> None:
    sut = session(tmp_path)
    # both moves change the kernel; parallelize, unroll-jam and most others change nothing on it: cgeist linearizes
    # the accesses with the runtime row length (i * symbol(N)), which MLIR's analyses cannot see through, and after
    # a tiling the tile loops' min upper bounds also stop a partial unroll (ault20, judge-amd image, 11-25)
    apply_pass_move(sut, "unroll", {"factor": 2})
    after_first = view_ir(sut)
    second = apply_pass_move(sut, "tile", {"tile_sizes": [8, 8]})

    apply_pass_move(sut, "rollback")

    assert second.status is MoveStatus.APPLIED, second.reason
    assert view_ir(sut) == after_first


@pytest.mark.vendor  # Polygeist (cgeist, polygeist-opt) is in the AMD judge image, not on CI
def test_an_llvm_vectorization_of_width_4_shows_in_the_outline_and_the_program_stays_correct(tmp_path: Path) -> None:
    sut = session(tmp_path)
    assert advance_pass_phase(sut).status is MoveStatus.APPLIED
    apply_pass_move(sut, "cleanup")

    done = apply_pass_move(sut, "vectorize", {"width": 4, "interleave": 1})

    assert done.status is MoveStatus.APPLIED
    assert "vec=4" in view_ir(sut)
    assert sut.performance(*data()).structured.correct is True


@pytest.mark.vendor  # Polygeist (cgeist, polygeist-opt) is in the AMD judge image, not on CI
def test_a_pass_its_tool_rejects_is_refused_with_the_tools_message_and_changes_nothing(tmp_path: Path) -> None:
    sut = session(tmp_path)

    failed = apply_pass_move(sut, "tile", {"tile_sizes": "x"})

    assert failed.status is MoveStatus.ILLEGAL and failed.reason.startswith("failed:")
    assert "tile-sizes" in failed.reason
    assert sut.pipeline is None


@pytest.mark.vendor  # Polygeist (cgeist, polygeist-opt) is in the AMD judge image, not on CI
def test_the_mlir_moves_close_once_the_agent_advances_to_llvm(tmp_path: Path) -> None:
    sut = session(tmp_path)
    advance_pass_phase(sut)

    refused = apply_pass_move(sut, "tile", {"tile_sizes": [8, 8]})

    assert refused.status is MoveStatus.ILLEGAL
    assert "tile is no llvm move" in refused.reason
    assert "fuse" in list_pass_moves(sut)
