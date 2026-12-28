# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""The MLIR and LLVM agent (docs/design/mlir-llvm-agent.rst): compiler passes applied one at a time as named moves,
with the loops after each move; a move that changes nothing or fails is refused, and rollback takes a move back."""

import re
import subprocess
from collections.abc import Sequence
from pathlib import Path

import dace
import numpy as np
import pytest
from helpers import canonical_session_of, two_kernels

from tactics.build import pass_moves, pipelines, toolchain
from tactics.build.pass_moves import PassMove, argument_text, ir_text, llvm_outline, made_move, mlir_outline
from tactics.build.pipelines import PipelineError, PipelineIr, run_step
from tactics.build.toolchain import sidecar_path
from tactics.pass_phase import advance_pass_phase, apply_pass_move, list_pass_moves, pass_units, view_ir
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
    return canonical_session_of(smooth, tmp_path, {"N": SIZE})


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


# Reproducer: pipelines.run shared toolchain.run's name while skipping its sealing and timeout (pipelines.py)
def test_run_step_replaces_run() -> None:
    assert callable(pipelines.run_step)
    assert "run" not in vars(pipelines)


# Reproducer: pipeline compiles ran unsealed and without timeout (pipelines.py)
def test_run_step_maps_a_tool_failure_to_pipeline_error() -> None:
    with pytest.raises(PipelineError, match="boom"):
        run_step("boom", ["sh", "-c", "exit 3"])


# Reproducer: pipeline compiles ran unsealed and without timeout (pipelines.py)
def test_run_step_routes_commands_through_the_sealing_timeout_path(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}

    def fake_toolchain_run(cmd: list[str], timeout: float | None = None) -> None:
        seen["cmd"] = cmd
        seen["timeout"] = timeout
        raise RuntimeError("sealed timeout")

    monkeypatch.setattr(pipelines, "toolchain_run", fake_toolchain_run)
    with pytest.raises(PipelineError, match="sealed timeout"):
        run_step("step", ("echo", "hi"), timeout=7.0)
    assert seen == {"cmd": ["echo", "hi"], "timeout": 7.0}


def test_a_pipeline_step_without_a_timeout_gets_the_compile_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[float | None] = []

    def fake_toolchain_run(cmd: list[str], timeout: float | None = None) -> None:
        seen.append(timeout)

    monkeypatch.setattr(pipelines, "toolchain_run", fake_toolchain_run)
    run_step("step", ("echo", "hi"))
    assert seen == [toolchain.COMPILE_TIMEOUT_S]


def test_llvm_front_end_pins_the_toolchain_cxx_std(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    commands: list[list[str]] = []

    def fake_step(step: str, command: Sequence[str], timeout: float | None = None) -> None:
        seen_step, seen_timeout = step, timeout
        assert seen_step and seen_timeout is None
        commands.append(list(command))

    def fake_sibling(compiler: str, tool: str) -> str | None:
        assert (compiler, tool) == ("g++", "opt")
        return "/usr/bin/opt"

    monkeypatch.setattr(pipelines, "run_step", fake_step)
    monkeypatch.setattr(pipelines, "sibling", fake_sibling)
    pipelines.build_llvm_pipeline([tmp_path / "unit.cpp"], "g++", "default<O3>", tmp_path / "lib.a", [])
    assert any(arg == f"-std={toolchain.CXX_STD}" for arg in commands[0])


# Reproducer: argument_text silently truncated floats (pass_moves.py)
def test_argument_text_rejects_non_integral_floats() -> None:
    with pytest.raises(ValueError, match="non-integral"):
        argument_text([2.5])


# Reproducer: argument_text silently truncated floats (pass_moves.py)
def test_argument_text_accepts_ints_and_integral_floats() -> None:
    assert argument_text([2, 4]) == "2,4"
    assert argument_text([2.0]) == "2"
    assert argument_text(True) == "true"


# Reproducer: argument_text silently truncated floats (pass_moves.py)
def test_made_move_refuses_non_integral_float_arguments() -> None:
    refused = made_move(PipelineIr.MLIR, "tile", {"tile_sizes": [8.5]})
    assert isinstance(refused, str) and "tile" in refused and "non-integral 8.5" in refused


def test_cgeist_without_the_compilers_builtin_headers_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Reproducer (never remove): a failed resource-directory probe left the headers out and was cached, so cgeist
    later failed with "stddef.h not found"."""
    pipelines.cgeist_flags.cache_clear()
    monkeypatch.setattr(pipelines, "sealed_probe", lambda argv: None)
    with pytest.raises(PipelineError, match="lost-clang -print-resource-dir failed"):
        pipelines.cgeist_flags("lost-clang")
    empty = subprocess.CompletedProcess([], 0, f"{tmp_path}\n", "")
    monkeypatch.setattr(pipelines, "sealed_probe", lambda argv: empty)
    with pytest.raises(PipelineError, match="no builtin headers"):
        pipelines.cgeist_flags("lost-clang")


#: Two functions whose loops share the block name ``for.body``: one on vectors, one on a scalar.
TWO_FUNCTIONS = """
define void @"vec$tor"(ptr %a, i64 %n) {
entry:
  br label %for.body

for.body:
  %i = phi i64 [ 0, %entry ], [ %next, %for.body ]
  %p = getelementptr double, ptr %a, i64 %i
  store <4 x double> zeroinitializer, ptr %p
  %next = add i64 %i, 4
  %done = icmp uge i64 %next, %n
  br i1 %done, label %exit, label %for.body

exit:
  ret void
}

define void @scalar(ptr %a, i64 %n) {
entry:
  br label %for.body

for.body:
  %i = phi i64 [ 0, %entry ], [ %next, %for.body ]
  %p = getelementptr double, ptr %a, i64 %i
  store double 0.0, ptr %p
  %next = add i64 %i, 1
  %done = icmp uge i64 %next, %n
  br i1 %done, label %exit, label %for.body

exit:
  ret void
}
"""


def test_a_scalar_loop_is_not_vectorized_by_its_namesake_in_another_function(tmp_path: Path) -> None:
    """Reproducer (never remove): view_ir kept vector widths by block name over the whole module."""
    ir = tmp_path / "two.ll"
    ir.write_text(TWO_FUNCTIONS)
    assert llvm_outline(ir, toolchain.tool_path("opt")) == [
        ("loop0", 0, "%for.body vec=4"),
        ("loop1", 0, "%for.body"),
    ]


# Reproducer: a stale .mlir beside the unit was reused after a rebuild (pass_moves.py)
def test_mlir_after_always_regenerates_the_affine_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    unit = tmp_path / "kernel.cpp"
    unit.write_text("// v2\n")
    stale = sidecar_path(tmp_path, unit, ".mlir")
    stale.write_text("// stale v1\n")
    monkeypatch.setattr(
        pass_moves, "tools", lambda compiler, names, needs: {"cgeist": "cgeist", "polygeist-opt": "popt"}
    )
    monkeypatch.setattr(pass_moves, "cgeist_flags", lambda compiler: ())
    steps: list[str] = []

    def fake_run_step(step: str, command: list[str] | tuple[str, ...], timeout: float | None = None) -> None:
        steps.append(step)
        if step == "cgeist":
            Path(str(command[-1])).write_text("// fresh v2\n")

    monkeypatch.setattr(pass_moves, "run_step", fake_run_step)
    assert pass_moves.mlir_after(unit, "g++", []) == sidecar_path(tmp_path, unit, ".moved.mlir")
    assert steps[0] == "cgeist"
    assert stale.read_text() == "// fresh v2\n"


# Reproducer (never remove): each look at a pass move's units left a trial's folder until the session ended.
def test_the_units_of_a_program_without_kernels_leave_no_trial_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session, *names = two_kernels(tmp_path / "session", gpu=False)
    for name in names:
        session.unset_scope(name)
    made: list[Session] = []
    trial = Session.trial

    def kept(self: Session) -> Session:
        made.append(trial(self))
        return made[-1]

    monkeypatch.setattr(Session, "trial", kept)

    units = pass_units(session, tmp_path / "units")

    assert units and all(unit.is_file() for unit in units.values())
    assert made, "the program has no kernels, so its units come from a trial"
    assert [copy.work_dir for copy in made if copy.work_dir.exists()] == []
