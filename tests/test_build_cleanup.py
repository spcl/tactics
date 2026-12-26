# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Cleanup regression tests for tactics/build/: each behavior fix carries its reproducer."""

from __future__ import annotations

import ctypes
import os
import subprocess
import tempfile
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from tactics.build import arena, isolation, pipelines, toolchain
from tactics.build.grading import output_precision
from tactics.build.isolation import Failure, Result, one_spawned_child, run_spawned
from tactics.build.pass_moves import argument_text, llvm_outline, made_move
from tactics.build.pipelines import PipelineError, run_step
from tactics.build.sdfg import BuiltSDFG


class SpawnAnswer(Result):
    """The expected answer of a spawned child."""

    value: int


class OtherAnswer(Result):
    """A well-formed answer of the wrong type."""

    name: str = ""


def make_spawn_answer(payload: Any) -> SpawnAnswer:
    """A spawned child's expected answer."""
    return SpawnAnswer(value=int(payload))


def make_other_answer(payload: Any) -> OtherAnswer:
    """A spawned child's answer of an unexpected type."""
    return OtherAnswer(name=str(payload))


class PlantedAnswer(SpawnAnswer):
    """An answer that writes the file its payload names when the parent unpickles it."""

    marker: str

    def __reduce__(self) -> tuple[Any, tuple[str, str]]:
        return (open, (self.marker, "w"))


def make_planted_answer(payload: Any) -> PlantedAnswer:
    """A sealed child's answer that runs code in a parent that unpickles it."""
    return PlantedAnswer(value=7, marker=str(payload))


def spawned_pid(payload: Any) -> SpawnAnswer:
    """The spawned child's process id; a payload of ``"raise"`` raises instead."""
    if payload == "raise":
        raise RuntimeError("asked to fail")
    return SpawnAnswer(value=os.getpid())


# Reproducer (never remove): every GPU kernel check spawned a fresh interpreter, seconds each (#129, Daint 5623357)
def test_calls_inside_one_spawned_child_share_its_interpreter() -> None:
    with one_spawned_child():
        first = run_spawned(spawned_pid, None, result=SpawnAnswer, timeout=300.0)
        second = run_spawned(spawned_pid, None, result=SpawnAnswer, timeout=300.0)
    assert isinstance(first, SpawnAnswer) and isinstance(second, SpawnAnswer)
    assert first.value == second.value != os.getpid()


def test_a_failed_call_ends_the_shared_child_and_the_next_call_gets_a_new_one() -> None:
    with one_spawned_child():
        before = run_spawned(spawned_pid, None, result=SpawnAnswer, timeout=300.0)
        failed = run_spawned(spawned_pid, "raise", result=SpawnAnswer, timeout=300.0)
        after = run_spawned(spawned_pid, None, result=SpawnAnswer, timeout=300.0)
    assert isinstance(failed, Failure) and "asked to fail" in failed.error
    assert isinstance(before, SpawnAnswer) and isinstance(after, SpawnAnswer)
    assert before.value != after.value


# Reproducer (never remove): a gpu=True call in a shared child started by a gpu=False call ran without the offload
# environment (tactics/build/isolation.py SpawnedChild.call, 0.2.2 review).
def test_a_shared_child_refuses_a_call_of_the_other_gpu() -> None:
    with one_spawned_child():
        cpu = run_spawned(spawned_pid, None, result=SpawnAnswer, timeout=300.0)
        with pytest.raises(ValueError, match="gpu=False"):
            run_spawned(spawned_pid, None, result=SpawnAnswer, timeout=300.0, gpu=True)
    assert isinstance(cpu, SpawnAnswer)


# Reproducer (never remove): run_spawned unpickled the sealed child's answer, so the child ran code in the parent
def test_a_spawned_answer_never_runs_code_in_the_parent(tmp_path: Path) -> None:
    marker = tmp_path / "planted"
    outcome = run_spawned(make_planted_answer, marker, result=SpawnAnswer, timeout=300.0)
    assert isinstance(outcome, Failure)  # the strict schema refuses the extra field
    assert not marker.exists()


# Reproducer: run_spawned trusted the pickled payload while run_isolated validates JSON (isolation.py)
def test_run_spawned_with_expected_type_accepts_the_right_result() -> None:
    assert run_spawned(make_spawn_answer, 41, result=SpawnAnswer, timeout=300.0) == SpawnAnswer(value=41)


# Reproducer: run_spawned trusted the pickled payload while run_isolated validates JSON (isolation.py)
def test_run_spawned_with_expected_type_rejects_the_wrong_result() -> None:
    outcome = run_spawned(cast(Any, make_other_answer), 1, result=SpawnAnswer, timeout=300.0)
    assert isinstance(outcome, Failure)
    assert "OtherAnswer" in outcome.error and "SpawnAnswer" in outcome.error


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


# Reproducer: time_device_reps silently dropped non-pointer outputs (arena.py)
def test_time_device_reps_rejects_outputs_without_device_buffers() -> None:
    memory = arena.DeviceMemory(arena.DeviceRuntime(cast(Any, None), "cuda"), {})
    with pytest.raises(KeyError, match="no device buffer"):
        arena.time_device_reps(cast(Any, None), [], memory, ["out"], [], {"out": np.zeros(2)}, 1)


class FakeFreeRuntime:
    """Counts the device frees it is asked for."""

    __slots__ = ("frees",)

    def __init__(self) -> None:
        self.frees: list[object] = []

    def call(self, function: str, *args: object) -> int:
        if function == "Free":
            self.frees.append(args[0])
        return 0


# Reproducer: DeviceMemory.free left stale entries so a second call double-freed (arena.py)
def test_device_memory_free_clears_and_is_idempotent() -> None:
    runtime = FakeFreeRuntime()
    memory = arena.DeviceMemory(cast(Any, runtime), {"a": ctypes.c_void_p(123)})
    memory.free()
    assert memory.pointers == {}
    assert len(runtime.frees) == 1
    memory.free()
    assert len(runtime.frees) == 1


# Reproducer: BuiltSDFG.init overwrote a live handle on a second call (sdfg.py)
def test_built_init_guards_a_second_init() -> None:
    built = BuiltSDFG("probe", Path("probe.so"), None, [], [])
    built.handle = ctypes.c_void_p(1)
    with pytest.raises(RuntimeError, match="twice"):
        built.init({})


# Reproducer: signature reused the non-greedy pattern raw_signature warns about (toolchain.py)
def test_signature_reads_multiline_params() -> None:
    assert toolchain.signature("init_state(float alpha,\n  int n)", "init_state") == "float alpha,\n  int n"


# Reproducer: os.write in the fork child was not guaranteed to write all bytes (isolation.py)
def test_write_all_drains_partial_writes(monkeypatch: pytest.MonkeyPatch) -> None:
    written: list[bytes] = []

    def partial_write(fd: int, data: bytes) -> int:
        assert fd == 9
        chunk = bytes(data[:2])
        written.append(chunk)
        return len(chunk)

    monkeypatch.setattr(os, "write", partial_write)
    isolation.write_all(9, b"hello")
    assert b"".join(written) == b"hello"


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
    refused = made_move("mlir", "tile", {"tile_sizes": [8.5]})
    assert refused == "tile refuses its arguments: an integer argument takes an int, not non-integral 8.5."


def test_output_precision_grades_integer_outputs_at_fp64() -> None:
    from hpcagent_bench.precision import Precision

    assert output_precision(np.zeros(3, dtype=np.int32)) == Precision.FP64


def test_bool_true_prob_names_the_old_magic_half() -> None:
    assert arena.BOOL_TRUE_PROB == 0.5


# Reproducer (never remove): GPU outputs travelled through /dev/shm, which the seal hides, and a killed session
# group left the segments behind (arena.py output_files)
def test_outputs_travel_as_npy_files_in_the_temporary_directory_and_vanish_after(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    with arena.output_files(["a"]) as files:
        assert files["a"].startswith(str(tmp_path))
        np.save(files["a"], np.arange(4.0), allow_pickle=False)
        np.testing.assert_array_equal(arena.read_output(files["a"], np.zeros(4)), np.arange(4.0))
        with pytest.raises(ValueError, match="expected"):
            arena.read_output(files["a"], np.zeros(3))
    assert list(tmp_path.iterdir()) == []


def test_an_output_file_holding_a_pickle_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "a.npy"
    np.save(path, np.array([object()], dtype=object), allow_pickle=True)
    with pytest.raises(ValueError, match="pickle"):
        arena.read_output(str(path), np.zeros(1))


def test_a_captured_command_that_times_out_takes_its_children_with_it(tmp_path: Path) -> None:
    # Reproducer (never remove): subprocess.run killed only the tool on a timeout, so a compiler driver's children
    # (cc1, ld) kept running and holding the cores after every timed-out remarks compile, probe or C example check.
    pid_file = tmp_path / "child.pid"
    script = f"sleep 30 & echo $! > {pid_file}; wait"

    with pytest.raises(subprocess.TimeoutExpired):
        toolchain.captured(["sh", "-c", script], timeout=2)

    child = int(pid_file.read_text())
    for _ in range(100):  # SIGKILL lands asynchronously, and reaping by init may lag
        try:
            state = Path(f"/proc/{child}/stat").read_text().split()[2]
        except (FileNotFoundError, ProcessLookupError):  # reaped, or exiting
            break
        if state == "Z":
            break
        time.sleep(0.02)
    else:
        pytest.fail(f"the child {child} outlived its timed-out parent")


def test_a_fork_that_fails_leaves_no_pipe_open(monkeypatch: pytest.MonkeyPatch) -> None:
    # Reproducer (never remove): run_isolated opened its pipe before the fork and left both ends open when the fork
    # failed (EAGAIN under a process limit), one more pair of descriptors per failed call.
    def no_fork() -> int:
        raise BlockingIOError("fork: Resource temporarily unavailable")

    monkeypatch.setattr(os, "fork", no_fork)
    before = set(os.listdir("/proc/self/fd"))

    with pytest.raises(BlockingIOError):
        isolation.run_isolated(lambda: Result(), Result)

    assert set(os.listdir("/proc/self/fd")) == before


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
    assert llvm_outline(ir, toolchain.tool_path("opt", "TOOLCHAIN_OPT")) == [
        ("loop0", 0, "%for.body vec=4"),
        ("loop1", 0, "%for.body"),
    ]


def exits_at_once(requests: Any, answers: Any, cpus: set[int], nodes: set[int], gpu: bool) -> None:
    """A spawned child that dies before it takes a call."""
    os._exit(3)


def test_a_child_that_dies_before_it_takes_the_call_is_a_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(isolation, "spawned_calls_entry", exits_at_once)
    outcome = run_spawned(make_spawn_answer, b"0" * (1 << 24), result=SpawnAnswer, timeout=300.0)
    assert outcome == Failure(error="crashed (exit code 3)")
