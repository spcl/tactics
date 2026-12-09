# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Fix verifications for the tactics/build review batch: each bug fix carries its reproducer."""

from __future__ import annotations

import ctypes
import os
import select
import signal
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from tactics.build import arena, isolation, pass_moves
from tactics.build.arena import DeviceMemory, device_memory
from tactics.build.isolation import Failure, Result, run_spawned
from tactics.build.toolchain import ensure_dir, object_path, object_paths, sidecar_path


class FixSpawnedOk(Result):
    """The spawned child's expected answer."""

    value: int


class FixSpawnedWrong(Result):
    """A well-formed spawned answer of the wrong type."""

    name: str = ""


def make_fix_ok(payload: object) -> FixSpawnedOk:
    """A spawned child's expected answer."""
    return FixSpawnedOk(value=int(cast(int, payload)))


def make_fix_wrong(payload: object) -> FixSpawnedWrong:
    """A spawned child's answer of an unexpected type."""
    return FixSpawnedWrong(name=str(payload))


# Reproducer: run_spawned unpickled the child's answer and trusted it when result was None (isolation.py)
def test_run_spawned_rejects_a_wrong_typed_child_answer() -> None:
    outcome = run_spawned(cast(Any, make_fix_wrong), 1, timeout=300.0, result=FixSpawnedOk)
    assert isinstance(outcome, Failure)
    assert "FixSpawnedWrong" in outcome.error and "FixSpawnedOk" in outcome.error


# Reproducer: run_isolated SIGKILLed an already-reaped pid, risking a recycled pid (isolation.py)
def test_run_isolated_skips_sigkill_when_the_child_is_already_reaped(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(os, "fork", lambda: 424242)
    kills: list[tuple[int, int]] = []
    monkeypatch.setattr(os, "kill", lambda pid, sig: kills.append((pid, sig)))

    def already_reaped(pid: int, options: int) -> tuple[int, int]:
        raise ChildProcessError("already reaped")

    monkeypatch.setattr(os, "waitpid", already_reaped)

    def refuse(_pid: int, _r: int, _timeout: float) -> bytes:
        os.close(_r)
        raise RuntimeError("stop here")

    monkeypatch.setattr(isolation, "forked_result", refuse)
    with pytest.raises(RuntimeError, match="stop here"):
        isolation.run_isolated(make_fix_ok_answer, FixSpawnedOk, timeout=60.0)
    assert kills == []


def make_fix_ok_answer() -> FixSpawnedOk:
    """An isolated child's expected answer."""
    return FixSpawnedOk(value=42)


# Reproducer: run_isolated SIGKILLed an already-reaped pid, risking a recycled pid (isolation.py)
def test_run_isolated_still_kills_a_child_that_is_running(monkeypatch: pytest.MonkeyPatch) -> None:
    pid = 424243
    monkeypatch.setattr(os, "fork", lambda: pid)
    kills: list[tuple[int, int]] = []
    monkeypatch.setattr(os, "kill", lambda p, sig: kills.append((p, sig)))

    def running_then_reaped(p: int, options: int) -> tuple[int, int]:
        assert p == pid
        return (0, 0) if options == os.WNOHANG else (p, 0)

    monkeypatch.setattr(os, "waitpid", running_then_reaped)

    def refuse(_pid: int, _r: int, _timeout: float) -> bytes:
        os.close(_r)
        raise RuntimeError("stop here")

    monkeypatch.setattr(isolation, "forked_result", refuse)
    with pytest.raises(RuntimeError, match="stop here"):
        isolation.run_isolated(make_fix_ok_answer, FixSpawnedOk, timeout=60.0)
    assert kills == [(pid, signal.SIGKILL)]


# Reproducer: same-stem sources in one sweep shared an object file (sdfg.py)
def test_same_stem_sources_map_to_distinct_objects(tmp_path: Path) -> None:
    left, right = tmp_path / "a" / "kernel.cpp", tmp_path / "b" / "kernel.cpp"
    for unit in (left, right):
        unit.parent.mkdir(parents=True)
        unit.write_text("int k() { return 0; }\n")
    first, second = object_path(tmp_path, left), object_path(tmp_path, right)
    assert first.parent == second.parent == tmp_path
    assert first.suffix == second.suffix == ".o"
    assert first.stem.startswith("kernel_") and second.stem.startswith("kernel_")
    assert first != second
    assert object_paths(tmp_path, [left, right]) == [first, second]


# Reproducer: same-stem sources in one sweep shared an object file (sdfg.py)
def test_unique_stems_keep_their_plain_object_names(tmp_path: Path) -> None:
    unit = tmp_path / "kernel.cpp"
    unit.write_text("int k() { return 0; }\n")
    assert object_paths(tmp_path, [unit]) == [tmp_path / "kernel.o"]


# Reproducer: a sweep building through a planted symlink wrote outside its folder (toolchain.py)
def test_ensure_dir_refuses_a_symlink(tmp_path: Path) -> None:
    target = tmp_path / "real"
    target.mkdir()
    link = tmp_path / "link"
    link.symlink_to(target, target_is_directory=True)
    with pytest.raises(RuntimeError, match="not a real directory"):
        ensure_dir(link)


# Reproducer: a truncated pipe buffer came back as a success (isolation.py)
def test_forked_result_refuses_an_oversized_answer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(isolation, "PIPE_CHUNK", 8 << 20)
    monkeypatch.setattr(select, "select", lambda *args: ([99], [], []))
    monkeypatch.setattr(os, "read", lambda fd, n: b"y" * (8 << 20))
    monkeypatch.setattr(os, "close", lambda fd: None)
    kills: list[tuple[int, int]] = []
    monkeypatch.setattr(os, "kill", lambda pid, sig: kills.append((pid, sig)))

    def reaped_on_kill(pid: int, options: int) -> tuple[int, int]:
        return (0, 0) if options == os.WNOHANG else (pid, 0)

    monkeypatch.setattr(os, "waitpid", reaped_on_kill)
    outcome = isolation.forked_result(424244, 99, 60.0)
    assert isinstance(outcome, Failure) and "more than" in outcome.error
    assert kills == [(424244, signal.SIGKILL)]


# Reproducer: a truncated pipe buffer came back as a success (isolation.py)
def test_forked_result_refuses_a_nonzero_exit_without_a_signal(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(select, "select", lambda *args: ([99], [], []))
    monkeypatch.setattr(os, "read", lambda fd, n: b"")
    monkeypatch.setattr(os, "close", lambda fd: None)
    monkeypatch.setattr(os, "waitpid", lambda pid, options: (pid, 1 << 8))
    outcome = isolation.forked_result(424245, 99, 60.0)
    assert outcome == Failure(error="crashed (exit status 1)")


# Reproducer: diff_stats raised KeyError on a dropped output and ignored extras (arena.py)
def test_diff_stats_fails_on_a_dropped_output() -> None:
    want = {"a": np.ones(4), "b": np.ones(4)}
    assert arena.diff_stats(want, {"a": np.ones(4)}) == (float("inf"), float("inf"))


# Reproducer: diff_stats raised KeyError on a dropped output and ignored extras (arena.py)
def test_diff_stats_fails_on_a_renamed_output() -> None:
    assert arena.diff_stats({"a": np.ones(4)}, {"b": np.ones(4)}) == (float("inf"), float("inf"))


# Reproducer: diff_stats raised KeyError on a dropped output and ignored extras (arena.py)
def test_diff_stats_fails_on_an_extra_output() -> None:
    assert arena.diff_stats({"a": np.ones(4)}, {"a": np.ones(4), "zzz": np.ones(4)}) == (
        float("inf"),
        float("inf"),
    )


class FakeDeviceRuntime:
    """A device runtime whose frees and mallocs the test scripts."""

    __slots__ = ("api", "frees", "malloc_status")

    def __init__(self, malloc_status: int = 0) -> None:
        self.api = "cuda"
        self.frees: list[object] = []
        self.malloc_status = malloc_status

    def call(self, function: str, *args: object) -> int:
        if function == "Free":
            self.frees.append(args[0])
            return 0
        return self.malloc_status

    def check(self, status: int, what: str) -> None:
        if status != 0:
            raise RuntimeError(f"{what} failed with {self.api} status {status}")


class FailingFreeRuntime(FakeDeviceRuntime):
    """A device runtime whose free of one buffer fails."""

    __slots__ = ("fail_on",)

    def __init__(self, fail_on: object) -> None:
        super().__init__()
        self.fail_on = fail_on

    def call(self, function: str, *args: object) -> int:
        if function == "Free":
            self.frees.append(args[0])
            return 1 if args[0] == self.fail_on else 0
        return 0


# Reproducer: DeviceMemory.free ignored Free status (arena.py)
def test_device_memory_free_raises_but_still_frees_the_rest() -> None:
    first, bad, last = ctypes.c_void_p(1), ctypes.c_void_p(2), ctypes.c_void_p(3)
    runtime = FailingFreeRuntime(bad)
    memory = DeviceMemory(cast(Any, runtime), {"a": first, "b": bad, "c": last})
    with pytest.raises(RuntimeError, match="free of b failed"):
        memory.free()
    assert memory.pointers == {}
    assert runtime.frees == [first, bad, last]


class FailNthMalloc(FakeDeviceRuntime):
    """A device runtime whose Nth malloc fails."""

    __slots__ = ("fail_on", "malloc_calls")

    def __init__(self, fail_on: int) -> None:
        super().__init__()
        self.fail_on = fail_on
        self.malloc_calls = 0

    def call(self, function: str, *args: object) -> int:
        if function != "Malloc":
            return super().call(function, *args)
        self.malloc_calls += 1
        return 1 if self.malloc_calls == self.fail_on else 0


# Reproducer: the Nth device malloc failure leaked earlier buffers (arena.py)
def test_device_memory_frees_earlier_buffers_when_a_later_malloc_fails() -> None:
    runtime = FailNthMalloc(fail_on=2)
    buffers = {"a": np.zeros(4), "b": np.zeros(4)}
    with pytest.raises(RuntimeError, match="allocation of b failed"):
        device_memory(cast(Any, runtime), buffers, ["a", "b"])
    assert len(runtime.frees) == 1


# Reproducer: a stale .mlir beside the unit was reused after a rebuild (pass_moves.py)
def test_mlir_after_always_regenerates_the_affine_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    unit = tmp_path / "kernel.cpp"
    unit.write_text("// v2\n")
    stale = sidecar_path(tmp_path, unit, ".mlir")
    stale.write_text("// stale v1\n")
    monkeypatch.setattr(pass_moves, "tools", lambda compiler: {"cgeist": "cgeist", "polygeist-opt": "popt"})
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
