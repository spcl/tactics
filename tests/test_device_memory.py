# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The device memory of a GPU measurement (``tactics/build/arena.py``): buffers allocated and freed exactly once, and the
output files a spawned child hands its results back in."""

import ctypes
import tempfile
from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from tactics.build import arena
from tactics.build.arena import DeviceMemory, device_memory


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
