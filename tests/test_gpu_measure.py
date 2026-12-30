# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A GPU measurement in Tactics runs as the bench grades it: synchronized, under the offload environment, built for
the bench's GFX target."""

from __future__ import annotations

import ctypes
import os
from collections.abc import Callable
from typing import Any, cast

import numpy as np
import pytest
from hpcagent_bench import flags as bench_flags
from hpcagent_bench import languages_offload

from tactics import server
from tactics.build import arena, flags, isolation
from tactics.build.isolation import Result
from tactics.build.toolchain import Backend

MARKER = {"HSA_XNACK": "marker-1"}


class CountingRuntime:
    """A device runtime that records the order of device calls."""

    __slots__ = ("api", "events")

    def __init__(self) -> None:
        self.api = "hip"
        self.events: list[str] = []

    def call(self, function: str, *args: object) -> int:
        self.events.append(function)
        return 0

    def check(self, status: int, what: str) -> None:
        assert status == 0, what


# Reproducer (never remove): on an MI300A a hipLaunchKernel in an agent's host unit returns before the kernel ends,
# so time_device_reps timed the launch alone and reported microseconds for a millisecond kernel.
def test_every_timed_device_call_is_followed_by_a_device_synchronize() -> None:
    runtime = CountingRuntime()
    memory = arena.DeviceMemory(cast(Any, runtime), {"x": ctypes.c_void_p()})
    host = {"x": np.zeros(2)}

    def fn(*args: object) -> None:
        runtime.events.append("launch")

    arena.time_device_reps(fn, [], memory, ["x"], [], host, 3)

    calls = [event for event in runtime.events if event in ("launch", "DeviceSynchronize")]
    assert calls and len(calls) % 2 == 0
    assert calls == ["launch", "DeviceSynchronize"] * (len(calls) // 2), "no launch is left unsynchronized"
    assert calls.count("launch") >= 5, "correctness call, warm call and the timed reps all synchronize"


# Reproducer (never remove): the MI300A faults a kernel under the wrong HSA_XNACK at HSA initialisation, so a
# spawned child without the bench's offload environment passed in Tactics and faulted in the bench's score.
def test_a_spawned_gpu_child_runs_under_the_bench_offload_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(languages_offload, "offload_runtime_env", lambda vendor="amd": MARKER)
    monkeypatch.setattr(os, "environ", {})

    class Seen(Result):
        value: str

    calls = OneCall(lambda _: Seen(value=os.environ["HSA_XNACK"]), Seen)
    isolation.spawned_calls_entry(calls, calls, set(os.sched_getaffinity(0)), set(), True)

    assert Seen.model_validate_json(calls.sent).value == "marker-1"


class OneCall:
    """Both pipes of a spawned child asked to run ``target`` once: its answer is ``sent``."""

    def __init__(self, target: Callable[[object], Result], result: type[Result]) -> None:
        self.requests = [(target, None, result)]
        self.sent = b""

    def recv(self) -> object:
        if not self.requests:
            raise EOFError
        return self.requests.pop()

    def send_bytes(self, data: bytes) -> None:
        self.sent = data


class Offloaded(Result):
    xnack: str | None
    sealed_first: bool


# Reproducer (never remove): apply_offload_env ran in every spawned child, CPU ones too, and after enter_seal, so the
# bench module's import happened inside the seal.
def test_a_spawned_child_reads_the_offload_env_before_the_seal_and_only_when_gpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    order: list[str] = []

    def fake_env(vendor: str = "amd") -> dict[str, str]:
        order.append("env")
        return MARKER

    monkeypatch.setattr(languages_offload, "offload_runtime_env", fake_env)
    monkeypatch.setattr(isolation, "enter_seal", lambda: order.append("seal"))
    monkeypatch.setattr(os, "environ", {})
    cores = set(os.sched_getaffinity(0))
    seen: dict[bool, Offloaded] = {}

    for gpu in (False, True):
        order.clear()
        calls = OneCall(
            lambda _: Offloaded(xnack=os.environ.get("HSA_XNACK"), sealed_first=order == ["seal"]), Offloaded
        )
        isolation.spawned_calls_entry(calls, calls, cores, set(), gpu)
        seen[gpu] = Offloaded.model_validate_json(calls.sent)
        assert order == (["env", "seal"] if gpu else ["seal"])
        os.environ.clear()

    assert seen[False].xnack is None
    assert seen[True].xnack == "marker-1"


# Reproducer (never remove): the session's pin() left HSA_XNACK unset for the children a GPU call starts, so an
# MI300A kernel ran in Tactics under another memory mode than the bench grades it in.
def test_pin_gives_a_gpu_session_the_bench_offload_env_and_a_cpu_session_none(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(languages_offload, "offload_runtime_env", lambda vendor="amd": MARKER)
    monkeypatch.setattr(os, "environ", {})
    cores = set(os.sched_getaffinity(0))

    server.pin(None, True, cores, {})
    assert os.environ["HSA_XNACK"] == "marker-1"
    server.pin(None, False, cores, {})
    assert "HSA_XNACK" not in os.environ


# Reproducer (never remove): --offload-arch=native needs a visible GPU at build time and ignores
# HPCAGENT_BENCH_GFX, so Tactics built gfx942 code the bench's gfx942 grading could not match (or no build at all).
def test_hip_flags_carry_the_bench_gfx_target_never_native(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(bench_flags, "detect_gfx", lambda: "gfx-marker")
    flags.hip_arch.cache_clear()

    built = flags.hip_base_flags()
    matrix = flags.device_flag_matrix(Backend.HIP)
    flags.hip_arch.cache_clear()

    assert "--offload-arch=gfx-marker" in built
    assert not any("native" in flag for flag in built)
    assert all("--offload-arch=gfx-marker" in cell.flags for cell in matrix)


# Reproducer (never remove): hip_base_flags ran the bench's detect_gfx (a rocminfo subprocess) on every HIP build.
def test_the_gfx_target_is_probed_once_per_process(monkeypatch: pytest.MonkeyPatch) -> None:
    probes: list[int] = []

    def probe() -> str:
        probes.append(1)
        return "gfx-marker"

    monkeypatch.setattr(bench_flags, "detect_gfx", probe)
    flags.hip_arch.cache_clear()

    flags.hip_base_flags()
    flags.hip_base_flags()
    flags.hip_arch.cache_clear()

    assert probes == [1]
