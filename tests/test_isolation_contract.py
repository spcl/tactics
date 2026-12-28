# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""``run_isolated`` turns a crash, a hang or a malformed result of fresh generated code into a result the sweep can
record, and the parent survives each one. The assertions read the returned model, since a dying child takes its
coverage with it.
"""

import contextlib
import ctypes
import multiprocessing
import os
import select
import signal
import subprocess
import sys
import textwrap
import threading
import time
import warnings
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Never, cast

import dace
import pytest

from tactics.answer_models import Device
from tactics.build import isolation
from tactics.build.flags import FpMode
from tactics.build.isolation import (
    ERROR_CHARS,
    HAS_AFFINITY,
    OPENMP_REGISTRATION,
    Failure,
    Result,
    one_spawned_child,
    restrict_cpus,
    run_isolated,
    run_spawned,
)
from tactics.build.sdfg import build_linked_program
from tactics.stages import kernel as kernel_stage
from tactics.stages.kernel import (
    KILLED_REASON,
    KernelNumbers,
    KernelSource,
    Probe,
    Workload,
    measure_kernel,
)

#: Seconds the parent waits for a spawned process's answer on the queue; the child builds a program first.
SPAWN_ANSWER_WAIT_S = 600.0

#: Seconds an isolated child gets to answer; a normal child answers at once, a runaway is killed.
ISOLATION_TIMEOUT_S = 60.0

#: Seconds the background thread of the warning test stays alive; it only needs to outlive one fork.
ISOLATION_WAIT_S = 5.0

#: Isolated runs of the registration-leak test; one leak per run would show as that many files.
ISOLATED_RUNS = 3

#: The CPU-mask tests read and set the mask, which only Linux has.
needs_affinity = pytest.mark.skipif(not HAS_AFFINITY, reason="the OS has no CPU-mask call (macOS)")


class Answer(Result):
    value: int
    name: str


class Done(Result):
    ok: bool


class Pid(Result):
    pid: int


class Mask(Result):
    cpus: list[int]


class Opaque(Result):
    array: object


def test_a_result_comes_back_from_the_child_unchanged() -> None:
    assert run_isolated(lambda: Answer(value=41 + 1, name="ok"), Answer, timeout=ISOLATION_TIMEOUT_S) == Answer(
        value=42, name="ok"
    )


def test_an_answer_of_another_shape_is_a_failure_not_a_coerced_result() -> None:
    # the child's answer is deliberately of another record type than the one asked for
    sut = run_isolated(cast(Callable[[], Pid], lambda: Answer(value=42, name="ok")), Pid, timeout=ISOLATION_TIMEOUT_S)

    assert sut == Failure(error="child produced malformed result (crashed mid-write)")


def test_an_exception_in_the_child_returns_an_error_instead_of_killing_the_sweep() -> None:
    """A kernel that raises during marshalling must not take the parent with it: the sweep records
    the reason and moves to the next cell."""

    def boom() -> Never:
        raise ValueError("bad argument shape")

    result = run_isolated(boom, Done, timeout=ISOLATION_TIMEOUT_S)
    assert isinstance(result, Failure) and result.error.startswith("ValueError: bad argument shape")


def test_the_error_text_is_truncated_so_one_bad_kernel_cannot_flood_the_report() -> None:
    """A C++ template error pasted into an exception can run to megabytes; the record is a table
    cell, not a log."""

    def verbose() -> Never:
        raise RuntimeError("x" * (ERROR_CHARS * 3))

    result = run_isolated(verbose, Done, timeout=ISOLATION_TIMEOUT_S)
    assert isinstance(result, Failure) and len(result.error) <= ERROR_CHARS + len("RuntimeError: ")


def test_a_segfault_is_reported_as_a_signal_and_the_parent_survives() -> None:
    """the case the fork exists for: freshly-compiled code faults. The signal number is kept because
    it distinguishes a genuine memory fault from a kernel the runtime aborted."""

    def crash() -> Done:
        os.kill(os.getpid(), signal.SIGSEGV)
        return Done(ok=False)

    result = run_isolated(crash, Done, timeout=ISOLATION_TIMEOUT_S)
    assert result == Failure(error=f"crashed (signal {int(signal.SIGSEGV)})", signal=signal.SIGSEGV)
    assert run_isolated(lambda: Done(ok=True), Done, timeout=ISOLATION_TIMEOUT_S) == Done(ok=True)  # the sweep moves on


#: The aggregate budget whose last ``REMAINING_LIMIT_S`` an explicitly timed child must not outlive.
AGGREGATE_LIMIT_S = 10.0

#: The short aggregate budget left when that child starts.
REMAINING_LIMIT_S = 0.25


# Reproducer: an explicit child timeout bypassed the caller's remaining aggregate deadline (#123 P1 audit)
def test_an_explicit_timeout_cannot_extend_the_aggregate_run_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    def runaway() -> Done:
        time.sleep(ISOLATION_WAIT_S)
        return Done(ok=True)

    clock = [time.monotonic()]
    monotonic = SimpleNamespace(monotonic=lambda: clock[0], perf_counter=time.perf_counter)
    monkeypatch.setattr(isolation, "time", monotonic)
    started = time.perf_counter()
    with isolation.run_limit(AGGREGATE_LIMIT_S):
        clock[0] += AGGREGATE_LIMIT_S - REMAINING_LIMIT_S
        result = run_isolated(runaway, Done, timeout=isolation.RUN_TIMEOUT_S)
    elapsed = time.perf_counter() - started

    assert isinstance(result, Failure)
    assert isolation.timeout_reached(result.timeout_s, REMAINING_LIMIT_S), (
        "the stopped child must not read as a failure"
    )
    assert elapsed < ISOLATION_WAIT_S / 2, "the explicit timeout extended the aggregate call"


def killed_by_sigkill(payload: object = None) -> Done:
    """A measuring child the kernel's OOM killer takes: it dies by SIGKILL, before it sends anything."""
    os.kill(os.getpid(), signal.SIGKILL)
    return Done(ok=False)


#: How a child killed by SIGKILL fails: a forked one and a spawned one.
KILLED = (
    Failure(error="crashed (signal 9)", signal=signal.SIGKILL),
    Failure(error="crashed (exit code -9)", signal=signal.SIGKILL),
)


def test_a_child_killed_by_sigkill_fails_as_the_kernel_stage_reads_a_kill() -> None:
    """Issue #126: the kernel stage tells a killed check (unchecked: out of memory) from a broken kernel by its
    signal, so a forked and a spawned child must keep failing exactly so."""
    forked = run_isolated(killed_by_sigkill, Done, timeout=ISOLATION_TIMEOUT_S)
    spawned = run_spawned(killed_by_sigkill, None, Done, timeout=ISOLATION_TIMEOUT_S)
    assert (forked, spawned) == KILLED


class KilledForm:
    """A kernel form whose measurement fails with ``failure``, as a killed or crashed child does."""

    __slots__ = ("calls", "failure", "succeed_first")

    def __init__(self, failure: Failure, succeed_first: bool = False) -> None:
        self.failure = failure
        self.succeed_first = succeed_first
        self.calls = 0

    def measure(self, *args: object) -> KernelNumbers | Failure:
        self.calls += 1
        if self.succeed_first and self.calls == 1:
            return KernelNumbers(md_rel=0.0, within=True, time_us=1.0)
        return self.failure


# Reproducer: poisson_cg_3d extcall_for0's OOM-killed check was reported as a kernel bug (spcl/tactics#126)
@pytest.mark.parametrize("failure", KILLED)
def test_a_killed_kernel_check_is_unchecked_and_a_crash_is_still_a_failure(
    monkeypatch: pytest.MonkeyPatch, failure: Failure
) -> None:
    """Issue #126: poisson_cg_3d's extcall_for0, about 63 GB in its check child at XL, was killed on its slot's NUMA
    node, and the agent was told to fix the kernel. A kill now says the whole program checks it; a segfault still
    asks for a fix."""
    workload = Workload({}, {})
    probe = Probe(workload, workload, {})
    src = cast(KernelSource, SimpleNamespace(device=Device.CPU))
    monkeypatch.setattr(kernel_stage, "kernel_form", lambda device: KilledForm(failure))
    killed = measure_kernel(Path("k.a"), src, probe, 1, FpMode.STRICT_IEEE)
    assert killed.unchecked == KILLED_REASON and not killed.error
    segfault = Failure(error=f"crashed (signal {int(signal.SIGSEGV)})", signal=signal.SIGSEGV)
    monkeypatch.setattr(kernel_stage, "kernel_form", lambda device: KilledForm(segfault))
    crashed = measure_kernel(Path("k.a"), src, probe, 1, FpMode.STRICT_IEEE)
    assert crashed.error and not crashed.unchecked


# Reproducer: a SIGKILL in the second, timed measurement was reported as a kernel bug (spcl/tactics#126)
def test_a_kill_in_the_timed_measurement_is_also_unchecked(monkeypatch: pytest.MonkeyPatch) -> None:
    probe = Probe(Workload({}, {}), Workload({}, {}), {})
    src = cast(KernelSource, SimpleNamespace(device=Device.CPU))
    form = KilledForm(KILLED[0], succeed_first=True)
    monkeypatch.setattr(kernel_stage, "kernel_form", lambda device: form)

    killed = measure_kernel(Path("k.a"), src, probe, 1, FpMode.STRICT_IEEE)

    assert form.calls == 2 and killed.unchecked == KILLED_REASON and not killed.error


def test_a_child_that_exits_without_writing_is_an_error_not_an_empty_success() -> None:
    """An empty pipe must not decode as "no differences found" -- an absent result is a failure."""

    def vanish() -> None:
        os._exit(0)

    assert run_isolated(cast(Callable[[], Done], vanish), Done, timeout=ISOLATION_TIMEOUT_S) == Failure(
        error="child produced no result"
    )


def test_a_runaway_child_is_killed_and_reported_rather_than_hanging_the_sweep(monkeypatch: pytest.MonkeyPatch) -> None:
    """The timeout guards an infinite loop in generated code. It must also reap: a sweep that leaks a
    zombie per runaway kernel exhausts the process table long before it finishes."""
    forked: list[int] = []
    fork = os.fork

    def recorded_fork() -> int:
        pid = fork()
        if pid:
            forked.append(pid)
        return pid

    def runaway() -> Done:
        time.sleep(120)
        return Done(ok=False)

    monkeypatch.setattr(os, "fork", recorded_fork)
    start = time.perf_counter()
    result = run_isolated(runaway, Done, timeout=1.0)
    elapsed = time.perf_counter() - start
    assert isinstance(result, Failure) and "timeout after" in result.error
    assert elapsed < 30, "the deadline did not fire; it waited for the child instead"
    # the runaway itself is reaped; a child another test left behind is not this contract's
    (child,) = forked
    with pytest.raises(ChildProcessError):
        os.waitpid(child, os.WNOHANG)


def test_a_child_returning_something_unserialisable_reports_the_reason() -> None:
    """``work_fn`` promises a JSON-able model. Breaking that promise is the author's bug, and it comes
    back named rather than as a silent empty result."""
    result = run_isolated(lambda: Opaque(array=object()), Opaque, timeout=ISOLATION_TIMEOUT_S)
    assert isinstance(result, Failure) and result.error.startswith("PydanticSerializationError:")


def test_isolation_warns_nothing_when_openmp_is_loaded() -> None:
    """A loaded, initialized libomp is paused once and the fork is deliberate, so neither warns."""
    libomp = ctypes.CDLL("libomp.so.5")  # RTLD_LOCAL: later tests must not bind GOMP_* to it
    libomp.omp_get_max_threads()  # initialize the runtime
    worker = threading.Thread(target=threading.Event().wait, args=(ISOLATION_WAIT_S,), daemon=True)
    worker.start()  # a live thread is what makes Python warn about fork
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert run_isolated(lambda: Done(ok=True), Done) == Done(ok=True)


def test_a_child_using_libomp_leaves_no_registration_behind() -> None:
    """libomp registers every process in shared memory and unregisters only at a normal exit; the isolated child
    leaves through ``os._exit``, so the parent removes what it left."""

    def work() -> Pid:
        ctypes.CDLL("libomp.so.5").omp_get_max_threads()  # initializes libomp, which registers this process
        return Pid(pid=os.getpid())

    results = [run_isolated(work, Pid) for _ in range(ISOLATED_RUNS)]
    pids = [r.pid for r in results if isinstance(r, Pid)]
    assert len(pids) == ISOLATED_RUNS, f"a child failed: {results}"
    left = [pid for pid in pids if Path(OPENMP_REGISTRATION.format(pid=pid, uid=os.getuid())).exists()]
    assert not left, f"children {left} left their libomp registration in shared memory"


#: Sonames LLVM libomp installs under; the name differs by install.
LIBOMP_SONAMES = ("libomp.so.5", "libomp.so", "libiomp5.so")


def start_libomp() -> None:
    for soname in LIBOMP_SONAMES:  # the name differs by install, and one that loads is enough
        with contextlib.suppress(OSError):
            ctypes.CDLL(soname).omp_get_max_threads()
            return


def isolated_mask() -> list[int]:
    child = run_isolated(lambda: Mask(cpus=sorted(os.sched_getaffinity(0))), Mask)
    assert isinstance(child, Mask), child
    return child.cpus


def child_mask_under_a_live_libomp() -> tuple[int, list[int]]:
    """The CPU a caller with an initialized libomp narrowed itself to, and the mask of its isolated child."""
    start_libomp()
    cpu = min(os.sched_getaffinity(0))
    restrict_cpus({cpu})
    return cpu, isolated_mask()


def child_mask_after_openmp_bound_the_caller() -> tuple[list[int], list[int], list[int]]:
    """The caller's mask, its mask once narrowed to one CPU the way libomp binds its initial thread to the first place
    (``OMP_PROC_BIND``), and the mask of its isolated child."""
    full = sorted(os.sched_getaffinity(0))
    os.environ.update(OMP_PROC_BIND="close", OMP_PLACES="cores")
    start_libomp()
    os.sched_setaffinity(0, {full[0]})  # what libomp's binding does to the thread that starts it
    return full, sorted(os.sched_getaffinity(0)), isolated_mask()


@needs_affinity
def test_a_child_keeps_its_callers_mask_when_libomp_is_initialized() -> None:
    """libomp's fork handler puts a child on the mask it first saw, so a slot's pin would not reach it. In a spawned
    process: this one must not initialize libomp, nor narrow its mask."""
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        cpu, cpus = pool.apply(child_mask_under_a_live_libomp)

    assert cpus == [cpu]


# Reproducer: timing child inherited libomp's one-core mask (#75)
@needs_affinity
def test_a_child_runs_on_the_session_cores_when_openmp_bound_the_caller_to_one() -> None:
    """libomp binds the thread that starts it to the first place, often one CPU; a child given that mask would run
    its whole team on one core and time the program tens of times slower (spcl/tactics#75). In a spawned process, as
    above."""
    with multiprocessing.get_context("spawn").Pool(1) as pool:
        full, bound, child = pool.apply(child_mask_after_openmp_bound_the_caller)

    assert len(full) >= 2, "one CPU: nothing for OpenMP to narrow"
    assert bound == full[:1]
    assert child == full


def spawned_mask(payload: None) -> Mask:
    """What a spawned child reports: its CPU mask."""
    return Mask(cpus=sorted(os.sched_getaffinity(0)))


def spawned_child_mask_after_openmp_bound_the_caller(answers: Any) -> None:
    """As :func:`child_mask_after_openmp_bound_the_caller`, for a spawned child (a GPU session's program)."""
    full = sorted(os.sched_getaffinity(0))
    os.sched_setaffinity(0, {full[0]})  # what libomp's binding does to the thread that starts it
    answers.put((full, run_spawned(spawned_mask, None, Mask)))


def in_fresh_process(target: Callable[..., None], *arguments: object) -> Any:  # noqa: ANN401 -- what target put
    """``target(queue, *arguments)``'s one answer, from a spawned process that is no pool worker (a pool's
    daemonic workers cannot spawn) and has loaded nothing of this one's."""
    context = multiprocessing.get_context("spawn")
    answers = context.Queue()
    process = context.Process(target=target, args=(answers, *arguments))
    process.start()
    answer = answers.get(timeout=SPAWN_ANSWER_WAIT_S)
    process.join()
    return answer


# Reproducer: spawned GPU session ran its CPU parts on one core (#99)
@needs_affinity
def test_a_spawned_child_runs_on_the_session_cores_when_openmp_bound_the_caller_to_one() -> None:
    """A spawned interpreter starts from its parent's mask; once libomp bound the parent to one core, a GPU
    session's program would run its CPU parts there (spcl/tactics#99)."""
    full, child = in_fresh_process(spawned_child_mask_after_openmp_bound_the_caller)

    assert len(full) >= 2, "one CPU: nothing for OpenMP to narrow"
    assert child == Mask(cpus=full)


N = dace.symbol("N")


@dace.program
def doubled(a: dace.float64[N], b: dace.float64[N]) -> None:
    for i in dace.map[0:N]:
        b[i] = 2.0 * a[i]


def mapped_libraries() -> set[str]:
    """The paths of the shared libraries mapped into this process."""
    return {line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines() if ".so" in line}


def build_and_report_mappings(answers: Any, folder: str) -> None:
    """Build a program with an OpenMP map; report its library, and what the build newly mapped into this process."""
    before = mapped_libraries()
    library = build_linked_program(doubled.to_sdfg(simplify=True), Path(folder))
    answers.put((library.is_file(), sorted(mapped_libraries() - before), str(library)))


# Reproducer: loading the timed program bound the caller to one core (#99)
@needs_affinity
def test_building_a_program_to_time_maps_neither_it_nor_an_openmp_runtime_into_the_caller(tmp_path: Path) -> None:
    """Loading the program maps libomp here, which with OMP_PROC_BIND or OMP_PLACES binds this process to one core
    and every child it forks with it (spcl/tactics#99); only the timing child may load it."""
    built, newly_mapped, library = in_fresh_process(build_and_report_mappings, str(tmp_path))

    assert built
    assert library not in newly_mapped
    assert not [path for path in newly_mapped if "omp" in Path(path).name], newly_mapped


def test_without_a_cpu_mask_call_a_child_runs_on_every_cpu_and_restricting_is_a_no_op(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """On an OS with no CPU-mask call (macOS) the import must not fail: a child gets every CPU, and narrowing only
    records the set."""
    monkeypatch.setattr(isolation, "HAS_AFFINITY", False)
    monkeypatch.setattr(isolation, "CHILD_PLACEMENT", isolation.ChildPlacement(isolation.process_cpus(), set()))

    assert isolation.CHILD_PLACEMENT.cpus == set(range(os.cpu_count() or 1))
    restrict_cpus({0})
    assert isolation.CHILD_PLACEMENT.cpus == {0}
    child = run_isolated(lambda: Answer(value=1, name="ok"), Answer)
    assert child == Answer(value=1, name="ok")


CHILD_SETUP_FAILS = """
import tactics.build.isolation as isolation
from tactics.build.isolation import Failure, Result, run_isolated

def refuse(cpus):
    raise OSError("pin refused")

isolation.pin_cpus = refuse
result = run_isolated(lambda: Result(), Result)
print("RESULT", isinstance(result, Failure) and result.error)
"""


def test_a_failing_child_setup_is_reported_not_returned_into_the_caller() -> None:
    proc = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(CHILD_SETUP_FAILS)], capture_output=True, text=True, timeout=120
    )
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.splitlines() == ["RESULT OSError: pin refused"], "only the parent prints, with the child's error"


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


def exits_at_once(requests: Any, answers: Any, cpus: set[int], nodes: set[int], gpu: bool) -> None:
    """A spawned child that dies before it takes a call."""
    os._exit(3)


def test_a_child_that_dies_before_it_takes_the_call_is_a_crash(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(isolation, "spawned_calls_entry", exits_at_once)
    outcome = run_spawned(make_spawn_answer, b"0" * (1 << 24), result=SpawnAnswer, timeout=300.0)
    assert outcome == Failure(error="crashed (exit code 3)")


class FixSpawnedOk(Result):
    """The spawned child's expected answer."""

    value: int


class FixSpawnedWrong(Result):
    """A well-formed spawned answer of the wrong type."""

    name: str = ""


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
