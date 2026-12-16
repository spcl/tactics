# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Run generated code in a child process, so a crash or a runaway loop becomes a :class:`Failure` instead of
taking down the caller. A child's answer is a :class:`Result` model, validated when it crosses back."""

from __future__ import annotations

import contextlib
import contextvars
import ctypes
import faulthandler
import multiprocessing
import os
import re
import select
import signal
import time
import warnings
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ordered_set import OrderedSet
from pydantic import BaseModel, ConfigDict, ValidationError

from tactics.settings import TacticsSettings

#: OpenMP runtimes whose thread pool must be torn down before a fork.
OMP_RUNTIME_SONAMES = ("libgomp.so.1", "libomp.so.5", "libomp.so", "libiomp5.so", "libomp.dylib")

#: A symbol only LLVM libomp exports. It identifies the runtime by what it is, not by its soname: ROCm and LLVM
#: installs alias libomp as ``libgomp.so.1``.
LIBOMP_SYMBOL = "__kmpc_fork_call"

#: ``omp_soft_pause`` of ``omp_pause_resource_t`` (OpenMP 5.0); unlike a hard pause it keeps threadprivate data.
OMP_PAUSE_SOFT = 1

#: Longest exception message a child reports back, after its type name.
ERROR_CHARS = 4000

#: Wall-clock seconds an isolated child may run before it counts as hung.
RUN_TIMEOUT_S = 900.0

#: The seconds a child gets when its caller names none: :data:`RUN_TIMEOUT_S`, or less inside :func:`run_limit`.
RUN_LIMIT: contextvars.ContextVar[float] = contextvars.ContextVar("run_limit", default=RUN_TIMEOUT_S)

#: The monotonic deadline of the innermost active :func:`run_limit`; a child started later gets only the time left.
RUN_DEADLINE: contextvars.ContextVar[float | None] = contextvars.ContextVar("run_deadline", default=None)

#: The rounded seconds an isolation timeout names (see :func:`timeout_failure`).
TIMEOUT_ERROR = re.compile(r"timeout after ([0-9]+)s \(runaway kernel\)")

#: The shared-memory file LLVM libomp registers per process and removes only at a normal exit; a child that
#: leaves through ``os._exit``, a signal or a kill leaves it behind.
OPENMP_REGISTRATION = "/dev/shm/__KMP_REGISTERED_LIB_{pid}_{uid}"

#: Bytes read from a child's result pipe at a time.
PIPE_CHUNK = 65536

#: Largest child answer accepted: a runaway child's pipe buffer is truncated reads, not a result.
MAX_RESULT_BYTES = 64 << 20

#: Set in a session that holds agent code, to the folder its builds and runs keep; the bench's seal hides the rest of
#: what the judge can read. Unset, nothing is sealed: everything else that runs is code Tactics generated.
SEAL_KEEP_ENV = "TACTICS_SEAL_KEEP"


@dataclass(slots=True)
class ChildCpus:
    """The CPUs an isolated child runs on. Not the caller's current mask: with ``OMP_PROC_BIND`` set, libomp binds
    the thread that starts it to the first place, often one CPU, and a child given that mask runs its whole team
    there."""

    cpus: set[int]


#: Whether the OS lets a process set its CPU mask (Linux does; macOS has no such call).
HAS_AFFINITY = "sched_getaffinity" in vars(os) and "sched_setaffinity" in vars(os)


def process_cpus() -> set[int]:
    """This process's CPU mask; every CPU where the OS has no mask."""
    if HAS_AFFINITY:
        return os.sched_getaffinity(0)
    return set(range(os.cpu_count() or 1))


def pin_cpus(cpus: set[int]) -> None:
    """Set this process's CPU mask to ``cpus``; nothing where the OS has no mask."""
    if HAS_AFFINITY:
        os.sched_setaffinity(0, cpus)


#: The process's mask at import, before any OpenMP runtime ran; only :func:`restrict_cpus` narrows it.
CHILD_CPUS = ChildCpus(process_cpus())


def restrict_cpus(cpus: set[int]) -> None:
    """Narrow this process to ``cpus``, and every child :func:`run_isolated` forks from here on."""
    pin_cpus(cpus)
    CHILD_CPUS.cpus = set(cpus)


@dataclass
class ChildMemory:
    """The NUMA nodes an isolated child binds its memory to; empty for no binding. Only the child is bound: the
    session that starts it holds its data across calls, and a process bound to one node is killed by the kernel once
    that node is full, however much the rest of the machine holds (aa3 smoke job 5563823: fv3_dycore's session, about
    84 GB, on a node of 122 GB)."""

    nodes: set[int]


CHILD_MEMORY = ChildMemory(set())


def bind_children_memory(nodes: set[int]) -> None:
    """Bind the memory of every child :func:`run_isolated` or :func:`run_spawned` starts from here on to ``nodes``;
    an empty set for none."""
    CHILD_MEMORY.nodes = set(nodes)


def bind_memory(nodes: set[int]) -> None:
    """Place every page this child faults in from now on on ``nodes`` only, as the bench binds a graded child; nothing
    for an empty set. Pages it inherited stay where they are."""
    if not nodes:
        return
    from hpcagent_bench.harness import native_call

    native_call.bind_memory(nodes)


def offload_env() -> dict[str, str]:
    """The offload runtime environment (``HSA_XNACK`` and the like) the bench sets in a graded GPU child, read with
    the bench's own call (no vendor, as its graders call it) so a timed child runs as the graded one; a GPU child
    therefore needs the ``bench`` extra. A spawned child reads it before :func:`enter_seal`, which would seal the
    bench module's import away."""
    from hpcagent_bench import languages_offload

    return dict(languages_offload.offload_runtime_env())


def apply_offload_env() -> None:
    """Set :func:`offload_env`; it is read when a device runtime loads, so it must precede the first load."""
    os.environ.update(offload_env())


def sealed_argv(argv: list[str]) -> list[str]:
    """``argv`` as a session holding agent code runs it: an agent's compile could ``#include`` the judge's secrets."""
    keep = TacticsSettings().seal_keep
    if keep is None:
        return argv
    from hpcagent_bench import seal

    return list(seal.wrap(seal.grading_plan([keep]), argv))


def enter_seal() -> None:
    """Seal this child of a session holding agent code, as the bench seals a graded child."""
    keep = TacticsSettings().seal_keep
    if keep is None:
        return
    from hpcagent_bench import seal

    plan = seal.grading_plan([keep])
    if plan is not None:
        seal.enter(plan)
    seal.scrub_environment()


def pause_openmp_pools() -> None:
    """Pause every loaded OpenMP runtime before a fork; a live libgomp pool deadlocks the child."""
    paused: OrderedSet[int | None] = OrderedSet([])  # one runtime loads under several sonames; a second pause fails
    for soname in OMP_RUNTIME_SONAMES:
        try:
            lib = ctypes.CDLL(soname, mode=os.RTLD_NOLOAD)  # only pause a runtime already mapped
        except OSError:
            continue
        try:
            pause = lib.omp_pause_resource_all
        except AttributeError as err:
            raise RuntimeError(
                f"{soname}: no omp_pause_resource_all (pre-OpenMP-5.0), so its pool would stay up across the fork "
                "and can deadlock the child: use an OpenMP 5.0 runtime"
            ) from err
        address = ctypes.cast(pause, ctypes.c_void_p).value
        if address in paused:
            continue
        paused.add(address)
        pause.argtypes = [ctypes.c_int]
        pause.restype = ctypes.c_int
        # LLVM libomp refuses only when it has no pool (never initialized) or already paused: nothing to pause
        if pause(OMP_PAUSE_SOFT) != 0 and not is_libomp(lib):
            raise RuntimeError(
                f"{soname}: omp_pause_resource_all(soft) failed, so its pool would stay up across the fork"
            )


def is_libomp(lib: ctypes.CDLL) -> bool:
    """Whether ``lib`` is LLVM libomp, under whichever soname it was loaded."""
    try:
        lib[LIBOMP_SYMBOL]
    except AttributeError:
        return False
    return True


def drop_openmp_registration(pid: int) -> None:
    """Remove the libomp registration a finished child ``pid`` may have left in shared memory."""
    Path(OPENMP_REGISTRATION.format(pid=pid, uid=os.getuid())).unlink(missing_ok=True)


class Result(BaseModel):
    """What a child sends back; a subclass names its fields. An infinite or NaN float travels as ``Infinity`` or
    ``NaN``: pydantic's default ``null`` fails the float field it came from, so the result read as malformed."""

    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True, ser_json_inf_nan="constants")


class Failure(Result):
    """A child that raised, crashed, hung or sent nothing usable."""

    error: str


def error_result(e: BaseException) -> Failure:
    """A child's exception as a result, its message cut to :data:`ERROR_CHARS`."""
    return Failure(error=f"{type(e).__name__}: {str(e)[:ERROR_CHARS]}")


def parse_result[T: Result](buf: bytes, result: type[T]) -> T | Failure:
    """The child's JSON as a :class:`Failure` or as ``result``; anything else is a malformed result."""
    if not buf:
        return Failure(error="child produced no result")
    for model in (Failure, result):
        try:
            return model.model_validate_json(buf)
        except ValidationError:
            continue
    return Failure(error="child produced malformed result (crashed mid-write)")


@contextlib.contextmanager
def run_limit(seconds: float) -> Iterator[None]:
    """Every child started inside runs at most ``seconds``, never longer than an enclosing limit allows: a caller that
    knows how long a run should take (``Session.tune_move``) stops a runaway one early. The children together get
    ``seconds`` too: one started later gets only what remains of the one deadline."""
    deadline = time.monotonic() + seconds
    enclosing = RUN_DEADLINE.get()
    limit_token = RUN_LIMIT.set(min(seconds, RUN_LIMIT.get()))
    deadline_token = RUN_DEADLINE.set(deadline if enclosing is None else min(deadline, enclosing))
    try:
        yield
    finally:
        RUN_DEADLINE.reset(deadline_token)
        RUN_LIMIT.reset(limit_token)


def child_timeout(timeout: float | None) -> float:
    """A child's timeout: ``timeout`` or the :func:`run_limit` in force, never past the limit's deadline."""
    seconds = RUN_LIMIT.get() if timeout is None else min(timeout, RUN_LIMIT.get())
    deadline = RUN_DEADLINE.get()
    return seconds if deadline is None else min(seconds, max(0.0, deadline - time.monotonic()))


def timeout_failure(timeout: float) -> Failure:
    """A child that runs past ``timeout`` becomes this; the spawn and fork awaits share the wording."""
    return Failure(error=f"timeout after {timeout:.0f}s (runaway kernel)")


def timeout_reached(error: str, limit: float) -> bool:
    """Whether ``error`` is a timeout no longer than ``limit``; both round to whole seconds."""
    match = TIMEOUT_ERROR.match(error)
    if match is None:
        return False
    seconds = float(match[1])
    return seconds <= limit or seconds == round(limit)


def run_spawned[T: Result](
    target: Callable[[Any], T], payload: Any, result: type[T], timeout: float | None = None, gpu: bool = False
) -> T | Failure:
    """:func:`run_isolated` in a freshly spawned interpreter: a CUDA context does not survive a fork. ``target``
    and ``payload`` must pickle. ``timeout`` defaults to the :func:`run_limit` in force. The child answers in JSON,
    parsed as ``result`` as :func:`run_isolated` parses it: a child running agent code must not send a pickle. A
    ``gpu`` child gets the offload environment (:func:`offload_env`); a CPU child gets none."""
    timeout = child_timeout(timeout)
    shared = SPAWNED_CHILD.get()
    if shared is not None:
        return shared.call(target, payload, timeout, result, gpu)
    context = multiprocessing.get_context("spawn")
    receiver, sender = context.Pipe(duplex=False)
    # a spawned interpreter starts from this process's mask, which an initialized libomp may have narrowed
    child = context.Process(
        target=spawned_entry,
        args=(target, payload, result, sender, set(CHILD_CPUS.cpus), set(CHILD_MEMORY.nodes), gpu),
    )
    child.start()
    assert child.pid is not None, "a started process has a pid"
    sender.close()
    try:
        outcome = next_answer(receiver, child, timeout, result)
        child.join(STOP_GRACE_S)  # it answered: a child hanging in its exit (a device runtime's teardown) is killed
        if child.is_alive():
            child.kill()
            child.join()
        return outcome
    except BaseException:  # the caller was stopped: its child must not stay on the device
        child.kill()
        child.join()
        raise
    finally:
        receiver.close()
        drop_openmp_registration(child.pid)


class SpawnedChild:
    """One spawned interpreter that makes the calls of :func:`run_spawned` in turn, started at the first call: a
    spawn imports DaCe and makes a device context, seconds a call. A call that fails ends the child, as a device
    context may not survive it; the next call starts a new one."""

    def __init__(self) -> None:
        self.child: Any = None
        self.requests: Any = None
        self.answers: Any = None
        self.gpu = False

    def call[T: Result](
        self, target: Callable[[Any], T], payload: Any, timeout: float, result: type[T], gpu: bool
    ) -> T | Failure:
        """``target(payload)`` in the child, or a :class:`Failure` on an exception, crash, timeout or bad result. A
        child starts for the ``gpu`` of its first call; a running child refuses a call of the other ``gpu``, as its
        offload environment is set once, before the device runtime loads."""
        if self.child is None:
            self.start(gpu)
        elif gpu != self.gpu:
            raise ValueError(f"this spawned child runs with gpu={self.gpu}; a call with gpu={gpu} needs its own child")
        try:
            self.requests.send((target, payload, result))
            answer = next_answer(self.answers, self.child, timeout, result)
        except BaseException:  # the caller was stopped: its child must not stay on the device
            self.stop()
            raise
        if isinstance(answer, Failure):
            self.stop()
        return answer

    def start(self, gpu: bool) -> None:
        self.gpu = gpu
        context = multiprocessing.get_context("spawn")
        request_end, self.requests = context.Pipe(duplex=False)
        self.answers, answer_end = context.Pipe(duplex=False)
        # a spawned interpreter starts from this process's mask, which an initialized libomp may have narrowed
        self.child = context.Process(
            target=spawned_calls_entry,
            args=(request_end, answer_end, set(CHILD_CPUS.cpus), set(CHILD_MEMORY.nodes), gpu),
        )
        self.child.start()
        assert self.child.pid is not None, "a started process has a pid"
        request_end.close()
        answer_end.close()

    def stop(self) -> None:
        """End the child: it leaves when its request pipe closes, and is killed if it does not."""
        if self.child is None:
            return
        self.requests.close()
        self.child.join(STOP_GRACE_S)
        if self.child.is_alive():
            self.child.kill()
            self.child.join()
        self.answers.close()
        drop_openmp_registration(self.child.pid)
        self.child = self.requests = self.answers = None


#: How long a :class:`SpawnedChild` may take to leave once its request pipe closes before it is killed.
STOP_GRACE_S = 10.0

#: The :class:`SpawnedChild` that :func:`run_spawned` calls through inside :func:`one_spawned_child`.
SPAWNED_CHILD: contextvars.ContextVar[SpawnedChild | None] = contextvars.ContextVar("spawned_child", default=None)


@contextlib.contextmanager
def one_spawned_child() -> Iterator[None]:
    """Inside, :func:`run_spawned` makes its calls in one :class:`SpawnedChild`. A library a call loads stays loaded
    in the child, so a library rebuilt at the same path inside must not be called again."""
    child = SpawnedChild()
    token = SPAWNED_CHILD.set(child)
    try:
        yield
    finally:
        SPAWNED_CHILD.reset(token)
        child.stop()


def next_answer[T: Result](receiver: Any, child: Any, timeout: float, result: type[T]) -> T | Failure:
    """A spawned child's next answer, its JSON parsed as ``result``; on a timeout the child is killed. A child that
    dies before answering fails as a crash."""
    if not receiver.poll(timeout):
        child.kill()
        child.join()
        return timeout_failure(timeout)
    try:
        buf = receiver.recv_bytes()
    except EOFError:  # the child exited, or was killed by a signal, without sending
        child.join()
        return Failure(error=f"crashed (exit code {child.exitcode})")
    return parse_result(buf, result)


def typed_answer(answer: object, result: type[Result]) -> Result:
    """``answer`` when it is a ``result`` or a :class:`Failure`, else the failure that names both types."""
    if isinstance(answer, (result, Failure)):
        return answer
    return Failure(error=f"child produced {type(answer).__name__}, not {result.__name__}")


def spawned_calls_entry(requests: Any, answers: Any, cpus: set[int], nodes: set[int], gpu: bool) -> None:
    """A :class:`SpawnedChild`'s body: :func:`spawned_entry` for each request in turn, until the request pipe closes
    or a call fails."""
    faulthandler.disable()  # a child's segfault must not dump the parent's stack
    try:
        pin_cpus(cpus)
        bind_memory(nodes)
        env = offload_env() if gpu else {}
        enter_seal()
        os.environ.update(env)
    except BaseException as e:
        requests.recv()
        answers.send_bytes(error_result(e).model_dump_json().encode())
        return
    while True:
        try:
            target, payload, result = requests.recv()
        except EOFError:
            return
        try:
            answer = typed_answer(target(payload), result)
            text = answer.model_dump_json()
        except BaseException as e:
            answer = error_result(e)
            text = answer.model_dump_json()
        answers.send_bytes(text.encode())
        if isinstance(answer, Failure):
            return


def spawned_entry(
    target: Callable[[Any], Result],
    payload: Any,
    result: type[Result],
    sender: Any,
    cpus: set[int],
    nodes: set[int],
    gpu: bool,
) -> None:
    """The spawned child's body, on the CPUs Tactics chose (``cpus``) and with its memory on ``nodes``, under the
    offload environment if ``gpu``; a Python exception comes back as an error."""
    faulthandler.disable()  # a child's segfault must not dump the parent's stack
    try:
        pin_cpus(cpus)
        bind_memory(nodes)
        env = offload_env() if gpu else {}
        enter_seal()
        os.environ.update(env)
        text = typed_answer(target(payload), result).model_dump_json()
    except BaseException as e:
        text = error_result(e).model_dump_json()
    sender.send_bytes(text.encode())
    sender.close()


def write_all(fd: int, data: bytes) -> None:
    """Write all of ``data`` to ``fd``; a single :func:`os.write` may write only part of it."""
    view = memoryview(data)
    while view:
        written = os.write(fd, view)
        if written == 0:
            raise OSError("os.write wrote nothing; the pipe cannot drain")
        view = view[written:]


def run_isolated[T: Result](work_fn: Callable[[], T], result: type[T], timeout: float | None = None) -> T | Failure:
    """``work_fn()`` from a forked child, or a :class:`Failure` on an exception, crash, timeout or bad result.
    ``timeout`` defaults to the :func:`run_limit` in force."""
    timeout = child_timeout(timeout)
    pause_openmp_pools()
    cpus, nodes = CHILD_CPUS.cpus, CHILD_MEMORY.nodes
    r, w = os.pipe()
    with warnings.catch_warnings():
        # the fork is the point: the child runs only work_fn, and the OpenMP pools were paused above
        warnings.filterwarnings(
            "ignore", message=".*use of fork\\(\\) may lead to deadlocks", category=DeprecationWarning
        )
        try:
            pid = os.fork()
        except OSError:  # no process to give the pipe to (EAGAIN, ENOMEM): its ends must not outlive the call
            os.close(r)
            os.close(w)
            raise
    if pid == 0:
        try:  # the child never returns into the caller's code, whatever raises
            try:
                os.close(r)
                faulthandler.disable()  # a child's segfault must not dump the parent's stack
                # an initialized libomp's fork handler widens the child to its own first mask, and its binding of the
                # caller narrows the caller's: the child takes the mask Tactics chose (CHILD_CPUS), whatever OpenMP did
                pin_cpus(cpus)
                bind_memory(nodes)
                enter_seal()
                payload = work_fn().model_dump_json()
            except BaseException as e:
                payload = error_result(e).model_dump_json()
            write_all(w, payload.encode())
        finally:
            os._exit(0)
    os.close(w)
    try:
        outcome = forked_result(pid, r, timeout)
        return outcome if isinstance(outcome, Failure) else parse_result(outcome, result)
    except BaseException:  # the caller was stopped: its child must not stay on the cores
        with contextlib.suppress(ProcessLookupError, ChildProcessError):
            # re-check first: the child may already be reaped (by forked_result), and a blind SIGKILL could hit
            # a recycled pid
            exited, status = os.waitpid(pid, os.WNOHANG)
            if exited == 0:  # still running: kill it, then reap it
                os.kill(pid, signal.SIGKILL)
                os.waitpid(pid, 0)
        raise
    finally:
        drop_openmp_registration(pid)


def forked_result(pid: int, r: int, timeout: float) -> bytes | Failure:
    """What the forked child wrote to pipe ``r``, or a :class:`Failure` when it crashes, exits nonzero, hangs past
    ``timeout`` or writes past :data:`MAX_RESULT_BYTES`; the child is reaped either way. A truncated pipe buffer is
    refused: without an exit-status check it would decode as a success."""
    start, buf, timed_out, oversized = time.perf_counter(), b"", False, False
    try:
        while True:
            remaining = timeout - (time.perf_counter() - start)
            if remaining <= 0:
                timed_out = True
                break
            ready = select.select([r], [], [], remaining)[0]
            if not ready:
                timed_out = True
                break
            chunk = os.read(r, PIPE_CHUNK)
            if not chunk:  # the child closed the pipe: done, or dead
                break
            buf += chunk
            if len(buf) > MAX_RESULT_BYTES:
                oversized = True
                break
    finally:
        os.close(r)
    if oversized:
        reaped, status = os.waitpid(pid, os.WNOHANG)
        if reaped == 0:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
        return Failure(error=f"child produced more than {MAX_RESULT_BYTES} bytes (runaway result)")
    if timed_out:
        reaped, status = os.waitpid(pid, os.WNOHANG)
        if reaped == 0:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            return timeout_failure(timeout)
    else:
        reaped_pid, status = os.waitpid(pid, 0)  # the child is exiting, so this returns
    if os.WIFSIGNALED(status):
        return Failure(error=f"crashed (signal {os.WTERMSIG(status)})")
    if not os.WIFEXITED(status):
        return Failure(error=f"crashed (no exit status {status:#x})")
    if os.WEXITSTATUS(status) != 0:
        return Failure(error=f"crashed (exit status {os.WEXITSTATUS(status)})")
    return buf
