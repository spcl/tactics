# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Validation and timing of a built kernel: seeded inputs, the NumPy oracle, the difference to it, and the ctypes call
that binds its arguments once and times repeated calls (the grade itself is :mod:`tactics.build.grading`)."""

from __future__ import annotations

import contextlib
import ctypes
import math
import mmap
import os
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from multiprocessing import resource_tracker
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import numpy as np
from dace import symbolic

from tactics.build.isolation import Failure, Result, run_isolated
from tactics.build.toolchain import (
    POINTER_TYPE,
    CType,
    SymbolValue,
    bind_argument,
    entry,
    needed_libraries,
    parse_params,
)
from tactics.corpus.translate import Prepared
from tactics.ir.emit_python import factored_inputs, load_emitted, oracle_sdfg, scratch_arrays
from tactics.ir.extract import Boundary


def resolve_shape(shape: Sequence[Any], sizes: Mapping[str, SymbolValue]) -> tuple[int, ...]:
    env: dict[symbolic.symbol | str, int | float] = {symbolic.symbol(k): v for k, v in sizes.items()}
    return tuple(int(symbolic.evaluate(d, env)) for d in shape)


#: Upper bound of random inputs [0, INPUT_HIGH); must stay <= 1/4 so TSVC s232's squaring recurrence converges.
INPUT_HIGH = 0.25

#: Probability a random bool input is true; both truth values must occur across a kernel's inputs.
BOOL_TRUE_PROB = 0.5


def make_inputs(
    boundary: Boundary,
    sizes: Mapping[str, SymbolValue],
    seed: int = 0,
    bench: Sequence[Mapping[str, np.ndarray]] = (),
) -> dict[str, np.ndarray]:
    """Seeded random inputs, and zeroed outputs and scratch buffers, all allocated by the caller. A bool input takes
    both truth values; an integer input is filled as the bench fills it (:func:`index_fill`).

    :param bench: The bench's data for the whole program, at the sizes it was drawn at. An input the program takes
        as an argument is a copy of the bench's array of the same name and shape when one is there: only the bench
        knows its domain (a CSR ``row_offsets`` rises, a ``cols`` subscripts a shorter ``x``, spcl/tactics#136)."""
    sdfg = oracle_sdfg(boundary)  # the raw nest's scratch is too small
    rng = np.random.default_rng(seed)
    arrays: dict[str, np.ndarray] = {}
    out_only = [o for o in boundary.outputs if o not in boundary.inputs]
    zero_filled = out_only + [s for s in scratch_arrays(sdfg) if s not in boundary.inputs]
    shapes = {name: resolve_shape(sdfg.arrays[name].shape, sizes) for name in list(boundary.inputs) + zero_filled}
    for name, shape in shapes.items():
        dt = np.dtype(sdfg.arrays[name].dtype.type)
        drawn = next((d[name] for d in bench if name in d and d[name].shape == shape), None)
        if name in zero_filled:
            arrays[name] = np.zeros(shape, dt)
        elif drawn is not None and drawn.dtype.kind == dt.kind:
            arrays[name] = drawn.astype(dt, copy=True)
        elif dt.kind == "b":
            arrays[name] = rng.random(shape) < BOOL_TRUE_PROB
        elif dt.kind in "iu":
            extent = min((s[0] for n, s in shapes.items() if n != name and math.prod(s) > 1), default=None)
            arrays[name] = index_fill(shape, dt, seed, stream=len(arrays), extent=extent)
        else:
            arrays[name] = (rng.random(shape) * INPUT_HIGH).astype(dt)
    for name in factored_inputs(sdfg):
        if name in boundary.inputs:
            arrays[name] = positive_definite(arrays[name])
    return arrays


def index_fill(shape: tuple[int, ...], dt: np.dtype, seed: int, stream: int, extent: int | None = None) -> np.ndarray:
    """The bench's fill of an integer array, subscripts its manifests keep in bounds; a 0-d integer has no
    extent to bound it, so it stays zero. The bench fills a 1-D array with a permutation of its own length, which
    subscripts past the end of a shorter array (a gather's ``x[cols[k]]``, ``cols`` longer than ``x``,
    spcl/tactics#136): where it reaches ``extent``, the smallest leading extent of the kernel's other arrays, the
    subscripts are drawn from ``[0, extent)`` instead, in bounds of every array the kernel can index."""
    if not shape:
        return np.zeros(shape, dt)
    from hpcagent_bench.initialize import fill_index_array  # the bench imports Tactics: no top-level import
    from hpcagent_bench.support.counter_generator import CounterGenerator

    generator = CounterGenerator(seed, stream=stream)
    filled: np.ndarray = fill_index_array(shape, dt.name, generator)
    if extent is not None and filled.max() >= extent:
        filled = generator.integers(0, extent, size=shape, dtype=filled.dtype)
    return filled


def positive_definite(array: np.ndarray) -> np.ndarray:
    """``array`` made a positive definite matrix: a factorization of random numbers fails, and both sides of the
    comparison would stop at a pivot of their own."""
    dominant: np.ndarray = (array @ array.T + array.shape[0] * np.eye(array.shape[0])).astype(array.dtype)
    return dominant


def run_oracle(
    prep: Prepared, boundary: Boundary, inputs: dict[str, np.ndarray], sizes: Mapping[str, SymbolValue]
) -> dict[str, np.ndarray]:
    """The outputs of the kernel's NumPy oracle on copies of ``inputs``."""
    args = {k: v.copy() for k, v in inputs.items()}
    call_oracle(prep, boundary, args, sizes)
    return {o: args[o] for o in boundary.outputs}


def emitted_function(module: ModuleType, name: str) -> Callable[..., float]:
    """The emitted oracle ``name`` of ``module``; :class:`AttributeError` when the emit renamed it."""
    try:
        func = module.__dict__[name]
    except KeyError:
        raise AttributeError(f"emitted module has no function {name!r}") from None
    if not callable(func):
        raise TypeError(f"emitted module entry {name!r} is not callable")
    return cast(Callable[..., float], func)


def call_oracle(
    prep: Prepared, boundary: Boundary, args: dict[str, np.ndarray], sizes: Mapping[str, SymbolValue]
) -> float:
    """The kernel's NumPy oracle on ``args``, in place; returns the seconds the call took."""
    missing = [s for s in boundary.symbols if s not in sizes]
    if missing:
        raise KeyError(
            f"no value for boundary symbol(s) {missing} (e.g. a loop index carried into an "
            f"extracted nest); pass them in `sizes`"
        )
    module = load_emitted(prep.numpy_source, prep.name)
    start = time.perf_counter()
    emitted_function(module, prep.name)(**{**args, **{s: sizes[s] for s in boundary.symbols}})
    return time.perf_counter() - start


def shared_copy(array: np.ndarray) -> np.ndarray:
    """``array`` in anonymous shared memory, so a forked child's writes reach the parent."""
    memory = mmap.mmap(-1, max(array.nbytes, 1))
    shared = np.ndarray(array.shape, array.dtype, buffer=memory)
    shared[...] = array
    return shared


class OracleDone(Result):
    """The oracle's child finished in ``seconds``; its outputs are in the shared arrays."""

    seconds: float


def bounded_oracle(
    prep: Prepared,
    boundary: Boundary,
    inputs: dict[str, np.ndarray],
    sizes: Mapping[str, SymbolValue],
    timeout_s: float,
) -> tuple[dict[str, np.ndarray], float] | Failure:
    """:func:`run_oracle` in a forked child, which an interpreted nest cannot hold past ``timeout_s``, nor a crash take
    the caller down: its outputs and the seconds of its call, or a :class:`Failure` when it did not finish. An oracle's
    loops are interpreted Python: hours at a size whose compiled kernel takes a minute."""
    args = {k: shared_copy(v) for k, v in inputs.items()}

    def work() -> OracleDone:
        return OracleDone(seconds=call_oracle(prep, boundary, args, sizes))

    done = run_isolated(work, OracleDone, timeout_s)
    return done if isinstance(done, Failure) else ({o: args[o] for o in boundary.outputs}, done.seconds)


def accumulating_outputs(boundary: Boundary, buffers: dict[str, np.ndarray]) -> list[str]:
    """Outputs the kernel both reads and writes; a timed rep loop restores these so an unrestored in-place
    kernel does not decay into denormals within a few reps and time subnormal arithmetic instead."""
    return [o for o in boundary.outputs if o in boundary.inputs and o in buffers]


def rewind_snapshot(boundary: Boundary, buffers: dict[str, np.ndarray]) -> list[tuple[np.ndarray, np.ndarray]]:
    """Each accumulating buffer paired with a pristine copy, taken once before the warm call for :func:`rewind`."""
    return [(buffers[o], buffers[o].copy()) for o in accumulating_outputs(boundary, buffers)]


def rewind(snapshot: list[tuple[np.ndarray, np.ndarray]]) -> None:
    """Restore the pristine contents of every accumulating buffer, outside the timed region."""
    for buf, pristine in snapshot:
        buf[...] = pristine


def call_native(
    so: Path,
    symbol: str,
    order: list[str],
    argtypes: list[CType],
    boundary: Boundary,
    inputs: dict[str, np.ndarray],
    sizes: Mapping[str, SymbolValue],
    reps: int,
    copy_inputs: bool = True,
    copy_outputs: bool = True,
    on_outputs: Callable[[Mapping[str, np.ndarray]], object] | None = None,
) -> tuple[dict[str, np.ndarray] | None, float]:
    """Call the compiled entry once and snapshot its outputs, then time ``reps`` calls on the same buffers.

    ``order`` is the compiled signature's order, not the oracle's: same-typed buffers in the wrong slot go
    unnoticed. A read-write output is restored before every timed call (see :func:`accumulating_outputs`).
    ``copy_inputs=False`` works on the caller's buffers; ``copy_outputs=False`` skips the snapshot.
    ``on_outputs`` sees the outputs of the correctness call in place, before any timed call overwrites them: a caller
    that only compares them needs no snapshot, which for a large kernel is as big as its outputs. The mapping
    aliases the timed buffers, so the callback must copy anything it keeps.
    """
    fn = entry(so, symbol, argtypes)
    work = {k: v.copy() for k, v in inputs.items()} if copy_inputs else inputs

    # bound once: per-call data_as would time Python marshaling
    args = [bind_argument(arg, ctype, work, sizes) for arg, ctype in zip(order, argtypes)]
    snapshot = rewind_snapshot(boundary, work)
    fn(*args)  # correctness run
    if on_outputs is not None:
        on_outputs({o: work[o] for o in boundary.outputs})
    outputs = {o: work[o].copy() for o in boundary.outputs} if copy_outputs else None
    # the warm call primes the caches from the same state a timed rep sees
    elapsed_us = time_reps(reps, lambda: rewind(snapshot), lambda: fn(*args))
    return outputs, elapsed_us


#: Microseconds per second.
US_PER_S = 1e6

#: Timed calls per measurement, after one warm-up call.
TIMED_REPS = 10

#: Seconds of timed calls one measurement aims for: a call too long for :data:`TIMED_REPS` of them gets fewer, never none.
TIMED_BUDGET_S = 60.0


def time_reps(reps: int, prepare: Callable[[], None], call: Callable[[], None]) -> float:
    """One warm call (prepared, outside the timed region), then ``reps`` timed calls, each prepared outside its own
    timed region; the mean call time in microseconds. ``reps`` is cut to :data:`TIMED_BUDGET_S` on the warm call."""
    prepare()
    warm = time.perf_counter()
    call()
    total, reps = 0.0, reps_within_budget(reps, time.perf_counter() - warm)
    for _rep in range(reps):
        prepare()
        t0 = time.perf_counter()
        call()
        total += time.perf_counter() - t0
    return total / reps * US_PER_S


def reps_within_budget(reps: int, call_s: float) -> int:
    """``reps``, cut so that calls of ``call_s`` seconds stay near :data:`TIMED_BUDGET_S`; a call is never left untimed."""
    return max(1, min(reps, int(TIMED_BUDGET_S / call_s))) if call_s > 0.0 else reps


#: ``cudaMemcpyKind`` / ``hipMemcpyKind`` values (the same in both runtimes).
HOST_TO_DEVICE = 1
DEVICE_TO_HOST = 2

#: Each device runtime's soname prefix -> the prefix of its API's names.
DEVICE_RUNTIMES: dict[str, str] = {"libcudart": "cuda", "libamdhip64": "hip"}


@dataclass(frozen=True, slots=True)
class DeviceRuntime:
    """The device runtime a kernel library links (``libcudart`` or ``libamdhip64``), called by its API prefix."""

    library: ctypes.CDLL
    api: str

    def call(self, function: str, *args: object) -> int:
        """``<api><function>(*args)``, e.g. ``cudaMalloc`` or ``hipMalloc``; returns its status."""
        return int(self.library[f"{self.api}{function}"](*args))

    def check(self, status: int, what: str) -> None:
        if status != 0:
            raise RuntimeError(f"{what} failed with {self.api} status {status}")


def loaded_device_runtime(shared: Path) -> DeviceRuntime:
    """The device runtime an already loaded kernel library links, bound without loading a second copy."""
    for soname in needed_libraries(shared):
        for prefix, api in DEVICE_RUNTIMES.items():
            if soname.startswith(prefix):
                return DeviceRuntime(ctypes.CDLL(soname, mode=os.RTLD_NOLOAD), api)
    raise LookupError(f"{shared} links no device runtime ({', '.join(DEVICE_RUNTIMES)}); a device kernel must name it")


@dataclass(slots=True)
class DeviceMemory:
    """Device copies of a kernel's pointer arguments, allocated and freed through one device runtime."""

    runtime: DeviceRuntime
    pointers: dict[str, ctypes.c_void_p]

    def upload(self, name: str, host: np.ndarray) -> None:
        source = host.ctypes.data_as(ctypes.c_void_p)
        size = ctypes.c_size_t(host.nbytes)
        status = self.runtime.call("Memcpy", self.pointers[name], source, size, HOST_TO_DEVICE)
        self.runtime.check(status, f"copy of {name} to the device")

    def download(self, name: str, host: np.ndarray) -> None:
        target = host.ctypes.data_as(ctypes.c_void_p)
        size = ctypes.c_size_t(host.nbytes)
        status = self.runtime.call("Memcpy", target, self.pointers[name], size, DEVICE_TO_HOST)
        self.runtime.check(status, f"copy of {name} to the host")

    def free(self) -> None:
        """Free every device buffer; a failed free raises, but only after the rest are still freed, so one bad
        status leaks nothing else."""
        try:
            failed: str | None = None
            for name, pointer in self.pointers.items():
                status = self.runtime.call("Free", pointer)
                if status != 0 and failed is None:
                    failed = f"free of {name} failed with {self.runtime.api} status {status}"
            if failed is not None:
                raise RuntimeError(failed)
        finally:
            self.pointers.clear()  # a second free frees nothing: double-freeing the device allocation faults


def device_memory(runtime: DeviceRuntime, buffers: dict[str, np.ndarray], names: Sequence[str]) -> DeviceMemory:
    """A device buffer per name, holding the host contents; a failed allocation frees what it already took."""
    memory = DeviceMemory(runtime, {})
    try:
        for name in names:
            pointer = ctypes.c_void_p()
            size = ctypes.c_size_t(buffers[name].nbytes)
            runtime.check(runtime.call("Malloc", ctypes.byref(pointer), size), f"allocation of {name}")
            memory.pointers[name] = pointer
            memory.upload(name, buffers[name])
    except BaseException:
        memory.free()
        raise
    return memory


def time_device_reps(
    fn: Any,
    args: list[object],
    memory: DeviceMemory,
    output_names: Sequence[str],
    restore: Sequence[str],
    host: dict[str, np.ndarray],
    reps: int,
) -> tuple[dict[str, np.ndarray], float]:
    """One correctness call and its outputs, a warm call, then ``reps`` timed calls; an accumulating output in
    ``restore`` is uploaded again from its pristine host copy before every call, outside the timed region.

    :raises KeyError: An output names no device buffer (only pointer arguments are copied to the device)."""
    missing = [name for name in output_names if name not in memory.pointers]
    if missing:
        raise KeyError(f"outputs {missing} have no device buffer (only pointer arguments live on the device)")
    missing_restore = [name for name in restore if name not in memory.pointers]
    if missing_restore:
        raise KeyError(f"restores {missing_restore} have no device buffer (only pointer arguments live on the device)")

    def restore_outputs() -> None:
        for name in restore:
            memory.upload(name, host[name])

    fn(*args)  # the CPF entry synchronizes before it returns
    outputs = {name: host[name].copy() for name in output_names if name in memory.pointers}
    for name, buffer in outputs.items():
        memory.download(name, buffer)
    return outputs, time_reps(reps, restore_outputs, lambda: fn(*args))


@dataclass(frozen=True, slots=True)
class DeviceCall:
    """A device kernel call a freshly spawned interpreter can make: every field pickles, and the entry's C
    parameter list stands in for its ctypes argument types."""

    shared: str
    symbol: str
    order: list[str]
    parameters: str
    output_names: list[str]
    restore: list[str]
    inputs: dict[str, np.ndarray]
    sizes: Mapping[str, SymbolValue]
    reps: int
    #: Per output, the shared memory block (:func:`output_blocks`) the child writes it to.
    output_blocks: dict[str, str] = field(default_factory=dict)


class DeviceResult(Result):
    """A device measurement's time per call; its outputs are in the call's output blocks."""

    time_us: float


@contextlib.contextmanager
def output_blocks(host: Mapping[str, np.ndarray], names: Sequence[str]) -> Iterator[dict[str, SharedMemory]]:
    """A shared memory block per output in ``names``, the size of its buffer in ``host``, freed on exit: a spawned
    child writes its outputs there and answers in JSON, never in a pickle the parent would have to load."""
    blocks = {name: SharedMemory(create=True, size=max(host[name].nbytes, 1)) for name in names}
    try:
        yield blocks
    finally:
        for block in blocks.values():
            block.close()
            block.unlink()


def block_array(block: SharedMemory, like: np.ndarray) -> np.ndarray:
    """``block`` seen as an array of ``like``'s shape and dtype."""
    return np.ndarray(like.shape, like.dtype, buffer=block.buf)


def write_block(name: str, array: np.ndarray) -> None:
    """``array`` into the parent's shared memory block ``name``; the parent alone frees the block."""
    # shortcut: Python 3.12 has no track=False, so the attach is unregistered by hand; drop it with 3.12 support
    if sys.version_info >= (3, 13):
        block = SharedMemory(name=name, track=False)
    else:
        block = SharedMemory(name=name)
        resource_tracker.unregister(f"/{block.name}", "shared_memory")  # the tracker keys POSIX names with "/"
    try:
        block_array(block, array)[...] = array
    finally:
        block.close()


def call_device(call: DeviceCall) -> DeviceResult:
    """The spawned child's side of a device measurement: the kernel's outputs and its time per call. Every
    pointer argument is a device buffer, copied down once and read back once; scalars and sizes go by value."""
    argtypes = [param.ctype for param in parse_params(call.parameters)]
    fn = entry(call.shared, call.symbol, argtypes)
    host = {k: v.copy() for k, v in call.inputs.items()}
    on_device = [arg for arg, ctype in zip(call.order, argtypes) if arg in host and isinstance(ctype, POINTER_TYPE)]
    memory = device_memory(loaded_device_runtime(Path(call.shared)), host, on_device)
    args = [
        ctypes.cast(memory.pointers[arg], cast("type[ctypes._Pointer[Any]]", ctype))
        if arg in memory.pointers
        else bind_argument(arg, ctype, host, call.sizes)
        for arg, ctype in zip(call.order, argtypes)
    ]
    try:
        outputs, time_us = time_device_reps(fn, args, memory, call.output_names, call.restore, host, call.reps)
    finally:
        memory.free()
    for name, array in outputs.items():
        write_block(call.output_blocks[name], array)
    return DeviceResult(time_us=time_us)


def diff_stats(a: dict[str, np.ndarray], b: dict[str, np.ndarray]) -> tuple[float, float]:
    """``(worst_abs, worst_scaled)`` over every array: the largest elementwise difference, and the same scaled by
    the larger magnitude compared, floored at 1.0 so a reduction's ULP noise passes while small values stay
    absolute. Both are ``inf`` on a non-finite difference, on a comparison of zero elements, on a shape mismatch,
    and on an output one side lacks (a dropped or renamed output fails like :func:`~tactics.build.grading.grade_kernel`
    fails it, instead of raising ``KeyError`` or passing over the rest)."""
    worst_abs, worst_rel = 0.0, 0.0
    compared = False
    keys = (*a, *(name for name in b if name not in a))
    for k in keys:
        if k not in a or k not in b:
            return float("inf"), float("inf")
        if a[k].shape != b[k].shape:
            return float("inf"), float("inf")
        if not a[k].size:
            continue
        compared = True
        # at least float64: bool cannot subtract and unsigned would wrap; complex keeps its magnitude
        diff = np.abs(np.subtract(a[k], b[k], dtype=np.result_type(a[k], b[k], np.float64)))
        d_abs = float(np.max(diff))
        if not np.isfinite(d_abs):
            return float("inf"), float("inf")
        scale = np.maximum(np.maximum(np.abs(a[k]), np.abs(b[k])), 1.0)
        with np.errstate(invalid="ignore"):  # inf/inf is nan, a failure caught below
            d_rel = float(np.max(diff / scale))
        if not np.isfinite(d_rel):
            return float("inf"), float("inf")
        worst_abs = max(worst_abs, d_abs)
        worst_rel = max(worst_rel, d_rel)
    if not compared:
        return float("inf"), float("inf")
    return worst_abs, worst_rel
