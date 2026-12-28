# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Performance feedback for every phase: the whole program's time, where each kernel runs with the transfers that
implies, and each kernel's own time. Stages not reached yet run with their defaults on a copy
(:meth:`~tactics.session.Session.trial`), so asking never changes the program being shaped."""

from __future__ import annotations

import copy
import ctypes
import time
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import dace
import numpy as np

from tactics.answer_models import Device, KernelReport, OffloadReport, ProgramReport, TransferReport
from tactics.build.arena import US_PER_S, reps_within_budget, rewind
from tactics.build.grading import ProgramRule, grade_program
from tactics.build.isolation import Failure, Result, run_isolated, run_spawned
from tactics.build.sdfg import BuiltSDFG, build_linked_program
from tactics.build.sdfg import array_bytes as built_array_bytes
from tactics.build.toolchain import SymbolValue, parse_params, signature
from tactics.stages.feedback import Evidence
from tactics.stages.layout import ArgumentLayout, logical_outputs
from tactics.stages.placement import Transfer

#: What ``ProgramReport.unchecked`` says when the program ran with no reference to compare its outputs against.
NO_REFERENCE = "no reference outputs, so nothing was compared: a time here is of a program not known to be right"


class ProgramTime(Result):
    time_us: float
    mismatched: list[str] | None
    mismatch_detail: str = ""


@dataclass(frozen=True, slots=True)
class Reference:
    """The outputs the whole program must reproduce, and the tolerance it is graded at. With ``rule`` (a bench
    kernel), the bench's own ``grade_outputs`` grades them, as the judge does. Without one, plain ``allclose``."""

    outputs: dict[str, np.ndarray]
    rtol: float
    atol: float
    #: The arguments the program takes laid out or cast (:func:`~tactics.stages.layout.argument_layouts`), read back
    #: into their logical shape and type at ``sizes`` before the comparison, as the harness reads them.
    layouts: Mapping[str, ArgumentLayout] = field(default_factory=dict)
    sizes: Mapping[str, int] = field(default_factory=dict)
    #: The complex arguments the program takes as real parts (:func:`~tactics.stages.layout.unzipped`), joined before
    #: the comparison.
    parts: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    #: How the bench grades this kernel's program. ``None`` for a reference no bench kernel stands behind.
    rule: ProgramRule | None = None

    def mismatched(self, buffers: dict[str, np.ndarray]) -> list[str]:
        """The outputs ``buffers`` gets wrong (:meth:`graded`)."""
        return self.graded(buffers)[0]

    def graded(self, buffers: dict[str, np.ndarray]) -> tuple[list[str], str]:
        """The outputs ``buffers`` gets wrong, and the bench's detail of each (empty without a rule): by the bench's
        rule when there is one, else exactly where both sides are integer and ``allclose`` otherwise."""
        buffers = logical_outputs(buffers, self.layouts, self.sizes, self.parts)
        actual = {name: buffers[name].reshape(np.shape(want)) for name, want in self.outputs.items()}
        if self.rule is not None:
            return grade_program(self.rule, self.outputs, actual, self.rtol, self.atol)
        wrong: list[str] = []
        for name, expected in self.outputs.items():
            got = actual[name]
            if got.dtype.kind in "iub" and np.asarray(expected).dtype.kind in "iub":
                same = np.array_equal(got, expected)
            else:
                same = np.allclose(got, expected, rtol=self.rtol, atol=self.atol, equal_nan=True)
            if not same:
                wrong.append(name)
        return wrong, ""


@dataclass(frozen=True, slots=True)
class BuiltProgram:
    """A built program and its arguments. Plain data, so it pickles into a spawned child."""

    so_path: str
    source: str
    name: str
    buffers: dict[str, np.ndarray]
    sizes: Mapping[str, SymbolValue]

    def load(self) -> BuiltSDFG:
        """The program loaded into this process."""
        return BuiltSDFG(
            self.name,
            Path(self.so_path),
            ctypes.CDLL(self.so_path),
            parse_params(signature(self.source, f"__dace_init_{self.name}")),
            parse_params(signature(self.source, f"__program_{self.name}")),
        )


@dataclass(frozen=True, slots=True)
class ProgramCall:
    """A program to time, how often, and the outputs it must reproduce."""

    program: BuiltProgram
    reps: int
    reference: Reference | None


def run_program(call: ProgramCall) -> ProgramTime:
    """Init once, one call checked against the reference, then the mean of up to ``reps`` timed calls."""
    built, buffers, sizes = call.program.load(), call.program.buffers, call.program.sizes
    built.init(sizes)
    pristine = [(buf, buf.copy()) for buf in buffers.values()]  # every call starts from the same inputs
    try:
        start = time.perf_counter()
        built.program(buffers, sizes)
        reps = reps_within_budget(call.reps, time.perf_counter() - start)
        mismatched, detail = call.reference.graded(buffers) if call.reference is not None else (None, "")
        call_once = built.bind(buffers, sizes)  # rewind restores in place, so the bound pointers stay valid
        total = 0.0
        for rep in range(reps):
            rewind(pristine)
            start = time.perf_counter()
            call_once()
            total += time.perf_counter() - start
        return ProgramTime(time_us=total / reps * US_PER_S, mismatched=mismatched, mismatch_detail=detail)
    finally:
        built.close()


def program_buffers(
    sdfg: dace.SDFG, inputs: dict[str, np.ndarray], sizes: Mapping[str, SymbolValue]
) -> dict[str, np.ndarray]:
    """Every non-transient array of ``sdfg``: from ``inputs`` where given, else zeros of its shape at ``sizes``."""
    buffers: dict[str, np.ndarray] = {}
    for name, desc in sdfg.arrays.items():
        if desc.transient:
            continue
        dtype = desc.dtype.as_numpy_dtype()
        if name in inputs:
            buffers[name] = np.array(inputs[name], dtype=dtype, order="C", copy=True).reshape(-1)
        else:
            shape = [int(dace.symbolic.evaluate(extent, sizes)) for extent in desc.shape]
            buffers[name] = np.zeros(int(np.prod(shape)), dtype=dtype)
    return buffers


def program_symbols(
    sdfg: dace.SDFG, inputs: dict[str, np.ndarray], sizes: Mapping[str, SymbolValue]
) -> dict[str, SymbolValue]:
    """``sizes``, and the value of each scalar input the program takes as a symbol: canonicalization makes a scalar
    parameter a symbol where it sizes or bounds something, and the bench passes it as a
    0-d array and never as a size."""
    scalars: dict[str, SymbolValue] = {
        name: inputs[name].item()
        for name in sorted(map(str, sdfg.free_symbols))
        if name not in sizes and name in inputs and np.ndim(inputs[name]) == 0
    }
    return {**sizes, **scalars}


def built_program(
    sdfg: dace.SDFG, out_dir: Path, inputs: dict[str, np.ndarray], sizes: Mapping[str, SymbolValue]
) -> BuiltProgram | str:
    """``sdfg`` built under ``out_dir``, linking its kernels' libraries (:func:`build_linked_program`, which stay
    unloaded here), with its arguments at ``sizes``, or the error of a refused build."""
    program = copy.deepcopy(sdfg)
    try:
        so_path = str(build_linked_program(program, out_dir))
    except Exception as err:  # noqa: BLE001 -- a refused build is feedback, not a crash
        return f"{type(err).__name__}: {err}"
    source = (out_dir / "src" / "cpu" / f"{program.name}.cpp").read_text()
    buffers, symbols = program_buffers(sdfg, inputs, sizes), program_symbols(sdfg, inputs, sizes)
    return BuiltProgram(so_path, source, program.name, buffers, symbols)


def time_program(
    sdfg: dace.SDFG,
    out_dir: Path,
    inputs: dict[str, np.ndarray],
    reference: Reference | None,
    sizes: Mapping[str, SymbolValue],
    reps: int,
    gpu: bool,
) -> ProgramReport:
    """Build ``sdfg`` (:func:`built_program`) and time it in an isolated child: forked on the CPU, spawned once a GPU
    context is needed."""
    program = built_program(sdfg, out_dir, inputs, sizes)
    if isinstance(program, str):
        return ProgramReport(error=program)
    call = ProgramCall(program, reps, reference)
    timed = (
        run_spawned(run_program, call, result=ProgramTime, gpu=True)
        if gpu
        else run_isolated(lambda: run_program(call), ProgramTime)
    )
    if isinstance(timed, Failure):
        return ProgramReport(error=timed.error, timeout_s=timed.timeout_s)
    return timed_report(timed, reference)


def timed_report(timed: ProgramTime, reference: Reference | None) -> ProgramReport:
    """The report of a program that ran: graded when it had a reference (``mismatched`` set), else marked unchecked."""
    if timed.mismatched is None or reference is None:
        return ProgramReport(time_us=timed.time_us, unchecked=NO_REFERENCE)
    return ProgramReport(
        time_us=timed.time_us,
        correct=not timed.mismatched,
        mismatched=timed.mismatched,
        mismatch_detail=timed.mismatch_detail,
    )


def offload_report(
    sdfg: dace.SDFG, devices: dict[str, Device], moves: tuple[Transfer, ...] | None, sizes: Mapping[str, SymbolValue]
) -> OffloadReport:
    """Where each kernel runs and what crosses memory spaces, with bytes at ``sizes``."""
    transfers = None
    if moves is not None:
        transfers = [
            TransferReport(
                direction=move.direction,
                arg=move.arg,
                producer=move.producer,
                consumer=move.consumer,
                bytes=array_bytes(sdfg, move.arg, sizes),
            )
            for move in moves
        ]
    counts = [move.bytes for move in transfers or ()]
    total = None if transfers is None or None in counts else sum(count for count in counts if count is not None)
    return OffloadReport(devices=devices, transfers=transfers, transfer_bytes=total)


def array_bytes(sdfg: dace.SDFG, name: str, sizes: Mapping[str, SymbolValue]) -> int | None:
    """The bytes of container ``name`` at ``sizes``. ``None`` for no container, or one the running program sizes
    (gmres' ``m*(m + 1)``, ``m`` computed at run time). Sized by :func:`tactics.build.sdfg.array_bytes`."""
    desc = sdfg.arrays.get(name)
    if desc is None:
        return None
    if isinstance(desc, dace.data.Array):
        return built_array_bytes(desc, sizes)
    total = dace.symbolic.pystr_to_symbolic(desc.total_size)
    if any(str(symbol) not in sizes for symbol in total.free_symbols):
        return None
    return int(dace.symbolic.evaluate(total, sizes)) * int(desc.dtype.bytes)


def kernel_reports(evidence: list[Evidence], devices: dict[str, Device]) -> list[KernelReport]:
    """Each kernel's verdict, with its share of the correct kernels' time."""
    total = sum(ev.verdict.time_us for ev in evidence if ev.verdict.ok)
    return [
        KernelReport(
            name=ev.kernel,
            device=devices.get(ev.kernel, Device.CPU),
            correct=None if ev.verdict.unchecked or ev.verdict.error else ev.verdict.ok,
            time_us=ev.verdict.time_us if ev.verdict.ok else None,
            share=ev.verdict.time_us / total if ev.verdict.ok and total > 0 else None,
            error=ev.verdict.error or ev.verdict.unchecked,
        )
        for ev in evidence
    ]
