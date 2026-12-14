# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The dynamic backstop of the manual synchronization mode (:mod:`tactics.stages.schedule`): the program built with
the agent's schedule runs several times at the small check sizes, and every run must match the serial schedule (every
GPU stream the default one, DaCe's syncs) bit for bit. A race at those sizes often passes by luck once; it rarely
passes five times."""

from __future__ import annotations

import copy
import ctypes
import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import dace
import numpy as np

from tactics.build.isolation import Failure, Result, run_isolated, run_spawned
from tactics.build.sdfg import BuiltSDFG, build_linked_program
from tactics.build.toolchain import SymbolValue, parse_params, signature
from tactics.stages.performance import program_buffers, program_symbols

#: How often the stress check runs the manual schedule; each run must match the serial schedule bit for bit.
STRESS_RUNS = 5


class Digests(Result):
    """The digest of every output buffer after each run."""

    runs: list[str]


@dataclass(frozen=True, slots=True)
class DigestCall:
    """A built program, its arguments and how often to run it; plain data, so it pickles into a spawned child."""

    so_path: str
    source: str
    name: str
    buffers: dict[str, np.ndarray]
    sizes: Mapping[str, SymbolValue]
    runs: int


def digest(buffers: Mapping[str, np.ndarray]) -> str:
    hashed = hashlib.sha256()
    for name in sorted(buffers):
        hashed.update(name.encode())
        hashed.update(np.ascontiguousarray(buffers[name]).tobytes())
    return hashed.hexdigest()


def run_digests(call: DigestCall) -> Digests:
    """Init once, then ``runs`` calls, each from the same inputs, and the digest of the buffers after each."""
    built = BuiltSDFG(
        call.name,
        Path(call.so_path),
        ctypes.CDLL(call.so_path),
        parse_params(signature(call.source, f"__dace_init_{call.name}")),
        parse_params(signature(call.source, f"__program_{call.name}")),
    )
    built.init(call.sizes)
    pristine = {name: buf.copy() for name, buf in call.buffers.items()}
    try:
        runs = []
        for _ in range(call.runs):
            for name, buf in call.buffers.items():
                buf[...] = pristine[name]
            built.program(call.buffers, call.sizes)
            runs.append(digest(call.buffers))
        return Digests(runs=runs)
    finally:
        built.close()


def program_digests(
    sdfg: dace.SDFG,
    out_dir: Path,
    inputs: dict[str, np.ndarray],
    sizes: Mapping[str, SymbolValue],
    runs: int,
    gpu: bool,
) -> list[str] | str:
    """The digests of ``runs`` runs of ``sdfg`` built linking its kernels' libraries, or why it did not build or run."""
    program = copy.deepcopy(sdfg)
    try:
        so_path = str(build_linked_program(program, out_dir))
    except Exception as err:  # noqa: BLE001 -- a refused build is feedback, as time_program reports it
        return f"{type(err).__name__}: {err}"
    frame = out_dir / "src" / "cpu" / f"{program.name}.cpp"
    call = DigestCall(
        so_path,
        frame.read_text(),
        program.name,
        program_buffers(sdfg, inputs, sizes),
        program_symbols(sdfg, inputs, sizes),
        runs,
    )
    done = run_spawned(run_digests, call, result=Digests) if gpu else run_isolated(lambda: run_digests(call), Digests)
    return done.error if isinstance(done, Failure) else done.runs
