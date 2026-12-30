# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The dynamic check of the manual synchronization mode: the scheduled program runs several times at check sizes and
must match the serial schedule. A race rarely passes five times.

The serial schedule runs twice. When both agree bit for bit, scheduled runs must too (``bitwise``). Else they must match
within the oracle tolerance (``tolerance``)."""

from __future__ import annotations

import dataclasses
import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import dace
import numpy as np

from tactics.build.isolation import Failure, Result, run_isolated, run_spawned
from tactics.build.toolchain import SymbolValue
from tactics.records import Name
from tactics.stages.layout import logical_outputs
from tactics.stages.performance import BuiltProgram, Reference, built_program


class StressOracle(Name):
    """How a stress run's outputs are compared: bit for bit, or within the task's oracle tolerance."""

    BITWISE = "bitwise"
    TOLERANCE = "tolerance"


@dataclass(frozen=True, slots=True)
class SerialRuns:
    """The serial runs at check sizes and the comparison for scheduled runs."""

    key: tuple[object, ...]
    oracle: StressOracle
    #: The digest of the first serial run's outputs.
    digest: str
    #: The first serial run's outputs graded at the task's oracle tolerance. Set only for the ``tolerance`` oracle.
    reference: Reference | None


class Digests(Result):
    """The digest of every output buffer after each run."""

    runs: list[str]


@dataclass(frozen=True, slots=True)
class DigestCall:
    """A program and how often to run it."""

    program: BuiltProgram
    runs: int
    #: The folder each run's buffers are saved to (:func:`keep_run`). Empty: none saved.
    keep: str


def digest(buffers: Mapping[str, np.ndarray]) -> str:
    """The SHA-256 of ``buffers``: their names, dtypes, shapes and bytes."""
    hashed = hashlib.sha256()
    for name in sorted(buffers):
        array = np.ascontiguousarray(buffers[name])
        hashed.update(f"{name}:{array.dtype.str}:{array.shape}".encode())
        hashed.update(array.tobytes())
    return hashed.hexdigest()


def keep_run(keep: Path, run: int, buffers: Mapping[str, np.ndarray]) -> None:
    """Save the buffers run ``run`` left into ``keep``, one ``.npy`` file per buffer in a folder per run."""
    folder = keep / f"run{run}"
    folder.mkdir(parents=True)
    for name, buffer in buffers.items():
        np.save(folder / f"{name}.npy", buffer, allow_pickle=False)


def kept_buffers(keep: Path, run: int) -> dict[str, np.ndarray]:
    """The buffers :func:`keep_run` saved for run ``run``."""
    return {file.stem: np.load(file, allow_pickle=False) for file in sorted((keep / f"run{run}").glob("*.npy"))}


def serial_reference(reference: Reference, buffers: Mapping[str, np.ndarray]) -> Reference:
    """``reference`` with the outputs ``buffers`` (a serial run's flat program buffers) hold, at its tolerance."""
    logical = logical_outputs(buffers, reference.layouts, reference.sizes, reference.parts)
    outputs = {name: logical[name].reshape(np.shape(want)).copy() for name, want in reference.outputs.items()}
    return dataclasses.replace(reference, outputs=outputs)


def run_digests(call: DigestCall) -> Digests:
    """Init once, then ``runs`` calls, each from the same inputs, and the digest of the buffers after each."""
    built, buffers, sizes = call.program.load(), call.program.buffers, call.program.sizes
    built.init(sizes)
    pristine = {name: buf.copy() for name, buf in buffers.items()}
    try:
        runs = []
        for _ in range(call.runs):
            for name, buf in buffers.items():
                buf[...] = pristine[name]
            built.program(buffers, sizes)
            runs.append(digest(buffers))
            if call.keep:
                keep_run(Path(call.keep), len(runs) - 1, buffers)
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
    keep: Path | None = None,
) -> list[str] | str:
    """The digests of ``runs`` runs of ``sdfg``, or why it did not build or run.

    :param keep: A folder for each run's buffers, or ``None``."""
    program = built_program(sdfg, out_dir, inputs, sizes)
    if isinstance(program, str):
        return program
    call = DigestCall(program, runs, str(keep) if keep is not None else "")
    done = (
        run_spawned(run_digests, call, result=Digests, gpu=True)
        if gpu
        else run_isolated(lambda: run_digests(call), Digests)
    )
    return done.error if isinstance(done, Failure) else done.runs
