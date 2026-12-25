# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The dynamic backstop of the manual synchronization mode (:mod:`tactics.stages.schedule`): the program built with
the agent's schedule runs several times at the small check sizes, and every run must match the serial schedule (every
GPU stream the default one, DaCe's syncs). A race at those sizes often passes by luck once. It rarely passes five times.

The serial schedule runs twice. When its two runs agree bit for bit, every scheduled run must match it bit for bit
(``bitwise``). When they differ, as a non-associative reduction or an atomic makes them, every scheduled run must
match the serial run within the task's oracle tolerance (``tolerance``)."""

from __future__ import annotations

import copy
import ctypes
import dataclasses
import hashlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import dace
import numpy as np

from tactics.build.isolation import Failure, Result, run_isolated, run_spawned
from tactics.build.sdfg import BuiltSDFG, build_linked_program
from tactics.build.toolchain import SymbolValue, parse_params, signature
from tactics.records import Name
from tactics.stages.layout import logical_outputs
from tactics.stages.performance import Reference, program_buffers, program_symbols


#: How the stress check compares the scheduled runs with the serial schedule (module docstring).
class StressOracle(Name):
    """How a stress run's outputs are compared: bit for bit, or within the task's oracle tolerance."""

    BITWISE = "bitwise"
    TOLERANCE = "tolerance"


@dataclass(frozen=True, slots=True)
class SerialRuns:
    """The serial schedule's runs at the check sizes, keyed by what they depend on (:attr:`key`), and the comparison
    every scheduled run gets: ``bitwise`` against :attr:`digest`, or ``tolerance`` against :attr:`reference`."""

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
    """A built program, its arguments and how often to run it. Plain data, so it pickles into a spawned child."""

    so_path: str
    source: str
    name: str
    buffers: dict[str, np.ndarray]
    sizes: Mapping[str, SymbolValue]
    runs: int
    #: The folder each run's buffers are saved to (``run<i>.npz``). Empty: none saved.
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
            if call.keep:
                keep_run(Path(call.keep), len(runs) - 1, call.buffers)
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
    """The digests of ``runs`` runs of ``sdfg`` built linking its kernels' libraries, or why it did not build or run.

    :param keep: A folder to save each run's buffers to (:func:`keep_run`). ``None``: none saved."""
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
        str(keep) if keep is not None else "",
    )
    done = (
        run_spawned(run_digests, call, result=Digests, gpu=True)
        if gpu
        else run_isolated(lambda: run_digests(call), Digests)
    )
    return done.error if isinstance(done, Failure) else done.runs
