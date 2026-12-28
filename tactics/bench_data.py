# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""What a session takes from the bench: the kernel, its inputs and references at the graded, check and half sizes, and
the sizes the data binds."""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import dace
import numpy as np
import pydantic
from dace.frontend.python.parser import DaceProgram

from tactics.build.grading import ProgramRule
from tactics.build.toolchain import SymbolValue
from tactics.corpus.bench import CorpusKernel, corpus_kernel, preset_sizes
from tactics.records import Record
from tactics.run_settings import RunSettings
from tactics.session import CheckData, Session
from tactics.stages.performance import Reference

if TYPE_CHECKING:
    from hpcagent_bench.numerical_oracle import ScaledSizes

#: The size rung a kernel falls back to when its NumPy oracle cannot finish at the graded rung.
CHECK_RUNG = "S"
#: Timed calls of a half ``get_performance``: one, after the correctness run :func:`time_program` always does.
HALF_REPS = 1

#: What a half ``get_performance`` measures on: the bench's inputs at half the session's sizes, the reference over
#: them, and the sizes it binds.
HalfBundle = tuple[dict[str, np.ndarray], Reference | None, dict[str, SymbolValue]]

#: The factor the half measure scales the integer sizes by (the bench's ``scaled_sizes``).
HALF_FACTOR = 0.5
#: The bench config key that points an ML kernel's PyTorch reference at a KernelBench checkout. A pip install of the
#: bench does not ship the submodule.
KERNELBENCH_DIR_KEY = "ml.kernelbench_dir"


class Setup(Record):
    """Which kernel a session serves: a bench kernel name, the size preset, the graded datatype and the device, and
    what the run fixes."""

    kernel: str
    #: The bench's preset token (``S``, ``XL+fuzz``).
    preset: str
    datatype: str
    gpu: bool
    #: The episode's folder, where finalize builds. The shared folder when empty.
    shared_root: str = ""
    settings: RunSettings = pydantic.Field(default_factory=RunSettings)


def bench_data(setup: Setup, sizes: Mapping[str, int] | None = None) -> tuple[dict[str, np.ndarray], Reference]:
    """The bench's inputs at ``setup``'s preset, and its reference outputs with the grading tolerance. Raises
    ``ReferenceUnavailable`` when the bench has none for this kernel.

    :param sizes: Integer sizes of the rung the data is drawn at instead of the rung's own (a half measure's scaled
        sizes). The rung still decides the draw around them."""
    from hpcagent_bench.frameworks.test import kernel_tolerances
    from hpcagent_bench.numerical_oracle import compiled_reference
    from hpcagent_bench.plugin_api import ReferenceUnavailable, contracted_extents, grade_eps
    from hpcagent_bench.support.bindings.contract import graded_datatype

    kernel, data, inputs = bench_draw(setup, sizes)
    renames = kernel.renames()
    try:
        # the bench ships no type information (its names are Unknown); the declared return type is this one
        expected: dict[str, np.ndarray] = compiled_reference(kernel.spec, dict(data))
    except ReferenceUnavailable as err:
        hint = (
            f"; set the bench config key {KERNELBENCH_DIR_KEY} to a KernelBench checkout"
            if "KernelBench" in str(err)
            else ""
        )
        raise ReferenceUnavailable(f"{setup.kernel}: the bench has no reference outputs: {err}{hint}") from err
    datatype = graded_datatype(kernel.spec, setup.datatype)
    rtol, atol = kernel_tolerances(kernel.spec, datatype)
    # the judge's l comes from a write probe of the oracle (contracted_extents(..., written=probe_mask)); without the
    # probe, l is the declared chain length or the contracted extent, which the probe only changes for partly written
    # outputs
    rule = ProgramRule(
        kernel.spec,
        contracted_extents(kernel.spec, data),
        grade_eps(datatype),
        {renames.get(name, name): name for name in expected},
    )
    return inputs, Reference({renames.get(k, k): v for k, v in expected.items()}, rtol, atol, rule=rule)


def reference_sources(kernel_name: str) -> tuple[str, ...]:
    """The kernel's references an agent can read, which no example of a request may copy: the NumPy reference
    (``<module>_numpy.py``, when the kernel has one) and the C and C++ ``*_reference.<ext>`` staged in the agent's
    folder."""
    from hpcagent_bench.categories import Language as BenchLanguage
    from hpcagent_bench.harness.agent import starting_source
    from hpcagent_bench.spec import numpy_reference_path

    kernel = corpus_kernel(kernel_name)
    path = None if kernel is None else numpy_reference_path(kernel.spec.relative_path, kernel.spec.module_name)
    staged = tuple(starting_source(kernel_name, language) for language in (BenchLanguage.C, BenchLanguage.CPP))
    return staged if path is None else (path.read_text(), *staged)


def size_rung(preset: str) -> str:
    """The rung a session of the judge's ``preset`` token runs on: a fuzzed token (``XL+fuzz``, ``fuzzed``) draws its
    sizes around a rung, and a session measures on that rung."""
    from hpcagent_bench.plugin_api import parse_preset

    return str(parse_preset(preset).anchor.text)


def session_preset(preset: str) -> str:
    """The token a session of the judge's resolved ``preset`` starts from: ``resolve_preset`` leaves a fuzzed token
    as the bare ``fuzzed`` and moves its rung into the ``fuzz.anchor`` override, which a spawned session process does
    not see, so ``fuzzed`` gets that rung back (``L+fuzz``). Every other token is kept. Call it in the judge's
    process, as the bench reads the rung of a fuzzed run (``hpcagent_bench.harness.service.profile_size``)."""
    from hpcagent_bench import config
    from hpcagent_bench.categories import Preset
    from hpcagent_bench.plugin_api import FUZZ_SUFFIX

    if preset != Preset.FUZZED.text:
        return preset
    return f"{config.current().fuzz.anchor.text}+{FUZZ_SUFFIX}"


def required_kernel(name: str) -> CorpusKernel:
    """The corpus kernel ``name``.

    :raises LookupError: Tactics has no program of it."""
    kernel = corpus_kernel(name)
    if kernel is None:
        raise LookupError(f"{name!r} has no DaCe program Tactics can start from")
    return kernel


def distributed_arguments(short_name: str) -> frozenset[str]:
    """The arguments the bench splits over the ranks: its spec's ``mpi.arrays``. None for a kernel without them."""
    from hpcagent_bench.spec import load_spec

    arrays = load_spec(short_name).mpi.get("arrays") or {}
    assert isinstance(arrays, dict), "the spec keeps mpi.arrays by argument name"
    return frozenset(str(name) for name in arrays)


def bench_draw(
    setup: Setup, sizes: Mapping[str, int] | None = None
) -> tuple[CorpusKernel, dict[str, Any], dict[str, np.ndarray]]:
    """The bench's data at ``setup``'s preset as the generator returns it, and the program's inputs from it, each
    under the name the program gives it: no reference is run.

    :param sizes: As :func:`bench_data`'s."""
    from hpcagent_bench.categories import Preset
    from hpcagent_bench.frameworks.benchmark import Benchmark

    kernel = required_kernel(setup.kernel)
    data: dict[str, Any] = Benchmark(kernel.short_name).get_data(
        preset=Preset.parse(size_rung(setup.preset)), sizes=sizes
    )
    # the program names an argument the generator renamed by its new name; unmapped, it would run on zeros
    renames = kernel.renames()
    # a scalar argument (cloudsc's timestep ptsphy) is a 0-d array; dropping it would zero it
    inputs = {
        renames.get(key, key): np.asarray(value)
        for key, value in data.items()
        if isinstance(value, (np.ndarray, np.generic, int, float, complex))
    }
    return kernel, data, inputs


def with_closure(
    setup: Setup, session: Session, drawn: tuple[dict[str, np.ndarray], Reference]
) -> tuple[dict[str, np.ndarray], Reference]:
    """``drawn``, the bench's inputs and reference, with the program's closure arrays added to a copy of the inputs.
    The inputs are kept on ``session`` for kernel probes."""
    inputs, reference = drawn
    inputs = inputs | closure_inputs(required_kernel(setup.kernel).program(), session.sdfg)
    session.keep_bench_inputs(inputs)
    return inputs, reference


def session_data(setup: Setup, session: Session) -> tuple[dict[str, np.ndarray], Reference]:
    """The data ``session``'s whole program runs on. Binds the sizes that come from it. Only code that runs needs it,
    so a read never waits for the reference. Call it after canonicalization: that promotes a scalar input to a
    symbol."""
    inputs, reference = with_closure(setup, session, bench_data(setup))
    session.sizes = session.sizes | symbol_inputs(session.sdfg, inputs)
    keep_check_rung(setup, session)
    return inputs, reference


def keep_check_rung(setup: Setup, session: Session) -> None:
    """Keep the bench's inputs at :data:`CHECK_RUNG` and the sizes they bind on ``session``, where kernel probes check
    (no reference runs)."""
    kernel, _, inputs = bench_draw(setup.model_copy(update={"preset": CHECK_RUNG}))
    session.check_sizes = check_rung_sizes(kernel, session, inputs)
    session.keep_bench_inputs(inputs | closure_inputs(kernel.program(), session.sdfg))


def check_rung_sizes(kernel: CorpusKernel, session: Session, inputs: dict[str, np.ndarray]) -> dict[str, SymbolValue]:
    """:attr:`~tactics.session.Session.sizes` at :data:`CHECK_RUNG`: ``inputs`` decides, then the rung, and what
    neither names keeps the session's value."""
    return session.sizes | preset_sizes(kernel, CHECK_RUNG) | symbol_inputs(session.sdfg, inputs)


def check_data(setup: Setup, session: Session) -> CheckData:
    """What ``apply_moves`` checks its program on: the bench's data at :data:`CHECK_RUNG`, and the sizes it binds.
    The draw and its reference are made once per session (:attr:`~tactics.session.Session.check_draw`). The closure
    arrays and the sizes follow the program."""
    if session.check_draw is None:
        session.check_draw = bench_data(setup.model_copy(update={"preset": CHECK_RUNG}))
    inputs, reference = with_closure(setup, session, session.check_draw)
    return CheckData(inputs, reference, check_rung_sizes(required_kernel(setup.kernel), session, inputs))


def half_scaled(setup: Setup) -> ScaledSizes:
    """The bench's :func:`~hpcagent_bench.numerical_oracle.scaled_sizes` of ``setup``'s rung at :data:`HALF_FACTOR`:
    the scaled integer sizes (declared trip counts and config knobs keep their rung value), or the bench's reason
    the kernel is not scaled down."""
    # hpcagent_bench is the optional 'bench' extra: importing tactics must never load it, hence deferred
    from hpcagent_bench.numerical_oracle import scaled_sizes

    return scaled_sizes(required_kernel(setup.kernel).spec, size_rung(setup.preset), HALF_FACTOR)


def half_sizes(setup: Setup) -> dict[str, int]:
    """The integer sizes of ``setup``'s rung at half (:func:`half_scaled`).

    :raises ValueError: The bench refuses to scale this kernel down. Its reason is in the message. Measure
        correctness only (the default) or time this run's sizes (``measure="full"``) instead."""
    scaled = half_scaled(setup)
    if scaled.refusal:
        raise ValueError(
            f"the half measure needs scaled-down sizes: {scaled.refusal}; measure correctness only (the default) "
            'or time this run\'s sizes (measure="full")'
        )
    sizes: dict[str, int] = scaled.sizes
    return sizes


def half_availability(setup: Setup) -> str:
    """Whether ``measure=half`` is available for ``setup``'s kernel, and the bench's reason when it is not, from the
    manifest alone (no build, no probe), so every ``get_cpf`` answer, the call an agent starts with, says it. Empty
    when the kernel has no corpus kernel to judge."""
    if corpus_kernel(setup.kernel) is None:
        return ""
    scaled = half_scaled(setup)
    if scaled.refusal:
        return (
            f"measure=half: refused for this kernel ({scaled.refusal}); "
            "use the default measure correctness or measure=full"
        )
    return "measure=half: available for this kernel, at half this run's sizes"


def half_data(setup: Setup, session: Session) -> HalfBundle:
    """What a half ``get_performance`` measures: the bench's data at half the session's preset sizes, the reference
    over it, and the sizes it binds. The draw and its reference are made once per session
    (:attr:`~tactics.session.Session.half_draw`). The closure arrays and the sizes follow the program. A session that
    has not loaded its own data yet gets its check sizes here, so the kernels are probed under the oracle's time cap
    (:func:`~tactics.stages.kernel.bounded_probe`) on the first call too.

    :raises ValueError: The bench refuses to scale this kernel (:func:`half_sizes`)."""
    half = half_sizes(setup)
    if session.half_draw is None:
        session.half_draw = bench_data(setup, half)
    inputs, reference = with_closure(setup, session, session.half_draw)
    sizes = session.sizes | half | symbol_inputs(session.sdfg, inputs)
    if session.check_sizes is None:
        keep_check_rung(setup, session)
    return inputs, reference, sizes


def symbol_inputs(sdfg: dace.SDFG, inputs: dict[str, np.ndarray]) -> dict[str, SymbolValue]:
    """The numeric scalars ``initialize()`` returns that the program reads as symbols and never as data.
    Canonicalization promotes them to symbols and only sizes bind a symbol, so each becomes one, a float kept a float.
    The data's value wins over the preset's, since a preset may name a nominal count the data does not have, and the
    arrays take the data's size."""
    free = {str(s) for s in sdfg.free_symbols}
    return {
        name: value.item()
        for name, value in inputs.items()
        if name in free and value.ndim == 0 and numeric_scalar(value.dtype)
    }


def closure_inputs(program: DaceProgram, sdfg: dace.SDFG) -> dict[str, np.ndarray]:
    """The arrays ``program`` computed when it was parsed, which ``sdfg`` takes as arguments: DaCe evaluates a
    subscripted NumPy call on constants (cp2k_density_matrix_trs4's ``np.arange(3, dtype=np.int64)[None, :]``) once,
    at parse time, and passes the result in as a closure array. Only the program holds its value, and the bench's
    inputs do not name it: left out, it would be zero-filled with the outputs and the program would run on zeros.
    ``program`` must have been parsed (``to_sdfg``), as :func:`~tactics.server.started_session` does."""
    return {
        name: np.asarray(value)
        for name, value in program.__sdfg_closure__().items()
        if name in sdfg.arrays and isinstance(value, np.ndarray)
    }


def numeric_scalar(dtype: np.dtype) -> bool:
    """A bool, an integer or a float: the kinds a symbol takes (vexx_k's ``gamma_only`` flag becomes one)."""
    return np.issubdtype(dtype, np.bool_) or np.issubdtype(dtype, np.integer) or np.issubdtype(dtype, np.floating)
