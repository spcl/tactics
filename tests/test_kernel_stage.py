# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations take sizes (dace.float64[N, 2]), which are not classes.
# pyright: reportGeneralTypeIssues=false
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""Kernel optimization on five tiny kernels: the default kernel is a standalone CPF unit, its one C entry takes
CPF's argument order with the types ``ExternalCall`` declares, ``lib<kernel>.a`` defines that entry, and every
built kernel matches its NumPy oracle."""

import json
import os
import re
import signal
import subprocess
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import dace
import numpy as np
import pytest
from dace.codegen.common import get_gpu_backend
from dace.frontend.python.parser import DaceProgram
from dace.libraries.sort.nodes.scatter_conflict_check import (
    INPUT_CONNECTOR_NAME,
    OUTPUT_CONNECTOR_NAME,
    SCRATCH_CONNECTOR_NAME,
    ScatterConflictCheck,
)
from dace.libraries.standard.nodes.external_call import ExternalCall
from helpers import compile_linked_program, extern_declaration_and_call, lower_nests_to_external_call, validate_kernel
from hpcagent_bench.harness.timer_audit import refused_imports

import tactics.build.sdfg as build_sdfg
import tactics.stages.kernel as kernel_stage
from tactics.answer_models import Device
from tactics.build import toolchain
from tactics.build.arena import DeviceCall, DeviceResult, make_inputs
from tactics.build.flags import FpMode
from tactics.build.grading import Expected
from tactics.build.isolation import Failure, Result, run_isolated, run_spawned
from tactics.build.toolchain import COMPILE_TIMEOUT_S, SymbolValue, needed_libraries, raw_signature, split_params
from tactics.corpus.translate import Prepared, prepare
from tactics.ir.extract import Boundary
from tactics.paths import REPO_ROOT
from tactics.stages.canonicalize import Targets, canonicalize, fuse_and_finish
from tactics.stages.expand import gpu_backend
from tactics.stages.kernel import (
    CPU_FORM,
    GPU_FORMS,
    KILLED_REASON,
    KernelForm,
    KernelNumbers,
    KernelSource,
    KernelVerdict,
    Probe,
    Workload,
    bounded_probe,
    build_cpu_library,
    build_cuda_library,
    build_hip_library,
    build_kernel_library,
    checked_probe,
    cpu_runtime_libraries,
    cuda_runtime_libraries,
    full_probe,
    gpu_schedule,
    hip_runtime_libraries,
    kernel_runtime_libraries,
    kernel_text,
    measure_kernel,
    measure_on_gpu,
    schedule_kernel,
    split_kernel_text,
    unspecified_outputs,
    use_kernel_library,
)
from tactics.stages.placement import default_devices, device_copies, insert_copies
from tactics.stages.variants import device_variants

N = dace.symbol("N")
M = dace.symbol("M")


@dace.program
def vadd(b: dace.float64[N], c: dace.float64[N], a: dace.float64[N]) -> None:
    for i in dace.map[0:N]:
        a[i] = b[i] + c[i]


@dace.program
def stencil_row_sum(a: dace.float64[M, N], r: dace.float64[M]) -> None:
    for i in dace.map[0:M]:
        acc = 0.0
        for j in range(1, N - 1):
            acc = acc + (0.25 * a[i, j - 1] + 0.5 * a[i, j] + 0.25 * a[i, j + 1])
        r[i] = acc


@dace.program
def axpy_in_place(a: dace.float64[N], b: dace.float64[N]) -> None:
    for i in dace.map[0:N]:
        a[i] = a[i] * 2.0 + b[i]


@dace.program
def scaled(alpha: dace.float64, x: dace.float64[N], y: dace.float64[N]) -> None:
    for i in dace.map[0:N]:
        y[i] = alpha * x[i]


@dace.program
def scaled_by_cell(alpha: dace.float64[1], x: dace.float64[N], y: dace.float64[N]) -> None:
    for i in dace.map[0:N]:
        y[i] = alpha[0] * x[i]


@dace.program
def scattered(x: dace.float64[N], idx: dace.int64[N], h: dace.float64[M]) -> None:
    for i in dace.map[0:N]:
        h[idx[i]] += x[i]


@dace.program
def gathered(x: dace.float64[N], cols: dace.int64[M], y: dace.float64[M]) -> None:
    for i in dace.map[0:M]:
        y[i] = x[cols[i]]


KERNELS = [vadd, stencil_row_sum, axpy_in_place, scaled, scaled_by_cell]
KERNEL_IDS = ["vadd", "stencil_row_sum", "axpy_in_place", "scaled", "scaled_by_cell"]
#: Extents off any vector width, so a compiler's remainder loop runs too.
KERNEL_SIZES = [{"N": 1037}, {"M": 13, "N": 67}, {"N": 1037}, {"N": 1037}, {"N": 1037}]
#: The ULPs of its dtype a reassociated reduction may miss the sequential sum by, relative to its largest value.
REDUCTION_ULPS = 4
#: DT_NEEDED soname stems of the OpenMP runtimes a library can name.
OPENMP_RUNTIME_STEMS = ("libgomp", "libomp", "libiomp5")
ENTRY_DEFINITION = re.compile(r'^extern "C" void (\w+)\s*\([^)]*\)\s*\{', re.MULTILINE)


class MaxDiff(Result):
    maxdiff: float


def lowered_kernel(program: DaceProgram) -> tuple[dace.SDFG, ExternalCall, Boundary]:
    """``program`` through stages 1-3: ``(parent SDFG, its one ExternalCall, that kernel's Boundary)``."""
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg, Targets())
    fuse_and_finish(sdfg, Targets())
    lowered = lower_nests_to_external_call(sdfg)
    assert len(lowered) == 1, [ext.name for ext, _ in lowered]
    ext, boundary = lowered[0]
    return sdfg, ext, boundary


def gpu_lowered_kernel(
    program: DaceProgram, on_device: tuple[str, ...] = ()
) -> tuple[dace.SDFG, ExternalCall, Boundary]:
    """``program`` through stages 1-4 for a GPU target; ``on_device`` names inputs the program keeps in GPU memory."""
    sdfg = program.to_sdfg(simplify=True)
    canonicalize(sdfg, Targets(gpu=True))
    fuse_and_finish(sdfg, Targets(gpu=True))
    for name in on_device:
        sdfg.arrays[name].storage = dace.StorageType.GPU_Global
    ((ext, boundary),) = lower_nests_to_external_call(sdfg)
    insert_copies(sdfg, default_devices(sdfg, Targets(gpu=True)))
    return sdfg, ext, boundary


def split_decl(decl: str) -> tuple[str, str]:
    """``(type, name)`` of one C parameter declaration, qualifiers other than ``const`` dropped."""
    text = " ".join(re.sub(r"\b__restrict__\b", "", decl).split()).replace(" *", "*")
    name = re.split(r"[\s*]+", text)[-1]
    return text[: text.rfind(name)].strip(), name


def parenthesized(prototype: str) -> str:
    """What the first parentheses of ``prototype`` hold: its parameter list."""
    found = re.search(r"\((.*)\)", prototype)
    assert found is not None, f"no parameter list in {prototype!r}"
    return found.group(1)


def openmp_runtime_stems(shared: Path) -> list[str]:
    return [name.split(".so")[0] for name in needed_libraries(shared) if name.split(".so")[0] in OPENMP_RUNTIME_STEMS]


def entry_params(src: KernelSource) -> list[tuple[str, str]]:
    return [split_decl(p) for p in split_params(raw_signature(src.unit.read_text(), src.symbol))]


@pytest.mark.parametrize("program", KERNELS, ids=KERNEL_IDS)
def test_the_default_kernel_is_a_standalone_cpf_unit(tmp_path: Path, program: DaceProgram) -> None:
    """The unit builds with a bare compiler: no DaCe header, no DaCe runtime entry, and the boundary SDFG the
    extraction produced stays untouched, since stages 4 and 5 may schedule it again."""
    _, ext, boundary = lowered_kernel(program)
    before = boundary.standalone_sdfg.to_json()

    src = schedule_kernel(ext, boundary, tmp_path)

    text = src.unit.read_text()
    assert not re.search(r'#include\s*[<"]dace/', text)
    assert "__dace_" not in text
    assert "dace::" not in text
    assert boundary.standalone_sdfg.to_json() == before


def test_the_cpu_kernel_renders_the_unspecialized_form_so_a_scatter_sums_with_atomics(tmp_path: Path) -> None:
    """Tactics renders a kernel without DaCe's CPU specialization: the moves are its only rewrites. A scatter
    reduction stays the canonical form's WCR, which CPF renders as one atomic update per iteration of one parallel
    loop; the specialized form range-privatizes ``h`` per thread, with barriers between its phases."""
    _, ext, boundary = lowered_kernel(scattered)

    text = schedule_kernel(ext, boundary, tmp_path).unit.read_text()

    assert "#pragma omp atomic update" in text
    assert "#pragma omp parallel for" in text
    assert "omp barrier" not in text


def test_the_gpu_schedule_puts_every_argument_array_on_the_device_and_copies_nothing() -> None:
    """The kernel takes device pointers, so the whole kernel moves to the device and places no copy of its own."""
    _, _, boundary = lowered_kernel(vadd)

    sdfg = gpu_schedule(boundary)

    arguments = [desc for desc in sdfg.arrays.values() if not desc.transient]
    maps = [node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, dace.nodes.MapEntry)]
    assert len(arguments) == 3
    assert all(desc.storage == dace.StorageType.GPU_Global for desc in arguments)
    assert any(entry.map.schedule == dace.ScheduleType.GPU_Device for entry in maps)
    assert device_copies(sdfg) == []


@pytest.mark.parametrize("program", [vadd, scaled], ids=["vadd", "scaled"])
def test_a_gpu_kernel_is_a_host_and_a_device_unit_whose_entry_matches_the_external_call_prototype(
    tmp_path: Path, program: DaceProgram
) -> None:
    """After stage 4 places the kernel on the GPU, stage 5 renders the GPU language with the same entry the parent
    calls: the host unit holds the entry, the device unit the kernels and the launchers the entry calls."""
    api = gpu_backend()
    suffix = GPU_FORMS[api].suffix
    sdfg, ext, boundary = gpu_lowered_kernel(program)
    src = schedule_kernel(ext, boundary, tmp_path)
    use_kernel_library(ext, tmp_path / "unused.a", src, [])

    proto, _ = extern_declaration_and_call(ext, next(s for s in sdfg.states() if ext in s.nodes()))

    text = src.unit.read_text()
    assert (src.device, src.unit.suffix) == ("gpu", suffix)
    assert ENTRY_DEFINITION.findall(text) == [ext.name] and text.count('extern "C"') == 1
    assert "__global__" not in text and "__dace_" not in text
    assert src.device_unit is not None and src.device_unit.name == f"{src.name}_device{suffix}"
    device_text = src.device_unit.read_text()
    assert "__global__" in device_text and f"{api}LaunchKernel(" in device_text
    launchers = set(re.findall(r"\b(__cpf_runkernel_\w+)\(", text))
    assert launchers and all(re.search(rf"\bvoid {name}\(", device_text) for name in launchers)
    assert src.units == [src.unit, src.device_unit]
    declared = [split_decl(p) for p in split_params(parenthesized(proto))]
    assert declared == entry_params(src)


def test_a_length_one_device_array_input_is_a_device_pointer_in_the_prototype(tmp_path: Path) -> None:
    sdfg, ext, boundary = gpu_lowered_kernel(scaled_by_cell, on_device=("alpha",))
    src = schedule_kernel(ext, boundary, tmp_path)
    use_kernel_library(ext, tmp_path / "unused.a", src, [])

    proto, _ = extern_declaration_and_call(ext, next(s for s in sdfg.states() if ext in s.nodes()))

    assert proto == (
        'extern "C" void extcall_0(const double * __restrict__ alpha, const double * __restrict__ x, '
        "double * __restrict__ y, int64_t N);"
    )
    assert [split_decl(p) for p in split_params(parenthesized(proto))] == entry_params(src)


def test_the_unit_defines_one_entry_in_cpf_order_not_manifest_order(tmp_path: Path) -> None:
    """The entry takes CPF's order (arrays by name, then scalars by name). For ``vadd`` the output ``a``
    sorts before the inputs, so the manifest's role order differs -- binding by it would swap same-typed
    pointers silently."""
    _, ext, boundary = lowered_kernel(vadd)

    src = schedule_kernel(ext, boundary, tmp_path)

    assert ENTRY_DEFINITION.findall(src.unit.read_text()) == [ext.name]
    assert [name for _, name in entry_params(src)] == src.abi_order == ["a", "b", "c", "N"]
    assert src.abi_order != list(ext.abi_order)  # stage 3 records the manifest's role order
    assert src.symbol == ext.name


@pytest.mark.parametrize("program", [vadd, scaled], ids=["vadd", "scaled"])
def test_the_entry_declares_each_parameter_as_the_external_call_prototype_does(
    tmp_path: Path, program: DaceProgram
) -> None:
    """C linkage matches on the name alone, so a prototype/definition type mismatch links cleanly and
    corrupts the call: an ``int`` symbol must arrive as the ``int64_t`` the parent declares, an array as a
    pointer, and the read-only scalar ``alpha`` by value."""
    sdfg, ext, boundary = lowered_kernel(program)
    src = schedule_kernel(ext, boundary, tmp_path)
    use_kernel_library(ext, tmp_path / "unused.a", src, [])

    proto, _ = extern_declaration_and_call(ext, next(s for s in sdfg.states() if ext in s.nodes()))

    declared = [split_decl(p) for p in split_params(parenthesized(proto))]
    assert declared == entry_params(src)


def test_a_read_only_scalar_input_crosses_the_boundary_by_value(tmp_path: Path) -> None:
    """``alpha`` is a Scalar in the program, so the prototype takes its value and the call passes it."""
    sdfg, ext, boundary = lowered_kernel(scaled)
    src = schedule_kernel(ext, boundary, tmp_path)
    use_kernel_library(ext, tmp_path / "unused.a", src, [])

    proto, call = extern_declaration_and_call(ext, next(s for s in sdfg.states() if ext in s.nodes()))

    assert (
        proto
        == 'extern "C" void extcall_0(const double * __restrict__ x, double * __restrict__ y, int64_t N, double alpha);'
    )
    assert call == "extcall_0(_in_x, _out_y, N, _in_alpha);"


@pytest.mark.e2e
def test_the_program_hands_a_length_one_host_array_to_the_kernel_as_a_pointer_to_its_element(tmp_path: Path) -> None:
    """``alpha`` is a length-1 array in host memory: the prototype takes it by pointer, as the entry does, the call
    passes the address of the parent's copy of its element, and the program's output matches NumPy."""
    sdfg, ext, boundary = lowered_kernel(scaled_by_cell)
    src = schedule_kernel(ext, boundary, tmp_path / "gen")
    archive = build_kernel_library(src, "g++", None, tmp_path / "lib")
    use_kernel_library(ext, archive, src, kernel_runtime_libraries(src, "g++"))

    proto, call = extern_declaration_and_call(ext, next(s for s in sdfg.states() if ext in s.nodes()))

    assert proto == (
        'extern "C" void extcall_0(const double * __restrict__ alpha, const double * __restrict__ x, '
        "double * __restrict__ y, int64_t N);"
    )
    assert call == "extcall_0(&_in_alpha, _in_x, _out_y, N);"
    assert [split_decl(p) for p in split_params(parenthesized(proto))] == entry_params(src)
    sdfg.expand_library_nodes()
    compiled = compile_linked_program(sdfg, tmp_path / "parent")
    x = np.random.default_rng(0).random(1037)

    def run() -> MaxDiff:
        y = np.zeros_like(x)
        compiled(alpha=np.array([0.75]), x=x, y=y, N=x.size)
        return MaxDiff(maxdiff=float(np.abs(y - 0.75 * x).max()))

    assert run_isolated(run, MaxDiff) == MaxDiff(maxdiff=0.0)


@pytest.mark.e2e
def test_the_archive_defines_the_entry_once_and_no_dace_runtime(tmp_path: Path) -> None:
    _, ext, boundary = lowered_kernel(vadd)
    src = schedule_kernel(ext, boundary, tmp_path / "gen")

    archive = build_kernel_library(src, "g++", None, tmp_path / "lib")

    assert archive == tmp_path / "lib" / f"lib{ext.name}.a"
    members = subprocess.run(["ar", "t", str(archive)], capture_output=True, text=True, check=True).stdout.split()
    assert members == [f"{ext.name}.o"]
    defined = subprocess.run(["nm", "--defined-only", str(archive)], capture_output=True, text=True, check=True).stdout
    assert re.findall(rf"^\S+ T ({re.escape(ext.name)})$", defined, re.MULTILINE) == [ext.name]
    assert "__dace_" not in defined and "__program_" not in defined


def strict_verdict(tmp_path: Path, program: DaceProgram, sizes: dict[str, int]) -> KernelVerdict:
    """The shipped entry on seeded inputs, forked, against the kernel's NumPy reference at the strict rung."""
    _, ext, boundary = lowered_kernel(program)
    src = schedule_kernel(ext, boundary, tmp_path / "gen")
    archive = build_kernel_library(src, "g++", None, tmp_path / "lib")
    return validate_kernel(archive, src, prepare(boundary, ext.name), sizes, reps=3)


# Reproducer: a seeded index array longer than the array it subscripts made the uncapped oracle raise and fail the
# whole get_performance call (tactics/stages/kernel.py full_probe; minife and edge_laplacian, T50-44).
def test_an_oracle_that_raises_on_seeded_inputs_leaves_the_kernel_unchecked(monkeypatch: pytest.MonkeyPatch) -> None:
    _, ext, boundary = lowered_kernel(gathered)
    seeded = make_inputs

    def past_x(
        boundary: Boundary,
        sizes: Mapping[str, SymbolValue],
        seed: int = 0,
        bench: Sequence[Mapping[str, np.ndarray]] = (),
    ) -> dict[str, np.ndarray]:
        """The seeded inputs with ``cols`` past ``x``, as the fill before spcl/tactics#136 drew it."""
        inputs = seeded(boundary, sizes, seed, bench)
        inputs["cols"] = np.arange(inputs["cols"].size, dtype=inputs["cols"].dtype)
        return inputs

    monkeypatch.setattr(kernel_stage, "make_inputs", past_x)

    probe = full_probe(prepare(boundary, ext.name), boundary, {"N": 4, "M": 64})

    assert probe.unchecked.startswith("its oracle did not finish (IndexError: ")
    assert probe.unchecked.endswith("the whole program checks it")
    assert probe.oracle == {} and probe.checked is probe.timed
    assert verdict_of_unchecked(probe).unchecked == probe.unchecked, "the kernel goes unchecked, not failed"


def verdict_of_unchecked(probe: Probe) -> KernelVerdict:
    """:func:`measure_kernel` on a probe that names why it is unchecked: it never builds or runs the kernel."""
    return measure_kernel(Path("never-built.a"), cast("KernelSource", None), probe, reps=1, fp_mode=FpMode.STRICT_IEEE)


#: The kernels without a reduction: the strict rung evaluates them in the oracle's order.
ORDERED = [(p, s, k) for p, s, k in zip(KERNELS, KERNEL_SIZES, KERNEL_IDS, strict=True) if p is not stencil_row_sum]


@pytest.mark.e2e
@pytest.mark.parametrize("program, sizes", [(p, s) for p, s, _ in ORDERED], ids=[k for _, _, k in ORDERED])
def test_the_built_kernel_matches_its_numpy_oracle_bit_for_bit(
    tmp_path: Path, program: DaceProgram, sizes: dict[str, int]
) -> None:
    """At the strict rung a kernel without a reduction matches its oracle exactly; the in-place kernel is restored
    before every timed rep."""
    verdict = strict_verdict(tmp_path, program, sizes)

    assert verdict.error == "", verdict.error
    assert verdict.ok and verdict.md_rel == 0.0, verdict
    assert verdict.time_us > 0.0


@pytest.mark.e2e
def test_a_reduction_kernel_matches_its_oracle_within_the_dtype_floor(tmp_path: Path) -> None:
    """A row sum is an OpenMP simd reduction, which may reassociate the sum even at the strict rung (floating-point
    reordering is allowed on reductions): it matches the sequential oracle within one ULP of its dtype, not bit for
    bit."""
    verdict = strict_verdict(tmp_path, stencil_row_sum, {"M": 13, "N": 67})

    assert verdict.error == "", verdict.error
    assert verdict.ok and verdict.md_rel <= np.finfo(np.float64).eps * REDUCTION_ULPS, verdict
    assert verdict.time_us > 0.0


GPU_KERNELS = [(vadd, ()), (scaled, ()), (scaled_by_cell, ("alpha",))]

#: Per DaCe GPU backend: the device runtime's soname prefix and its link flag.
DEVICE_RUNTIME = {"cuda": ("libcudart", "-lcudart"), "hip": ("libamdhip64", "-lamdhip64")}


@pytest.mark.gpu
@pytest.mark.parametrize("program, on_device", GPU_KERNELS, ids=["vadd", "scaled_by_value", "alpha_on_device"])
def test_a_built_gpu_kernel_matches_its_numpy_oracle_bit_for_bit(
    tmp_path: Path, program: DaceProgram, on_device: tuple[str, ...]
) -> None:
    """Device buffers for the arrays, a by-value scalar, and a length-1 device array all reach the GPU kernel,
    built by nvcc or hipcc at the strict rung."""
    _, ext, boundary = gpu_lowered_kernel(program, on_device)
    src = schedule_kernel(ext, boundary, tmp_path / "gen")
    strict = next(v for v in device_variants(Device.GPU) if v.fp_mode == "strict-ieee")
    archive = build_kernel_library(src, strict.compiler, list(strict.flags), tmp_path / "lib")
    prep = prepare(boundary, ext.name)

    verdict = validate_kernel(archive, src, prep, {"N": 1037}, reps=3)

    assert verdict.error == "", verdict.error
    assert verdict.ok and verdict.md_rel == 0.0, verdict
    assert verdict.time_us > 0.0


@pytest.mark.e2e
@pytest.mark.parametrize("compiler", ["g++", "clang++"])
def test_a_cpu_kernel_library_links_libomp_as_its_only_openmp_runtime(tmp_path: Path, compiler: str) -> None:
    """Whichever compiler builds the kernel, its library names libomp, the process's one OpenMP runtime."""
    _, ext, boundary = lowered_kernel(vadd)
    src = schedule_kernel(ext, boundary, tmp_path / "gen")

    archive = build_kernel_library(src, compiler, None, tmp_path / "lib")

    assert openmp_runtime_stems(archive.with_suffix(".so")) == ["libomp"]


@pytest.mark.gpu
def test_a_gpu_kernel_library_links_its_device_runtime_and_no_foreign_openmp_runtime(tmp_path: Path) -> None:
    _, ext, boundary = gpu_lowered_kernel(vadd)
    src = schedule_kernel(ext, boundary, tmp_path / "gen")
    strict = next(v for v in device_variants(Device.GPU) if v.fp_mode == "strict-ieee")

    archive = build_kernel_library(src, strict.compiler, list(strict.flags), tmp_path / "lib")

    shared = archive.with_suffix(".so")
    soname, _ = DEVICE_RUNTIME[get_gpu_backend()]
    assert any(name.startswith(f"{soname}.so") for name in needed_libraries(shared))
    assert [stem for stem in openmp_runtime_stems(shared) if stem != "libomp"] == []


# Reproducer (never remove): CUB's header-only NVTX put dlopen and dlsym into every GPU kernel library, which the
# judge's timer audit refuses (timer_tampering), so no finalized GPU program graded correct.
@pytest.mark.gpu
def test_a_gpu_kernel_library_imports_nothing_the_judges_timer_audit_refuses(tmp_path: Path) -> None:
    _, ext, boundary = gpu_lowered_kernel(vadd)
    src = schedule_kernel(ext, boundary, tmp_path / "gen")
    strict = next(v for v in device_variants(Device.GPU) if v.fp_mode == "strict-ieee")

    archive = build_kernel_library(src, strict.compiler, list(strict.flags), tmp_path / "lib")

    assert refused_imports(archive.with_suffix(".so")) == []


class ScaledRun(Result):
    maxdiff: float
    program: str


def run_scaled_by_cell_on_device(folder: str) -> ScaledRun:
    """The program of ``scaled_by_cell`` linking its GPU kernel, built and run with ``alpha`` in device memory."""
    import cupy  # the optional GPU array library, needed only where a GPU runs this test

    tmp_path = Path(folder)
    sdfg, ext, boundary = gpu_lowered_kernel(scaled_by_cell, on_device=("alpha",))
    src = schedule_kernel(ext, boundary, tmp_path / "gen")
    strict = next(v for v in device_variants(Device.GPU) if v.fp_mode == "strict-ieee")
    archive = build_kernel_library(src, strict.compiler, list(strict.flags), tmp_path / "lib")
    use_kernel_library(ext, archive, src, kernel_runtime_libraries(src, strict.compiler))
    sdfg.expand_library_nodes()
    compiled = compile_linked_program(sdfg, tmp_path / "parent")
    x = np.random.default_rng(0).random(1037)
    y = np.zeros_like(x)
    compiled(alpha=cupy.asarray([0.75]), x=x, y=y, N=x.size)
    return ScaledRun(maxdiff=float(np.abs(y - 0.75 * x).max()), program=str(compiled._lib._library_filename))


@pytest.mark.gpu
def test_the_program_hands_a_length_one_device_array_to_the_gpu_kernel_as_a_device_pointer(tmp_path: Path) -> None:
    """The program calls the linked GPU kernel with ``alpha`` still in device memory. A host address in that
    slot reads garbage or faults, so the program's output is compared with NumPy, in a spawned interpreter: a CUDA
    context made by an earlier test of this process does not survive a fork."""
    result = run_spawned(run_scaled_by_cell_on_device, str(tmp_path), ScaledRun)

    assert isinstance(result, ScaledRun), result
    assert result.maxdiff == 0.0
    program = Path(result.program)
    soname, _ = DEVICE_RUNTIME[get_gpu_backend()]
    assert any(name.startswith(f"{soname}.so") for name in needed_libraries(program))
    assert [stem for stem in openmp_runtime_stems(program) if stem != "libomp"] == []


def recorded_links(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Every command the build runs from now on, still run for real: a spy at the subprocess edge."""
    commands: list[list[str]] = []
    real_run = toolchain.run

    def record(cmd: list[str], timeout: float | None = COMPILE_TIMEOUT_S) -> None:
        commands.append(list(cmd))
        real_run(cmd, timeout)

    monkeypatch.setattr(build_sdfg, "run", record)
    return commands


def shared_link(commands: list[list[str]], shared: Path) -> list[str]:
    """The command that linked ``shared``."""
    (link,) = [cmd for cmd in commands if "-shared" in cmd and cmd[-1] == str(shared)]
    return link


@pytest.mark.e2e
def test_the_kernel_link_passes_as_needed_before_its_libraries(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    _, ext, boundary = lowered_kernel(vadd)
    src = schedule_kernel(ext, boundary, tmp_path / "gen")
    commands = recorded_links(monkeypatch)

    archive = build_kernel_library(src, "g++", None, tmp_path / "lib")

    link = shared_link(commands, archive.with_suffix(".so"))
    libraries = [i for i, arg in enumerate(link) if arg.startswith("-l")]
    assert libraries and "-Wl,--as-needed" in link
    assert link.index("-Wl,--as-needed") < min(libraries)


@pytest.mark.gpu
def test_the_gpu_kernel_link_passes_as_needed_before_its_device_runtime(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, ext, boundary = gpu_lowered_kernel(vadd)
    src = schedule_kernel(ext, boundary, tmp_path / "gen")
    strict = next(v for v in device_variants(Device.GPU) if v.fp_mode == "strict-ieee")
    commands = recorded_links(monkeypatch)

    archive = build_kernel_library(src, strict.compiler, list(strict.flags), tmp_path / "lib")

    link = shared_link(commands, archive.with_suffix(".so"))
    _, runtime = DEVICE_RUNTIME[get_gpu_backend()]
    assert "-Wl,--as-needed" in link and runtime in link
    assert link.index("-Wl,--as-needed") < link.index(runtime)


#: Creates this process's device context, then validates a GPU kernel from the same process. A measurement run
#: in a child forked from a device-initialized parent fails (CUDA status 3, not initialized).
DEVICE_INITIALIZED_PARENT = """import ctypes
import json
import os
import sys
from pathlib import Path

import dace
from hpcagent_bench.harness.timer_audit import refused_imports
from helpers import extern_declaration_and_call

from dace.codegen.common import get_gpu_backend
from tactics.build.toolchain import Backend, discover_device_toolchains
from tactics.corpus.translate import prepare
from tactics.answer_models import Device
from tactics.stages.kernel import (build_kernel_library, schedule_kernel)
from helpers import validate_kernel
from tactics.stages.canonicalize import Targets, canonicalize
from tactics.stages.placement import default_devices, insert_copies
from tactics.stages.canonicalize import fuse_and_finish
from helpers import lower_nests_to_external_call
from tactics.stages.variants import device_variants

N = dace.symbol("N")


@dace.program
def vadd(b: dace.float64[N], c: dace.float64[N], a: dace.float64[N]):
    for i in dace.map[0:N]:
        a[i] = b[i] + c[i]


if __name__ == "__main__":
    out = Path(sys.argv[1])
    if get_gpu_backend() == "hip":
        runtime = ctypes.CDLL(os.path.join(discover_device_toolchains(Backend.HIP)[0].runtime_dir, "libamdhip64.so"))
        status = runtime.hipFree(ctypes.c_void_p(0))
    else:
        runtime = ctypes.CDLL(os.path.join(discover_device_toolchains(Backend.CUDA)[0].runtime_dir, "libcudart.so"))
        status = runtime.cudaFree(ctypes.c_void_p(0))
    sdfg = vadd.to_sdfg(simplify=True)
    canonicalize(sdfg, Targets(gpu=True))
    fuse_and_finish(sdfg, Targets(gpu=True))
    ((ext, boundary),) = lower_nests_to_external_call(sdfg)
    insert_copies(sdfg, default_devices(sdfg, Targets(gpu=True)))
    strict = next(v for v in device_variants(Device.GPU) if v.fp_mode == "strict-ieee")
    src = schedule_kernel(ext, boundary, out / "gen")
    archive = build_kernel_library(src, strict.compiler, list(strict.flags), out / "lib")
    verdict = validate_kernel(archive, src, prepare(boundary, ext.name), {"N": 1037}, reps=2)
    print(json.dumps({"init_status": status, "error": verdict.error, "ok": verdict.ok, "md_rel": verdict.md_rel}))
"""


@pytest.mark.gpu
def test_a_gpu_kernel_measures_correctly_after_its_process_created_a_device_context(tmp_path: Path) -> None:
    """A device context does not survive fork, so the measurement must not run in a child forked from a process
    that already used the GPU. A fresh interpreter keeps this test's context out of the rest of the suite."""
    script = tmp_path / "device_initialized_parent.py"
    script.write_text(DEVICE_INITIALIZED_PARENT)
    env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(REPO_ROOT), *sys.path])}

    run = subprocess.run(
        [sys.executable, str(script), str(tmp_path)], capture_output=True, text=True, env=env, timeout=900
    )

    assert run.returncode == 0, run.stderr[-3000:]
    report = json.loads(run.stdout.strip().splitlines()[-1])
    assert report == {"init_status": 0, "error": "", "ok": True, "md_rel": 0.0}


def test_a_cpu_kernel_is_one_unit(tmp_path: Path) -> None:
    _, ext, boundary = lowered_kernel(vadd)

    src = schedule_kernel(ext, boundary, tmp_path)

    assert src.device_unit is None and src.units == [src.unit]
    assert kernel_text(src) == src.unit.read_text()


def test_a_gpu_kernel_text_round_trips_through_its_two_units(tmp_path: Path) -> None:
    """An agent reads a GPU kernel as one text and writes it back; the marker line is the only seam."""
    _, ext, boundary = gpu_lowered_kernel(vadd)
    src = schedule_kernel(ext, boundary, tmp_path)

    host, device = split_kernel_text(kernel_text(src))

    assert src.device_unit is not None
    assert (host, device) == (src.unit.read_text(), src.device_unit.read_text())
    assert split_kernel_text(src.unit.read_text()) == (src.unit.read_text(), None)


def test_the_cuda_archive_compiles_every_unit_into_one_library(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A device unit left out of the build leaves the launcher the host unit calls undefined in the library."""
    commands: list[list[str]] = []
    linked: list[list[Path]] = []
    monkeypatch.setattr(build_sdfg, "run", commands.append)
    monkeypatch.setattr(build_sdfg, "device_link_flags", lambda backend, compiler: [])
    monkeypatch.setattr(build_sdfg, "archive_and_link", lambda objs, *rest: linked.append(list(objs)))
    units = [tmp_path / "k.cu", tmp_path / "k_device.cu"]

    archive, shared = tmp_path / "out" / "libk.a", tmp_path / "out" / "libk.so"
    build_sdfg.build_device_archive(units, archive, shared, "nvcc", ["-O2"], [], toolchain.Backend.CUDA)

    assert [cmd[cmd.index("-c") + 1] for cmd in commands] == [str(u) for u in units]
    assert linked == [[tmp_path / "out" / "k.o", tmp_path / "out" / "k_device.o"]]


def scatter_check_sdfg(nested: bool) -> dace.SDFG:
    """A ``ScatterConflictCheck`` writing its flag into ``flag`` and its tag scratch into ``owner``, at the top level
    or inside a nested SDFG whose connectors carry other names."""
    inner_names = ("i", "f", "o") if nested else ("idx", "flag", "owner")
    body = dace.SDFG("check_body" if nested else "check")
    for name, shape in zip(inner_names, ([dace.symbol("N")], [1], [dace.symbol("M")]), strict=True):
        body.add_array(name, shape, dace.int64)
    state = body.add_state("check")
    node = ScatterConflictCheck("check")
    node.add_out_connector(SCRATCH_CONNECTOR_NAME)
    state.add_node(node)
    idx, flag, owner = inner_names
    state.add_edge(state.add_read(idx), None, node, INPUT_CONNECTOR_NAME, dace.Memlet(f"{idx}[0:N]"))
    state.add_edge(node, OUTPUT_CONNECTOR_NAME, state.add_write(flag), None, dace.Memlet(f"{flag}[0]"))
    state.add_edge(node, SCRATCH_CONNECTOR_NAME, state.add_write(owner), None, dace.Memlet(f"{owner}[0:M]"))
    if not nested:
        return body
    sdfg = dace.SDFG("check")
    for name, shape in (("idx", [dace.symbol("N")]), ("flag", [1]), ("owner", [dace.symbol("M")])):
        sdfg.add_array(name, shape, dace.int64)
    outer = sdfg.add_state("outer")
    call = outer.add_nested_sdfg(body, inputs={"i"}, outputs={"f", "o"})
    outer.add_edge(outer.add_read("idx"), None, call, "i", dace.Memlet("idx[0:N]"))
    outer.add_edge(call, "f", outer.add_write("flag"), None, dace.Memlet("flag[0]"))
    outer.add_edge(call, "o", outer.add_write("owner"), None, dace.Memlet("owner[0:M]"))
    return sdfg


# Reproducer: a ScatterConflictCheck's tag scratch graded against zeros failed a correct kernel (T48-42, ilu0 CPU)
@pytest.mark.parametrize("nested", [False, True])
def test_a_scatter_checks_tag_scratch_is_not_graded(nested: bool) -> None:
    sdfg = scatter_check_sdfg(nested)
    boundary = Boundary(
        inputs=["idx"], outputs=["flag", "owner"], symbols=["N", "M"], nsdfg_node=None, state=None, standalone_sdfg=sdfg
    )
    assert unspecified_outputs(boundary) == ["owner"]
    sizes = {"N": 4, "M": 4}
    workload = Workload({"idx": np.arange(4, dtype=np.int64)}, sizes)
    oracle = {"flag": np.zeros(1, dtype=np.int64), "owner": np.zeros(4, dtype=np.int64)}
    probe = checked_probe(boundary, workload, workload, oracle)
    assert list(probe.expected.outputs) == ["flag"]


def make_source(tmp_path: Path) -> KernelSource:
    """A CPU kernel source whose boundary names one array; the tests stub out every build and call."""
    unit = tmp_path / "k.cpp"
    unit.write_text("void k(double *a) { (void)a; }\n")
    boundary = Boundary(
        inputs=["a"],
        outputs=["a"],
        symbols=[],
        nsdfg_node=None,
        state=None,
        standalone_sdfg=dace.SDFG("cleanup_probe"),
    )
    return KernelSource(name="k", unit=unit, abi_order=["a"], boundary=boundary, device=Device.CPU)


def make_probe() -> Probe:
    """A probe checked at smaller sizes than its timed sizes, with an empty oracle the stubbed measures ignore."""
    return Probe(timed=Workload(inputs={}, sizes={}), checked=Workload(inputs={}, sizes={}), oracle={})


def stub_form(
    measure: Callable[
        [Path, KernelSource, dict[str, np.ndarray], Expected | None, Mapping[str, SymbolValue], int],
        KernelNumbers | Failure,
    ],
) -> KernelForm:
    """A kernel form that only measures, with ``measure``."""
    return KernelForm(
        language="c",
        suffix=".c",
        schedule=lambda boundary: boundary.standalone_sdfg,
        build=lambda units, compiler, flags, archive, link, includes: None,
        measure=measure,
        runtime=lambda compiler: [],
    )


# Reproducer: a timeout in the timed phase discarded a successful checked comparison (kernel.py measure_kernel)
def test_timed_failure_keeps_checked_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Expected | None] = []

    def fake_measure(
        shared: Path,
        src: KernelSource,
        inputs: dict[str, np.ndarray],
        expected: Expected | None,
        sizes: Mapping[str, SymbolValue],
        reps: int,
    ) -> KernelNumbers | Failure:
        seen.append(expected)
        if len(seen) == 1:
            return KernelNumbers(md_rel=0.125, within=True, time_us=5.0)
        return Failure(error="timeout after 900s (runaway kernel)")

    monkeypatch.setattr(kernel_stage, "kernel_form", lambda device: stub_form(fake_measure))
    verdict = measure_kernel(tmp_path / "libk.a", make_source(tmp_path), make_probe(), 1, FpMode.STRICT_IEEE)
    assert verdict.error == "timeout after 900s (runaway kernel)"
    assert verdict.md_rel == 0.125
    assert verdict.within
    assert verdict.time_us == float("inf")


# Reproducer: a SIGKILL in the timed phase lost the checked verdict's md_rel/within (kernel.py measure_kernel)
def test_timed_kill_keeps_checked_evidence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[Expected | None] = []

    def fake_measure(
        shared: Path,
        src: KernelSource,
        inputs: dict[str, np.ndarray],
        expected: Expected | None,
        sizes: Mapping[str, SymbolValue],
        reps: int,
    ) -> KernelNumbers | Failure:
        seen.append(expected)
        if len(seen) == 1:
            return KernelNumbers(md_rel=0.125, within=True, time_us=5.0)
        return Failure(error="crashed (signal 9)", signal=signal.SIGKILL)

    monkeypatch.setattr(kernel_stage, "kernel_form", lambda device: stub_form(fake_measure))
    verdict = measure_kernel(tmp_path / "libk.a", make_source(tmp_path), make_probe(), 1, FpMode.STRICT_IEEE)
    assert verdict.unchecked == KILLED_REASON
    assert not verdict.error
    assert verdict.md_rel == 0.125
    assert verdict.within


# Reproducer: measure_on_gpu downloaded every output even with nothing to grade (kernel.py measure_on_gpu)
def test_gpu_timing_without_comparison_downloads_nothing(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kernel_stage, "raw_signature", lambda text, symbol: "void k(void)")
    captured: list[DeviceCall] = []

    def fake_spawned(
        target: object, payload: DeviceCall, result: object, timeout: float | None = None, gpu: bool = False
    ) -> DeviceResult | Failure:
        captured.append(payload)
        return DeviceResult(time_us=1.0)

    monkeypatch.setattr(kernel_stage, "run_spawned", fake_spawned)
    result = measure_on_gpu(tmp_path / "libk.so", make_source(tmp_path), {"a": np.zeros(4)}, None, {}, 1)
    assert isinstance(result, KernelNumbers)
    assert result.time_us == 1.0
    assert captured[0].output_names == []


def test_gpu_comparison_still_downloads_outputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kernel_stage, "raw_signature", lambda text, symbol: "void k(void)")
    captured: list[DeviceCall] = []

    def fake_spawned(
        target: object, payload: DeviceCall, result: object, timeout: float | None = None, gpu: bool = False
    ) -> DeviceResult | Failure:
        captured.append(payload)
        np.save(payload.output_files["a"], np.zeros(4), allow_pickle=False)
        return DeviceResult(time_us=1.0)

    monkeypatch.setattr(kernel_stage, "run_spawned", fake_spawned)
    expected = Expected(outputs={"a": np.zeros(4)}, lengths={})
    result = measure_on_gpu(tmp_path / "libk.so", make_source(tmp_path), {"a": np.zeros(4)}, expected, {}, 1)
    assert isinstance(result, KernelNumbers)
    assert captured[0].output_names == ["a"]


# Reproducer: one kernel form per backend for builds and runtimes (stages review, kernel.py).
def test_each_backend_builds_and_links_through_its_one_form() -> None:
    forms = {"cpu": CPU_FORM, **{backend.value: form for backend, form in GPU_FORMS.items()}}
    assert {name: (form.build, form.runtime) for name, form in forms.items()} == {
        "cpu": (build_cpu_library, cpu_runtime_libraries),
        "cuda": (build_cuda_library, cuda_runtime_libraries),
        "hip": (build_hip_library, hip_runtime_libraries),
    }


def oracle_boundary() -> Boundary:
    sdfg = dace.SDFG("nosyms")
    sdfg.add_array("a", [4], dace.float64)
    sdfg.add_array("o", [4], dace.float64)
    return Boundary(inputs=["a"], outputs=["o"], symbols=["n"], nsdfg_node=None, state=None, standalone_sdfg=sdfg)


def oracle_prep(source: str) -> Prepared:
    return Prepared(name="k", numpy_source=source, args=("a", "o"))


def counting_oracle(monkeypatch: pytest.MonkeyPatch, seconds: float) -> list[dict[str, int]]:
    calls: list[dict[str, int]] = []

    def oracle(
        prep: object, boundary: Boundary, inputs: dict[str, np.ndarray], sizes: Any, timeout: float
    ) -> tuple[dict[str, np.ndarray], float]:
        calls.append(dict(sizes))
        return ({"o": np.zeros(4)}, seconds)

    monkeypatch.setattr(kernel_stage, "bounded_oracle", oracle)
    monkeypatch.setattr(kernel_stage, "make_inputs", lambda boundary, sizes, seed=0, bench=(): {})
    return calls


# Reproducer: the oracle regex missed while(True): (stages review, kernel.py).
def test_bounded_probe_sees_a_while_loop_without_a_space(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = counting_oracle(monkeypatch, 1.0)
    source = "def k(a, o):\n    while(True):\n        break\n    o[:] = a"

    probe = bounded_probe(oracle_prep(source), oracle_boundary(), {"n": 100}, {"n": 4}, full=True)

    assert len(calls) == 1, "a loop scales from the first run; the full size is not tried"
    assert probe.checked.sizes == {"n": 4}


# Reproducer: an empty symbol intersection scaled by a prod of nothing (stages review, kernel.py).
def test_bounded_probe_skips_the_full_size_oracle_without_a_scaling_symbol(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = counting_oracle(monkeypatch, 0.001)
    boundary = oracle_boundary()
    boundary = Boundary(
        inputs=boundary.inputs,
        outputs=boundary.outputs,
        symbols=[],
        nsdfg_node=None,
        state=None,
        standalone_sdfg=boundary.standalone_sdfg,
    )
    source = "def k(a, o):\n    for i in range(64):\n        o[i] = a[i]"

    probe = bounded_probe(oracle_prep(source), boundary, {"n": 64}, {"n": 4}, full=True)

    assert len(calls) == 1, "with no shared symbol the scale is meaningless; the full size is not tried"
    assert probe.checked.sizes == {"n": 4}


# Reproducer (never remove): an oracle out of time at the check sizes repaid its whole budget on every retry
# (tactics/stages/kernel.py bounded_probe, spcl/tactics#136).
def test_a_check_size_oracle_failure_is_not_repaid(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, int]] = []

    def oracle(prep: object, boundary: Boundary, inputs: dict[str, np.ndarray], sizes: Any, timeout: float) -> Failure:
        calls.append(dict(sizes))
        return Failure(error="oracle timed out")

    monkeypatch.setattr(kernel_stage, "bounded_oracle", oracle)
    monkeypatch.setattr(kernel_stage, "make_inputs", lambda boundary, sizes, seed=0, bench=(): {})
    prep, boundary = oracle_prep("def k(a, o):\n    o[:] = a"), oracle_boundary()

    first = bounded_probe(prep, boundary, {"n": 100}, {"n": 4}, full=True)
    second = bounded_probe(prep, boundary, {"n": 100}, {"n": 4}, full=False, known_failure=first.unchecked)

    assert len(calls) == 1, "the retry spends no oracle budget on an oracle that already failed at check sizes"
    assert first.unchecked and second.unchecked == first.unchecked and second.oracle == {}
    verdict = measure_kernel(Path("never-built.a"), cast("KernelSource", None), second, 1, FpMode.STRICT_IEEE)
    assert verdict.unchecked == first.unchecked and not verdict.ok, "the kernel stays unchecked, never correct"


def counting_form(calls: list[dict[str, int]]) -> KernelForm:
    def measure(
        shared: Path,
        src: KernelSource,
        inputs: dict[str, np.ndarray],
        expected: Expected | None,
        sizes: Any,
        reps: int,
    ) -> KernelNumbers | Failure:
        calls.append(dict(sizes))
        if expected is None:
            return Failure(error="timed blew up")
        return KernelNumbers(md_rel=0.0, within=True, time_us=1.0)

    return KernelForm(
        language="c",
        suffix=".c",
        schedule=lambda boundary: boundary.standalone_sdfg,
        build=lambda *args: None,
        measure=measure,
        runtime=lambda compiler: [],
    )


def kernel_probe_source() -> tuple[KernelSource, Probe]:
    sdfg = dace.SDFG("k")
    boundary = Boundary(inputs=[], outputs=[], symbols=[], nsdfg_node=None, state=None, standalone_sdfg=sdfg)
    src = KernelSource(name="k", unit=Path("k.cpp"), abi_order=[], boundary=boundary, device=Device.CPU)
    workload = Workload(inputs={}, sizes={"n": 4})
    return src, Probe(timed=workload, checked=workload, oracle={})


# Reproducer: the timed probe was skipped by identity, not by sizes (stages review, kernel.py).
def test_measure_kernel_skips_the_timed_run_at_the_checked_sizes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[dict[str, int]] = []
    monkeypatch.setattr(kernel_stage, "kernel_form", lambda device: counting_form(calls))
    src, same = kernel_probe_source()

    verdict = measure_kernel(tmp_path / "libk.a", src, same, 1, FpMode.STRICT_IEEE)

    assert verdict.ok and len(calls) == 1
