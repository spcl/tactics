# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage 5, kernel optimization: render one kernel as a standalone CPF unit with one C entry, then build and validate
``lib<kernel>.a``."""

from __future__ import annotations

import copy
import dataclasses
import math
import re
import signal
from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import dace
import numpy as np
from dace import dtypes
from dace.codegen import cpf
from dace.codegen.common import get_gpu_backend
from dace.libraries.sort.nodes.scatter_conflict_check import SCRATCH_CONNECTOR_NAME, ScatterConflictCheck
from dace.libraries.standard.nodes.external_call import ExternalCall
from dace.libraries.standard.nodes.reduce import Reduce
from dace.sdfg import infer_types, nodes
from dace.sdfg.state import LoopRegion, SymbolResolver
from dace.transformation.dataflow.map_for_loop import MapToForLoop
from dace.transformation.helpers import small_map_axes
from dace.transformation.passes.finalize.finalize import finalize_for_target, offload_to_gpu
from dace.transformation.passes.megakernel.megakernel import MegakernelLoops, MegaKernelOptimization
from ordered_set import OrderedSet

from tactics.build.arena import (
    TIMED_REPS,
    DeviceCall,
    DeviceResult,
    accumulating_outputs,
    bounded_oracle,
    call_device,
    call_native,
    diff_stats,
    make_inputs,
    output_files,
    read_output,
    run_oracle,
)
from tactics.build.flags import cuda_base_flags, hip_base_flags
from tactics.build.grading import Expected, grade_kernel
from tactics.build.isolation import Failure, Result, error_result, run_isolated, run_spawned
from tactics.build.sdfg import (
    BuildOptions,
    build_archive,
    build_cuda_archive,
    build_hip_archive,
    force_register_arrays,
    new_gpu_codegen,
    program_compiler,
)
from tactics.build.toolchain import (
    SymbolValue,
    cudart_dir,
    cudart_link_flags,
    hip_link_flags,
    hip_runtime_dir,
    openmp_link_flags,
    parse_params,
    raw_signature,
)
from tactics.corpus.translate import Prepared
from tactics.ir.accumulation import accumulation_lengths
from tactics.ir.extract import INT64, Boundary
from tactics.records import CRASHES
from tactics.stages.expand import pin_pure_without_library
from tactics.stages.moves import MAX_BLOCK_DIMS  # the one definition lives in moves
from tactics.stages.placement import kernel_device
from tactics.stages.schedule import ASSIGN_STREAM, ScheduleEdit, apply_edits, check_happens_before, violations_text
from tactics.wire import SCHEDULE_STREAMS

# Suffix of a GPU kernel's device unit: ``<kernel>_device.cu`` (``.hip``) beside the host unit ``<kernel>.cu``.
DEVICE_UNIT_SUFFIX = "_device"
# Line that separates the host and device units in the one text an agent reads and writes for a GPU kernel.
DEVICE_UNIT_MARKER = "// ---- device unit ----"

#: Per-size wall-clock limit (seconds) for running a kernel's interpreted Python oracle.
ORACLE_TIMEOUT_S = 10.0


@dataclass(slots=True)
class KernelSource:
    """The kernel's CPF translation unit, defining ``extern "C" <name>`` with parameters in ``abi_order``. A GPU
    kernel CPF renders in two has the host launcher in ``unit`` and the ``__global__`` kernels and the launchers
    it calls in ``device_unit``."""

    name: str
    unit: Path
    abi_order: list[str]
    boundary: Boundary
    device: str
    device_unit: Path | None = None
    link: list[str] = dataclasses.field(default_factory=list)  # the vendor libraries the units call
    #: The ``-I`` of those libraries' headers when they sit off the default search path (a module OpenBLAS).
    includes: list[str] = dataclasses.field(default_factory=list)

    @property
    def units(self) -> list[Path]:
        """Every file the kernel's library is built from, host unit first."""
        return [self.unit] if self.device_unit is None else [self.unit, self.device_unit]

    @property
    def symbol(self) -> str:
        return self.name


@dataclass(slots=True)
class KernelVerdict:
    """A build built at ``fp_mode``, compared to the NumPy oracle and timed. ``within`` says whether its outputs pass
    the bench's grade (:func:`~tactics.build.grading.grade_kernel`), the same band at every FP mode. ``md_rel`` is
    the bench's max relative error and ``maxdiff`` the largest absolute difference. ``unchecked`` says why the kernel
    cannot run standalone (a symbol only the program computes), so it was neither compared nor timed."""

    fp_mode: str
    maxdiff: float
    md_rel: float
    within: bool
    time_us: float
    error: str = ""
    unchecked: str = ""

    @property
    def ok(self) -> bool:
        return not self.error and not self.unchecked and self.within


def failed_verdict(fp_mode: str, error: str) -> KernelVerdict:
    return KernelVerdict(fp_mode, float("inf"), float("inf"), False, float("inf"), error)


def unchecked_verdict(fp_mode: str, reason: str) -> KernelVerdict:
    return KernelVerdict(fp_mode, float("inf"), float("inf"), False, float("inf"), unchecked=reason)


#: How a measuring child killed by SIGKILL fails: a forked child (``run_isolated``) and a spawned one (``run_spawned``).
#: A runaway child is killed too, but fails as a timeout.
KILLED_ERRORS = (f"crashed (signal {int(signal.SIGKILL)})", f"crashed (exit code -{int(signal.SIGKILL)})")

#: Why a kernel whose measuring child was killed goes unchecked (issue #126): the kernel's OOM killer takes a child
#: whose memory, bound to its slot's NUMA node, no longer fits beside what else that node holds. The kernel itself
#: did nothing wrong.
KILLED_REASON = (
    "its run alone was killed (signal 9), most likely out of memory on its NUMA node; the whole program checks it"
)


def killed_verdict(fp_mode: str, failure: Failure) -> KernelVerdict | None:
    """The unchecked verdict of a measurement whose child was killed by SIGKILL. ``None`` for any other failure."""
    return unchecked_verdict(fp_mode, KILLED_REASON) if failure.error in KILLED_ERRORS else None


def computed_symbols_reason(symbols: list[str]) -> str:
    return f"takes {', '.join(symbols)}, which only the running program computes; the whole program checks it"


def abi_ready_copy(boundary: Boundary) -> dace.SDFG:
    """A copy of the kernel whose entry takes the integer symbols as the ``int64_t`` ``ExternalCall`` passes."""
    sdfg = copy.deepcopy(boundary.standalone_sdfg)
    for name in boundary.symbols:
        if sdfg.symbols[name] in dtypes.INTEGER_TYPES:
            sdfg.symbol_repo.set_type(name, INT64)
    return sdfg


def cpu_schedule(boundary: Boundary) -> dace.SDFG:
    """The kernel copy the C++ unit renders: :func:`abi_ready_copy` finalized for the CPU, unspecialized (top-level
    maps parallel, nested maps sequential, no CPU specialization pass): the moves are the kernel's only rewrites."""
    sdfg = abi_ready_copy(boundary)
    pin_pure_without_library(sdfg)
    sdfg = finalize_for_target(sdfg, "cpu", specialize=False)
    force_register_arrays(sdfg)
    return sdfg


def gpu_schedule(boundary: Boundary) -> dace.SDFG:
    """The kernel copy the CUDA or HIP unit renders: offloaded whole, so its arrays arrive as device pointers, then
    finalized for the GPU, unspecialized (no GPU specialization pass, DaCe's default block size): the device moves
    are the kernel's only rewrites."""
    sdfg = abi_ready_copy(boundary)
    # placement offloaded the body already; DaCe's offloading takes only Default or CPU scopes and derives them again
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, (nodes.MapEntry, nodes.LibraryNode)) and node.schedule == dtypes.ScheduleType.GPU_Device:
            node.schedule = dtypes.ScheduleType.Default
    offload_to_gpu(sdfg, specialize=False)
    return finalize_for_target(sdfg, "gpu", specialize=False)


def build_cpu_library(
    units: Sequence[Path],
    compiler: str,
    flags: list[str] | None,
    archive: Path,
    link: Sequence[str],
    includes: Sequence[str] = (),
) -> None:
    opts = BuildOptions(compiler=compiler, flags=flags, libraries=list(link), includes=list(includes))
    build_archive(units, None, archive, archive.with_suffix(".so"), opts)


def build_gpu_archive(
    archive_fn: Callable[..., Any],
    default_flags: Callable[[], list[str]],
    units: Sequence[Path],
    compiler: str,
    flags: list[str] | None,
    archive: Path,
    link: Sequence[str],
    includes: Sequence[str] = (),
) -> None:
    """Build ``archive`` from ``units`` with ``archive_fn`` (a GPU archive builder), falling back to
    ``default_flags`` when the sweep passes none."""
    chosen = flags if flags is not None else default_flags()
    archive_fn(units, archive, archive.with_suffix(".so"), compiler, [*chosen, *includes], link)


def build_cuda_library(
    units: Sequence[Path],
    compiler: str,
    flags: list[str] | None,
    archive: Path,
    link: Sequence[str],
    includes: Sequence[str] = (),
) -> None:
    build_gpu_archive(
        build_cuda_archive,
        lambda: cuda_base_flags(cpf.CUDA_BUILD_FLAGS),
        units,
        compiler,
        flags,
        archive,
        link,
        includes,
    )


def build_hip_library(
    units: Sequence[Path],
    compiler: str,
    flags: list[str] | None,
    archive: Path,
    link: Sequence[str],
    includes: Sequence[str] = (),
) -> None:
    build_gpu_archive(build_hip_archive, hip_base_flags, units, compiler, flags, archive, link, includes)


def process_runtime_libraries() -> list[str]:
    """libomp, the process's one OpenMP runtime, spelled for the program's linker."""
    return openmp_link_flags(program_compiler())


def cpu_runtime_libraries(compiler: str) -> list[str]:
    """What a program linking a CPU kernel's library links: the process's runtime (``compiler`` is unused because the
    runtime is the process's)."""
    return process_runtime_libraries()


def cuda_runtime_libraries(compiler: str) -> list[str]:
    """libomp, and the ``libcudart`` the kernel's own nvcc links."""
    return [*process_runtime_libraries(), *cudart_link_flags(cudart_dir(compiler))]


def hip_runtime_libraries(compiler: str) -> list[str]:
    """libomp, and the ``libamdhip64`` of the kernel's own hipcc."""
    return [*process_runtime_libraries(), *hip_link_flags(hip_runtime_dir(compiler))]


#: A kernel archive builder: the units, the compiler, the sweep's flags (``None``: the backend default), the
#: archive, the vendor libraries it calls and their headers.
BuildLibrary = Callable[[Sequence[Path], str, list[str] | None, Path, Sequence[str], Sequence[str]], None]
#: The runtimes a program linking a kernel's library, built by one compiler, must link after its objects.
RuntimeLibraries = Callable[[str], list[str]]

#: How a kernel library for each backend is built and linked: the archive builder and the runtimes after its
#: objects. Kernel forms are built from this one table.
BACKENDS: dict[str, tuple[BuildLibrary, RuntimeLibraries]] = {
    "cpu": (build_cpu_library, cpu_runtime_libraries),
    "cuda": (build_cuda_library, cuda_runtime_libraries),
    "hip": (build_hip_library, hip_runtime_libraries),
}


class KernelNumbers(Result):
    """One measured kernel: its largest absolute difference to the oracle, the bench's grade of its outputs, and its
    time per call. ``ungradeable`` says why the bench refuses the band at an output's accumulation length."""

    maxdiff: float
    md_rel: float
    within: bool
    time_us: float
    ungradeable: str = ""


def kernel_numbers(expected: Expected | None, outputs: dict[str, np.ndarray], time_us: float) -> KernelNumbers:
    """``expected`` is ``None`` for a kernel timed at sizes it was not checked at: there is nothing to compare."""
    if expected is None:
        return KernelNumbers(maxdiff=0.0, md_rel=0.0, within=True, time_us=time_us)
    grade = grade_kernel(expected, outputs)
    # an output whose values the kernel leaves undefined is no difference; one it dropped is
    maxdiff, _ = diff_stats(expected.outputs, {name: outputs[name] for name in expected.outputs if name in outputs})
    return KernelNumbers(
        maxdiff=maxdiff, md_rel=grade.error, within=grade.ok, time_us=time_us, ungradeable=grade.ungradeable
    )


def measure_on_cpu(
    shared: Path,
    src: KernelSource,
    inputs: dict[str, np.ndarray],
    expected: Expected | None,
    sizes: Mapping[str, SymbolValue],
    reps: int,
) -> KernelNumbers | Failure:
    """The CPU twin, called in a forked child."""
    argtypes = [p.ctype for p in parse_params(raw_signature(src.unit.read_text(), src.symbol))]

    def work() -> KernelNumbers:
        # graded in place before the timed calls overwrite the outputs, so no snapshot of them is held (issue #126)
        graded: list[KernelNumbers] = []
        _, us = call_native(
            shared,
            src.symbol,
            src.abi_order,
            argtypes,
            src.boundary,
            inputs,
            sizes,
            reps,
            copy_outputs=False,
            on_outputs=lambda outs: graded.append(kernel_numbers(expected, dict(outs), 0.0)),
        )
        return graded[0].model_copy(update={"time_us": us})

    return run_isolated(work, KernelNumbers)


def measure_on_gpu(
    shared: Path,
    src: KernelSource,
    inputs: dict[str, np.ndarray],
    expected: Expected | None,
    sizes: Mapping[str, SymbolValue],
    reps: int,
) -> KernelNumbers | Failure:
    """The GPU twin, called in a freshly spawned interpreter: a child forked from a process that already holds a
    device context cannot use the device. The comparison runs here, so this process never touches the device."""
    # without a comparison there is nothing to grade: leave the outputs on the device, as the CPU path skips its
    # snapshot when there is nothing to compare.
    names = list(src.boundary.outputs) if expected is not None else []
    with output_files(names) as files:
        call = DeviceCall(
            str(shared),
            src.symbol,
            list(src.abi_order),
            raw_signature(src.unit.read_text(), src.symbol),
            names,
            accumulating_outputs(src.boundary, inputs),
            inputs,
            sizes,
            reps,
            files,
        )
        res = run_spawned(call_device, call, DeviceResult, gpu=True)
        if isinstance(res, Failure):
            return res
        outputs = {name: read_output(path, inputs[name]) for name, path in files.items()}
    return kernel_numbers(expected, outputs, res.time_us)


@dataclass(frozen=True, slots=True)
class KernelForm:
    """How the kernels of one device are scheduled, rendered, built and called."""

    language: str
    suffix: str
    schedule: Callable[[Boundary], dace.SDFG]
    build: Callable[[Sequence[Path], str, list[str] | None, Path, Sequence[str], Sequence[str]], None]
    measure: Callable[
        [Path, KernelSource, dict[str, np.ndarray], Expected | None, Mapping[str, SymbolValue], int],
        KernelNumbers | Failure,
    ]
    runtime: Callable[[str], list[str]]


CPU_FORM = KernelForm("c++", ".cpp", cpu_schedule, BACKENDS["cpu"][0], measure_on_cpu, BACKENDS["cpu"][1])

#: The GPU form per DaCe GPU backend (``compiler.cuda.backend``, else probed from the machine).
GPU_FORMS: dict[str, KernelForm] = {
    "cuda": KernelForm("cuda", ".cu", gpu_schedule, BACKENDS["cuda"][0], measure_on_gpu, BACKENDS["cuda"][1]),
    "hip": KernelForm("hip", ".hip", gpu_schedule, BACKENDS["hip"][0], measure_on_gpu, BACKENDS["hip"][1]),
}


def kernel_form(device: str) -> KernelForm:
    """How a kernel on ``device`` (``cpu`` or ``gpu``) is scheduled, rendered, built and called. A GPU kernel in
    the dialect of this machine's GPU backend."""
    return CPU_FORM if device == "cpu" else GPU_FORMS[get_gpu_backend()]


def persistent_loops(sdfg: dace.SDFG, device: str, loops: AbstractSet[str]) -> int:
    """Run the sequential loops of kernels labeled ``loops`` in the scheduled kernel ``sdfg`` as one persistent kernel
    each (DaCe's ``MegakernelLoops``: on the GPU behind a runtime test that every kernel's work fits the resident
    threads, with the per-launch loop as the fallback. On the CPU as one OpenMP team). The number of loops it fused, 0
    for none."""
    device_type = dtypes.DeviceType.GPU if device == "gpu" else dtypes.DeviceType.CPU
    return MegakernelLoops(device_type, set(loops)).apply_pass(sdfg, {}) or 0


def with_megakernel_blocks(boundary: Boundary, loops: AbstractSet[str]) -> Boundary:
    """Copy ``boundary`` and set 1-D megakernel thread-block sizes on unconfigured doalls inside ``loops`` so GPU
    tiling does not conflict with the megakernel's 1-D launch."""
    body = copy.deepcopy(boundary.standalone_sdfg)
    threads = MegakernelLoops().block_size
    for loop in body.all_control_flow_regions(recursive=True):
        if not isinstance(loop, LoopRegion) or loop.label not in loops:
            continue
        for node, parent in loop.all_nodes_recursive():
            if isinstance(node, nodes.MapEntry) and parent.entry_node(node) is None and not node.map.gpu_block_size:
                if not node.map.params:
                    continue
                node.map.gpu_block_size = [threads, *[1] * (min(len(node.map.params), MAX_BLOCK_DIMS) - 1)]
    return dataclasses.replace(boundary, standalone_sdfg=body)


def launches(sdfg: dace.SDFG) -> int:
    """The GPU kernels ``sdfg`` launches: its ``GPU_Device`` doalls."""
    return sum(
        isinstance(node, nodes.MapEntry) and node.map.schedule == dtypes.ScheduleType.GPU_Device
        for node, _ in sdfg.all_nodes_recursive()
    )


def thread_block_maps(sdfg: dace.SDFG) -> bool:
    """Whether a doall of ``sdfg`` runs on a GPU kernel's thread block."""
    return any(
        isinstance(node, nodes.MapEntry)
        and node.map.schedule in (dtypes.ScheduleType.GPU_ThreadBlock, dtypes.ScheduleType.GPU_ThreadBlock_Dynamic)
        for node, _ in sdfg.all_nodes_recursive()
    )


def expand_device_reductions(sdfg: dace.SDFG) -> bool:
    """Expand each reduction that is a GPU kernel of its own as CPF would (``pure``: a kernel over the results, each
    thread reducing one). Few results (a size declared small, as a block count) leave the device idle, so a loop runs
    over them instead and one kernel reduces each on all threads. Whether there was one."""
    reductions = [
        (node, state)
        for node, state in sdfg.all_nodes_recursive()
        if isinstance(node, Reduce) and node.schedule == dtypes.ScheduleType.GPU_Device
    ]
    known = OrderedSet(node for node, _ in sdfg.all_nodes_recursive())
    for node, state in reductions:
        node.expand(state, "pure")
    made = [
        (node, state)
        for node, state in sdfg.all_nodes_recursive()
        if isinstance(node, nodes.MapEntry) and node not in known and state.entry_node(node) is None
    ]
    for results, state in made:
        values = [node for node in state.scope_children()[results] if isinstance(node, nodes.MapEntry)]
        if len(values) == 1 and len(results.map.params) == 1 and all(small_map_axes(state, results, SymbolResolver())):
            values[0].map.schedule = dtypes.ScheduleType.GPU_Device
            MapToForLoop.apply_to(state.sdfg, map_entry=results, save=False)
    return bool(reductions)


def with_default_blocks(sdfg: dace.SDFG) -> None:
    """Give every GPU kernel of ``sdfg`` that sets no thread block and holds no thread-block doall DaCe's default
    block as a 1-D block, so the size is part of the program instead of DaCe's warned codegen fallback. A reduction that
    is a kernel of its own is expanded first, as CPF would (``pure``), for the kernels it launches."""
    if expand_device_reductions(sdfg):
        infer_types.set_default_schedule_and_storage_types(sdfg, None)
    threads = math.prod(int(size) for size in str(dace.Config.get("compiler", "cuda", "default_block_size")).split(","))
    for node, state in sdfg.all_nodes_recursive():
        if not (isinstance(node, nodes.MapEntry) and node.map.schedule == dtypes.ScheduleType.GPU_Device):
            continue
        body = state.scope_subgraph(node).nodes()
        if node.map.gpu_block_size or any(
            thread_block_maps(inner.sdfg)
            if isinstance(inner, nodes.NestedSDFG)
            else inner.map.schedule
            in (dtypes.ScheduleType.GPU_ThreadBlock, dtypes.ScheduleType.GPU_ThreadBlock_Dynamic)
            for inner in body
            if isinstance(inner, (nodes.NestedSDFG, nodes.MapEntry)) and inner is not node
        ):
            continue
        node.map.gpu_block_size = [threads, *[1] * (min(len(node.map.params), MAX_BLOCK_DIMS) - 1)]


def scheduled_kernel(
    ext: ExternalCall,
    boundary: Boundary,
    persistent: AbstractSet[str] = frozenset(),
    edits: Sequence[ScheduleEdit] = (),
) -> dace.SDFG:
    """The body of kernel ``ext`` as its unit is rendered from: scheduled for its device, the loops labeled
    ``persistent`` run as one persistent kernel each (:func:`persistent_loops`), then the ``edits`` of the schedule
    phase applied in order."""
    device = kernel_device(ext)
    if persistent and device == "gpu":
        # shortcut: a block the agent set that is not 1-D still conflicts; refuse it at set-schedule-gpu if it shows
        boundary = with_megakernel_blocks(boundary, persistent)
    sdfg = kernel_form(device).schedule(boundary)
    if persistent:
        persistent_loops(sdfg, device, persistent)
    elif device == "gpu" and launches(sdfg) > 1 and not thread_block_maps(sdfg):
        # one scope is one kernel: its doalls (a branch of each, a run of them) launch as one persistent kernel.
        # shortcut: DaCe's megakernel takes flat kernels only, so a body with thread-block maps (a block reduction)
        # launches per doall; upgrade when MegaKernelOptimization keeps an inner block's size
        MegaKernelOptimization().apply_pass(sdfg, {})
    apply_edits(sdfg, edits)
    if device == "gpu":
        with_default_blocks(sdfg)
    return sdfg


def schedule_kernel(
    ext: ExternalCall,
    boundary: Boundary,
    out_dir: Path,
    persistent: AbstractSet[str] = frozenset(),
    edits: Sequence[ScheduleEdit] = (),
    manual: bool = False,
) -> KernelSource:
    """The kernel for the device stage 4 placed ``ext`` on, rendered by CPF into ``<out_dir>/<kernel>.cpp``,
    ``.cu`` or ``.hip``, whose one entry is ``ext``'s symbol (:func:`scheduled_kernel`). In the ``manual``
    synchronization mode the body passes :func:`check_happens_before` first, and its streams run concurrently.

    :raises ValueError: In the manual mode, the body holds a race no sync orders."""
    device = kernel_device(ext)
    form = kernel_form(device)
    sdfg = scheduled_kernel(ext, boundary, persistent, edits)
    if manual and (found := check_happens_before(sdfg)):
        raise ValueError(f"kernel {ext.name} is not built: its schedule races: {violations_text(found)}")
    sdfg.name = ext.name  # pyright: ignore[reportAttributeAccessIssue]  # a DaCe Property, not read-only
    # DaCe's offloading pins every stream to the default one (-1); streams the agent assigned run concurrently
    streams = SCHEDULE_STREAMS if any(edit.kind == ASSIGN_STREAM for edit in edits) else -1
    with new_gpu_codegen(), dace.config.set_temporary("compiler", "cuda", "max_concurrent_streams", value=streams):
        rendering = cpf.render(sdfg, language=form.language)
    out_dir.mkdir(parents=True, exist_ok=True)
    unit = out_dir / f"{ext.name}{form.suffix}"
    unit.write_text(rendering.code)
    device_unit = out_dir / f"{ext.name}{DEVICE_UNIT_SUFFIX}{form.suffix}" if rendering.device_code else None
    if device_unit is not None:
        device_unit.write_text(rendering.device_code)
    return KernelSource(
        ext.name,
        unit,
        list(rendering.arguments),
        boundary,
        device,
        device_unit,
        list(rendering.link),
        list(rendering.includes),
    )


def kernel_text(src: KernelSource) -> str:
    """The kernel's source as one text: the host unit, then, for a GPU kernel CPF rendered in two, the marker line
    and the device unit."""
    if src.device_unit is None:
        return src.unit.read_text()
    return f"{src.unit.read_text()}\n{DEVICE_UNIT_MARKER}\n{src.device_unit.read_text()}"


def split_kernel_text(text: str) -> tuple[str, str | None]:
    """The inverse of :func:`kernel_text`: the host unit and the device unit, ``None`` when there is no marker."""
    host, marker, device = text.partition(f"\n{DEVICE_UNIT_MARKER}\n")
    return (host, device) if marker else (text, None)


def build_kernel_library(src: KernelSource, compiler: str, flags: list[str] | None, out_dir: Path) -> Path:
    """Build ``<out_dir>/lib<kernel>.a`` from the kernel's unit, plus its shared twin for validation."""
    archive = out_dir / f"lib{src.name}.a"
    kernel_form(src.device).build(src.units, compiler, flags, archive, src.link, src.includes)
    return archive


def kernel_runtime_libraries(src: KernelSource, compiler: str) -> list[str]:
    """What a program linking ``src``'s library, built by ``compiler``, must link after its objects."""
    return [*src.link, *kernel_form(src.device).runtime(compiler)]


def use_kernel_library(ext: ExternalCall, lib_path: Path, src: KernelSource, runtime_libraries: Sequence[str]) -> None:
    """Point ``ext`` at a built library and the runtimes it needs, and select the extern-call expansion. The
    prototype is the unit's own parameter list: the parent's symbol types may be narrower than the entry's. A half
    is declared by DaCe's name for it: the program passes ``dace::float16`` and CPF lowers that name back to the
    unit's ``_Float16``."""
    ext.lib_path, ext.symbol, ext.abi_order = str(lib_path), src.symbol, list(src.abi_order)
    ext.signature = re.sub(r"\b_Float16\b", dace.float16.ctype, raw_signature(src.unit.read_text(), src.symbol))
    ext.link_flags = list(runtime_libraries)
    ext.implementation = "ExternCall"


@dataclass(frozen=True, slots=True)
class Workload:
    """Inputs and the sizes they were drawn at."""

    inputs: dict[str, np.ndarray]
    sizes: Mapping[str, SymbolValue]


@dataclass(frozen=True, slots=True)
class Probe:
    """What a build of a kernel is measured on: timed on ``timed``, compared on ``checked`` to the ``oracle`` outputs
    of those inputs. ``checked`` is ``timed`` unless the oracle cannot finish at the timed sizes. A kernel checked at
    a smaller size is timed without a comparison. ``unchecked`` says why the oracle finished at no size: such a kernel
    goes unchecked, and the whole program checks it. ``lengths`` is each output's accumulation length at the checked
    sizes (:func:`~tactics.ir.accumulation.accumulation_lengths`). An output without one takes the bench's default."""

    timed: Workload
    checked: Workload
    oracle: dict[str, np.ndarray]
    unchecked: str = ""
    lengths: Mapping[str, int] = dataclasses.field(default_factory=dict)

    @property
    def expected(self) -> Expected:
        return Expected(self.oracle, self.lengths)


def outermost_name(sdfg: dace.SDFG, name: str) -> str:
    """The container of the top SDFG that ``name`` of nested ``sdfg`` is written into, through each parent's output
    connector of that name."""
    while sdfg.parent_nsdfg_node is not None and sdfg.parent is not None:
        state, node = sdfg.parent, sdfg.parent_nsdfg_node
        edge = next((e for e in state.out_edges(node) if e.src_conn == name), None)
        if edge is None:
            return name
        name = state.memlet_path(edge)[-1].dst.data
        sdfg = state.sdfg
    return name


def unspecified_outputs(boundary: Boundary) -> list[str]:
    """The outputs of ``boundary`` whose values the kernel does not define: the tag scratch a ``ScatterConflictCheck``
    writes (DaCe: never read before it is written, and it may carry stale values), which no oracle can predict."""
    names: list[str] = []
    for node, state in boundary.standalone_sdfg.all_nodes_recursive():
        if not isinstance(node, ScatterConflictCheck):
            continue
        for edge in state.out_edges(node):
            if edge.src_conn == SCRATCH_CONNECTOR_NAME:
                name = outermost_name(state.sdfg, state.memlet_path(edge)[-1].dst.data)
                if name in boundary.outputs and name not in names:
                    names.append(name)
    return names


def checked_probe(boundary: Boundary, timed: Workload, checked: Workload, oracle: dict[str, np.ndarray]) -> Probe:
    """A probe compared on ``checked``, with the accumulation length of each output at its sizes. An output whose
    values the kernel leaves undefined (:func:`unspecified_outputs`) is not compared."""
    unspecified = unspecified_outputs(boundary)
    oracle = {name: array for name, array in oracle.items() if name not in unspecified}
    arrays = {**checked.inputs, **oracle}
    lengths = accumulation_lengths(boundary.standalone_sdfg, checked.sizes, arrays, boundary.outputs, boundary.inputs)
    return Probe(timed, checked, oracle, lengths=lengths)


def unfinished_oracle(error: str) -> str:
    """Why a probe whose oracle raised ``error`` leaves its kernel unchecked."""
    return f"its oracle did not finish ({error}); the whole program checks it"


def full_probe(
    prep: Prepared,
    boundary: Boundary,
    sizes: Mapping[str, SymbolValue],
    bench: Sequence[Mapping[str, np.ndarray]] = (),
) -> Probe:
    """A probe at ``sizes`` with no timeout: the oracle runs interpreted in this process (:func:`run_oracle`),
    however long that takes. Only callers without a time budget use this (``Session.kernel_probe`` when the session
    names no ``check_sizes``). Everywhere else :func:`bounded_probe` caps the oracle at :data:`ORACLE_TIMEOUT_S`. An
    oracle that raises leaves the kernel unchecked, as in :func:`bounded_probe`: the seeded inputs can be outside its
    domain (an intermediate index array filled as a permutation of its own length subscripts a shorter array).
    ``bench`` is the bench's data :func:`make_inputs` takes the program's arguments from."""
    timed = Workload(make_inputs(boundary, sizes, bench=bench), sizes)
    try:
        oracle = run_oracle(prep, boundary, timed.inputs, sizes)
    except CRASHES as err:
        return Probe(timed, timed, {}, unfinished_oracle(error_result(err).error))
    return checked_probe(boundary, timed, timed, oracle)


def bounded_probe(
    prep: Prepared,
    boundary: Boundary,
    sizes: Mapping[str, SymbolValue],
    check_sizes: Mapping[str, SymbolValue],
    full: bool,
    bench: Sequence[Mapping[str, np.ndarray]] = (),
    known_failure: str = "",
) -> Probe:
    """Build a probe bounded by :data:`ORACLE_TIMEOUT_S` per size, running the oracle at ``check_sizes`` and
    optionally at ``sizes`` when estimated to finish in time.

    :param full: Whether to attempt oracle evaluation at ``sizes``.
    :param bench: Whole-program benchmark arrays used to populate matching inputs.
    :param known_failure: Prior check-size failure reason. Skips re-running the oracle when non-empty."""
    timed = Workload(make_inputs(boundary, sizes, bench=bench), sizes)
    checked = Workload(make_inputs(boundary, check_sizes, bench=bench), check_sizes)
    if known_failure:
        return Probe(timed, checked, {}, known_failure)
    small = bounded_oracle(prep, boundary, checked.inputs, check_sizes, ORACLE_TIMEOUT_S)
    if isinstance(small, Failure):
        return Probe(timed, checked, {}, unfinished_oracle(small.error))
    outputs, seconds = small
    factors = [sizes[s] / check_sizes[s] for s in boundary.symbols if sizes.get(s) and check_sizes.get(s)]
    scale = math.prod(factors)
    interpreted = re.search(r"^\s*(for|while)\b", prep.numpy_source, re.MULTILINE)
    if full and (not interpreted or (factors and seconds * scale <= ORACLE_TIMEOUT_S)):
        at_size = bounded_oracle(prep, boundary, timed.inputs, sizes, ORACLE_TIMEOUT_S)
        if not isinstance(at_size, Failure):
            return checked_probe(boundary, timed, timed, at_size[0])
    return checked_probe(boundary, timed, checked, outputs)


def measure_kernel(archive: Path, src: KernelSource, probe: Probe, reps: int, fp_mode: str) -> KernelVerdict:
    """Call the twin's C entry in an isolated child (forked for a CPU kernel, spawned for a GPU kernel): one run
    compared to the oracle, then ``reps`` timed runs. A crash or timeout comes back as a verdict with ``error`` set."""
    if probe.unchecked:
        return unchecked_verdict(fp_mode, probe.unchecked)
    measure, shared = kernel_form(src.device).measure, archive.with_suffix(".so")
    checked = measure(shared, src, probe.checked.inputs, probe.expected, probe.checked.sizes, reps)
    if isinstance(checked, Failure):
        return killed_verdict(fp_mode, checked) or failed_verdict(fp_mode, checked.error)
    if checked.ungradeable:
        return unchecked_verdict(
            fp_mode, f"the bench cannot grade it ({checked.ungradeable}); the whole program checks it"
        )
    verdict = KernelVerdict(fp_mode, checked.maxdiff, checked.md_rel, checked.within, checked.time_us)
    if probe.checked is probe.timed or not verdict.ok:
        return verdict
    timed = measure(shared, src, probe.timed.inputs, None, probe.timed.sizes, reps)
    if isinstance(timed, Failure):
        # the comparison above already passed: keep its evidence, only the timed time is missing.
        killed = killed_verdict(fp_mode, timed)
        if killed is not None:
            return dataclasses.replace(verdict, time_us=float("inf"), unchecked=killed.unchecked)
        return dataclasses.replace(verdict, time_us=float("inf"), error=timed.error)
    return dataclasses.replace(verdict, time_us=timed.time_us)


def validate_kernel(
    archive: Path,
    src: KernelSource,
    prep: Prepared,
    sizes: Mapping[str, SymbolValue],
    reps: int = TIMED_REPS,
    fp_mode: str = "strict-ieee",
) -> KernelVerdict:
    """:func:`measure_kernel` on seeded inputs against the kernel's NumPy oracle."""
    return measure_kernel(archive, src, full_probe(prep, src.boundary, sizes), reps, fp_mode)
