# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage 5: render one kernel as a standalone CPF unit with one C entry, then build and check ``lib<kernel>.a``."""

from __future__ import annotations

import copy
import dataclasses
import functools
import math
import re
import signal
from collections.abc import Callable, Mapping, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path

import dace
import numpy as np
from dace import dtypes
from dace.codegen import cpf
from dace.libraries.sort.nodes.scatter_conflict_check import SCRATCH_CONNECTOR_NAME, ScatterConflictCheck
from dace.libraries.standard.nodes.external_call import ExternalCall
from dace.libraries.standard.nodes.reduce import Reduce
from dace.properties import CodeBlock
from dace.sdfg import infer_types, nodes
from dace.sdfg.state import LoopRegion, SymbolResolver
from dace.transformation.dataflow.map_for_loop import MapToForLoop
from dace.transformation.helpers import small_map_axes
from dace.transformation.passes.finalize.finalize import finalize_for_target, offload_to_gpu
from dace.transformation.passes.megakernel.megakernel import MegakernelLoops, MegaKernelOptimization
from ordered_set import OrderedSet

from tactics.answer_models import Device
from tactics.build.arena import (
    DeviceCall,
    DeviceResult,
    accumulating_outputs,
    bounded_oracle,
    call_device,
    call_native,
    make_inputs,
    output_files,
    read_output,
    run_oracle,
)
from tactics.build.flags import DEVICE_BASE_FLAGS, FpMode
from tactics.build.grading import Expected, grade_kernel
from tactics.build.isolation import Failure, Result, error_result, run_isolated, run_spawned
from tactics.build.sdfg import (
    BuildOptions,
    build_archive,
    build_device_archive,
    force_register_arrays,
    new_gpu_codegen,
    program_compiler,
)
from tactics.build.toolchain import (
    Backend,
    SymbolValue,
    device_link_flags,
    openmp_link_flags,
    parse_params,
    raw_signature,
)
from tactics.corpus.translate import Prepared
from tactics.ir.accumulation import accumulation_lengths
from tactics.ir.extract import INT64, Boundary
from tactics.records import CRASHES
from tactics.stages.categories import MoveName
from tactics.stages.expand import gpu_backend, pin_pure_without_library
from tactics.stages.gpu_schedule import MAX_BLOCK_DIMS
from tactics.stages.placement import kernel_device
from tactics.stages.schedule import ScheduleEdit, apply_edits, check_happens_before, violations_text
from tactics.wire import SCHEDULE_STREAMS

# Suffix of a GPU kernel's device unit: ``<kernel>_device.cu`` (``.hip``) beside the host unit ``<kernel>.cu``.
DEVICE_UNIT_SUFFIX = "_device"
# Line that separates the host and device units in the one text an agent reads and writes for a GPU kernel.
DEVICE_UNIT_MARKER = "// ---- device unit ----"

#: Per-size wall-clock limit (seconds) for running a kernel's interpreted Python oracle.
ORACLE_TIMEOUT_S = 10.0


@dataclass(slots=True)
class KernelSource:
    """The kernel's CPF unit with ``extern "C" <name>``, parameters in ``abi_order``. A two-unit GPU kernel has the
    launcher in ``unit`` and the device code in ``device_unit``."""

    name: str
    unit: Path
    abi_order: list[str]
    boundary: Boundary
    device: Device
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
    """A build at ``fp_mode``, compared to the NumPy oracle and timed. ``within``: the outputs pass the bench grade.
    ``md_rel``: the max relative error. ``unchecked``: why it cannot run standalone."""

    fp_mode: FpMode
    md_rel: float
    within: bool
    time_us: float
    error: str = ""
    unchecked: str = ""
    #: The seconds the measuring child had, when it ran past them (:attr:`~tactics.build.isolation.Failure.timeout_s`).
    timeout_s: float | None = None

    @property
    def ok(self) -> bool:
        return not self.error and not self.unchecked and self.within


def failed_verdict(fp_mode: FpMode, error: str, timeout_s: float | None = None) -> KernelVerdict:
    return KernelVerdict(fp_mode, float("inf"), False, float("inf"), error, timeout_s=timeout_s)


def unchecked_verdict(fp_mode: FpMode, reason: str) -> KernelVerdict:
    return KernelVerdict(fp_mode, float("inf"), False, float("inf"), unchecked=reason)


#: Why a killed measuring child leaves its kernel unchecked: the OOM killer, not the kernel.
KILLED_REASON = (
    "its run alone was killed (signal 9), most likely out of memory on its NUMA node; the whole program checks it"
)


def killed_verdict(fp_mode: FpMode, failure: Failure) -> KernelVerdict | None:
    """The unchecked verdict for a child killed by SIGKILL. ``None`` for any other failure."""
    return unchecked_verdict(fp_mode, KILLED_REASON) if failure.signal == signal.SIGKILL else None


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
    """The CPU kernel copy the C++ unit renders: top-level maps parallel, nested maps sequential, no specialization.
    Only the moves rewrite it."""
    sdfg = abi_ready_copy(boundary)
    pin_pure_without_library(sdfg)
    sdfg = finalize_for_target(sdfg, "cpu", specialize=False)
    force_register_arrays(sdfg)
    return sdfg


def gpu_schedule(boundary: Boundary) -> dace.SDFG:
    """The GPU kernel copy the CUDA or HIP unit renders: offloaded whole, no specialization. Only the device moves
    rewrite it."""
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
    backend: Backend,
    units: Sequence[Path],
    compiler: str,
    flags: list[str] | None,
    archive: Path,
    link: Sequence[str],
    includes: Sequence[str] = (),
) -> None:
    """Build ``archive`` from ``units`` with ``backend``'s compiler. A sweep without flags uses the backend's."""
    chosen = flags if flags is not None else DEVICE_BASE_FLAGS[backend]()
    build_device_archive(units, archive, archive.with_suffix(".so"), compiler, [*chosen, *includes], link, backend)


def process_runtime_libraries() -> list[str]:
    """libomp, the process's one OpenMP runtime, spelled for the program's linker."""
    return openmp_link_flags(program_compiler())


def cpu_runtime_libraries(compiler: str) -> list[str]:
    """The libraries a program with a CPU kernel links: the process's runtime."""
    return process_runtime_libraries()


def gpu_runtime_libraries(backend: Backend, compiler: str) -> list[str]:
    """libomp, and the device runtime the kernel's own nvcc or hipcc links."""
    return [*process_runtime_libraries(), *device_link_flags(backend, compiler)]


#: A kernel archive builder: units, compiler, flags (``None``: default), archive, vendor libraries and headers.
BuildLibrary = Callable[[Sequence[Path], str, list[str] | None, Path, Sequence[str], Sequence[str]], None]

#: The runtimes a program linking a kernel's library, built by one compiler, must link after its objects.
RuntimeLibraries = Callable[[str], list[str]]

build_cuda_library: BuildLibrary = functools.partial(build_gpu_archive, Backend.CUDA)
build_hip_library: BuildLibrary = functools.partial(build_gpu_archive, Backend.HIP)
cuda_runtime_libraries: RuntimeLibraries = functools.partial(gpu_runtime_libraries, Backend.CUDA)
hip_runtime_libraries: RuntimeLibraries = functools.partial(gpu_runtime_libraries, Backend.HIP)


class KernelNumbers(Result):
    """One measured kernel: the grade of its outputs and its time per call. ``ungradeable`` says why the bench refuses
    the band."""

    md_rel: float
    within: bool
    time_us: float
    ungradeable: str = ""


def kernel_numbers(expected: Expected | None, outputs: dict[str, np.ndarray], time_us: float) -> KernelNumbers:
    """``expected`` is ``None`` for a kernel timed at sizes it was not checked at: there is nothing to compare."""
    if expected is None:
        return KernelNumbers(md_rel=0.0, within=True, time_us=time_us)
    grade = grade_kernel(expected, outputs)
    return KernelNumbers(md_rel=grade.error, within=grade.ok, time_us=time_us, ungradeable=grade.ungradeable)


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
        # graded in place before the timed calls overwrite the outputs, so no snapshot of them is held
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
    """The GPU twin in a fresh interpreter: a forked child cannot use the parent's device context. The comparison runs
    there."""
    # Without a comparison, leave the outputs on the device.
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
    build: BuildLibrary
    measure: Callable[
        [Path, KernelSource, dict[str, np.ndarray], Expected | None, Mapping[str, SymbolValue], int],
        KernelNumbers | Failure,
    ]
    runtime: RuntimeLibraries


CPU_FORM = KernelForm("c++", ".cpp", cpu_schedule, build_cpu_library, measure_on_cpu, cpu_runtime_libraries)

#: The GPU form per DaCe GPU backend (``compiler.cuda.backend``, else probed from the machine).
GPU_FORMS: dict[Backend, KernelForm] = {
    Backend.CUDA: KernelForm("cuda", ".cu", gpu_schedule, build_cuda_library, measure_on_gpu, cuda_runtime_libraries),
    Backend.HIP: KernelForm("hip", ".hip", gpu_schedule, build_hip_library, measure_on_gpu, hip_runtime_libraries),
}


def kernel_form(device: Device) -> KernelForm:
    """How a kernel on ``device`` is scheduled, rendered, built and called."""
    return CPU_FORM if device is Device.CPU else GPU_FORMS[gpu_backend()]


def persistent_loops(sdfg: dace.SDFG, device: Device, loops: AbstractSet[str]) -> int:
    """Run the loops labeled ``loops`` as one persistent kernel each (DaCe's ``MegakernelLoops``). Returns the number
    fused."""
    device_type = dtypes.DeviceType.GPU if device is Device.GPU else dtypes.DeviceType.CPU
    return MegakernelLoops(device_type, set(loops)).apply_pass(sdfg, {}) or 0


def line_block(entry: nodes.MapEntry, threads: int) -> list[int]:
    """The thread block of the doall ``entry`` that puts all ``threads`` along its first dimension."""
    return [threads, *[1] * (min(len(entry.map.params), MAX_BLOCK_DIMS) - 1)]


def with_megakernel_blocks(boundary: Boundary, loops: AbstractSet[str]) -> Boundary:
    """A copy of ``boundary`` with 1-D thread blocks on unconfigured doalls in ``loops``, to match the 1-D megakernel
    launch."""
    body = copy.deepcopy(boundary.standalone_sdfg)
    threads = MegakernelLoops().block_size
    for loop in body.all_control_flow_regions(recursive=True):
        if not isinstance(loop, LoopRegion) or loop.label not in loops:
            continue
        for node, parent in loop.all_nodes_recursive():
            if isinstance(node, nodes.MapEntry) and parent.entry_node(node) is None and not node.map.gpu_block_size:
                if not node.map.params:
                    continue
                node.map.gpu_block_size = line_block(node, threads)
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
    """Expand each reduction that is its own GPU kernel as CPF would (``pure``). Few results get a loop with one kernel
    each. Returns whether there was one."""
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
    """Give every GPU kernel without a thread block the 1-D default block, so the program states it. Own reductions are
    expanded first."""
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
        node.map.gpu_block_size = line_block(node, threads)


def scheduled_kernel(
    ext: ExternalCall,
    boundary: Boundary,
    persistent: AbstractSet[str] = frozenset(),
    edits: Sequence[ScheduleEdit] = (),
) -> dace.SDFG:
    """The kernel body that the unit renders: scheduled for its device, persistent loops fused, then the schedule
    ``edits`` in order."""
    device = kernel_device(ext)
    if persistent and device is Device.GPU:
        boundary = with_megakernel_blocks(boundary, persistent)
    sdfg = kernel_form(device).schedule(boundary)
    if persistent:
        blocks = {block.label for block in boundary.standalone_sdfg.all_control_flow_blocks(recursive=True)}
        if not persistent <= blocks or not persistent_loops(sdfg, device, persistent):
            raise ValueError(
                f"the blocks {sorted(persistent)} of kernel {ext.name} run as no persistent kernel any more; its body "
                f"has {sorted(blocks)}"
            )
    elif device is Device.GPU and launches(sdfg) > 1 and not thread_block_maps(sdfg):
        # One scope is one persistent kernel. shortcut: DaCe's megakernel takes flat kernels only, so a body with
        # thread-block maps launches per doall. Upgrade when MegaKernelOptimization keeps an inner block size.
        MegaKernelOptimization().apply_pass(sdfg, {})
    apply_edits(sdfg, edits)
    if device is Device.GPU:
        with_default_blocks(sdfg)
    return sdfg


def round_halves_in_the_language(sdfg: dace.SDFG) -> None:
    """Drop FP-Arena's ``round_to_half`` calls: DaCe's half rounds a double twice, ``_Float16`` rounds once."""
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, nodes.Tasklet) and "round_to_half(" in node.code.as_string:
            node.code = CodeBlock(re.sub(r"\b(fp_arena::)?round_to_half\(", "(", node.code.as_string), node.language)


def schedule_kernel(
    ext: ExternalCall,
    boundary: Boundary,
    out_dir: Path,
    persistent: AbstractSet[str] = frozenset(),
    edits: Sequence[ScheduleEdit] = (),
    manual: bool = False,
) -> KernelSource:
    """Render the kernel for its device into ``<out_dir>/<kernel>.cpp``, ``.cu`` or ``.hip``. ``manual`` synchronization
    checks happens-before first and runs streams concurrently.

    :raises ValueError: In manual mode, the body has a race that no sync orders."""
    device = kernel_device(ext)
    form = kernel_form(device)
    sdfg = scheduled_kernel(ext, boundary, persistent, edits)
    if manual and (found := check_happens_before(sdfg)):
        raise ValueError(f"kernel {ext.name} is not built: its schedule races: {violations_text(found)}")
    round_halves_in_the_language(sdfg)
    sdfg.name = ext.name  # pyright: ignore[reportAttributeAccessIssue]  # a DaCe Property, not read-only
    # DaCe's offloading pins every stream to the default one (-1); streams the agent assigned run concurrently
    streams = SCHEDULE_STREAMS if any(edit.kind == MoveName.ASSIGN_STREAM for edit in edits) else -1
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
    """The kernel source as one text: the host unit, then the marker and the device unit."""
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
    """Point ``ext`` at a built library and select the extern-call expansion. The prototype is the unit's parameter
    list. A half is declared as ``dace::float16``."""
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
    """What a kernel build is measured on: timed on ``timed``, compared on ``checked`` to ``oracle``. A smaller check
    size means no comparison at the timed size. ``unchecked`` says why no oracle finished. ``lengths`` are the
    accumulation lengths per output."""

    timed: Workload
    checked: Workload
    oracle: dict[str, np.ndarray]
    unchecked: str = ""
    lengths: Mapping[str, int] = dataclasses.field(default_factory=dict)

    @property
    def expected(self) -> Expected:
        return Expected(self.oracle, self.lengths)


def outermost_name(sdfg: dace.SDFG, name: str) -> str:
    """The container of the top SDFG that ``name`` of nested ``sdfg`` is written into."""
    while sdfg.parent_nsdfg_node is not None and sdfg.parent is not None:
        state, node = sdfg.parent, sdfg.parent_nsdfg_node
        edge = next((e for e in state.out_edges(node) if e.src_conn == name), None)
        if edge is None:
            return name
        name = state.memlet_path(edge)[-1].dst.data
        sdfg = state.sdfg
    return name


def unspecified_outputs(boundary: Boundary) -> list[str]:
    """The outputs the kernel leaves undefined, such as the tag scratch of ``ScatterConflictCheck``."""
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
    """A probe on ``checked`` with accumulation lengths. Undefined outputs are not compared."""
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
    """A probe at ``sizes`` without timeout. The oracle runs in this process. Use it only without a time budget:
    :func:`bounded_probe` caps the oracle. A failing oracle leaves the kernel unchecked."""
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
    """Build a probe with the oracle capped at :data:`ORACLE_TIMEOUT_S` per size. It runs at ``check_sizes``, and at
    ``sizes`` when that fits.

    :param full: Also try the oracle at ``sizes``.
    :param bench: Benchmark arrays that fill matching inputs.
    :param known_failure: An earlier failure at check size. It skips the oracle."""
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


def measure_kernel(archive: Path, src: KernelSource, probe: Probe, reps: int, fp_mode: FpMode) -> KernelVerdict:
    """Call the C entry in an isolated child, forked for CPU and spawned for GPU: one compared run, then ``reps`` timed
    runs. A crash or timeout sets ``error``."""
    if probe.unchecked:
        return unchecked_verdict(fp_mode, probe.unchecked)
    measure, shared = kernel_form(src.device).measure, archive.with_suffix(".so")
    checked = measure(shared, src, probe.checked.inputs, probe.expected, probe.checked.sizes, reps)
    if isinstance(checked, Failure):
        return killed_verdict(fp_mode, checked) or failed_verdict(fp_mode, checked.error, checked.timeout_s)
    if checked.ungradeable:
        return unchecked_verdict(
            fp_mode, f"the bench cannot grade it ({checked.ungradeable}); the whole program checks it"
        )
    verdict = KernelVerdict(fp_mode, checked.md_rel, checked.within, checked.time_us)
    if probe.checked is probe.timed or not verdict.ok:
        return verdict
    timed = measure(shared, src, probe.timed.inputs, None, probe.timed.sizes, reps)
    if isinstance(timed, Failure):
        # the comparison above already passed: keep its evidence, only the timed time is missing.
        killed = killed_verdict(fp_mode, timed)
        if killed is not None:
            return dataclasses.replace(verdict, time_us=float("inf"), unchecked=killed.unchecked)
        return dataclasses.replace(verdict, time_us=float("inf"), error=timed.error, timeout_s=timed.timeout_s)
    return dataclasses.replace(verdict, time_us=timed.time_us)
