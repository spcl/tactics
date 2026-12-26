# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations take sizes (dace.float64[1]), which are not classes.
# pyright: reportGeneralTypeIssues=false
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""The kernel stage's GPU source on each DaCe GPU backend, chosen and not probed, rendered without a GPU or a GPU
toolkit: a device unit with the ``__global__`` kernel and a host unit that launches it; a CPU kernel has neither."""

import re
from pathlib import Path

import dace
import pytest
from dace.sdfg.state import ConditionalBlock, LoopRegion
from helpers import dace_gpu_backend
from test_kernel_stage import gpu_lowered_kernel, lowered_kernel, vadd

from tactics.records import MoveStatus
from tactics.session import Session
from tactics.stages.canonicalize import Targets
from tactics.stages.kernel import kernel_text, launches, schedule_kernel, scheduled_kernel, with_default_blocks
from tactics.wire import Stage

N = dace.symbol("N", dtype=dace.int64)
T = dace.symbol("T", dtype=dace.int64)


@dace.program
def branchy(A: dace.float64[N], B: dace.float64[N], flag: dace.int64) -> None:
    if flag > 0:
        for i in dace.map[0:N]:
            B[i] = A[i] * 2.0
    else:
        for i in dace.map[0:N]:
            B[i] = A[i] + 1.0


#: Per backend: the unit suffix, the runtime header and the launch call of its dialect.
DIALECTS = {
    "cuda": (".cu", "<cuda_runtime.h>", "cudaLaunchKernel("),
    "hip": (".hip", "<hip/hip_runtime.h>", "hipLaunchKernel("),
}


@pytest.mark.parametrize("api", sorted(DIALECTS))
def test_a_gpu_kernel_renders_a_global_kernel_and_its_launch_in_the_backends_dialect(tmp_path: Path, api: str) -> None:
    suffix, header, launch = DIALECTS[api]
    with dace_gpu_backend(api):
        _, ext, boundary = gpu_lowered_kernel(vadd)
        src = schedule_kernel(ext, boundary, tmp_path)

    assert src.device == "gpu" and src.unit.suffix == suffix and src.device_unit is not None
    host, device = src.unit.read_text(), src.device_unit.read_text()
    assert src.device_unit.suffix == suffix and f"#include {header}" in device
    assert re.search(r"__global__\s+void", device) and launch in device
    assert "__global__" not in host and launch not in host
    launchers = set(re.findall(r"\b(__cpf_runkernel_\w+)\(", host))
    assert launchers and all(re.search(rf"\bvoid {name}\(", device) for name in launchers), "the host calls a launcher"
    other_launch = next(call for other, (_, _, call) in DIALECTS.items() if other != api)
    assert other_launch not in device


# Reproducer (never remove): a GPU kernel reached codegen with no thread block, so DaCe chose its config default
# behind a warning the build never saw (warnings-as-errors CI, test_gpu_kernel_render).
def test_every_gpu_kernel_states_its_thread_block_before_codegen() -> None:
    with dace_gpu_backend("cuda"):
        _, ext, boundary = gpu_lowered_kernel(vadd)
        sut = scheduled_kernel(ext, boundary)

    blocks = [
        node.map.gpu_block_size
        for node, _ in sut.all_nodes_recursive()
        if isinstance(node, dace.nodes.MapEntry) and node.map.schedule == dace.ScheduleType.GPU_Device
    ]
    assert blocks == [[128]]


def level_maxima() -> dace.SDFG:
    """``maxima[k] = max of cells[k, :, :]``, one GPU reduction in device memory."""
    sdfg = dace.SDFG("level_maxima")
    for name in ("K", "N"):
        sdfg.add_symbol(name, dace.int64)
    for name, shape in (("cells", ["K", "N", "N"]), ("maxima", ["K"])):
        sdfg.add_array(name, shape, dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state()
    reduce = state.add_reduce("lambda a, b: max(a, b)", (1, 2), 0.0, schedule=dace.ScheduleType.GPU_Device)
    reduce.add_in_connector("_in")
    reduce.add_out_connector("_out")
    state.add_edge(state.add_read("cells"), None, reduce, "_in", dace.Memlet("cells[0:K, 0:N, 0:N]"))
    state.add_edge(reduce, "_out", state.add_write("maxima"), None, dace.Memlet("maxima[0:K]"))
    return sdfg


def kernels_of(sdfg: dace.SDFG) -> list[dace.nodes.MapEntry]:
    return [
        node
        for node, _ in sdfg.all_nodes_recursive()
        if isinstance(node, dace.nodes.MapEntry) and node.map.schedule == dace.ScheduleType.GPU_Device
    ]


# Reproducer (never remove): the expansion of a reduction launched kernels with no thread block (icon_velocity_tendencies)
def test_a_reduction_states_the_thread_block_of_every_kernel_it_launches() -> None:
    sut = level_maxima()

    with dace_gpu_backend("cuda"):
        with_default_blocks(sut)

    assert kernels_of(sut)
    assert all(kernel.map.gpu_block_size for kernel in kernels_of(sut))


# Reproducer (never remove): the kernel ran one GPU thread per block of cells, so one thread reduced 8.5 million values
# of icon_velocity_tendencies (375 ms of preset L).
def test_a_reduction_into_few_results_reduces_each_on_all_threads() -> None:
    sut = level_maxima()
    sut.set_symbol_scale("K", dace.symbolic.Scale.SMALL)

    with dace_gpu_backend("cuda"):
        with_default_blocks(sut)

    sut.validate()
    assert any(isinstance(region, LoopRegion) for region in sut.all_control_flow_regions(recursive=True))
    assert ["N", "N"] in [[str(size) for size in kernel.map.range.size()] for kernel in kernels_of(sut)]


def test_a_gpu_scope_of_a_branch_over_two_doalls_launches_one_megakernel(tmp_path: Path) -> None:
    session = Session(branchy.to_sdfg(simplify=True), targets=Targets(gpu=True), work_dir=str(tmp_path))
    session.canonicalize()
    session.describe()
    (branch,) = [label for label, (obj, _) in session.row_index().items() if isinstance(obj, ConditionalBlock)]
    name = str(session.set_scope([branch]).reason)
    assert session.apply_move("run-on-gpu", [name]).status is MoveStatus.APPLIED
    session.finalize_scope()
    body = session.kernel(name).standalone_sdfg
    assert body is not None and launches(body) == 2, "one scope, a doall per branch"

    with dace_gpu_backend("cuda"):
        src = session.default_kernel(name)

    assert src.device_unit is not None
    device = src.device_unit.read_text()
    assert len(re.findall(r"__global__\s+void", device)) == 1 and device.count("cudaLaunchKernel(") == 1
    # only one branch runs, so no grid barrier: DaCe v1.2.0 launches cooperatively only for a grid Sync
    assert "cudaLaunchCooperativeKernel(" not in device


@dace.program
def running_total(a: dace.float64[N], total: dace.float64[1]) -> None:
    for _ in range(T):
        for i in dace.map[0:N]:
            a[i] = a[i] * 0.5
        for i in dace.map[0:N]:
            total[0] += a[i]


def test_a_kernel_that_adds_into_an_argument_defaults_to_the_gpu_and_renders_after_a_round_trip(tmp_path: Path) -> None:
    # Reproducer (never remove): the tasklet that starts the reduction counted as work outside a map, which put the
    # kernel on the CPU. Moved to the GPU from there, DaCe's megakernel pass left an isolated access node in it.
    with dace_gpu_backend("cuda"):
        sut = Session(running_total.to_sdfg(simplify=True), targets=Targets(gpu=True), work_dir=str(tmp_path))
        sut.canonicalize()
        sut.run_defaults(Stage.SCOPES)
        sut.run_defaults(Stage.PLACEMENT)
        ((name, device),) = sut.devices().items()
        by_default = sut.kernel_source(name)
        moved = [sut.apply_move(kind, [name]).status for kind in ("run-on-cpu", "run-on-gpu")]
        after_round_trip = sut.kernel_source(name)

    assert device == "gpu"
    assert moved == [MoveStatus.APPLIED, MoveStatus.APPLIED]
    assert "__global__" in by_default and "__global__" in after_round_trip


def test_a_cpu_kernel_renders_no_device_code(tmp_path: Path) -> None:
    _, ext, boundary = lowered_kernel(vadd)

    src = schedule_kernel(ext, boundary, tmp_path)

    text = kernel_text(src)
    assert src.device == "cpu" and src.device_unit is None and src.unit.suffix == ".cpp"
    assert "__global__" not in text and "LaunchKernel(" not in text and "__cpf_runkernel_" not in text
