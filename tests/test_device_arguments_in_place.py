# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Reproducer (never remove): the finalized GPU library copied each device argument into a buffer and back."""

import dace
from dace import dtypes

from tactics.stages.finalize import device_arguments

GPU = dtypes.StorageType.GPU_Global


def copy(state: dace.SDFGState, source: str, target: str) -> None:
    state.add_nedge(state.add_access(source), state.add_access(target), dace.Memlet(f"{source}[0:8]"))


def kernel(state: dace.SDFGState, read: str, written: str) -> None:
    state.add_mapped_tasklet(
        "kernel",
        {"i": "0:8"},
        {"value": dace.Memlet(f"{read}[i]")},
        "result = value + 1",
        {"result": dace.Memlet(f"{written}[i]")},
        schedule=dtypes.ScheduleType.GPU_Device,
        external_edges=True,
    )


def placed(copied_out: str = "always", copied_in_again: bool = False) -> dace.SDFG:
    """``b = a + 1`` on the buffers placement makes, as ``Session.insert_copies`` leaves them."""
    sdfg = dace.SDFG("placed")
    for name in ("a", "b"):
        sdfg.add_array(name, [8], dace.float64)
        sdfg.add_array(f"{name}_gpu", [8], dace.float64, storage=GPU, transient=True)
    sdfg.add_symbol("flag", dace.int64)
    before = sdfg.add_state("before", is_start_block=True)
    copy(before, "a", "a_gpu")
    copy(before, "b", "b_gpu")
    work = sdfg.add_state_after(before, "work")
    kernel(work, "a_gpu", "b_gpu")
    after = sdfg.add_state("after")
    copy(after, "b_gpu", "b")
    if copied_out == "always":
        sdfg.add_edge(work, after, dace.InterstateEdge())
    else:
        end = sdfg.add_state("end")
        sdfg.add_edge(work, after, dace.InterstateEdge("flag > 0"))
        sdfg.add_edge(work, end, dace.InterstateEdge("flag <= 0"))
        sdfg.add_edge(after, end, dace.InterstateEdge())
    if copied_in_again:
        copy(sdfg.add_state_after(work, "again"), "b", "b_gpu")
    sdfg.validate()
    return sdfg


def copies(sdfg: dace.SDFG) -> list[tuple[str, str]]:
    return sorted(
        (edge.src.data, edge.dst.data)
        for state in sdfg.states()
        for edge in state.edges()
        if isinstance(edge.src, dace.nodes.AccessNode) and isinstance(edge.dst, dace.nodes.AccessNode)
    )


def test_kernels_work_on_the_device_arguments_themselves() -> None:
    sdfg = placed()
    order = list(sdfg.arg_names)

    device_arguments(sdfg)

    sdfg.validate()
    assert copies(sdfg) == [] and sorted(sdfg.arrays) == ["a", "b"]
    assert all(desc.storage == GPU and not desc.transient for desc in sdfg.arrays.values())
    assert sdfg.arg_names == order


def test_a_buffer_copied_out_on_one_way_only_stays() -> None:
    sdfg = placed(copied_out="when flag > 0")

    device_arguments(sdfg)

    sdfg.validate()
    assert copies(sdfg) == [("b", "b_gpu"), ("b_gpu", "b")]


def test_a_buffer_copied_in_again_after_its_write_stays() -> None:
    sdfg = placed(copied_in_again=True)

    device_arguments(sdfg)

    sdfg.validate()
    assert copies(sdfg) == [("b", "b_gpu"), ("b", "b_gpu"), ("b_gpu", "b")]
