# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Reproducer (never remove): the finalized GPU library copied each device argument into a buffer and back."""

import dace
import pytest
from dace import dtypes
from dace.properties import CodeBlock
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, ReturnBlock

from tactics.stages.finalize import device_arguments, host_touched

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


# Reproducer (never remove): an argument only a branch or loop condition reads went to device memory, where the host's
# condition cannot read it.
@pytest.mark.parametrize("where", ["branch", "loop"])
def test_an_argument_a_host_condition_reads_is_touched_by_the_host(where: str) -> None:
    sdfg = dace.SDFG("guarded")
    sdfg.add_array("flag", [1], dace.int64)
    sdfg.add_array("other", [1], dace.int64)
    if where == "branch":
        block = dace.sdfg.state.ConditionalBlock("guard")
        sdfg.add_node(block, is_start_block=True)
        body = dace.sdfg.state.ControlFlowRegion("then", sdfg=sdfg)
        body.add_state("work", is_start_block=True)
        block.add_branch(CodeBlock("flag[0] > 0"), body)
    else:
        loop = dace.sdfg.state.LoopRegion("until", condition_expr="flag[0] > 0")
        sdfg.add_node(loop, is_start_block=True)
        loop.add_state("work", is_start_block=True)

    assert host_touched(sdfg, "flag")
    assert not host_touched(sdfg, "other")


# Reproducer (never remove): the copies back to the caller's device arrays sat only after the last block, so a program
# that returned early left the caller without what it had written.
def test_an_early_return_copies_the_written_arguments_back_to_the_device() -> None:
    sdfg = dace.SDFG("early_return")
    sdfg.add_symbol("stop", dace.int32)
    sdfg.add_array("a", [4], dace.float64)
    written = sdfg.add_state("written", is_start_block=True)
    task = written.add_tasklet("one", {}, {"out"}, "out = 1.0")
    written.add_edge(task, "out", written.add_write("a"), None, dace.Memlet("a[0]"))
    branch = ConditionalBlock("maybe_return")
    body = ControlFlowRegion("leave", sdfg=sdfg)
    leave = ReturnBlock("return")
    body.add_node(leave, is_start_block=True)
    branch.add_branch(CodeBlock("stop > 0"), body)
    sdfg.add_node(branch)
    sdfg.add_edge(written, branch, dace.InterstateEdge())
    sdfg.add_edge(branch, sdfg.add_state("rest"), dace.InterstateEdge())

    device_arguments(sdfg)
    sdfg.validate()

    (before,) = body.predecessors(leave)
    ends = [before, *sdfg.sink_nodes()]
    assert all([node.data for node in end.sink_nodes()] == ["a"] for end in ends), ends
    assert body.start_block is before


# Reproducer: host_touched counted empty (ordering-only) memlets (stages review, finalize.py).
def test_host_touched_ignores_an_ordering_only_edge() -> None:
    sdfg = dace.SDFG("ordering")
    sdfg.add_array("x", [4], dace.float64)
    sdfg.add_array("d", [4], dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state("s", is_start_block=True)
    x = state.add_access("x")
    d = state.add_access("d")
    state.add_nedge(x, d, dace.Memlet())

    assert host_touched(sdfg, "x") is False
    assert host_touched(sdfg, "d") is False
