# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Reproducers of the whole-repository review of 2026-12-23."""

import ctypes
import subprocess
from pathlib import Path
from typing import Any, cast

import dace
import networkx as nx
import numpy as np
import pytest
from dace.libraries.comm.nodes import Send
from dace.libraries.standard.nodes.copy import CopyLibraryNode
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, ReturnBlock
from helpers import two_kernels

from tactics.answer_models import Move
from tactics.build.grading import Expected
from tactics.build.toolchain import entry
from tactics.ir.introspect import Row
from tactics.pass_phase import pass_units
from tactics.server import TOOL_PHASES, kind_phases
from tactics.session import Session
from tactics.stages import variants
from tactics.stages.compress_indices import narrow_index_arrays
from tactics.stages.finalize import device_arguments, host_touched
from tactics.stages.kernel import kernel_numbers
from tactics.stages.lib_motion import block_extents, started
from tactics.stages.moves import plan_move
from tactics.stages.requests import LEAK_LINES, copied_lines
from tactics.stages.rewrite import Rewrite
from tactics.wire import TuneMove


def library_returning(so: Path, value: int) -> None:
    """A library at ``so`` whose ``f`` stores ``value``; an earlier one there is replaced, as a rebuild does."""
    fresh = so.with_suffix(".new")
    subprocess.run(
        ["cc", "-shared", "-fPIC", "-x", "c", "-", "-o", str(fresh)],
        input=f"void f(int *out) {{ *out = {value}; }}",
        text=True,
        check=True,
    )
    fresh.replace(so)


# Reproducer (never remove): dlopen answered a rebuilt path with the library it had open, so the old code ran.
def test_a_library_rebuilt_at_its_path_runs_the_new_code(tmp_path: Path) -> None:
    so, out = tmp_path / "libkernel.so", ctypes.c_int()
    seen = []
    for value in (1, 2, 3):
        library_returning(so, value)
        entry(so, "f", [ctypes.POINTER(ctypes.c_int)])(ctypes.byref(out))
        seen.append(out.value)

    assert seen == [1, 2, 3]
    assert [path.name for path in tmp_path.iterdir()] == ["libkernel.so"], "no name of an old build stays behind"


# Reproducer (never remove): comments between copied lines hid the reference in a request's example.
@pytest.mark.parametrize("mark", ["#", "//"])
def test_comments_between_lines_do_not_hide_a_copied_reference(mark: str) -> None:
    lines = [f"x{i} = y{i} + {i}" for i in range(LEAK_LINES)]

    assert copied_lines(f"\n{mark} note\n".join(lines), "\n".join(lines))
    assert not copied_lines("\n".join(lines[:-1]), "\n".join(lines))


# Reproducer (never remove): tune_move offered set-schedule-gpu, which no phase of the tool applies.
def test_every_kind_tune_move_offers_is_applied_in_a_phase_of_the_tool() -> None:
    kinds = TuneMove.model_json_schema()["properties"]["kind"]["enum"]

    assert [kind for kind in kinds if kind_phases(kind).isdisjoint(TOOL_PHASES["tune_move"])] == []


# Reproducer (never remove): each look at a pass move's units left a trial's folder until the session ended.
def test_the_units_of_a_program_without_kernels_leave_no_trial_behind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session, *names = two_kernels(tmp_path / "session", gpu=False)
    for name in names:
        session.unset_scope(name)
    made: list[Session] = []
    trial = Session.trial

    def kept(self: Session) -> Session:
        made.append(trial(self))
        return made[-1]

    monkeypatch.setattr(Session, "trial", kept)

    units = pass_units(session, tmp_path / "units")

    assert units and all(unit.is_file() for unit in units.values())
    assert made, "the program has no kernels, so its units come from a trial"
    assert [copy.work_dir for copy in made if copy.work_dir.exists()] == []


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


# Reproducer (never remove): an output the kernel leaves undefined, which the oracle leaves out, made the difference inf.
def test_an_output_the_oracle_leaves_out_is_no_difference_and_a_dropped_one_is() -> None:
    oracle = Expected({"b": np.ones(4)}, {"b": 1})

    assert kernel_numbers(oracle, {"b": np.ones(4), "tags": np.arange(4.0)}, 1.0).md_rel == 0.0
    assert kernel_numbers(oracle, {"tags": np.arange(4.0)}, 1.0).md_rel == float("inf")


# Reproducer (never remove): a sweep after a stopped one built into the folders its compilers may still write.
def test_a_sweep_builds_in_no_folder_an_earlier_one_made(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    built: list[str] = []

    def stopped(src: object, variant: object, folder: Path) -> str:
        built.append(folder.name)
        raise KeyboardInterrupt

    monkeypatch.setattr(variants, "build_variant", stopped)
    for _ in range(2):
        with pytest.raises(KeyboardInterrupt):
            variants.select_variant(cast(Any, None), cast(Any, None), 1, [cast(Any, "gcc")], tmp_path)

    assert built == ["v0", "v1"]


def doall(state: dace.SDFGState, name: str, reads: dict[str, nodes.AccessNode], written: str) -> nodes.MapEntry:
    """A doall over eight elements storing the sum of ``reads`` (connector -> access) into ``written``."""
    entry, exit_node = state.add_map(name, {"i": "0:8"})
    body = state.add_tasklet(name, set(reads), {"out"}, f"out = {' + '.join(reads)}")
    for conn, access in reads.items():
        state.add_memlet_path(access, entry, body, dst_conn=conn, memlet=dace.Memlet(f"{access.data}[i]"))
    target = next((n for n in state.data_nodes() if n.data == written), None) or state.add_access(written)
    state.add_memlet_path(body, exit_node, target, src_conn="out", memlet=dace.Memlet(f"{written}[i]"))
    return entry


# Reproducer (never remove): lib-into ordered the call after the access it overwrites and not after its readers, so
# the copy into B ran before the doall that reads the old B.
def test_a_call_joining_an_earlier_state_waits_for_the_readers_of_what_it_overwrites() -> None:
    sdfg = dace.SDFG("joined")
    for name in "ABCXT":
        sdfg.add_array(name, [8], dace.float64)
    first = sdfg.add_state("first", is_start_block=True)
    doall(first, "make", {"x": first.add_read("X")}, "T")
    (made,) = [n for n in first.data_nodes() if n.data == "T"]
    reader = doall(first, "read", {"b": first.add_read("B"), "t": made}, "C")
    second = sdfg.add_state_after(first, "second")
    copy = CopyLibraryNode(name="lib_copy0")
    second.add_node(copy)
    second.add_edge(second.add_read("A"), None, copy, CopyLibraryNode.INPUT_CONNECTOR_NAME, dace.Memlet("A[0:8]"))
    second.add_edge(copy, CopyLibraryNode.OUTPUT_CONNECTOR_NAME, second.add_write("B"), None, dace.Memlet("B[0:8]"))

    plan = plan_move(Move(kind="lib-into", labels=()), [Row(copy, second), Row(first)])
    assert isinstance(plan, Rewrite), plan
    plan.commit()

    sdfg.validate()
    assert nx.has_path(first.nx, first.exit_node(reader), copy)


# Reproducer (never remove): an array a transition reads counted only by its memlets, so a call writing the element
# the transition reads crossed the block.
def test_an_array_a_transition_reads_counts_whole() -> None:
    sdfg = dace.SDFG("branching")
    sdfg.add_array("a", [16], dace.int64)
    sdfg.add_array("b", [16], dace.int64)
    sdfg.add_symbol("k", dace.int64)
    loop = dace.sdfg.state.LoopRegion("loop", "i < 2", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    start = loop.add_state("start", is_start_block=True)
    use = loop.add_state("use")
    loop.add_edge(start, use, dace.InterstateEdge(assignments={"k": "a[0]"}))
    use.add_nedge(use.add_read("a"), use.add_write("b"), dace.Memlet("a[5:10] -> [0:5]"))

    assert block_extents(loop, {"a"}, writes=False) == {"a": None}


# Reproducer (never remove): split-blocking lost the communicator of a Send, and the program no longer validated.
def test_a_started_send_keeps_its_communicator() -> None:
    sdfg = dace.SDFG("sending")
    for name, dtype in (("buf", dace.float64), ("to", dace.int32), ("tag", dace.int32)):
        sdfg.add_array(name, [1], dtype)
    sdfg.add_array("comm", [1], dace.dtypes.opaque("MPI_Comm"))
    state = sdfg.add_state()
    send = Send("send")
    send.add_in_connector("_comm")
    state.add_node(send)
    for conn, name in (("_buffer", "buf"), ("_dest", "to"), ("_tag", "tag"), ("_comm", "comm")):
        state.add_edge(state.add_read(name), None, send, conn, dace.Memlet(f"{name}[0]"))

    start = started(state, send)

    assert {edge.dst_conn for edge in state.in_edges(start)} <= set(start.in_connectors)
    assert "_comm" in start.in_connectors


# Reproducer (never remove): an array already named like the narrow copy was taken for it and overwritten.
def test_a_narrowed_index_array_leaves_an_array_of_the_same_name_alone() -> None:
    sdfg = dace.SDFG("narrowed")
    sdfg.add_array("idx", [8], dace.int64)
    sdfg.add_array("idx_int16", [2], dace.int16)
    sdfg.add_array("sink", [8], dace.int64)
    state = sdfg.add_state(is_start_block=True)
    doall(state, "use", {"x": state.add_read("idx")}, "sink")

    narrow_index_arrays(sdfg, ["idx"], dace.int16)

    sdfg.validate()
    accessed = {n.data for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.AccessNode)}
    assert "idx_int16" not in accessed
    assert not sdfg.arrays["idx_int16"].transient and sdfg.arrays["idx_int16"].shape == (2,)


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
