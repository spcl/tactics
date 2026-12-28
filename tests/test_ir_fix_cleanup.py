# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Review fixes in ``tactics/ir/``: each test pins one fixed defect, tagged with its reproducer."""

import copy

import dace
import pytest
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion, LoopRegion

from tactics.ir import comm, depends, emit_python, python_text
from tactics.ir.accumulation import corners
from tactics.ir.emit_c import conditional_c, copy_c, edge_assignment_lines, loop_c, tasklet_c
from tactics.ir.extract import export_outside_reads


# Reproducer: copy_c silently picked a side when the memlet named neither end (tactics/ir/emit_c.py)
def test_copy_c_refuses_a_memlet_naming_neither_end() -> None:
    sdfg = dace.SDFG("copy_mismatch")
    for name in ("a", "b", "c"):
        sdfg.add_array(name, [4], dace.float64)
    state = sdfg.add_state()
    read, write = state.add_read("a"), state.add_write("b")
    edge = state.add_edge(read, None, write, None, dace.Memlet("c[0]"))

    with pytest.raises(ValueError, match="names neither"):
        copy_c(state, edge.data, read, write)


# Reproducer: math.ceil(float(value)) loses precision past 2**53 (tactics/ir/accumulation.py)
def test_corners_stay_exact_past_float_precision() -> None:
    big = 2**60

    assert corners("N + 1", {"N": (big, big)}) == (big + 1, big + 1)
    assert corners("N + 3", {"N": (big, big)}) == (big + 3, big + 3)


# Reproducer: the C view assigns on a conditional edge only under its condition, as DaCe codegen does; the Python
# emitter refuses such an edge, because its oracle cannot guard (tactics/ir/emit_c.py edge_assignment_lines)
def test_edge_assignment_lines_guards_a_conditional_edge() -> None:
    sdfg = dace.SDFG("guarded_assign")
    sdfg.add_symbol("sel", dace.int64)
    first = sdfg.add_state("first", is_start_block=True)
    second = sdfg.add_state("second")
    sdfg.add_edge(first, second, dace.InterstateEdge(condition="sel > 0", assignments={"k": "1"}))

    lines = [line.strip() for line in edge_assignment_lines(sdfg, first)]

    assert lines == ["if ((sel > 0)) {", "k = 1;", "}"], lines


# Reproducer: an edgeless transient View aborted the whole run (tactics/ir/depends.py)
def test_an_isolated_view_is_skipped_instead_of_aborting() -> None:
    sdfg = dace.SDFG("isolated_view")
    sdfg.add_array("a", [8], dace.float64)
    sdfg.add_view("v", [4], dace.float64, strides=[2])
    state = sdfg.add_state(is_start_block=True)
    state.add_read("a")
    state.add_access("v")

    assert depends.kernel_dependencies(sdfg).kernels == ()


# Reproducer: an edgeless View carrying a memlet is still refused (tactics/ir/depends.py)
def test_a_view_carrying_a_memlet_but_bound_to_nothing_is_still_refused() -> None:
    sdfg = dace.SDFG("dangling_view")
    sdfg.add_array("a", [8], dace.float64)
    sdfg.add_view("v", [4], dace.float64, strides=[2])
    state = sdfg.add_state(is_start_block=True)
    view = state.add_access("v")
    task = state.add_tasklet("t", {"x"}, set(), "print(x)")
    state.add_edge(state.add_read("a"), None, task, "x", dace.Memlet("a[0]"))
    state.add_edge(task, None, view, None, dace.Memlet("v[0]"))

    with pytest.raises(depends.UnsupportedProgram, match="binds no container"):
        depends.kernel_dependencies(sdfg)


# Reproducer: the operand size test looked up the unresolved memlet (tactics/ir/comm.py)
def test_operand_sizes_the_viewed_container_not_the_view() -> None:
    sdfg = dace.SDFG("view_operand")
    sdfg.add_array("big", [1024], dace.float64)
    sdfg.add_view("v", [1], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    state.add_edge(state.add_read("big"), None, state.add_access("v"), None, dace.Memlet("big[7]"))
    view = next(node for node in state.data_nodes() if node.data == "v")
    task = state.add_tasklet("t", {"x"}, set(), "print(x)")
    state.add_edge(view, None, task, "x", dace.Memlet("v[0]"))
    (edge,) = list(state.out_edges(view))

    shown = comm.operand(state, edge)

    assert shown.startswith("big[") and shown.endswith("]"), shown


# Reproducer: skeleton_rows collapsed duplicate signatures, hiding a removed row (tactics/ir/comm.py)
def test_skeleton_difference_sees_one_of_two_identical_rows_removed() -> None:
    before = comm.Skeleton("top", (), ("send", "send"), (), labels=(("send", "r0"), ("send", "r1")))
    after = comm.Skeleton("top", (), ("send",), (), labels=(("send", "r0"),))

    assert comm.skeleton_rows(before)[("send", 1)] == (("top",), "r1")
    assert comm.skeleton_difference(before, after) == "remove r1"


# Reproducer: sdfg.states() misses nested SDFG bodies while isolation_refusal recurses (tactics/ir/comm.py)
def test_program_states_reaches_states_of_nested_sdfgs() -> None:
    outer = dace.SDFG("outer_states")
    outer.add_array("a", [4], dace.float64)
    state = outer.add_state(is_start_block=True)
    inner = dace.SDFG("inner_states")
    inner.add_array("a", [4], dace.float64)
    nested = inner.add_state("nested_body", is_start_block=True)
    state.add_nested_sdfg(inner, set(), set())

    assert {block.label for block in comm.program_states(outer)} >= {state.label, nested.label}


# Reproducer: conditional_c emitted `} else {` for a non-last unconditional branch (tactics/ir/emit_c.py)
def test_conditional_c_refuses_an_unconditional_branch_before_its_last() -> None:
    sdfg = dace.SDFG("cond_mid_else")
    head = sdfg.add_state("head", is_start_block=True)
    block = ConditionalBlock("c", sdfg=sdfg)
    sdfg.add_node(block)
    sdfg.add_edge(head, block, dace.InterstateEdge())
    branches = [ControlFlowRegion(f"b{i}", sdfg=sdfg) for i in range(3)]
    for branch in branches:
        branch.add_state("s", is_start_block=True)
    block.add_branch("x > 0", branches[0])
    block.add_branch(None, branches[1])
    block.add_branch("y > 0", branches[2])

    with pytest.raises(ValueError, match="unconditional branch before its last"):
        conditional_c(block)


# Reproducer: tasklet_c substituted connector names inside string literals (tactics/ir/emit_c.py)
def test_tasklet_c_leaves_connector_names_inside_string_literals_alone() -> None:
    sdfg = dace.SDFG("tasklet_literal")
    sdfg.add_array("a", [4], dace.float64)
    sdfg.add_array("b", [4], dace.float64)
    state = sdfg.add_state()
    task = state.add_tasklet(
        "t", {"out"}, {"out2"}, 'printf("out=%d\\n", out); out2 = out;', language=dace.dtypes.Language.CPP
    )
    state.add_edge(state.add_read("a"), None, task, "out", dace.Memlet("a[0]"))
    state.add_edge(task, "out2", state.add_write("b"), None, dace.Memlet("b[0]"))

    assert tasklet_c(state, task) == ['printf("out=%d\\n", a[0]); b[0] = a[0];']


# Reproducer: non-inverted loop_lines with an update statement and a ContinueBlock (tactics/ir/emit_python.py)
def test_loop_lines_runs_the_update_before_a_continue() -> None:
    sdfg = dace.SDFG("loop_continue")
    sdfg.add_symbol("n", dace.int64)
    pre = sdfg.add_state("pre", is_start_block=True)
    loop = LoopRegion("loop", "i < n", "i", "i = 0", "i = i + 1", sdfg=sdfg)
    sdfg.add_node(loop)
    sdfg.add_edge(pre, loop, dace.InterstateEdge())
    inner = loop.add_state("inner", is_start_block=True)
    cont = loop.add_continue("cont")
    loop.add_edge(inner, cont, dace.InterstateEdge())

    lines = emit_python.loop_lines(emit_python.scope_of(sdfg), loop)
    update_at = next(i for i, line in enumerate(lines) if line.strip() == "i = i + 1")
    continued_at = next(i for i, line in enumerate(lines) if line.strip() == "continue")

    assert update_at < continued_at
    assert any(line.strip() == "continue;" for line in loop_c(loop))


# Reproducer: `&dst = &src` is invalid C for multi-element memlets (tactics/ir/emit_c.py)
def test_copy_c_emits_memcpy_for_a_multi_element_memlet() -> None:
    sdfg = dace.SDFG("copy_multi")
    sdfg.add_array("a", [8], dace.float64)
    sdfg.add_array("b", [8], dace.float64)
    state = sdfg.add_state()
    read, write = state.add_read("a"), state.add_write("b")
    edge = state.add_edge(read, None, write, None, dace.Memlet("a[0:8]"))

    line = copy_c(state, edge.data, read, write)

    assert line.startswith("memcpy(") and "sizeof(double)" in line, line


# Reproducer: single-element copies stay a plain assignment while multi-element ones copy bytes
# (tactics/ir/emit_c.py)
def test_copy_c_of_a_single_element_is_a_plain_assignment() -> None:
    sdfg = dace.SDFG("copy_single")
    sdfg.add_array("a", [8], dace.float64)
    sdfg.add_array("b", [8], dace.float64)
    state = sdfg.add_state()
    read, write = state.add_read("a"), state.add_write("b")
    edge = state.add_edge(read, None, write, None, dace.Memlet("a[3]"))

    assert copy_c(state, edge.data, read, write) == "b[3] = a[3];"


# Reproducer: `&` bound tighter than `-`, so a container that left the program was re-exported (tactics/ir/extract.py)
def test_export_outside_reads_ignores_a_container_nothing_reads_outside() -> None:
    parent = dace.SDFG("outer_export")
    parent.add_array("w", [4], dace.float64)
    state = parent.add_state(is_start_block=True)
    state.add_read("w")
    inner = dace.SDFG("inner_export")
    inner.add_array("w", [4], dace.float64)
    nest = state.add_nested_sdfg(inner, set(), set())
    before = {"w": copy.deepcopy(parent.arrays["w"]), "dead": copy.deepcopy(parent.arrays["w"])}

    export_outside_reads(parent, before, nest, state)

    assert "dead" not in parent.arrays and "dead" not in nest.out_connectors


# Reproducer: Normalize.visit_Call grew a branch per call family (tactics/ir/python_text.py)
def test_normalize_still_spells_every_call_family() -> None:
    names = python_text.names_of(dace.SDFG("calls"))
    cases = [
        "x = int_floor(a, b)",
        "x = ceiling(a)",
        "x = int_ceil(a, b)",
        "x = Max(a, b)",
        "x = sqrt(a)",
        "x = iround(a)",
    ]
    for code in cases:
        assert python_text.python(code, names)
    assert python_text.python("x = Max(a, b)", names) == ["x = max(a, b)"]
    assert python_text.python("x = iround(a)", names) == ["x = int(round_half_away(a))"]
