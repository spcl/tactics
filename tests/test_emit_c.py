# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The C emitter (``tactics/ir/emit_c.py``), one construct per test: nested bindings, loops, conditionals, copies and
array offsets."""

import dace
import pytest
from dace import subsets
from dace.sdfg.state import ConditionalBlock, ControlFlowRegion

from tactics.ir.emit_c import (
    body_c,
    conditional_c,
    copy_c,
    edge_assignment_lines,
    element,
    loop_c,
    nested_binding_lines,
    tasklet_c,
)

#: Size of the maps and arrays the C-emitter tests build.
TEST_SIZE = 10


# Reproducer: emit_c ignored nested symbol bindings, the C body referred to unbound inner names (tactics/ir/emit_c.py)
def test_nested_symbol_bindings_are_emitted_before_the_nested_body() -> None:
    outer = dace.SDFG("outer_bind")
    state = outer.add_state()
    entry, exit_node = state.add_map("m", {"i": "0:4"})
    inner = dace.SDFG("inner_bind")
    inner.add_symbol("j", dace.int64)
    inner.add_symbol("x", dace.int64)
    first = inner.add_state("first", is_start_block=True)
    second = inner.add_state("second")
    inner.add_edge(first, second, dace.InterstateEdge(assignments={"x": "j + 1"}))
    nest = state.add_nested_sdfg(inner, set(), set(), symbol_mapping={"j": "i + 1"})
    state.add_nedge(entry, nest, dace.Memlet())
    state.add_nedge(nest, exit_node, dace.Memlet())

    assert nested_binding_lines(nest) == ["j = (i + 1);"]
    assert body_c(state, entry) == ["j = (i + 1);", "x = (j + 1);"]


# Reproducer: emit_c always emitted a pre-tested for loop, an inverted post-tested loop mis-printed (tactics/ir/emit_c.py)
def test_inverted_loop_emits_a_post_tested_loop_like_the_python_side() -> None:
    sdfg = dace.SDFG("inverted_loop")
    loop = dace.sdfg.state.LoopRegion("loop", sdfg)
    loop.loop_variable = "i"
    loop.init_statement = dace.properties.CodeBlock("i = 0")
    loop.loop_condition = dace.properties.CodeBlock("i < 10")
    loop.update_statement = dace.properties.CodeBlock("i += 1")
    loop.inverted = True
    loop.update_before_condition = False
    loop.add_state("body", is_start_block=True)

    lines = loop_c(loop)

    assert lines[1] == "while (1) {"
    assert any(line.strip() == "if (!((i < 10))) break;" for line in lines)


# Reproducer: emit_c refused an inverted loop holding a continue, which would skip its exit test (tactics/ir/emit_c.py)
def test_inverted_loop_with_continue_is_refused() -> None:
    sdfg = dace.SDFG("inverted_continue")
    loop = dace.sdfg.state.LoopRegion("loop", sdfg)
    loop.loop_variable = "i"
    loop.init_statement = dace.properties.CodeBlock("i = 0")
    loop.loop_condition = dace.properties.CodeBlock("i < 10")
    loop.inverted = True
    body = loop.add_state("body", is_start_block=True)
    cont = loop.add_continue("cont")
    loop.add_edge(body, cont, dace.InterstateEdge())

    with pytest.raises(ValueError, match="continue"):
        loop_c(loop)


# Reproducer: emit_c ignored array offsets, the C body mis-indexed by the offset (tactics/ir/emit_c.py)
def test_element_shifts_by_the_array_offset() -> None:
    subset = subsets.Range([(0, 0, 1)])

    assert element("A", subset) == "A[0]"
    assert element("A", subset, (3,)) == "A[(0 + 3)]"


# Reproducer: emit_c ignored array offsets, the C body mis-indexed by the offset (tactics/ir/emit_c.py)
def test_body_c_shifts_accesses_by_the_array_offset() -> None:
    sdfg = dace.SDFG("offset_tasklet")
    sdfg.add_array("A", [TEST_SIZE], dace.float64)
    sdfg.add_array("B", [TEST_SIZE], dace.float64)
    sdfg.arrays["A"].offset = (2,)
    state = sdfg.add_state()
    read = state.add_read("A")
    write = state.add_write("B")
    tasklet = state.add_tasklet("t", {"a"}, {"b"}, "b = a")
    state.add_edge(read, None, tasklet, "a", dace.Memlet("A[3]"))
    state.add_edge(tasklet, "b", write, None, dace.Memlet("B[3]"))

    from tactics.ir.emit_c import tasklet_c

    lines = tasklet_c(state, tasklet)

    assert lines == ["B[3] = A[(3 + 2)];"], lines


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
