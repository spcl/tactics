# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Cleanup regression tests for ``tactics/ir/``: the C emitter's nested bindings, inverted loops and offsets, and the
deterministic order of :func:`paths_between`."""

import dace
from dace import subsets

from tactics.ir.comm import collect_between
from tactics.ir.emit_c import body_c, element, loop_c, nested_binding_lines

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

    try:
        loop_c(loop)
    except ValueError as exc:
        assert "continue" in str(exc)
    else:
        raise AssertionError("an inverted loop holding a continue was emitted")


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


# Reproducer: paths_between iterated a plain set, order depended on PYTHONHASHSEED (tactics/ir/comm.py)
def test_paths_between_collects_states_in_deterministic_label_order() -> None:
    sdfg = dace.SDFG("deterministic_paths")
    late = sdfg.add_state("b_state")
    early = sdfg.add_state("a_state")
    start = sdfg.add_state("start")
    wait = sdfg.add_state("wait")
    key_late: tuple[int, bool, frozenset[str]] = (id(late), False, frozenset())
    key_early: tuple[int, bool, frozenset[str]] = (id(early), True, frozenset())
    nodes_of = {
        key_late: late,
        key_early: early,
        (id(start), False, frozenset()): start,
        (id(wait), False, frozenset()): wait,
    }

    first = collect_between({key_late, key_early}, nodes_of, start, wait)
    second = collect_between({key_early, key_late}, nodes_of, start, wait)

    assert [state.label for state, stepped in first] == ["a_state", "b_state"]
    assert first == second
