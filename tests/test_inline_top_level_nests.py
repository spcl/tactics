# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Reproducer (never remove): DaCe 1.2.0 removed the option that kept the widening to the top-level nests and ignored it
silently, so the kernel bodies inside doalls were widened too."""

import dace
import numpy as np
from dace.sdfg.dealias import convert_legacy_nested_sdfgs

from tactics.ir.names import inline_top_level_nsdfgs, top_level_nsdfgs


def body(name: str) -> dace.SDFG:
    """``y[0] = x[0] + 1``."""
    sdfg = dace.SDFG(name)
    for array in ("x", "y"):
        sdfg.add_array(array, [1], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    tasklet = state.add_tasklet("add", {"value"}, {"result"}, "result = value + 1")
    state.add_edge(state.add_read("x"), None, tasklet, "value", dace.Memlet("x[0]"))
    state.add_edge(tasklet, "result", state.add_write("y"), None, dace.Memlet("y[0]"))
    return sdfg


def program() -> dace.SDFG:
    """``b[3] = a[3] + 1`` in a top-level nest, then ``c[i] = b[i] + 1`` in a nest inside a doall."""
    sdfg = dace.SDFG("nests")
    for array in ("a", "b", "c"):
        sdfg.add_array(array, [8], dace.float64)
    first = sdfg.add_state(is_start_block=True)
    nest = first.add_nested_sdfg(body("top"), {"x"}, {"y"})
    first.add_edge(first.add_read("a"), None, nest, "x", dace.Memlet("a[3]"))
    first.add_edge(nest, "y", first.add_write("b"), None, dace.Memlet("b[3]"))
    second = sdfg.add_state_after(first)
    entry, leave = second.add_map("doall", {"i": "0:8"})
    inner = second.add_nested_sdfg(body("kernel"), {"x"}, {"y"})
    second.add_memlet_path(second.add_read("b"), entry, inner, dst_conn="x", memlet=dace.Memlet("b[i]"))
    second.add_memlet_path(inner, leave, second.add_write("c"), src_conn="y", memlet=dace.Memlet("c[i]"))
    convert_legacy_nested_sdfgs(sdfg)
    sdfg.validate()
    return sdfg


def test_a_top_level_nest_is_inlined_and_the_body_of_a_doall_stays() -> None:
    sdfg = program()

    assert inline_top_level_nsdfgs(sdfg) > 0

    sdfg.validate()
    assert top_level_nsdfgs(sdfg) == []
    kernels = [(n, state) for state in sdfg.states() for n in state.nodes() if isinstance(n, dace.nodes.NestedSDFG)]
    assert [[str(edge.data) for edge in state.all_edges(n)] for n, state in kernels] == [["b[i]", "c[i]"]]
    a, b, c = np.arange(8.0), np.zeros(8), np.zeros(8)
    sdfg(a=a, b=b, c=c)
    np.testing.assert_array_equal(b, [0, 0, 0, 4, 0, 0, 0, 0])
    np.testing.assert_array_equal(c, b + 1)
