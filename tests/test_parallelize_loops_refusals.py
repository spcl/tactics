# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""``parallelize_loops`` lifts what DaCe's ParallelizeLoops accepts and names every loop it left a loop."""

from __future__ import annotations

import dace

from tactics.ir.loops import parallelize_loops

N = dace.symbol("N")


@dace.program
def prefix_and_scale(a: dace.float64[N], b: dace.float64[N]) -> None:
    for i in range(1, N):
        a[i] = a[i - 1] + 1.0
    for j in range(N):
        b[j] = b[j] * 2.0


# Reproducer (never remove): a carried loop stayed a loop with no word of why (icon_vt.py stage 1, blocked_fp.py prepare_pointwise, LoopToMap direct calls)
def test_a_carried_loop_is_named_with_its_refusal_and_the_independent_one_is_lifted() -> None:
    sdfg = prefix_and_scale.to_sdfg(simplify=True)
    lifted, kept = parallelize_loops(sdfg)
    assert lifted == 1
    assert len(kept) == 1 and "a" in kept[0]
