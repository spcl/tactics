# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The loops a kernel sits inside: their iterators are symbols the kernel takes, defined by the loop, and a
standalone check of the kernel needs a value for each."""

from __future__ import annotations

import copy
import logging
from collections.abc import Mapping

import dace
from dace.sdfg.state import BreakBlock, ControlFlowRegion, LoopRegion, SDFGState
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.parallelization.parallelize_loops import REFUSALS, ParallelizeLoops

from tactics.build.toolchain import SymbolValue

logger = logging.getLogger(__name__)

#: A loop's iteration count is halved to pick its middle iteration, an interior value that boundary reads miss.
HALF = 2

#: A loop bound as DaCe hands it out: an expression, or the string it was parsed from.
type SymbolicBound = dace.symbolic.SymbolicType | str


def enclosing_loops(state: SDFGState) -> list[LoopRegion]:
    """The counted loops around ``state``, outermost first, including those around the nested SDFGs it sits in."""
    loops: list[LoopRegion] = []
    region: ControlFlowRegion | None = state.parent_graph
    while region is not None:
        if isinstance(region, dace.SDFG):
            holder = region.parent  # the state holding this nested SDFG, ``None`` at the program's top
            region = holder.parent_graph if holder is not None else None
            continue
        if isinstance(region, LoopRegion) and region.loop_variable:
            loops.append(region)
        region = region.parent_graph
    return loops[::-1]


def has_unvalued_symbol(bounds: list[SymbolicBound], env: dict[dace.symbolic.symbol | str, int | float]) -> bool:
    """Whether a bound uses a symbol ``env`` has no value for: one only the running program computes."""
    known = {str(name) for name in env}
    return any(
        str(free) not in known for bound in bounds for free in dace.symbolic.pystr_to_symbolic(bound).free_symbols
    )


def middle_value(loop: LoopRegion, env: dict[dace.symbolic.symbol | str, int | float]) -> int | None:
    """The iterator value halfway through ``loop`` under ``env``, or ``None`` for a loop that is not a counted range or
    whose bounds use a symbol ``env`` has no value for (``gmres``'s ``kk_iter``, which the program computes)."""
    start = loop_analysis.get_init_assignment(loop)
    end = loop_analysis.get_loop_end(loop)
    stride = loop_analysis.get_loop_stride(loop)
    if start is None or end is None or stride is None:
        return None
    if has_unvalued_symbol([start, end, stride], env):
        return None
    first, last, step = (int(dace.symbolic.evaluate(x, env)) for x in (start, end, stride))
    count = (last - first) // step + 1
    return first + (max(count, 1) - 1) // HALF * step


def loop_symbol_values(state: SDFGState, sizes: Mapping[str, SymbolValue]) -> dict[str, int]:
    """A value for the iterator of each loop around ``state``: the middle of its range under ``sizes`` and the
    values already chosen for the loops outside it. A loop whose bounds need a value neither has, and so any loop
    inside it that needs its iterator, gets none."""
    env: dict[dace.symbolic.symbol | str, int | float] = {dace.symbolic.symbol(k): v for k, v in sizes.items()}
    values: dict[str, int] = {}
    for loop in enclosing_loops(state):
        value = middle_value(loop, env)
        if value is not None:
            values[loop.loop_variable] = value
            env[dace.symbolic.symbol(loop.loop_variable)] = value
    return values


def parallelize_loops(sdfg: dace.SDFG) -> tuple[int, list[str]]:
    """Lift every loop DaCe's :class:`ParallelizeLoops` accepts into a map: how many it lifted and, for each loop it
    left a loop, its label and DaCe's refusal (also logged)."""
    results: dict[str, object] = {}
    lifted = ParallelizeLoops().apply_pass(sdfg, results) or 0
    refusals = results.get(REFUSALS, {})
    assert isinstance(refusals, dict)
    left = [f"{loop.label}: {why.message if why else 'held back after acceptance'}" for loop, why in refusals.items()]
    for line in left:
        logger.info("loop left sequential, %s", line)
    return lifted, left


def at_full_count(sdfg: dace.SDFG) -> dace.SDFG:
    """``sdfg``, or a copy of it whose every break is an empty state, which DaCe's work-depth analysis costs: a loop
    that can leave early is then costed at all its iterations. With a break in the program it gives no cost at all."""
    if not any(isinstance(block, BreakBlock) for block in sdfg.all_control_flow_blocks(recursive=True)):
        return sdfg
    full = copy.deepcopy(sdfg)
    for region in list(full.all_control_flow_regions(recursive=True)):
        for block in [b for b in region.nodes() if isinstance(b, BreakBlock)]:
            state = SDFGState(block.label, sdfg=region.sdfg)
            region.add_node(state, is_start_block=region.start_block is block)
            for edge in region.in_edges(block):
                region.add_edge(edge.src, state, edge.data)
            region.remove_node(block)
    return full
