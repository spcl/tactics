# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Persistent kernels: the runs of blocks and of kernels that ``persistent-kernel`` and ``run-on-*-persistent`` launch
once, and why one is refused."""

from __future__ import annotations

from collections.abc import Sequence
from collections.abc import Set as AbstractSet

import dace
from dace.libraries.standard.nodes.external_call import ExternalCall
from dace.sdfg import nodes
from dace.sdfg.state import ControlFlowBlock, ControlFlowRegion, LoopRegion, SDFGState
from dace.transformation.passes.megakernel.discovery import holds_jump, linear_chain

from tactics.answer_models import Device
from tactics.ir.introspect import Row
from tactics.ir.names import tree_label
from tactics.records import Refusal, Refused
from tactics.stages.kernel import kernel_form, persistent_loops
from tactics.stages.scopes import node_boundary


def holds_doall(block: ControlFlowBlock) -> bool:
    return any(isinstance(n, nodes.MapEntry) for n, _ in block.all_nodes_recursive())


def block_chain(region: ControlFlowRegion) -> list[ControlFlowBlock] | None:
    """Ordered blocks of ``region`` if they form a single unconditional chain, else ``None`` (conditionals have no
    start block)."""
    if region.start_block is None:
        return None
    chain: list[ControlFlowBlock] | None = linear_chain(region)
    return chain


def persistent_runs(body: dace.SDFG) -> list[tuple[str, ...]]:
    """What ``persistent-kernel`` is offered on in a kernel's ``body``: each for loop holding doalls, and each longest
    run of two or more blocks holding doalls in a region whose blocks follow one another. Blocks without doalls between
    them are glue MegakernelLoops runs inside the persistent kernel."""
    runs: list[tuple[str, ...]] = []
    for region in body.all_control_flow_regions(recursive=True):
        blocks = [b for b in region.nodes() if not holds_jump(b)]  # MegakernelLoops runs no block with a jump
        runs += [(b.label,) for b in blocks if isinstance(b, LoopRegion) and b.loop_variable and holds_doall(b)]
        with_doalls = [b.label for b in block_chain(region) or [] if b in blocks and holds_doall(b)]
        if len(with_doalls) > 1:
            runs.append(tuple(with_doalls))
    return runs


def external_calls_in(block: ControlFlowBlock) -> list[ExternalCall]:
    """The kernels ``block`` holds, at any depth."""
    return [n for n, _ in block.all_nodes_recursive() if isinstance(n, ExternalCall)]


def lies_in(state: ControlFlowBlock | None, blocks: AbstractSet[str], body: dace.SDFG) -> bool:
    """Whether ``state`` of ``body`` is one of ``blocks`` or lies in one, at any depth."""
    block = state
    while block is not None and block is not body:
        if block.label in blocks:
            return True
        block = block.parent_graph
    return False


def megakernel_refusal(ext: ExternalCall, device: Device, blocks: Sequence[str]) -> Refused | None:
    """Why MegakernelLoops runs none of ``blocks`` of kernel ``ext`` as one persistent kernel on ``device``, or
    ``None``: tried on the kernel's scheduled body."""
    trial = kernel_form(device).schedule(node_boundary(ext))
    if persistent_loops(trial, device, set(blocks)) > 0:
        return None
    return Refused(
        f"blocked by MegakernelLoops: {', '.join(blocks)} are not consecutive blocks of one region whose doalls run "
        "together (control flow reading only grid-uniform values), or, on the GPU, no bound of their doalls' work is "
        "known.",
        Refusal.WRONG_ROW_KIND,
    )


def run_block(row: Row) -> ControlFlowBlock | Refused:
    """The block a ``persistent-kernel`` row stands for: a for loop or a state itself, a doall its state."""
    obj, state = row
    if isinstance(obj, nodes.MapEntry) and state is not None:
        return state
    if isinstance(obj, LoopRegion) and holds_jump(obj):
        return Refused(
            f"persistent-kernel runs no loop that leaves early: {tree_label(obj)!r} breaks, continues or returns.",
            Refusal.WRONG_ROW_KIND,
        )
    if isinstance(obj, SDFGState) or (isinstance(obj, LoopRegion) and obj.loop_variable):
        return obj
    return Refused(
        f"persistent-kernel takes for loops, states and doalls; {tree_label(obj)!r} is a {type(obj).__name__}.",
        Refusal.WRONG_ROW_KIND,
    )


def run_blocks(rows: Sequence[Row]) -> list[str] | Refused:
    """The labels of the blocks ``rows`` name, in program order without repeats: a for loop or a state itself, a doall
    its state, or why they are no persistent run: a row of another kind, blocks of two regions, or a block between
    them that holds doalls."""
    found: list[ControlFlowBlock] = []
    for row in rows:
        block = run_block(row)
        if isinstance(block, Refused):
            return block
        if block not in found:
            found.append(block)
    region = found[0].parent_graph
    order = block_chain(region) or [found[0]]
    if any(b.parent_graph is not region or b not in order for b in found):
        return Refused(
            f"persistent-kernel takes rows of one region that follow one another; {[b.label for b in found]} are not.",
            Refusal.WRONG_ROW_KIND,
        )
    held = sorted(order.index(b) for b in found)
    if any(holds_doall(b) for b in order[held[0] : held[-1] + 1] if b not in found):
        return Refused(
            f"persistent-kernel takes consecutive rows; a block between {[b.label for b in found]} holds doalls.",
            Refusal.WRONG_ROW_KIND,
        )
    return [b.label for b in sorted(found, key=order.index)]


def consecutive_refusal(names: Sequence[str], homes: Sequence[SDFGState]) -> Refused | None:
    """Why the kernels ``names``, in the states ``homes``, are no consecutive kernels: they sit in different regions,
    a block between them holds a doall or another kernel, or their states hold work besides them."""
    region = homes[0].parent_graph
    order = block_chain(region) if all(home.parent_graph is region for home in homes) else None
    if order is None or not all(home in order for home in homes):
        return Refused(f"{', '.join(names)} are not kernels of one straight run of blocks.", Refusal.WRONG_ROW_KIND)
    span = order[min(map(order.index, homes)) : max(map(order.index, homes)) + 1]
    busy = [block.label for block in span if holds_doall(block) or len(external_calls_in(block)) != (block in homes)]
    if not busy:
        return None
    return Refused(
        f"{', '.join(busy)} hold work besides the kernels {', '.join(names)}: they are no consecutive kernels.",
        Refusal.WRONG_ROW_KIND,
    )
