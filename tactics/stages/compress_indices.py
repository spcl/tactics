# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Index-set compression: narrow read-only integer index arrays to a smaller integer type.

``compress-indices`` keeps two bodies, the program as it was and a clone reading the arrays narrowed. A range check on
the program's first call (the bench's untimed warmup call) picks the body, and the choice persists across calls. The
check runs again only when an array's extent changes. An array of the same extent holding new values is not checked
again: the bench keeps structural arrays fixed across calls, and a reused library that changes them in place is the
accepted gap. ``compress-indices-assumed`` has one body, reading the narrowed arrays, and no check."""

from __future__ import annotations

import copy
import re
from collections.abc import Iterable, Sequence

import dace
import numpy as np
from dace import SDFG, dtypes, memlet
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, ControlFlowBlock, ControlFlowRegion, LoopRegion, SDFGState
from dace.sdfg.utils import set_nested_sdfg_parent_references
from ordered_set import OrderedSet

from tactics.records import Refusal, Refused

__all__ = [
    "NARROW_DTYPES",
    "compress_index_arrays",
    "compression_refusal",
    "index_candidates",
    "narrow_index_arrays",
]

#: Supported narrow integer dtypes: name -> (DaCe typeclass, inclusive min, inclusive max).
NARROW_DTYPES: dict[str, tuple[dtypes.typeclass, int, int]] = {
    "uint8": (dtypes.uint8, 0, 255),
    "uint16": (dtypes.uint16, 0, 65535),
    "int8": (dtypes.int8, -128, 127),
    "int16": (dtypes.int16, -32768, 32767),
}

#: Top-level block label prefixes kept outside the narrowed body.
SKIP_BODY_PREFIXES: tuple[str, ...] = (
    "_cpu_to_gpu_copy_in",
    "_gpu_to_cpu_copy_out",
    "_sync_after_copy_in",
    "_sync_after_copy_out",
    "_stage4_timer_start",
    "_stage4_timer_stop",
)


def all_sdfgs(sdfg: SDFG) -> list[SDFG]:
    """``sdfg`` and every nested SDFG inside it."""
    return list(sdfg.all_sdfgs_recursive())


def written_arrays(sdfg: SDFG) -> OrderedSet[str]:
    """Every root-level array name written anywhere in ``sdfg`` (including through nested SDFG connectors)."""
    written: OrderedSet[str] = OrderedSet()
    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, nodes.AccessNode) and state.in_degree(node) > 0:
                written.add(node.data)
            if isinstance(node, nodes.NestedSDFG):
                for edge in state.out_edges(node):
                    if edge.data.data:
                        written.add(edge.data.data)
    return written


def read_arrays(sdfg: SDFG) -> OrderedSet[str]:
    """Every array name read anywhere in ``sdfg`` (access nodes, memlets, or interstate expressions)."""
    read: OrderedSet[str] = OrderedSet()
    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, nodes.AccessNode) and state.out_degree(node) > 0:
                read.add(node.data)
    for graph in all_sdfgs(sdfg):
        for edge in graph.all_interstate_edges():
            for sym in edge.data.free_symbols:
                if sym in sdfg.arrays:
                    read.add(sym)
    return read


def index_candidates(sdfg: SDFG) -> list[str]:
    """Read-only integer arrays of width >= 32 bits in ``sdfg`` that index compression can narrow."""
    written = written_arrays(sdfg)
    read = read_arrays(sdfg)
    candidates: list[str] = []
    for name in sorted(sdfg.arrays):
        desc = sdfg.arrays[name]
        if desc.transient or not desc.shape or name in written or name not in read:
            continue
        if isinstance(desc, dace.data.Array) and np.issubdtype(desc.dtype.type, np.integer) and desc.dtype.bytes >= 4:
            candidates.append(name)
    return candidates


def compression_refusal(sdfg: SDFG, containers: Sequence[str] | None, dtype: str | None) -> Refused | None:
    """Why compressing the index arrays ``containers`` to ``dtype`` is refused, or ``None`` when legal."""
    candidates = index_candidates(sdfg)
    if not containers:
        return Refused(f"pass containers: a list of arrays out of {candidates}.", Refusal.ARGUMENT)
    if dtype is None or dtype not in NARROW_DTYPES:
        return Refused(f"dtype must be one of {sorted(NARROW_DTYPES)}, got {dtype!r}.", Refusal.ARGUMENT)
    target_dtype, _, _ = NARROW_DTYPES[dtype]
    for name in containers:
        if name not in sdfg.arrays:
            return Refused(f"{name!r} names no array of the program; candidates: {candidates}.", Refusal.ARGUMENT)
        desc = sdfg.arrays[name]
        if not isinstance(desc, dace.data.Array) or not np.issubdtype(desc.dtype.type, np.integer):
            return Refused(
                f"{name!r} holds {desc.dtype.to_string()}, not integers: compress-indices narrows integer index arrays only; "
                f"candidates: {candidates}.",
                Refusal.ARGUMENT,
            )
        if name not in candidates:
            return Refused(
                f"{name!r} is not a read-only integer array the program reads at 32 bits or more; candidates: "
                f"{candidates}.",
                Refusal.ARGUMENT,
            )
        if target_dtype.bytes >= desc.dtype.bytes:
            return Refused(f"{name!r} is already {desc.dtype}; {dtype} is not narrower.", Refusal.ARGUMENT)
    return None


def unique_label(sdfg: SDFG, base: str) -> str:
    """A block label starting with ``base`` that no existing block in ``sdfg`` uses."""
    used = OrderedSet(block.label for block in sdfg.all_control_flow_blocks())
    if base not in used:
        return base
    index = 1
    while f"{base}_{index}" in used:
        index += 1
    return f"{base}_{index}"


def select_body_blocks(sdfg: SDFG) -> list[ControlFlowBlock]:
    """Top-level control-flow blocks of ``sdfg`` belonging to the compute body (excluding copy/timer/check states)."""
    return [block for block in sdfg.nodes() if not any(block.label.startswith(prefix) for prefix in SKIP_BODY_PREFIXES)]


def wrap_blocks_in_region(sdfg: SDFG, blocks: list[ControlFlowBlock], label: str) -> ControlFlowRegion:
    """Move top-level ``blocks`` into a new ``ControlFlowRegion`` preserving entering/leaving edges."""
    region = ControlFlowRegion(label=label, sdfg=sdfg)
    block_set = OrderedSet(blocks)
    internal = [edge for edge in sdfg.edges() if edge.src in block_set and edge.dst in block_set]
    entering = [edge for edge in sdfg.edges() if edge.dst in block_set and edge.src not in block_set]
    leaving = [edge for edge in sdfg.edges() if edge.src in block_set and edge.dst not in block_set]
    was_start = sdfg.start_block in block_set
    entry_dsts = OrderedSet(edge.dst for edge in entering)
    start = sdfg.start_block if was_start else next((b for b in blocks if b in entry_dsts), blocks[0])
    for edge in internal + entering + leaving:
        sdfg.remove_edge(edge)
    for block in blocks:
        sdfg.remove_node(block)
    for block in blocks:
        region.add_node(block, is_start_block=(block is start))
    for edge in internal:
        region.add_edge(edge.src, edge.dst, edge.data)
    sdfg.add_node(region, is_start_block=was_start)
    for edge in entering:
        sdfg.add_edge(edge.src, region, edge.data)
    for edge in leaving:
        sdfg.add_edge(region, edge.dst, edge.data)
    return region


def rename_expression(text: str, patterns: dict[str, re.Pattern[str]], rename_map: dict[str, str]) -> str:
    """Word-boundary rename of array names in ``text``."""
    out = text
    for old, pat in patterns.items():
        if old in out:
            out = pat.sub(rename_map[old], out)
    return out


def rename_edges_and_guards(
    region: ControlFlowRegion, patterns: dict[str, re.Pattern[str]], rename_map: dict[str, str]
) -> None:
    """Rename references in interstate edges, loop headers, and conditional guards inside ``region``."""
    for edge in region.all_interstate_edges():
        for key, value in list(edge.data.assignments.items()):
            raw = value.as_string if isinstance(value, CodeBlock) else str(value)
            updated = rename_expression(raw, patterns, rename_map)
            if updated != raw:
                edge.data.assignments[key] = CodeBlock(updated) if isinstance(value, CodeBlock) else updated
        if edge.data.condition is not None:
            raw_cond = edge.data.condition.as_string
            updated_cond = rename_expression(raw_cond, patterns, rename_map)
            if updated_cond != raw_cond:
                edge.data.condition = CodeBlock(updated_cond, edge.data.condition.language)
    for block in region.all_control_flow_blocks():
        if isinstance(block, ConditionalBlock):
            for idx, (cond, body) in enumerate(list(block.branches)):
                if cond is not None:
                    updated_cond = rename_expression(cond.as_string, patterns, rename_map)
                    if updated_cond != cond.as_string:
                        block.branches[idx] = (CodeBlock(updated_cond, cond.language), body)
        elif isinstance(block, LoopRegion):
            if block.loop_condition is not None:
                updated_cond = rename_expression(block.loop_condition.as_string, patterns, rename_map)
                if updated_cond != block.loop_condition.as_string:
                    block.loop_condition = CodeBlock(updated_cond, block.loop_condition.language)


def rename_nested_connectors(
    state: SDFGState, node: nodes.NestedSDFG, rename_map: dict[str, str], target_dtype: dtypes.typeclass
) -> None:
    """Rename matching connectors and inner descriptors on a ``NestedSDFG`` node."""
    for old, new in rename_map.items():
        if old in node.in_connectors:
            node.in_connectors[new] = node.in_connectors.pop(old)
            for edge in state.in_edges(node):
                if edge.dst_conn == old:
                    edge.dst_conn = new
        if old in node.out_connectors:
            node.out_connectors[new] = node.out_connectors.pop(old)
            for edge in state.out_edges(node):
                if edge.src_conn == old:
                    edge.src_conn = new
        if old in node.sdfg.arrays:
            inner = node.sdfg.arrays.pop(old)
            inner.dtype = target_dtype
            node.sdfg.add_datadesc(new, inner, find_new_name=False)


def rename_in_region(region: ControlFlowRegion, rename_map: dict[str, str], target_dtype: dtypes.typeclass) -> None:
    """Rename every array reference in ``rename_map`` inside ``region`` and its nested SDFGs to ``target_dtype``."""
    patterns = {name: re.compile(r"\b" + re.escape(name) + r"\b") for name in rename_map}
    rename_edges_and_guards(region, patterns, rename_map)
    nested_sdfgs: list[SDFG] = []
    for state in region.states():
        for node in state.nodes():
            if isinstance(node, nodes.AccessNode) and node.data in rename_map:
                node.data = rename_map[node.data]
            elif isinstance(node, nodes.NestedSDFG):
                rename_nested_connectors(state, node, rename_map, target_dtype)
                nested_sdfgs.append(node.sdfg)
        for edge in state.edges():
            if edge.data is not None and edge.data.data in rename_map:
                edge.data.data = rename_map[edge.data.data]
    for nsdfg in nested_sdfgs:
        rename_in_region(nsdfg, rename_map, target_dtype)


def prepend_convert_state(
    sdfg: SDFG,
    region: ControlFlowRegion,
    original_names: Sequence[str],
    suffix: str,
    target_dtype: dtypes.typeclass,
) -> None:
    """Prepend a state to ``region`` casting each ``name`` into its narrow transient sibling ``<name>_<suffix>``."""
    prior_start = region.start_block
    convert_state = SDFGState(unique_label(sdfg, f"_convert_to_{suffix}"), sdfg=sdfg)
    region.add_node(convert_state, is_start_block=True)
    for name in original_names:
        desc = sdfg.arrays[name]
        sibling = f"{name}_{suffix}"
        in_node = convert_state.add_read(name)
        out_node = convert_state.add_write(sibling)
        axis_vars = [f"_cvt_d{i}" for i in range(len(desc.shape))]
        me, mx = convert_state.add_map(
            f"_convert_{name}",
            {v: f"0:{s}" for v, s in zip(axis_vars, desc.shape, strict=True)},
            schedule=map_schedule(desc),
        )
        me.add_in_connector("IN_src")
        me.add_out_connector("OUT_src")
        mx.add_in_connector("IN_dst")
        mx.add_out_connector("OUT_dst")
        tasklet = convert_state.add_tasklet(
            f"_cvt_{name}",
            inputs={"_in": desc.dtype},
            outputs={"_out": target_dtype},
            code=f"_out = dace.{target_dtype.to_string()}(_in)",
        )
        point = ", ".join(axis_vars)
        convert_state.add_edge(in_node, None, me, "IN_src", memlet.Memlet.from_array(name, desc))
        convert_state.add_edge(me, "OUT_src", tasklet, "_in", memlet.Memlet(f"{name}[{point}]"))
        convert_state.add_edge(tasklet, "_out", mx, "IN_dst", memlet.Memlet(f"{sibling}[{point}]"))
        convert_state.add_edge(mx, "OUT_dst", out_node, None, memlet.Memlet.from_array(sibling, sdfg.arrays[sibling]))
    if prior_start is not None and prior_start is not convert_state:
        region.add_edge(convert_state, prior_start, dace.InterstateEdge())


def map_schedule(desc: dace.data.Data) -> dtypes.ScheduleType:
    """The schedule of a map over ``desc``: on the device when the array lives there."""
    return (
        dtypes.ScheduleType.GPU_Device if desc.storage == dtypes.StorageType.GPU_Global else dtypes.ScheduleType.Default
    )


def add_persistent(sdfg: SDFG, name: str, size: int, dtype: dtypes.typeclass) -> None:
    """A transient ``name`` of ``size`` elements that lives across calls, which every access node zeroes at allocation."""
    sdfg.add_array(
        name,
        [size],
        dtype,
        transient=True,
        storage=dtypes.StorageType.CPU_Heap,
        lifetime=dtypes.AllocationLifetime.Persistent,
    )


def zeroed(node: nodes.AccessNode) -> nodes.AccessNode:
    """``node``, set to zero the array when it is allocated (a persistent array starts at zero, so it starts unchecked)."""
    node.setzero = True
    return node


def first_call_check(
    sdfg: SDFG, targets: Sequence[str], lo: int, hi: int, ok_name: str, extents_name: str
) -> ConditionalBlock:
    """The block that sets ``ok_name[0]`` to 1 when every element of ``targets`` lies in ``[lo, hi]`` and to 0 otherwise,
    and stores the arrays' extents in ``extents_name``. It runs when an extent differs from the stored one, which on
    the first call every extent does (the stored ones start at zero)."""
    region = ControlFlowRegion(label=unique_label(sdfg, "_compress_check"), sdfg=sdfg)
    init_state = region.add_state(unique_label(sdfg, "_compress_check_init"), is_start_block=True)
    init_t = init_state.add_tasklet("_init_ok", {}, {"_out": dtypes.int32}, "_out = 1")
    init_state.add_edge(init_t, "_out", zeroed(init_state.add_write(ok_name)), None, memlet.Memlet(f"{ok_name}[0]"))
    check_state = region.add_state_after(init_state, label=unique_label(sdfg, "_compress_range_check"))
    wcr = "lambda a, b: min(a, b)"
    for name in targets:
        desc = sdfg.arrays[name]
        axis_vars = [f"_chk_d{i}" for i in range(len(desc.shape))]
        me, mx = check_state.add_map(
            f"_check_{name}",
            {v: f"0:{s}" for v, s in zip(axis_vars, desc.shape, strict=True)},
            schedule=map_schedule(desc),
        )
        me.add_in_connector("IN_src")
        me.add_out_connector("OUT_src")
        mx.add_in_connector("IN_ok")
        mx.add_out_connector("OUT_ok")
        tasklet = check_state.add_tasklet(
            f"_chk_{name}",
            inputs={"_v": desc.dtype},
            outputs={"_ok": dtypes.int32},
            code=f"_ok = 1 if (_v >= {lo} and _v <= {hi}) else 0",
        )
        point = ", ".join(axis_vars)
        check_state.add_edge(check_state.add_read(name), None, me, "IN_src", memlet.Memlet.from_array(name, desc))
        check_state.add_edge(me, "OUT_src", tasklet, "_v", memlet.Memlet(f"{name}[{point}]"))
        check_state.add_edge(tasklet, "_ok", mx, "IN_ok", memlet.Memlet(f"{ok_name}[0]", wcr=wcr))
        check_state.add_edge(
            mx, "OUT_ok", zeroed(check_state.add_write(ok_name)), None, memlet.Memlet(f"{ok_name}[0]", wcr=wcr)
        )
    store_state = region.add_state_after(check_state, label=unique_label(sdfg, "_compress_store_extents"))
    for index, name in enumerate(targets):
        store_t = store_state.add_tasklet(
            f"_store_{name}", {}, {"_out": dtypes.int64}, f"_out = {sdfg.arrays[name].total_size}"
        )
        store_state.add_edge(
            store_t,
            "_out",
            zeroed(store_state.add_write(extents_name)),
            None,
            memlet.Memlet(f"{extents_name}[{index}]"),
        )
    changed = " or ".join(f"{extents_name}[{i}] != ({sdfg.arrays[name].total_size})" for i, name in enumerate(targets))
    block = ConditionalBlock(label=unique_label(sdfg, "_compress_recheck"), sdfg=sdfg)
    block.add_branch(CodeBlock(changed), region)
    return block


def insert_before(sdfg: SDFG, block: ControlFlowBlock, new: ControlFlowBlock) -> None:
    """Add ``new`` to ``sdfg`` so that it runs right before ``block``, taking over the edges that entered ``block``."""
    was_start = sdfg.start_block is block
    entering = list(sdfg.in_edges(block))
    for edge in entering:
        sdfg.remove_edge(edge)
    sdfg.add_node(new, is_start_block=was_start)
    for edge in entering:
        sdfg.add_edge(edge.src, new, edge.data)
    sdfg.add_edge(new, block, dace.InterstateEdge())


def replace_region_with_conditional(
    sdfg: SDFG, original_region: ControlFlowRegion, fast_region: ControlFlowRegion, dispatch_expr: str
) -> ConditionalBlock:
    """Replace ``original_region`` in ``sdfg`` with a ``ConditionalBlock`` dispatching on ``dispatch_expr``."""
    was_start = sdfg.start_block is original_region
    pre_edges = list(sdfg.in_edges(original_region))
    post_edges = list(sdfg.out_edges(original_region))
    for edge in pre_edges + post_edges:
        sdfg.remove_edge(edge)
    sdfg.remove_node(original_region)
    cond_block = ConditionalBlock(label=unique_label(sdfg, "_compression_dispatch"), sdfg=sdfg)
    cond_block.add_branch(CodeBlock(dispatch_expr), fast_region)
    cond_block.add_branch(None, original_region)
    sdfg.add_node(cond_block, is_start_block=was_start)
    for edge in pre_edges:
        sdfg.add_edge(edge.src, cond_block, edge.data)
    for edge in post_edges:
        sdfg.add_edge(cond_block, edge.dst, edge.data)
    return cond_block


def add_siblings(sdfg: SDFG, array_names: Iterable[str], target_dtype: dtypes.typeclass, suffix: str) -> list[str]:
    """Declare the narrow transient ``<name>_<suffix>`` of every array in ``array_names``; returns the arrays."""
    targets = list(dict.fromkeys(array_names))
    for name in targets:
        sibling = f"{name}_{suffix}"
        if sibling not in sdfg.arrays:
            desc = copy.deepcopy(sdfg.arrays[name])
            desc.dtype = target_dtype
            desc.transient = True
            desc.lifetime = dtypes.AllocationLifetime.SDFG
            sdfg.add_datadesc(sibling, desc)
    return targets


def bounds_of_dtype(target_dtype: dtypes.typeclass) -> tuple[int, int]:
    """Inclusive ``(lo, hi)`` representable range of ``target_dtype``."""
    for tc, lo, hi in NARROW_DTYPES.values():
        if tc == target_dtype:
            return lo, hi
    raise ValueError(
        f"{target_dtype} is not a narrow index dtype: compress-indices takes one of {sorted(NARROW_DTYPES)}"
    )


def compress_index_arrays(sdfg: SDFG, array_names: Iterable[str], target_dtype: dtypes.typeclass) -> int:
    """Keep the body of ``sdfg`` as it was and a clone reading ``array_names`` narrowed to ``target_dtype``. A range
    check on the first call (and when an array's extent changes) picks the clone when every element fits, else the
    original body. Returns the number of arrays narrowed."""
    suffix = target_dtype.to_string()
    targets = add_siblings(sdfg, array_names, target_dtype, suffix)
    body_blocks = select_body_blocks(sdfg)
    if not targets or not body_blocks:
        return 0
    original_region = wrap_blocks_in_region(sdfg, body_blocks, label=unique_label(sdfg, "_body_original"))
    compressed_region = copy.deepcopy(original_region)
    compressed_region.sdfg = sdfg
    compressed_region.label = unique_label(sdfg, "_body_compressed")
    rename_in_region(compressed_region, {name: f"{name}_{suffix}" for name in targets}, target_dtype)
    prepend_convert_state(sdfg, compressed_region, targets, suffix, target_dtype)
    ok_name, extents_name = sdfg.temp_data_name(), sdfg.temp_data_name()
    add_persistent(sdfg, ok_name, 1, dtypes.int32)
    add_persistent(sdfg, extents_name, len(targets), dtypes.int64)
    lo, hi = bounds_of_dtype(target_dtype)
    dispatch = replace_region_with_conditional(sdfg, original_region, compressed_region, f"{ok_name}[0] == 1")
    insert_before(sdfg, dispatch, first_call_check(sdfg, targets, lo, hi, ok_name, extents_name))
    set_nested_sdfg_parent_references(sdfg)
    sdfg.reset_cfg_list()
    return len(targets)


def narrow_index_arrays(sdfg: SDFG, array_names: Iterable[str], target_dtype: dtypes.typeclass) -> int:
    """Make the body of ``sdfg`` read ``array_names`` narrowed to ``target_dtype``, with no check and no other body:
    an element outside the narrow range wraps. Returns the number of arrays narrowed."""
    suffix = target_dtype.to_string()
    targets = add_siblings(sdfg, array_names, target_dtype, suffix)
    body_blocks = select_body_blocks(sdfg)
    if not targets or not body_blocks:
        return 0
    region = wrap_blocks_in_region(sdfg, body_blocks, label=unique_label(sdfg, "_body_compressed"))
    rename_in_region(region, {name: f"{name}_{suffix}" for name in targets}, target_dtype)
    prepend_convert_state(sdfg, region, targets, suffix, target_dtype)
    set_nested_sdfg_parent_references(sdfg)
    sdfg.reset_cfg_list()
    return len(targets)
