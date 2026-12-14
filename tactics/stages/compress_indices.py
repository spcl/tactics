# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Index-set compression passes: narrow integer index arrays under symbolic or runtime bounds, and fold
single-valued index arrays to symbolic expressions."""

from __future__ import annotations

import copy
import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import dace
import numpy as np
import sympy
from dace import SDFG, dtypes, memlet, symbolic
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.state import ConditionalBlock, ControlFlowBlock, ControlFlowRegion, LoopRegion, SDFGState
from dace.sdfg.utils import set_nested_sdfg_parent_references
from sympy.core.function import AppliedUndef

from tactics.records import Refusal, Refused

__all__ = [
    "NARROW_DTYPES",
    "IndexConstraint",
    "compress_index_arrays",
    "compression_refusal",
    "fold_index_accesses",
    "index_candidates",
]

#: Supported narrow integer dtypes: name -> (DaCe typeclass, inclusive min, inclusive max).
NARROW_DTYPES: dict[str, tuple[dtypes.typeclass, int, int]] = {
    "uint8": (dtypes.uint8, 0, 255),
    "uint16": (dtypes.uint16, 0, 65535),
    "int8": (dtypes.int8, -128, 127),
    "int16": (dtypes.int16, -32768, 32767),
}

#: Top-level block label prefixes kept outside the cloned body region during compression dispatch.
SKIP_BODY_PREFIXES: tuple[str, ...] = (
    "_cpu_to_gpu_copy_in",
    "_gpu_to_cpu_copy_out",
    "_sync_after_copy_in",
    "_sync_after_copy_out",
    "_compression_precondition_check",
    "_stage4_timer_start",
    "_stage4_timer_stop",
)

#: State label for abort-on-violation precondition checks.
CHECK_STATE_LABEL = "_compression_precondition_check"


@dataclass(frozen=True, slots=True)
class IndexConstraint:
    """Symbolic runtime predicate guarding an index compression or fold (C-boolean or Python-boolean syntax)."""

    expr: str

    def python_expr(self) -> str:
        """Predicate translated to Python boolean syntax for ``ConditionalBlock`` guards."""
        return (
            self.expr.replace("&&", " and ")
            .replace("||", " or ")
            .replace("!=", "__NE__")
            .replace("!", " not ")
            .replace("__NE__", "!=")
        )

    def c_expr(self) -> str:
        """Predicate translated to C boolean syntax for precondition checks."""
        text = re.sub(r"\band\b", "&&", self.expr)
        text = re.sub(r"\bor\b", "||", text)
        return re.sub(r"\bnot\b", "!", text)


def all_sdfgs(sdfg: SDFG) -> list[SDFG]:
    """``sdfg`` and every nested SDFG inside it."""
    return list(sdfg.all_sdfgs_recursive())


def written_arrays(sdfg: SDFG) -> set[str]:
    """Every root-level array name written anywhere in ``sdfg`` (including through nested SDFG connectors)."""
    written: set[str] = set()
    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, nodes.AccessNode) and state.in_degree(node) > 0:
                written.add(node.data)
            if isinstance(node, nodes.NestedSDFG):
                for edge in state.out_edges(node):
                    if edge.data.data:
                        written.add(edge.data.data)
    return written


def read_arrays(sdfg: SDFG) -> set[str]:
    """Every array name read anywhere in ``sdfg`` (access nodes, memlets, or interstate expressions)."""
    read: set[str] = set()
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


def compression_refusal(
    sdfg: SDFG, container: str | None, dtype: str | None, guard: str | None = None
) -> Refused | None:
    """Why ``compress-indices`` is refused on ``(container, dtype, guard)``, or ``None`` when legal."""
    candidates = index_candidates(sdfg)
    if container is None:
        return Refused(f"pass container: one of {candidates}.", Refusal.ARGUMENT)
    if container not in sdfg.arrays:
        return Refused(f"{container!r} names no array of the program; candidates: {candidates}.", Refusal.ARGUMENT)
    if container not in candidates:
        return Refused(
            f"{container!r} is not a read-only >=32-bit integer array; candidates: {candidates}.", Refusal.ARGUMENT
        )
    if dtype is None or dtype not in NARROW_DTYPES:
        return Refused(f"dtype must be one of {sorted(NARROW_DTYPES)}, got {dtype!r}.", Refusal.ARGUMENT)
    target_dtype, _, _ = NARROW_DTYPES[dtype]
    if target_dtype.bytes >= sdfg.arrays[container].dtype.bytes:
        return Refused(
            f"{container!r} is already {sdfg.arrays[container].dtype}; {dtype} is not narrower.", Refusal.ARGUMENT
        )
    if guard is not None and not guard.strip():
        return Refused("guard must be a non-empty boolean expression when provided.", Refusal.ARGUMENT)
    return None


def name_present(sdfg: SDFG, name: str) -> bool:
    """Whether ``name`` appears as an array descriptor or inside any interstate expression of ``sdfg``."""
    for graph in all_sdfgs(sdfg):
        if name in graph.arrays:
            return True
        for edge in graph.all_interstate_edges():
            if any(name in str(val) for val in edge.data.assignments.values()):
                return True
            if edge.data.condition is not None and name in edge.data.condition.as_string:
                return True
    return False


def ensure_check_state(sdfg: SDFG) -> SDFGState:
    """Return or prepend the dedicated precondition-check start state of ``sdfg``."""
    for block in sdfg.nodes():
        if isinstance(block, SDFGState) and block.label == CHECK_STATE_LABEL:
            return block
    return sdfg.add_state_before(sdfg.start_block, label=CHECK_STATE_LABEL, is_start_block=True)


def append_abort_check(state: SDFGState, c_expr: str) -> None:
    """Append a C++ precondition check tasklet to ``state`` that aborts when ``c_expr`` is false."""
    code = f'if (!({c_expr})) {{\n  printf("compression precondition failed: expected `{c_expr}`\\n");\n  abort();\n}}'
    state.add_tasklet(
        name="_precondition_check",
        inputs={},
        outputs={},
        code=code,
        language=dtypes.Language.CPP,
        side_effects=True,
    )


def rewrite_folded_expr(expr_str: str, targets: set[str], rule_expr: sympy.Expr) -> str:
    """Replace ``name(...)`` and ``name[...]`` subscripts for every ``name`` in ``targets`` with ``rule_expr``."""
    if not any(name in expr_str for name in targets):
        return expr_str
    try:
        parsed = symbolic.pystr_to_symbolic(expr_str)
    except (SyntaxError, TypeError, ValueError):
        return expr_str
    if not isinstance(parsed, sympy.Basic):
        return expr_str
    subs: dict[sympy.Basic, sympy.Expr] = {}
    remaining: set[str] = set()
    for node in sympy.preorder_traversal(parsed):
        if isinstance(node, AppliedUndef):
            func_name = node.func.__name__
            if func_name in targets:
                placeholder_subs = {sympy.Symbol(f"idx_{i}"): arg for i, arg in enumerate(node.args)}
                subs[node] = rule_expr.xreplace(placeholder_subs)
            else:
                remaining.add(func_name)
        elif isinstance(node, (sympy.Indexed, symbolic.Subscript)) and node.args:
            arr_name = str(node.args[0])
            if arr_name in targets:
                placeholder_subs = {sympy.Symbol(f"idx_{i}"): arg for i, arg in enumerate(node.args[1:])}
                subs[node] = rule_expr.xreplace(placeholder_subs)
            else:
                remaining.add(arr_name)
    if not subs:
        return expr_str
    return str(symbolic.symstr(parsed.xreplace(subs), arrayexprs=frozenset(remaining)))


def fold_interstate_and_guards(graph: SDFG, targets: set[str], rule_expr: sympy.Expr) -> int:
    """Fold ``targets`` subscripts in all interstate edges and ``ConditionalBlock`` guards of ``graph``."""
    changed = 0
    for edge in graph.all_interstate_edges():
        for key, value in list(edge.data.assignments.items()):
            raw = value.as_string if isinstance(value, CodeBlock) else str(value)
            rewritten = rewrite_folded_expr(raw, targets, rule_expr)
            if rewritten != raw:
                edge.data.assignments[key] = CodeBlock(rewritten) if isinstance(value, CodeBlock) else rewritten
                changed += 1
        if edge.data.condition is not None:
            raw_cond = edge.data.condition.as_string
            rewritten_cond = rewrite_folded_expr(raw_cond, targets, rule_expr)
            if rewritten_cond != raw_cond:
                edge.data.condition = CodeBlock(rewritten_cond, edge.data.condition.language)
                changed += 1
    for block in graph.all_control_flow_blocks():
        if not isinstance(block, ConditionalBlock):
            continue
        for idx, (cond, body) in enumerate(list(block.branches)):
            if cond is None:
                continue
            raw_cond = cond.as_string
            rewritten_cond = rewrite_folded_expr(raw_cond, targets, rule_expr)
            if rewritten_cond != raw_cond:
                block.branches[idx] = (CodeBlock(rewritten_cond, cond.language), body)
                changed += 1
    return changed


def fold_index_accesses(
    sdfg: SDFG,
    array_names: Sequence[str],
    expression: str,
    constraints: Sequence[IndexConstraint] = (),
    abort_on_violation: bool = False,
) -> int:
    """Fold every subscript access to ``array_names`` in ``sdfg`` to ``expression`` (in terms of ``idx_0``, ...).

    When ``constraints`` are given and ``abort_on_violation`` is False, dispatches between a folded body clone and
    the original body via a ``ConditionalBlock`` so inputs violating the constraint fall back cleanly. With
    ``abort_on_violation=True``, mutates in place behind a precondition abort check.
    """
    targets = {name for name in array_names if name_present(sdfg, name)}
    if not targets:
        return 0
    rule_expr = symbolic.pystr_to_symbolic(expression)
    if constraints and not abort_on_violation:
        body_blocks = select_body_blocks(sdfg)
        if not body_blocks:
            return 0
        original_region = wrap_blocks_in_region(sdfg, body_blocks, label=unique_label(sdfg, "_fold_original"))
        folded_region = copy.deepcopy(original_region)
        folded_region.sdfg = sdfg
        folded_region.label = unique_label(sdfg, "_fold_fast")
        fold_in_region(folded_region, targets, rule_expr)
        dispatch_expr = " and ".join(f"({c.python_expr()})" for c in constraints)
        replace_region_with_conditional(sdfg, original_region, folded_region, dispatch_expr)
        set_nested_sdfg_parent_references(sdfg)
        sdfg.reset_cfg_list()
        return len(targets)
    if constraints and abort_on_violation:
        check_state = ensure_check_state(sdfg)
        for constraint in constraints:
            append_abort_check(check_state, constraint.c_expr())
    for graph in all_sdfgs(sdfg):
        fold_interstate_and_guards(graph, targets, rule_expr)
    return len(targets)


def fold_in_region(region: ControlFlowRegion, targets: set[str], rule_expr: sympy.Expr) -> None:
    """Apply ``fold_interstate_and_guards`` across ``region`` and every nested SDFG inside it."""
    for edge in region.all_interstate_edges():
        for key, value in list(edge.data.assignments.items()):
            raw = value.as_string if isinstance(value, CodeBlock) else str(value)
            rewritten = rewrite_folded_expr(raw, targets, rule_expr)
            if rewritten != raw:
                edge.data.assignments[key] = CodeBlock(rewritten) if isinstance(value, CodeBlock) else rewritten
        if edge.data.condition is not None:
            raw_cond = edge.data.condition.as_string
            rewritten_cond = rewrite_folded_expr(raw_cond, targets, rule_expr)
            if rewritten_cond != raw_cond:
                edge.data.condition = CodeBlock(rewritten_cond, edge.data.condition.language)
    for node, _ in region.all_nodes_recursive():
        if isinstance(node, nodes.NestedSDFG):
            for graph in all_sdfgs(node.sdfg):
                fold_interstate_and_guards(graph, targets, rule_expr)


def unique_label(sdfg: SDFG, base: str) -> str:
    """A block label starting with ``base`` that no existing block in ``sdfg`` uses."""
    used = {block.label for block in sdfg.all_control_flow_blocks()}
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
    block_set = set(blocks)
    internal = [edge for edge in sdfg.edges() if edge.src in block_set and edge.dst in block_set]
    entering = [edge for edge in sdfg.edges() if edge.dst in block_set and edge.src not in block_set]
    leaving = [edge for edge in sdfg.edges() if edge.src in block_set and edge.dst not in block_set]
    was_start = sdfg.start_block in block_set
    entry_dsts = {edge.dst for edge in entering}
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
        if not desc.shape:
            continue
        in_node = convert_state.add_read(name)
        out_node = convert_state.add_write(sibling)
        axis_vars = [f"_cvt_d{i}" for i in range(len(desc.shape))]
        schedule = (
            dtypes.ScheduleType.GPU_Device
            if desc.storage == dtypes.StorageType.GPU_Global
            else dtypes.ScheduleType.Default
        )
        me, mx = convert_state.add_map(
            f"_convert_{name}", {v: f"0:{s}" for v, s in zip(axis_vars, desc.shape, strict=True)}, schedule=schedule
        )
        me.add_in_connector("IN_src")
        me.add_out_connector("OUT_src")
        mx.add_in_connector("IN_dst")
        mx.add_out_connector("OUT_dst")
        tasklet = convert_state.add_tasklet(
            f"_cvt_{name}",
            inputs={"_in": desc.dtype},
            outputs={"_out": target_dtype},
            code=f"_out = ({target_dtype.ctype})_in;",
            language=dtypes.Language.CPP,
        )
        point = ", ".join(axis_vars)
        convert_state.add_edge(in_node, None, me, "IN_src", memlet.Memlet.from_array(name, desc))
        convert_state.add_edge(me, "OUT_src", tasklet, "_in", memlet.Memlet(f"{name}[{point}]"))
        convert_state.add_edge(tasklet, "_out", mx, "IN_dst", memlet.Memlet(f"{sibling}[{point}]"))
        convert_state.add_edge(mx, "OUT_dst", out_node, None, memlet.Memlet.from_array(sibling, sdfg.arrays[sibling]))
    if prior_start is not None and prior_start is not convert_state:
        region.add_edge(convert_state, prior_start, dace.InterstateEdge())


def add_runtime_range_check(
    sdfg: SDFG,
    before_block: ControlFlowBlock,
    array_names: Sequence[str],
    lo: int,
    hi: int,
    flag_name: str,
) -> str:
    """Insert a pre-state checking every element of ``array_names`` lies in ``[lo, hi]``; returns condition expr."""
    sdfg.add_scalar(flag_name, dtypes.int32, transient=True, storage=dtypes.StorageType.CPU_Heap)
    init_state = sdfg.add_state_before(
        before_block,
        label=unique_label(sdfg, "_compress_check_init"),
        is_start_block=(before_block is sdfg.start_block),
    )
    init_t = init_state.add_tasklet("_init_ok", {}, {"_out": dtypes.int32}, "_out = 1;", language=dtypes.Language.CPP)
    init_state.add_edge(init_t, "_out", init_state.add_write(flag_name), None, memlet.Memlet(f"{flag_name}[0]"))
    check_state = sdfg.add_state_after(init_state, label=unique_label(sdfg, "_compress_range_check"))
    for name in array_names:
        desc = sdfg.arrays[name]
        axis_vars = [f"_chk_d{i}" for i in range(len(desc.shape))]
        schedule = (
            dtypes.ScheduleType.GPU_Device
            if desc.storage == dtypes.StorageType.GPU_Global
            else dtypes.ScheduleType.Default
        )
        me, mx = check_state.add_map(
            f"_check_{name}", {v: f"0:{s}" for v, s in zip(axis_vars, desc.shape, strict=True)}, schedule=schedule
        )
        me.add_in_connector("IN_src")
        me.add_out_connector("OUT_src")
        mx.add_in_connector("IN_ok")
        mx.add_out_connector("OUT_ok")
        tasklet = check_state.add_tasklet(
            f"_chk_{name}",
            inputs={"_v": desc.dtype},
            outputs={"_ok": dtypes.int32},
            code=f"_ok = ((int64_t)_v >= {lo}LL && (int64_t)_v <= {hi}LL) ? 1 : 0;",
            language=dtypes.Language.CPP,
        )
        point = ", ".join(axis_vars)
        wcr = "lambda a, b: min(a, b)"
        check_state.add_edge(check_state.add_read(name), None, me, "IN_src", memlet.Memlet.from_array(name, desc))
        check_state.add_edge(me, "OUT_src", tasklet, "_v", memlet.Memlet(f"{name}[{point}]"))
        check_state.add_edge(tasklet, "_ok", mx, "IN_ok", memlet.Memlet(f"{flag_name}[0]", wcr=wcr))
        check_state.add_edge(
            mx, "OUT_ok", check_state.add_write(flag_name), None, memlet.Memlet(f"{flag_name}[0]", wcr=wcr)
        )
    return f"{flag_name}[0] == 1"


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


def bounds_of_dtype(target_dtype: dtypes.typeclass) -> tuple[int, int]:
    """Inclusive ``(lo, hi)`` representable range of ``target_dtype``."""
    for tc, lo, hi in NARROW_DTYPES.values():
        if tc == target_dtype:
            return lo, hi
    info = np.iinfo(target_dtype.as_numpy_dtype())
    return int(info.min), int(info.max)


def compress_index_arrays(
    sdfg: SDFG,
    array_names: Iterable[str],
    target_dtype: dtypes.typeclass,
    constraints: Sequence[IndexConstraint] = (),
    name_suffix: str | None = None,
) -> int:
    """Clone the body of ``sdfg``, demote ``array_names`` to ``target_dtype`` in the clone, and dispatch at runtime.

    When ``constraints`` are provided, the compressed branch runs when their conjunction holds; otherwise a runtime
    range check verifies every element of ``array_names`` fits in ``target_dtype`` before entering the compressed
    branch, falling back to the original body when any element exceeds the narrow range.
    """
    targets = [name for name in dict.fromkeys(array_names) if name in sdfg.arrays]
    if not targets:
        return 0
    suffix = name_suffix or target_dtype.to_string()
    for name in targets:
        sibling = f"{name}_{suffix}"
        if sibling not in sdfg.arrays:
            desc = copy.deepcopy(sdfg.arrays[name])
            desc.dtype = target_dtype
            desc.transient = True
            desc.lifetime = dtypes.AllocationLifetime.SDFG
            sdfg.add_datadesc(sibling, desc)
    body_blocks = select_body_blocks(sdfg)
    if not body_blocks:
        return 0
    original_region = wrap_blocks_in_region(sdfg, body_blocks, label=unique_label(sdfg, "_body_original"))
    compressed_region = copy.deepcopy(original_region)
    compressed_region.sdfg = sdfg
    compressed_region.label = unique_label(sdfg, "_body_compressed")
    rename_map = {name: f"{name}_{suffix}" for name in targets}
    rename_in_region(compressed_region, rename_map, target_dtype)
    prepend_convert_state(sdfg, compressed_region, targets, suffix, target_dtype)
    if constraints:
        dispatch_expr = " and ".join(f"({c.python_expr()})" for c in constraints)
    else:
        lo, hi = bounds_of_dtype(target_dtype)
        flag_name = sdfg.temp_data_name()
        dispatch_expr = add_runtime_range_check(sdfg, original_region, targets, lo, hi, flag_name)
    replace_region_with_conditional(sdfg, original_region, compressed_region, dispatch_expr)
    set_nested_sdfg_parent_references(sdfg)
    sdfg.reset_cfg_list()
    return len(targets)
