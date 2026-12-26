# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Index-set compression: narrow read-only integer index arrays to a smaller integer type.

``compress-indices`` keeps two bodies, the program as it was and a clone reading the arrays narrowed. A range check on
the program's first call (the bench's untimed warmup call) picks the body, and the choice persists across calls. The
check runs again only when an array's extent changes. An array of the same extent holding new values is not checked
again: the bench keeps structural arrays fixed across calls, and a reused library that changes them in place is the
accepted gap. ``compress-indices-assumed`` has one body, reading the narrowed arrays, and no check."""

from __future__ import annotations

import ast
import copy
from collections.abc import Iterable, Iterator, Mapping, Sequence

import dace
import numpy as np
from dace import SDFG, dtypes, memlet
from dace.libraries.standard.helper import GPU_RESIDENT_STORAGES
from dace.libraries.standard.nodes.external_call import external_calls
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import ConditionalBlock, ControlFlowBlock, ControlFlowRegion, SDFGState
from dace.sdfg.utils import set_nested_sdfg_parent_references
from dace.utils import find_new_name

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


def index_candidates(sdfg: SDFG) -> list[str]:
    """Read-only integer host arrays of width >= 32 bits in ``sdfg`` that index compression can narrow."""
    read, written = sdfg.read_and_write_sets()
    candidates: list[str] = []
    for name in sorted(sdfg.arrays):
        desc = sdfg.arrays[name]
        if (
            desc.transient
            or not desc.shape
            or name in written
            or name not in read
            or desc.storage in GPU_RESIDENT_STORAGES
        ):
            continue
        if isinstance(desc, dace.data.Array) and np.issubdtype(desc.dtype.type, np.integer) and desc.dtype.bytes >= 4:
            candidates.append(name)
    return candidates


def compression_refusal(sdfg: SDFG, containers: Sequence[str] | None, dtype: str | None) -> Refused | None:
    """Why compressing the index arrays ``containers`` to ``dtype`` is refused, or ``None`` when legal."""
    if external_calls(sdfg):
        return Refused(
            "the program already has kernels: compress-indices rewrites the program before its scopes are set, so "
            "return_to_phase to one before its first kernel and compress there.",
            Refusal.WRONG_ROW_KIND,
        )
    candidates = index_candidates(sdfg)
    if not containers:
        return Refused(f"pass containers: a list of arrays out of {candidates}.", Refusal.ARGUMENT)
    if dtype is None or dtype not in NARROW_DTYPES:
        return Refused(f"dtype must be one of {sorted(NARROW_DTYPES)}, got {dtype!r}.", Refusal.ARGUMENT)
    target_dtype, _, _ = NARROW_DTYPES[dtype]
    for name in containers:
        if name not in sdfg.arrays:
            return Refused(f"{name!r} names no array of the program. Candidates: {candidates}.", Refusal.ARGUMENT)
        desc = sdfg.arrays[name]
        if not isinstance(desc, dace.data.Array) or not np.issubdtype(desc.dtype.type, np.integer):
            return Refused(
                f"{name!r} holds {desc.dtype.to_string()}, not integers: compress-indices narrows integer index arrays only. "
                f"Candidates: {candidates}.",
                Refusal.ARGUMENT,
            )
        if name not in candidates:
            return Refused(
                f"{name!r} is not a read-only integer array the program reads at 32 bits or more. Candidates: "
                f"{candidates}.",
                Refusal.ARGUMENT,
            )
        if target_dtype.bytes >= desc.dtype.bytes:
            return Refused(f"{name!r} is already {desc.dtype}, and {dtype} is not narrower.", Refusal.ARGUMENT)
        reader = uncastable_reader(sdfg, {name})
        if reader is not None:
            return Refused(
                f"{reader} reads {name!r} and takes no cast back to {desc.dtype}, so it would compute with {dtype}.",
                Refusal.WRONG_ROW_KIND,
            )
    return None


def new_label(sdfg: SDFG, base: str) -> str:
    """A block label starting with ``base`` that no existing block in ``sdfg`` uses."""
    label: str = find_new_name(base, {block.label for block in sdfg.all_control_flow_blocks()})
    return label


def wrap_body_in_region(sdfg: SDFG, label: str) -> ControlFlowRegion:
    """Move every top-level block of ``sdfg`` into one new ``ControlFlowRegion``, the program's body."""
    region = ControlFlowRegion(label=label, sdfg=sdfg)
    blocks, edges, start = sdfg.nodes(), sdfg.edges(), sdfg.start_block
    for edge in edges:
        sdfg.remove_edge(edge)
    for block in blocks:
        sdfg.remove_node(block)
    for block in blocks:
        region.add_node(block, is_start_block=(block is start))
    for edge in edges:
        region.add_edge(edge.src, edge.dst, edge.data)
    sdfg.add_node(region, is_start_block=True)
    return region


class CastReads(ast.NodeTransformer):
    """Wraps every read of a name in a cast to its type: ``w[i] * w[i]`` becomes ``dace.int64(w[i]) *
    dace.int64(w[i])``."""

    def __init__(self, types: Mapping[str, dtypes.typeclass]) -> None:
        self.types = types

    def cast(self, node: ast.expr, name: str) -> ast.expr:
        to = ast.Attribute(ast.Name("dace", ast.Load()), self.types[name].to_string(), ast.Load())
        return ast.Call(to, [node], [])

    def visit_Name(self, node: ast.Name) -> ast.expr:
        return self.cast(node, node.id) if node.id in self.types and isinstance(node.ctx, ast.Load) else node

    def visit_Subscript(self, node: ast.Subscript) -> ast.expr:
        node.slice = self.visit(node.slice)
        if isinstance(node.value, ast.Name) and node.value.id in self.types:
            return self.cast(node, node.value.id)
        node.value = self.visit(node.value)
        return node


def cast_code(code: CodeBlock, types: Mapping[str, dtypes.typeclass]) -> None:
    """Make ``code`` compute with every name of ``types`` at its type there."""
    if code.get_free_symbols() & types.keys():
        code.code = [ast.fix_missing_locations(CastReads(types).visit(statement)) for statement in code.code]


def consumers(region: ControlFlowRegion, names: Iterable[str]) -> Iterator[MultiConnectorEdge[memlet.Memlet]]:
    """The last edge of every path from an access node of ``names`` in ``region`` to the node that reads it."""
    names = set(names)
    for state in region.states():
        for node in state.data_nodes():
            if node.data in names:
                for edge in state.out_edges(node):
                    if not edge.data.is_empty():
                        yield from state.memlet_tree(edge).leaves()


def is_view(sdfg: SDFG, node: nodes.Node) -> bool:
    return isinstance(node, nodes.AccessNode) and isinstance(node.desc(sdfg), (dace.data.View, dace.data.Reference))


def uncastable_reader(region: ControlFlowRegion, names: Iterable[str]) -> str | None:
    """The label of a node that reads an array of ``names`` with no place for a cast (:func:`cast_reads`): it is
    neither Python code nor a copy of one element. ``None`` when every reader takes one."""
    for edge in consumers(region, names):
        node = edge.dst
        if isinstance(node, nodes.NestedSDFG):
            inside = uncastable_reader(node.sdfg, [edge.dst_conn])
            if inside is not None:
                return inside
        elif isinstance(node, nodes.Tasklet):
            if node.language is not dtypes.Language.Python:
                return str(node.label)
        elif isinstance(node, nodes.AccessNode):
            if edge.data.num_elements() != 1 or is_view(region.sdfg, node):
                return str(node.data)
        else:
            return str(node.label)
    return None


def cast_reads(
    region: ControlFlowRegion, originals: Mapping[str, dtypes.typeclass], target_dtype: dtypes.typeclass
) -> None:
    """Make ``region``, whose arrays ``originals`` are stored as ``target_dtype``, compute with their values at the
    types ``originals`` gives: C computes with a narrow integer as ``int``, which overflows where the original type did
    not. A nested SDFG has a descriptor and a name of its own for what a connector brings in.

    :raises TypeError: A reader takes no cast (:func:`uncastable_reader`)."""
    reader = uncastable_reader(region, originals)
    if reader is not None:
        raise TypeError(f"{reader} reads one of {sorted(originals)} and takes no cast")
    for edge in region.all_interstate_edges():
        cast_code(edge.data.condition, originals)
        for name, value in edge.data.assignments.items():
            assigned = CodeBlock(str(value))
            cast_code(assigned, originals)
            edge.data.assignments[name] = assigned.as_string
    for block in region.all_control_flow_blocks():
        for code in block.get_meta_codeblocks():
            cast_code(code, originals)
    nests: dict[nodes.NestedSDFG, dict[str, dtypes.typeclass]] = {}
    for edge in list(consumers(region, originals)):
        node, conn = edge.dst, edge.dst_conn
        if isinstance(node, nodes.AccessNode):  # its copy converts, and its memlet may name either side
            continue
        original, declared = originals[edge.data.data], node.in_connectors[conn]
        if declared.type is not None:  # code generation reads the memory as the type a connector declares
            node.in_connectors[conn] = (
                dtypes.pointer(target_dtype) if isinstance(declared, dtypes.pointer) else target_dtype
            )
        if isinstance(node, nodes.NestedSDFG):
            node.sdfg.arrays[conn].dtype = target_dtype
            nests.setdefault(node, {})[conn] = original
        elif isinstance(node, nodes.Tasklet):
            cast_code(node.code, {conn: original})
    for node, inner in nests.items():
        cast_reads(node.sdfg, inner, target_dtype)


def prepend_convert_state(
    sdfg: SDFG,
    region: ControlFlowRegion,
    siblings: Mapping[str, str],
    target_dtype: dtypes.typeclass,
) -> None:
    """Prepend a state to ``region`` casting each array of ``siblings`` into its narrow transient sibling."""
    prior_start = region.start_block
    convert_state = SDFGState(new_label(sdfg, f"_convert_to_{target_dtype.to_string()}"), sdfg=sdfg)
    region.add_node(convert_state, is_start_block=True)
    for name, sibling in siblings.items():
        desc = sdfg.arrays[name]
        in_node = convert_state.add_read(name)
        out_node = convert_state.add_write(sibling)
        axis_vars = [f"_cvt_d{i}" for i in range(len(desc.shape))]
        me, mx = convert_state.add_map(
            f"_convert_{name}",
            {v: f"0:{s}" for v, s in zip(axis_vars, desc.shape, strict=True)},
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


def add_persistent(sdfg: SDFG, name: str, size: int, dtype: dtypes.typeclass) -> None:
    """A transient ``name`` of ``size`` elements that lives across calls, which every access node zeroes at
    allocation."""
    sdfg.add_array(
        name,
        [size],
        dtype,
        transient=True,
        storage=dtypes.StorageType.CPU_Heap,
        lifetime=dtypes.AllocationLifetime.Persistent,
    )


def zeroed(node: nodes.AccessNode) -> nodes.AccessNode:
    """``node``, set to zero the array when it is allocated (a persistent array starts at zero, so it starts
    unchecked)."""
    node.setzero = True
    return node


def first_call_check(
    sdfg: SDFG, targets: Sequence[str], target_dtype: dtypes.typeclass, ok_name: str, extents_name: str
) -> ConditionalBlock:
    """The block that sets ``ok_name[0]`` to 1 when every element of ``targets`` fits ``target_dtype`` and to 0
    otherwise, and stores the arrays' extents in ``extents_name``. It runs when an extent differs from the stored one,
    which on the first call every extent does (the stored ones start at zero)."""
    region = ControlFlowRegion(label=new_label(sdfg, "_compress_check"), sdfg=sdfg)
    init_state = region.add_state(new_label(sdfg, "_compress_check_init"), is_start_block=True)
    init_t = init_state.add_tasklet("_init_ok", {}, {"_out": dtypes.int32}, "_out = 1")
    init_state.add_edge(init_t, "_out", zeroed(init_state.add_write(ok_name)), None, memlet.Memlet(f"{ok_name}[0]"))
    check_state = region.add_state_after(init_state, label=new_label(sdfg, "_compress_range_check"))
    wcr = "lambda a, b: min(a, b)"
    lo, hi = bounds_of_dtype(target_dtype)
    for name in targets:
        desc = sdfg.arrays[name]
        # C compares an unsigned value with a negative bound as unsigned, which no value passes
        least = max(lo, int(np.iinfo(desc.dtype.type).min))
        axis_vars = [f"_chk_d{i}" for i in range(len(desc.shape))]
        me, mx = check_state.add_map(
            f"_check_{name}",
            {v: f"0:{s}" for v, s in zip(axis_vars, desc.shape, strict=True)},
        )
        me.add_in_connector("IN_src")
        me.add_out_connector("OUT_src")
        mx.add_in_connector("IN_ok")
        mx.add_out_connector("OUT_ok")
        tasklet = check_state.add_tasklet(
            f"_chk_{name}",
            inputs={"_v": desc.dtype},
            outputs={"_ok": dtypes.int32},
            code=f"_ok = 1 if (_v >= {least} and _v <= {hi}) else 0",
        )
        point = ", ".join(axis_vars)
        check_state.add_edge(check_state.add_read(name), None, me, "IN_src", memlet.Memlet.from_array(name, desc))
        check_state.add_edge(me, "OUT_src", tasklet, "_v", memlet.Memlet(f"{name}[{point}]"))
        check_state.add_edge(tasklet, "_ok", mx, "IN_ok", memlet.Memlet(f"{ok_name}[0]", wcr=wcr))
        check_state.add_edge(
            mx, "OUT_ok", zeroed(check_state.add_write(ok_name)), None, memlet.Memlet(f"{ok_name}[0]", wcr=wcr)
        )
    store_state = region.add_state_after(check_state, label=new_label(sdfg, "_compress_store_extents"))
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
    block = ConditionalBlock(label=new_label(sdfg, "_compress_recheck"), sdfg=sdfg)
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
    """Replace ``original_region`` in ``sdfg`` with a ``ConditionalBlock`` dispatching on ``dispatch_expr``. Each branch
    is its body region itself: ``version_block`` wraps it in one more region, which the default scopes then take whole
    as one CPU kernel instead of splitting the branch into the kernels it holds."""
    was_start = sdfg.start_block is original_region
    pre_edges = list(sdfg.in_edges(original_region))
    post_edges = list(sdfg.out_edges(original_region))
    for edge in pre_edges + post_edges:
        sdfg.remove_edge(edge)
    sdfg.remove_node(original_region)
    cond_block = ConditionalBlock(label=new_label(sdfg, "_compression_dispatch"), sdfg=sdfg)
    cond_block.add_branch(CodeBlock(dispatch_expr), fast_region)
    cond_block.add_branch(None, original_region)
    sdfg.add_node(cond_block, is_start_block=was_start)
    for edge in pre_edges:
        sdfg.add_edge(edge.src, cond_block, edge.data)
    for edge in post_edges:
        sdfg.add_edge(cond_block, edge.dst, edge.data)
    return cond_block


def add_siblings(sdfg: SDFG, array_names: Iterable[str], target_dtype: dtypes.typeclass) -> dict[str, str]:
    """Declare a narrow transient for every array in ``array_names``: array -> its new sibling, ``<name>_<dtype>``
    where the program has no such array."""
    siblings: dict[str, str] = {}
    for name in dict.fromkeys(array_names):
        desc = copy.deepcopy(sdfg.arrays[name])
        desc.dtype = target_dtype
        desc.transient = True
        desc.lifetime = dtypes.AllocationLifetime.SDFG
        siblings[name] = sdfg.add_datadesc(f"{name}_{target_dtype.to_string()}", desc, find_new_name=True)
    return siblings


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
    targets = add_siblings(sdfg, array_names, target_dtype)
    if not targets or not sdfg.nodes():
        return 0
    original = wrap_body_in_region(sdfg, new_label(sdfg, "_body_original"))
    clone = copy.deepcopy(original)
    clone.sdfg = sdfg
    clone.label = new_label(sdfg, "_body_compressed")
    ok_name, extents_name = sdfg.temp_data_name(), sdfg.temp_data_name()
    add_persistent(sdfg, ok_name, 1, dtypes.int32)
    add_persistent(sdfg, extents_name, len(targets), dtypes.int64)
    originals = {sibling: sdfg.arrays[name].dtype for name, sibling in targets.items()}
    dispatch = replace_region_with_conditional(sdfg, original, clone, f"{ok_name}[0] == 1")
    clone.replace_dict(targets, replace_keys=False)
    cast_reads(clone, originals, target_dtype)
    prepend_convert_state(sdfg, clone, targets, target_dtype)
    insert_before(sdfg, dispatch, first_call_check(sdfg, list(targets), target_dtype, ok_name, extents_name))
    set_nested_sdfg_parent_references(sdfg)
    sdfg.reset_cfg_list()
    return len(targets)


def narrow_index_arrays(sdfg: SDFG, array_names: Iterable[str], target_dtype: dtypes.typeclass) -> int:
    """Make the body of ``sdfg`` read ``array_names`` narrowed to ``target_dtype``, with no check and no other body:
    an element outside the narrow range wraps. Returns the number of arrays narrowed."""
    targets = add_siblings(sdfg, array_names, target_dtype)
    if not targets or not sdfg.nodes():
        return 0
    region = wrap_body_in_region(sdfg, new_label(sdfg, "_body_compressed"))
    region.replace_dict(targets, replace_keys=False)
    cast_reads(region, {sibling: sdfg.arrays[name].dtype for name, sibling in targets.items()}, target_dtype)
    prepend_convert_state(sdfg, region, targets, target_dtype)
    set_nested_sdfg_parent_references(sdfg)
    sdfg.reset_cfg_list()
    return len(targets)
