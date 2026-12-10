# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""What one iteration of a leaf doall computes, as C: the tree's second spelling of a body (the first is Python,
:func:`~tactics.ir.introspect.body_lines`). A Python tasklet is spelled by DaCe's own C++ unparser; a C++ tasklet
(intrinsics, inline assembly: what vectorization leaves) is printed as written. Each connector reads or writes the
element its memlet names, and a connector that takes more than one element (a vector lane, a tile) takes the address
of the first. Nothing is lowered or changed: the live program is read."""

import re
from collections.abc import Sequence

import dace
from dace import dtypes, subsets, symbolic
from dace.codegen.common import sym2cpp
from dace.codegen.cppunparse import py2cpp
from dace.data import Array
from dace.frontend.operations import detect_reduction_type
from dace.sdfg import nodes
from dace.sdfg.state import (
    BreakBlock,
    ConditionalBlock,
    ContinueBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    SDFGState,
)

from tactics.ir.names import in_order, ordered_scope_children

__all__ = ["body_c"]

#: ``ReductionType`` -> the C compound assignment it is; any other accumulation is spelled as a call.
COMPOUND = {
    dtypes.ReductionType.Sum: "+=",
    dtypes.ReductionType.Product: "*=",
    dtypes.ReductionType.Bitwise_And: "&=",
    dtypes.ReductionType.Bitwise_Or: "|=",
    dtypes.ReductionType.Bitwise_Xor: "^=",
}
#: One level of a C block.
INDENT = "    "
#: ``ReductionType`` -> the C function an accumulation calls when it is no compound assignment.
CALLED = {dtypes.ReductionType.Min: "min", dtypes.ReductionType.Max: "max"}


def offset_of(sdfg: dace.SDFG, name: str) -> Sequence[object] | None:
    """The index offset of array ``name`` of ``sdfg``, or ``None`` when it has none."""
    desc = sdfg.arrays.get(name)
    return desc.offset if isinstance(desc, Array) else None


def shifted_start(start: object, offset: object) -> str:
    """``start`` moved by ``offset``, as C; DaCe adds the offset to every index."""
    if offset == 0:
        return str(sym2cpp(start))
    return f"({sym2cpp(start)} + {sym2cpp(offset)})"


def element(data: str, subset: subsets.Subset, offset: Sequence[object] | None = None) -> str:
    """The C access of ``subset`` of ``data``: its element, or the address of its first one when it spans more."""
    parts: list[str] = []
    for index, (start, end_unused, step_unused) in enumerate(subset.ndrange()):
        if offset is not None and index < len(offset):
            parts.append(f"[{shifted_start(start, offset[index])}]")
        else:
            parts.append(f"[{sym2cpp(start)}]")
    starts = "".join(parts)
    return f"{data}{starts}" if subset.num_elements() == 1 else f"&{data}{starts}"


def access(memlet: dace.Memlet, offset: Sequence[object] | None = None) -> str:
    """The C access a tasklet's memlet names."""
    assert isinstance(memlet.subset, subsets.Subset), "a data memlet has a subset"
    return element(memlet.data, memlet.subset, offset)


def accumulate(target: str, wcr: str, value: str) -> str:
    """``target`` combined with ``value`` by ``wcr``, as one C statement."""
    kind = detect_reduction_type(wcr)
    if kind in COMPOUND:
        return f"{target} {COMPOUND[kind]} {value};"
    if kind in CALLED:
        return f"{target} = {CALLED[kind]}({target}, {value});"
    return f"{target} = ({wcr})({target}, {value});"


#: A string or character literal in emitted C: its text names no connector, so the connector pattern below
#: matches around it, never inside it.
LITERAL = r"\"(?:[^\"\\]|\\.)*\"|'(?:[^'\\]|\\.)*'"


def tasklet_c(state: SDFGState, tasklet: nodes.Tasklet) -> list[str]:
    """``tasklet`` with each connector replaced by the access its memlet names; an accumulated output keeps its
    connector as a local and is combined into its target after the code."""
    code = tasklet.code.as_string
    # the connectors are declared (they become accesses below), so no assignment to one is spelled a declaration
    connectors = {**tasklet.in_connectors, **tasklet.out_connectors}
    text = py2cpp(code, defined_symbols=connectors) if tasklet.language is dtypes.Language.Python else code
    named: dict[str, str] = {}
    folds: list[str] = []
    for edge in state.in_edges(tasklet):
        if edge.dst_conn is not None and not edge.data.is_empty():
            named[edge.dst_conn] = access(edge.data, offset_of(state.sdfg, edge.data.data))
    for edge in state.out_edges(tasklet):
        if edge.src_conn is None or edge.data.is_empty():
            continue
        target = access(edge.data, offset_of(state.sdfg, edge.data.data))
        if edge.data.wcr is None:
            named[edge.src_conn] = target
        else:
            folds.append(accumulate(target, edge.data.wcr, edge.src_conn))
    if named:
        pattern = re.compile(
            LITERAL + r"|\b(" + "|".join(map(re.escape, sorted(named, key=len, reverse=True))) + r")\b"
        )
        text = pattern.sub(lambda match: match.group(0) if match.group(1) is None else named[match.group(1)], text)
    return [line for line in text.splitlines() if line.strip()] + folds


def address_of(access_text: str) -> str:
    """``access_text`` as an address: already one when it spans more than one element."""
    return access_text if access_text.startswith("&") else f"&{access_text}"


def copy_c(state: SDFGState, memlet: dace.Memlet, src: nodes.AccessNode, dst: nodes.AccessNode) -> str:
    """A copy between two access nodes: the memlet's subset is of its own data, ``other_subset`` (default the same)
    of the other end. A multi-element copy is a ``memcpy``; the ``&`` form stays an address a tasklet connector
    takes, never a whole copy."""
    if memlet.data not in (src.data, dst.data):
        raise ValueError(f"copy memlet {memlet.data!r} names neither {src.data!r} nor {dst.data!r}")
    own, other = memlet.subset, memlet.other_subset if memlet.other_subset is not None else memlet.subset
    assert isinstance(own, subsets.Subset) and isinstance(other, subsets.Subset), "a copy memlet has subsets"
    read, written = (own, other) if memlet.data == src.data else (other, own)
    read_access = element(src.data, read, offset_of(state.sdfg, src.data))
    written_access = element(dst.data, written, offset_of(state.sdfg, dst.data))
    if own.num_elements() == 1 and other.num_elements() == 1:
        return f"{written_access} = {read_access};"
    extent = sym2cpp(own.num_elements())
    ctype = state.sdfg.arrays[dst.data].dtype.ctype
    return f"memcpy({address_of(written_access)}, {address_of(read_access)}, {extent} * sizeof({ctype}));"


def access_out_c(state: SDFGState, node: nodes.AccessNode) -> list[str]:
    """What leaves the access node ``node``: copies into other access nodes, and writes (an accumulation in canonical
    form: ``tasklet -> local -wcr-> map exit``) of its value into the array a memlet of the scope's exit names."""
    lines: list[str] = []
    for edge in state.out_edges(node):
        memlet = edge.data
        if memlet.is_empty():
            continue
        if isinstance(edge.dst, nodes.AccessNode):
            lines.append(copy_c(state, memlet, node, edge.dst))
        elif isinstance(edge.dst, nodes.MapExit) and memlet.data != node.data:
            assert isinstance(memlet.subset, subsets.Subset), "a data memlet has a subset"
            own = memlet.other_subset if memlet.other_subset is not None else subsets.Range.from_array(node.desc(state))
            value = element(node.data, own, offset_of(state.sdfg, node.data))
            target = element(memlet.data, memlet.subset, offset_of(state.sdfg, memlet.data))
            lines.append(f"{target} = {value};" if memlet.wcr is None else accumulate(target, memlet.wcr, value))
    return lines


def loop_header(entry: nodes.MapEntry) -> list[str]:
    """One C ``for`` per dimension of ``entry``'s map, outermost first."""
    heads = []
    for param, (start, end, step) in zip(entry.map.params, entry.map.range.ranges):
        heads.append(f"for ({param} = {sym2cpp(start)}; {param} <= {sym2cpp(end)}; {param} += {sym2cpp(step)}) {{")
    return heads


def indent(lines: list[str]) -> list[str]:
    """One level deeper: each line prefixed."""
    return [INDENT + line for line in lines]


def passes_through(name: str, value: object) -> bool:
    """Whether a symbol mapping entry hands the nest the outer ``name`` unchanged."""
    return bool(name == symbolic.symstr(symbolic.pystr_to_symbolic(value)))


def nested_binding_lines(node: nodes.NestedSDFG) -> list[str]:
    """The nest's symbol bindings as C assignments, so the body it prints refers to bound names."""
    lines: list[str] = []
    for inner, outer in node.symbol_mapping.items():
        if not passes_through(str(inner), outer):
            lines.append(f"{inner} = {sym2cpp(outer)};")
    return lines


def enclosing_loop(block: ControlFlowBlock) -> LoopRegion | None:
    """The loop a ``break`` or ``continue`` in ``block`` targets, within its SDFG."""
    region = block.parent_graph
    while region is not None and not isinstance(region, (LoopRegion, dace.SDFG)):
        region = region.parent_graph
    return region if isinstance(region, LoopRegion) else None


def inverted_loop_body(block: LoopRegion, body: list[str], cond: str) -> list[str]:
    """``body`` of post-tested ``block`` looping while ``cond`` holds, mirroring the Python emitter."""
    update = py2cpp(block.update_statement.as_string).splitlines() if block.update_statement else []
    update = [line for line in update if line.strip()]
    test = [f"if (!({cond})) break;"]
    inner = body + (update + test if block.update_before_condition else test + update)
    return ["while (1) {", *indent(inner), "}"]


def loop_c(block: LoopRegion) -> list[str]:
    """``block`` as C: a pre-tested ``for``, or a post-tested loop mirroring the Python emitter."""
    init = py2cpp(block.init_statement.as_string, expr_semicolon=False) if block.init_statement else ""
    cond = py2cpp(block.loop_condition.as_string, expr_semicolon=False)
    step = py2cpp(block.update_statement.as_string, expr_semicolon=False) if block.update_statement else ""
    body = region_c(block)
    if not block.inverted:
        return [f"for ({init}; {cond}; {step}) {{", *indent(body), "}"]
    continues = any(
        isinstance(inner, ContinueBlock) and enclosing_loop(inner) is block for inner in block.all_control_flow_blocks()
    )
    if continues:
        raise ValueError(f"do-while loop {block.label} holds a continue, which would skip its exit test")
    init_lines = py2cpp(block.init_statement.as_string).splitlines() if block.init_statement else []
    init_lines = [line for line in init_lines if line.strip()]
    return [*init_lines, *inverted_loop_body(block, body, cond)]


def scope_c(state: SDFGState, scope: nodes.MapEntry | None) -> list[str]:
    """The statements directly in ``scope`` of ``state`` (``None``: its top level), in execution order; a map
    becomes its loops, a nested SDFG its control flow, a library call a comment naming it."""
    lines: list[str] = []
    for node in ordered_scope_children(state)[scope]:
        if isinstance(node, nodes.Tasklet):
            lines += tasklet_c(state, node)
        elif isinstance(node, nodes.AccessNode):
            lines += access_out_c(state, node)
        elif isinstance(node, nodes.MapEntry):
            heads = loop_header(node)
            body = scope_c(state, node)
            for head in heads:
                body = indent(body)
            lines += [INDENT * depth + head for depth, head in enumerate(heads)] + body
            lines += [INDENT * depth + "}" for depth in reversed(range(len(heads)))]
        elif isinstance(node, nodes.NestedSDFG):
            lines += nested_binding_lines(node)
            lines += region_c(node.sdfg)
        elif isinstance(node, nodes.LibraryNode):
            lines.append(f"// {node.label}: {type(node).__name__} [{node.implementation or 'auto'}]")
    return lines


def conditional_c(block: ConditionalBlock) -> list[str]:
    """``block``'s branches as ``if``/``else if``/``else``; an unconditional branch before the last is refused, as the
    Python emitter refuses it: ``else`` closes the chain."""
    lines: list[str] = []
    for index, (condition, branch) in enumerate(block.branches):
        if condition is None:
            if index != len(block.branches) - 1:
                raise ValueError(f"conditional {block.label} has an unconditional branch before its last")
            head = "} else {"
        else:
            test = py2cpp(condition.as_string, expr_semicolon=False)
            head = f"if ({test}) {{" if index == 0 else f"}} else if ({test}) {{"
        lines += [head, *indent(region_c(branch))]
    lines.append("}")
    return lines


def edge_assignment_lines(region: ControlFlowRegion, block: ControlFlowBlock) -> list[str]:
    """The interstate assignments on ``region``'s edges out of ``block``, under their condition when guarded."""
    lines: list[str] = []
    for edge in region.out_edges(block):
        assigned = [f"{name} = {py2cpp(value, expr_semicolon=False)};" for name, value in edge.data.assignments.items()]
        if assigned and not edge.data.is_unconditional():
            # an edge taken only when its condition holds assigns only then
            test = py2cpp(edge.data.condition.as_string, expr_semicolon=False)
            assigned = [f"if ({test}) {{", *indent(assigned), "}"]
        lines += assigned
    return lines


def region_c(region: ControlFlowRegion) -> list[str]:
    """A control-flow region's blocks as C, in execution order, each followed by its interstate assignments (under
    the edge's condition when it has one)."""
    lines: list[str] = []
    for block in in_order(region):
        if isinstance(block, SDFGState):
            lines += scope_c(block, None)
        elif isinstance(block, LoopRegion):
            lines += loop_c(block)
        elif isinstance(block, ConditionalBlock):
            lines += conditional_c(block)
        elif isinstance(block, ControlFlowRegion):
            lines += region_c(block)
        elif isinstance(block, BreakBlock):
            lines.append("break;")
        elif isinstance(block, ContinueBlock):
            lines.append("continue;")
        else:
            lines.append(f"// {block.label}: {type(block).__name__} is not emitted in C")
        lines += edge_assignment_lines(region, block)
    return lines


def body_c(state: SDFGState, entry: nodes.MapEntry) -> list[str]:
    """What one iteration of the leaf doall ``entry`` computes, as C, statement by statement in execution order,
    nested SDFGs (a vectorized body's tile loads, operations and stores) written out where they run."""
    return scope_c(state, entry)
