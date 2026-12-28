# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Inverse hoisting: ``push_if_into_maps`` moves an invariant guard into doalls. ``sink_into_loop`` and
``sink_into_map`` move tasklet chains of a single-use temporary to the consumer."""

import ast
import copy
import re
from collections.abc import Mapping
from dataclasses import dataclass

from dace import data
from dace import memlet as mm
from dace import sdfg as sd
from dace.memlet import Memlet
from dace.sdfg import nodes
from dace.sdfg.state import (
    ConditionalBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    SDFGState,
    StateSubgraphView,
)
from dace.transformation.interstate.move_if_into_map import (
    GuardMatch,
    MoveIfIntoMap,
    descriptor_symbols,
    guard_inner_body,
    names_read,
    sibling_maps,
    single_body_nsdfg,
    single_meaningful_state,
)
from dace.transformation.passes.canonicalize.normalization.normalize_wcr import NormalizeWCR
from ordered_set import OrderedSet

from tactics.stages.lib_motion import assigned_symbols


def with_values(text: str, values: Mapping[str, str]) -> str:
    """``text`` with each name of ``values`` replaced by its value, every one read before any is replaced."""
    if not values:
        return text
    names = "|".join(re.escape(name) for name in values)
    return re.sub(rf"(?<![\w.])(?:{names})(?!\w)", lambda found: f"({values[found.group()]})", text)


def assigned_on_the_way(region: ControlFlowRegion, last: ControlFlowBlock) -> dict[str, str] | None:
    """What the assignments from ``region``'s start to ``last`` leave in each name, or ``None`` when the way does more."""
    values: dict[str, str] = {}
    block = region.start_block
    while block is not last:
        if isinstance(block, ConditionalBlock):
            condition, branch = block.branches[0]
            negated = condition and re.fullmatch(r"\(*not \(*(\w+)\)*", condition.as_string.strip())
            sinks = branch.sink_nodes()
            if len(block.branches) != 1 or not negated or len(sinks) != 1:
                return None
            other = assigned_on_the_way(branch, sinks[0])
            tested = values.get(negated.group(1))
            if other is None or tested is None or not (isinstance(sinks[0], SDFGState) and sinks[0].is_empty()):
                return None
            # a name the branch alone assigns has no value on the other way, so it gets none here
            for name in values.keys() & other.keys():
                if ast.dump(ast.parse(values[name])) != ast.dump(ast.parse(tested)):  # parentheses do not count
                    return None
                values[name] = f"({tested}) or ({with_values(other[name], values)})"
        elif not (isinstance(block, SDFGState) and block.is_empty()):
            return None
        out = region.out_edges(block)
        if len(out) != 1 or not out[0].data.is_unconditional():
            return None
        values |= {name: with_values(value, values) for name, value in out[0].data.assignments.items()}
        block = out[0].dst
    return values


def condition_of_body(cond_block: ConditionalBlock) -> str:
    """The condition of ``cond_block`` in the values at the start of its map body, when the body computes it first."""
    condition, region = str(cond_block.branches[0][0].as_string), cond_block.parent_graph
    if not isinstance(region, sd.SDFG) or region.parent_nsdfg_node is None or region.out_edges(cond_block):
        return condition
    if re.fullmatch(r"\(*(not \(*)?\w+\)*", condition.strip()) is None:  # an ``or`` stands for a truth value only
        return condition
    values = assigned_on_the_way(region, cond_block)
    if not values or values.keys() & cond_block.branches[0][1].used_symbols(all_symbols=False):
        return condition
    return with_values(condition, values)


def match_if_over_maps(cond_block: ConditionalBlock) -> GuardMatch | None:
    """The guard of ``if c: <sibling maps>`` without ``else`` that :func:`push_if_into_maps` can move, or ``None``.

    Only the condition moves. Refused when the branch writes what it reads, when it uses a symbol undefined at the maps,
    or when a body uses one of its names. A condition that a body computes first also matches."""
    if len(cond_block.branches) != 1 or cond_block.branches[0][0] is None:
        return None
    branch_state = single_meaningful_state(cond_block.branches[0][1])
    if branch_state is None or sibling_maps(branch_state) is None:
        return None
    sdfg = cond_block.sdfg
    reads, symbols = names_read(condition_of_body(cond_block), sdfg.arrays)
    symbols |= descriptor_symbols(sdfg.arrays, reads)
    body_writes = branch_state.read_and_write_sets()[1]
    defined = branch_state.symbols_defined_at(sibling_maps(branch_state)[0])
    if reads & body_writes or not symbols <= defined.keys():
        return None
    match = GuardMatch(sdfg, branch_state, [], reads, set(), set(), symbols)
    return match if all(MoveIfIntoMap.fits(match, me) for me in sibling_maps(branch_state)) else None


def push_if_into_maps(cond_block: ConditionalBlock) -> bool:
    """``if c: map i: B`` becomes ``map i: if c: B`` for every sibling map of the branch's state.

    The condition runs once per iteration with the same value, as the branch writes nothing it reads. It inverts
    ``hoist_map_invariant_guards`` for one map.

    :param cond_block: The conditional block to push in.
    :returns: Whether :func:`match_if_over_maps` matched and the block moved."""
    match = match_if_over_maps(cond_block)
    if match is None:
        return False
    state, parent = match.branch_state, cond_block.parent_graph
    condition = condition_of_body(cond_block)
    computed_here = condition != cond_block.branches[0][0].as_string
    cond_block.branches[0][0].as_string = condition
    for entry in sibling_maps(state):
        # A loop variable is no symbol of the SDFG, so its type comes from where the map sits
        defined = state.symbols_defined_at(entry)
        nsdfg = single_body_nsdfg(state, entry)
        # The nest repeats a body reduction on its boundary; surface it the way NormalizeWCR does
        NormalizeWCR().normalize_nested_node(state, nsdfg)
        for name in sorted(match.symbols - nsdfg.sdfg.symbols.keys()):
            nsdfg.sdfg.add_symbol(name, defined[name])
        guard_inner_body(match, cond_block, nsdfg)
        for name in sorted(match.reads):
            nsdfg.add_in_connector(name)
            memlet = mm.Memlet.from_array(name, match.enclosing.arrays[name])
            state.add_memlet_path(state.add_read(name), entry, nsdfg, memlet=memlet, dst_conn=name)

    if computed_here:  # nothing before the test is read any more
        parent.remove_nodes_from([block for block in parent.nodes() if block is not cond_block])
    was_start = parent.start_block is cond_block
    cond_block.branches[0][1].remove_node(state)
    parent.add_node(state, ensure_unique_name=True, is_start_block=was_start)
    for e in parent.in_edges(cond_block):
        parent.add_edge(e.src, state, e.data)
    for e in parent.out_edges(cond_block):
        parent.add_edge(state, e.dst, e.data)
    parent.remove_node(cond_block)
    return True


@dataclass(slots=True)
class SinkPlan:
    """What a sink moves: statements, their state, the containers computed and those read from outside."""

    source: SDFGState
    statements: OrderedSet[nodes.Node]
    computed: set[str]
    inputs: set[str]


def mentions(code: str, name: str) -> bool:
    """Whether ``name`` appears in ``code`` as a whole word."""
    return re.search(rf"(?<![\w.]){re.escape(name)}(?!\w)", code) is not None


def control_flow_reads(sdfg: sd.SDFG, name: str) -> str | None:
    """Where an interstate edge or a block's own condition or bounds uses ``name``, or ``None``."""
    for edge in sdfg.all_interstate_edges():
        assigned = edge.data.assignments
        if mentions(edge.data.condition.as_string, name) or name in assigned:
            return f"an interstate edge uses {name}."
        if any(mentions(value, name) for value in assigned.values()):
            return f"an interstate edge uses {name}."
    for block in sdfg.all_control_flow_blocks():
        if any(mentions(code.as_string, name) for code in block.get_meta_codeblocks()):
            return f"{block.label} reads {name} in its own condition or bounds."
    return None


def used_elsewhere(sdfg: sd.SDFG, name: str, source: SDFGState, readers: set[SDFGState]) -> str | None:
    """Why ``name`` cannot sink: another state or control flow uses it. ``None`` when nothing else does."""
    for state in sdfg.states():
        if state is source:
            continue
        for node in state.data_nodes():
            if node.data != name:
                continue
            if state.in_degree(node) > 0:
                return f"{name} is also written in {state.label}; only its computation just before the loop sinks."
            if state not in readers:
                return f"{name} is also read in {state.label}, outside the loop."
    return control_flow_reads(sdfg, name)


def statements_writing(state: SDFGState, name: str) -> OrderedSet[nodes.Node] | str:
    """The tasklets and access nodes that compute ``name``, up to containers read from outside."""
    sdfg = state.sdfg
    writes = [n for n in state.data_nodes() if n.data == name and state.in_degree(n) > 0]
    if not writes:
        return f"{state.label} does not compute {name}."
    found: OrderedSet[nodes.Node] = OrderedSet([])
    stack: list[nodes.Node] = list(writes)
    while stack:
        node = stack.pop()
        if node in found:
            continue
        found.add(node)
        for edge in state.in_edges(node):
            src = edge.src
            if isinstance(src, nodes.Tasklet):
                if src.has_side_effects(sdfg):
                    return f"{src.label} has a side effect; it runs once and stays outside the loop."
                stack.append(src)
            elif isinstance(src, nodes.AccessNode):
                desc = sdfg.arrays[src.data]
                private = desc.transient and used_elsewhere(sdfg, src.data, state, set()) is None
                if src.data != name and private and state.in_degree(src) > 0:
                    stack.append(src)
            else:
                return f"{name} is computed by {src.label}, not by plain statements; only statements sink."
    return found


def container_refusal(sdfg: sd.SDFG, name: str) -> str | None:
    """Why ``name`` is no plain temporary of ``sdfg``, the only kind of container whose statements sink."""
    desc = sdfg.arrays.get(name)
    if desc is None:
        return f"{name} is no container of {sdfg.label}."
    if not desc.transient:
        return f"{name} is an argument; only a temporary sinks."
    if isinstance(desc, (data.Stream, data.View)):
        return f"{name} is a stream or a view; only plain temporaries sink."
    return None


def plan_statements(source: SDFGState, name: str) -> OrderedSet[nodes.Node] | str:
    """The statements of ``source`` that compute ``name``, or why there are none."""
    why = container_refusal(source.sdfg, name)
    if why is not None:
        return why
    return statements_writing(source, name)


def plan_conflicts(
    source: SDFGState,
    name: str,
    statements: OrderedSet[nodes.Node],
    readers: set[SDFGState],
    written: set[str],
    consumers: set[nodes.Node],
) -> SinkPlan | str:
    """Whether ``statements`` may sink into the loop or map of ``readers``."""
    reason = used_elsewhere(source.sdfg, name, source, readers)
    if reason is not None:
        return reason
    for node in statements:
        if any(e.dst not in statements and e.dst not in consumers for e in source.out_edges(node)):
            what = node.data if isinstance(node, nodes.AccessNode) else node.label
            return f"{what} is also used in {source.label} outside the loop; it must stay."
    computed = {n.data for n in statements if isinstance(n, nodes.AccessNode)}
    inputs = {
        e.src.data
        for n in statements
        for e in source.in_edges(n)
        if isinstance(e.src, nodes.AccessNode) and e.src not in statements
    }
    if inputs & written:
        changed = ", ".join(sorted(inputs & written))
        return f"the loop writes {changed}, which the statements read: they would compute another value."
    if computed & written:
        return f"the loop writes {', '.join(sorted(computed & written))}, which the statements compute."
    return SinkPlan(source, statements, computed, inputs)


def plan(
    source: SDFGState,
    name: str,
    readers: set[SDFGState],
    written: set[str],
    consumers: set[nodes.Node],
) -> SinkPlan | str:
    """The statements of ``source`` that compute ``name`` for a loop or map."""
    statements = plan_statements(source, name)
    if isinstance(statements, str):
        return statements
    return plan_conflicts(source, name, statements, readers, written, consumers)


def symbols_read(planned: SinkPlan) -> set[str]:
    """The symbols the statements of ``planned`` read, in their code and their memlets."""
    source = planned.source
    read = OrderedSet(e.src for node in planned.statements for e in source.in_edges(node))
    return {str(s) for s in StateSubgraphView(source, [*(planned.statements | read)]).free_symbols}


def written_reads(planned: SinkPlan, name: str) -> list[nodes.AccessNode]:
    """The access nodes of ``name`` read after a write in their state."""
    source = planned.source
    read = OrderedSet(e.src for node in planned.statements for e in source.in_edges(node))
    return [
        n
        for n in read - planned.statements
        if isinstance(n, nodes.AccessNode) and n.data == name and source.in_degree(n) > 0
    ]


def predecessor_state(block: ControlFlowBlock) -> SDFGState | None:
    """The one state that runs just before ``block``, through a plain edge, or ``None``."""
    edges = block.parent_graph.in_edges(block)
    if len(edges) != 1 or not edges[0].data.is_unconditional() or edges[0].data.assignments:
        return None
    return edges[0].src if isinstance(edges[0].src, SDFGState) else None


def plan_loop(loop: LoopRegion, name: str) -> SinkPlan | str:
    """What :func:`sink_into_loop` would move, or why it cannot."""
    source = predecessor_state(loop)
    if source is None:
        return f"{loop.label} has no single state just before it, through a plain edge, to sink from."
    planned = plan(source, name, set(loop.states()), loop.read_and_write_sets()[1], set())
    if isinstance(planned, SinkPlan) and (changed := sorted(symbols_read(planned) & assigned_symbols(loop))):
        return (
            f"{loop.label} assigns {', '.join(changed)}, which the statements read: they would compute another value."
        )
    return planned


def sink_into_loop(loop: LoopRegion, name: str) -> str | None:
    """Move the statements that compute ``name`` to the start of ``loop``'s body.

    :param loop: The loop that reads ``name``.
    :param name: The computed transient.
    :returns: ``None`` once moved, else why nothing changed."""
    planned = plan_loop(loop, name)
    if isinstance(planned, str):
        return planned
    target = SDFGState(f"sunk_{name}")
    copy_statements(planned, target, {})
    start = loop.start_block
    loop.add_node(target, is_start_block=True, ensure_unique_name=True)
    loop.add_edge(target, start, sd.InterstateEdge())
    remove_statements(planned)
    return None


def map_read_refusal(state: SDFGState, entry: nodes.MapEntry, name: str) -> str | None:
    """Why the map ``entry`` cannot take the statements: it is nested or does not read all of ``name``."""
    if state.entry_node(entry) is not None:
        return f"{entry.map.label} is inside another map; only a top-level map takes statements."
    reads = [e for e in state.in_edges(entry) if e.data.data == name]
    if not reads:
        return f"{entry.map.label} does not read {name}."
    desc = state.sdfg.arrays.get(name)
    if desc is None:
        return None
    whole = Memlet.from_array(name, desc).subset
    if any(e.data.subset != whole or e.data.wcr is not None for e in reads):
        return f"{entry.map.label} reads only a part of {name}; only a container it reads whole sinks."
    return None


def rebound_symbols(state: SDFGState, entry: nodes.MapEntry, names: set[str]) -> list[str]:
    """The ``names`` that stand for another value inside the body of ``entry``."""
    rebound = names & set(entry.map.params)
    for body in OrderedSet(e.dst for e in state.out_edges(entry)):
        if isinstance(body, nodes.NestedSDFG):
            rebound |= {n for n in names & body.sdfg.symbols.keys() if str(body.symbol_mapping.get(n)) != n}
    return sorted(rebound)


def plan_map(state: SDFGState, entry: nodes.MapEntry, name: str) -> SinkPlan | str:
    """What :func:`sink_into_map` would move, or why it cannot."""
    planned = plan_map_statements(state, entry, name)
    if isinstance(planned, str):
        return planned
    if rebound := rebound_symbols(state, entry, symbols_read(planned)):
        return f"{', '.join(rebound)}, which the statements read, stands for another value inside {entry.map.label}."
    for outer in sorted(planned.inputs):
        if planned.source is state and len(written_reads(planned, outer)) > 1:
            return f"the statements read {outer} after more than one write in {state.label}."
    return planned


def plan_map_statements(state: SDFGState, entry: nodes.MapEntry, name: str) -> SinkPlan | str:
    """:func:`plan_map` by the containers alone."""
    why = map_read_refusal(state, entry, name)
    if why is not None:
        return why
    reads = [e for e in state.in_edges(entry) if e.data.data == name]
    if any(state.in_degree(e.src) > 0 for e in reads):
        written = {e.data.data for e in state.out_edges(state.exit_node(entry)) if e.data.data is not None}
        return plan(state, name, set(), written, {entry})
    source = predecessor_state(state)
    if source is None:
        return f"the state of {entry.map.label} has no single state just before it, through a plain edge."
    others = [
        n
        for n in state.data_nodes()
        if n.data == name and (state.in_degree(n) > 0 or any(e.dst is not entry for e in state.out_edges(n)))
    ]
    if others:
        return f"{name} is also used in {state.label} outside {entry.map.label}."
    # the body reads the inputs through access nodes of its own, which nothing orders after a write in the state
    return plan(source, name, {state}, state.read_and_write_sets()[1], set())


def sink_into_map(state: SDFGState, entry: nodes.MapEntry, name: str) -> str | None:
    """Move the statements that compute ``name`` into a first state of the map body.

    The body becomes a nested SDFG. Computed containers become its transients. Read containers enter through the map.

    :param state: The state of the map.
    :param entry: The map that reads ``name``.
    :param name: The computed transient.
    :returns: ``None`` once moved, else why nothing changed."""
    planned = plan_map(state, entry, name)
    if isinstance(planned, str):
        return planned
    sdfg = state.sdfg
    defined = state.symbols_defined_at(entry)
    nsdfg = single_body_nsdfg(state, entry)
    inner = nsdfg.sdfg
    rename: dict[str, str] = {}
    for edge in [e for e in state.in_edges(nsdfg) if e.data.data == name]:
        rename[name] = edge.dst_conn
        state.remove_memlet_path(edge)
        nsdfg.remove_in_connector(edge.dst_conn)
    for computed in sorted(planned.computed):
        desc = copy.deepcopy(sdfg.arrays[computed])
        desc.transient = True
        inner_name = rename.get(computed, computed)
        if inner_name in inner.arrays:
            inner.remove_data(inner_name, validate=False)
        rename[computed] = inner.add_datadesc(inner_name, desc, find_new_name=True)
    for outer in sorted(planned.inputs):
        desc = copy.deepcopy(sdfg.arrays[outer])
        desc.transient = False
        inner_name = inner.add_datadesc(f"{outer}_sunk", desc, find_new_name=True)
        rename[outer] = inner_name
        nsdfg.add_in_connector(inner_name)
        memlet = Memlet.from_array(outer, sdfg.arrays[outer])
        written = written_reads(planned, outer) if planned.source is state else []
        state.add_memlet_path(
            written[0] if written else state.add_read(outer), entry, nsdfg, memlet=memlet, dst_conn=inner_name
        )
    target = SDFGState(f"sunk_{name}")
    copy_statements(planned, target, rename)
    start = inner.start_block
    inner.add_node(target, is_start_block=True, ensure_unique_name=True)
    inner.add_edge(target, start, sd.InterstateEdge())
    for symbol in sorted(target.free_symbols - inner.symbols.keys()):
        inner.add_symbol(symbol, defined[symbol])
        nsdfg.symbol_mapping[symbol] = symbol
    remove_statements(planned)
    return None


def copy_statements(planned: SinkPlan, target: SDFGState, rename: Mapping[str, str]) -> None:
    """Copy the statements and their read access nodes into ``target``, with names from ``rename``."""
    source = planned.source
    copies: dict[nodes.Node, nodes.Node] = {}
    for node in planned.statements:
        if isinstance(node, nodes.AccessNode):
            copies[node] = target.add_access(rename.get(node.data, node.data))
        else:
            copies[node] = copy.deepcopy(node)
            target.add_node(copies[node])
    for node in planned.statements:
        for edge in source.in_edges(node):
            if edge.src not in copies:
                copies[edge.src] = target.add_access(rename.get(edge.src.data, edge.src.data))
            memlet = copy.deepcopy(edge.data)
            if memlet.data is not None:
                memlet.data = rename.get(memlet.data, memlet.data)
            target.add_edge(copies[edge.src], edge.src_conn, copies[node], edge.dst_conn, memlet)


def remove_statements(planned: SinkPlan) -> None:
    """Remove the statements, their idle access nodes and the unused containers."""
    source = planned.source
    feeding = {e.src for n in planned.statements for e in source.in_edges(n) if e.src not in planned.statements}
    # the access node of the map's read may have gone with its memlet path already
    source.remove_nodes_from([n for n in planned.statements if n in source.nodes()])
    source.remove_nodes_from([n for n in feeding if source.degree(n) == 0])
    sdfg = source.sdfg
    for computed in planned.computed:
        if not any(n.data == computed for s in sdfg.states() for n in s.data_nodes()):
            sdfg.remove_data(computed, validate=False)
