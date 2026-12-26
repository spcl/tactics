# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Outline a map nest or a control-flow nest into a standalone SDFG with DaCe's nesting helpers. :class:`Boundary`
records its data and symbols and the nested SDFG node that stage 3 replaces with an ``ExternalCall``."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TypeAlias, cast

import dace
import sympy
from dace import dtypes
from dace.frontend.operations import detect_reduction_type
from dace.libraries.standard.nodes.external_call import one_element
from dace.sdfg import nodes
from dace.sdfg.graph import SubgraphView
from dace.sdfg.state import ConditionalBlock, ControlFlowBlock, LoopRegion, SDFGState
from dace.sdfg.type_inference import infer_expr_type
from dace.symbolic_facts import Relation, RelationKind
from dace.transformation import helpers
from dace.transformation.passes.analysis import loop_analysis
from ordered_set import OrderedSet

from tactics.ir.loops import enclosing_loops

# TypeAlias, not ``type``: isinstance needs the runtime union
CfgNest: TypeAlias = LoopRegion | ConditionalBlock  # noqa: UP040

#: ``dace.int64``, which DaCe annotates as the NumPy type rather than its typeclass.
INT64 = cast(dace.dtypes.typeclass, dace.int64)


@dataclass(slots=True)
class Boundary:
    """The interface of an extracted nest, in argument order."""

    inputs: list[str]
    outputs: list[str]
    symbols: list[str]
    nsdfg_node: nodes.NestedSDFG | None  # placed in the parent; None for a boundary built without one
    state: SDFGState | None  # None for a boundary built without a parent
    standalone_sdfg: dace.SDFG  # detached, independently compilable copy of the nest


def detach(sdfg: dace.SDFG) -> dace.SDFG:
    """Deep-copy an outlined nested SDFG and cut its parent links so it stands alone."""
    det = copy.deepcopy(sdfg)
    det.parent = None
    det.parent_sdfg = None
    det.parent_nsdfg_node = None
    det.reset_cfg_list()
    return det


def empty_twin(sdfg: dace.SDFG) -> tuple[dace.SDFG, SDFGState]:
    """A new SDFG named as ``sdfg`` with its symbols, holding one empty start state."""
    twin = dace.SDFG(sdfg.name)
    for name, dtype in sdfg.symbols.items():
        twin.add_symbol(name, dtype)
    return twin, twin.add_state(is_start_block=True)


def scope_keep(state: SDFGState, entry: nodes.MapEntry, exit_node: nodes.MapExit) -> OrderedSet[nodes.Node]:
    """The scope of ``entry`` with the access nodes it reads and writes, keyed for membership tests."""
    outer = [e.src for e in state.in_edges(entry)] + [e.dst for e in state.out_edges(exit_node)]
    body: list[nodes.Node] = list(state.all_nodes_between(entry, exit_node) or ())
    return OrderedSet([*(n for n in outer if isinstance(n, nodes.AccessNode)), entry, exit_node, *body])


def copy_scope_nodes(
    twin: dace.SDFG, twin_state: SDFGState, keep: OrderedSet[nodes.Node]
) -> dict[nodes.Node, nodes.Node]:
    """Copies of ``keep`` in ``twin_state``, nested SDFGs reparented to the twin."""
    memo: dict[int, object] = {}
    copies: dict[nodes.Node, nodes.Node] = {node: copy.deepcopy(node, memo) for node in keep}
    for node in copies.values():
        twin_state.add_node(node)
        if isinstance(node, nodes.NestedSDFG):
            node.sdfg.parent = twin_state
            node.sdfg.parent_sdfg = twin
            node.sdfg.parent_nsdfg_node = node
    return copies


def copy_scope_edges(
    state: SDFGState,
    twin_state: SDFGState,
    keep: OrderedSet[nodes.Node],
    copies: dict[nodes.Node, nodes.Node],
) -> None:
    """The edges of ``state`` inside ``keep``, copied between the copied nodes."""
    memo: dict[int, object] = {}
    for edge in state.edges():
        if edge.src in keep and edge.dst in keep:
            twin_state.add_edge(
                copies[edge.src], edge.src_conn, copies[edge.dst], edge.dst_conn, copy.deepcopy(edge.data, memo)
            )


def twin_of(state: SDFGState, keep: OrderedSet[nodes.Node]) -> tuple[SDFGState, dict[nodes.Node, nodes.Node]]:
    """``keep``'s nodes and the edges between them, copied into a new state of a new SDFG that has the program's
    symbols and the containers they touch, and the copies by original."""
    sdfg = state.sdfg
    twin, twin_state = empty_twin(sdfg)
    edges = [edge for edge in state.edges() if edge.src in keep and edge.dst in keep]
    used = {n.data for n in keep if isinstance(n, nodes.AccessNode)}
    used |= {edge.data.data for edge in edges if edge.data.data is not None}
    for name in sorted(used):
        twin.add_datadesc(name, copy.deepcopy(sdfg.arrays[name]))
    copies = copy_scope_nodes(twin, twin_state, keep)
    copy_scope_edges(state, twin_state, keep, copies)
    twin.reset_cfg_list()
    return twin_state, copies


def scope_twin(state: SDFGState, entry: nodes.MapEntry) -> tuple[SDFGState, nodes.MapEntry]:
    """A copy of the scope of ``entry`` and the access nodes it reads and writes, alone in a new state of a new SDFG
    that has the containers they touch and the program's symbols. A probe that rewrites one doall copies that doall,
    not the program: on cloudsc a copy of every container per probe made listing the moves take minutes.
    """
    exit_node = cast(nodes.MapExit, state.exit_node(entry))
    twin_state, copies = twin_of(state, scope_keep(state, entry, exit_node))
    return twin_state, cast(nodes.MapEntry, copies[entry])


def state_twin(state: SDFGState) -> tuple[SDFGState, dict[nodes.Node, nodes.Node]]:
    """A copy of ``state`` with its nodes and the edges between them, alone in a new state of a new SDFG that has the
    program's symbols and the containers they touch: probing a rewrite of the state changes only this copy."""
    return twin_of(state, OrderedSet(state.nodes()))


def detached_twin(
    sdfg: dace.SDFG, state: SDFGState, entry: nodes.MapEntry
) -> tuple[dace.SDFG, SDFGState, nodes.MapEntry]:
    """A detached copy of ``sdfg`` and the copies of ``state`` and ``entry`` in it."""
    twin = detach(sdfg)
    twin_state = list(twin.states())[list(sdfg.states()).index(state)]
    twin_entry = twin_state.node(state.node_id(entry))
    assert isinstance(twin_entry, nodes.MapEntry), "a deep copy keeps node ids"
    return twin, twin_state, twin_entry


def find_state_of_node(sdfg: dace.SDFG, node: nodes.Node) -> SDFGState:
    """Return the ``SDFGState`` in ``sdfg`` that contains ``node``."""
    for state in sdfg.states():
        if node in state.nodes():
            return state
    raise ValueError(f"node {node} not found in any state of SDFG {sdfg.label}")


def custom_reduction(state: SDFGState, node: nodes.Node) -> str | None:
    """Why the nest ``node`` ends (a map's exit, or the nested SDFG it became) is no kernel, or ``None``: it reduces
    into one element by an operator without a known identity, which a kernel would have to start from."""
    for edge in state.out_edges(node):
        memlet = edge.data
        if memlet.wcr is None or not one_element(memlet):
            continue
        kind = detect_reduction_type(memlet.wcr)
        if kind is dtypes.ReductionType.Exchange:  # it replaces the target, so nothing is started
            continue
        if dtypes.reduction_identity(state.sdfg.arrays[memlet.data].dtype, kind) is None:
            return (
                f"the nest reduces into {memlet.data!r} through {memlet.wcr!r}, which has no known identity to start a "
                "kernel from. It stays outside kernels."
            )
    return None


def separate_reductions(nsdfg_node: nodes.NestedSDFG, state: SDFGState) -> None:
    """Let the nest reduce into a transient of its own, which the program then combines into the target. A kernel's call
    takes a one-element output from a local nothing sets, so the nest has to start it at the reduction's identity. In
    the target itself, which the nest reaches through a pointer on a GPU or expanded in place, that start would erase
    the value from before the nest."""
    inner = nsdfg_node.sdfg
    for edge in state.out_edges(nsdfg_node):
        memlet, connector = edge.data, edge.src_conn
        if memlet.wcr is None or not one_element(memlet) or connector in nsdfg_node.in_connectors:
            continue
        kind = detect_reduction_type(memlet.wcr)
        if kind is dtypes.ReductionType.Exchange:  # it replaces the target, so nothing is started
            continue
        identity = dtypes.reduction_identity(inner.arrays[connector].dtype, kind)
        if identity is None:
            raise ValueError(f"{inner.name}: {custom_reduction(state, nsdfg_node)}")
        start = inner.add_state_before(inner.start_block, is_start_block=True)
        tasklet = start.add_tasklet("start_reduction", {}, {"out"}, f"out = {identity}")
        started = dace.Memlet(data=connector, subset=copy.deepcopy(memlet.subset))
        start.add_edge(tasklet, "out", start.add_write(connector), None, started)
        partial = copy.deepcopy(state.sdfg.arrays[memlet.data])
        partial.transient = True
        name = state.sdfg.add_datadesc(f"{memlet.data}_reduced", partial, find_new_name=True)
        access = state.add_access(name)
        state.add_edge(nsdfg_node, connector, access, None, dace.Memlet(data=name, subset=copy.deepcopy(memlet.subset)))
        memlet.other_subset = copy.deepcopy(memlet.subset)
        state.add_edge(access, None, edge.dst, edge.dst_conn, memlet)
        state.remove_edge(edge)


def inherit_symbol_predicates(standalone: dace.SDFG, nsdfg_node: nodes.NestedSDFG, state: SDFGState) -> None:
    """Declare on ``standalone`` the sign predicates the enclosing programs declare for the symbols the nest receives
    under their own name. Cutting the parent drops them, and a nested SDFG inside the nest that assumes ``0 < N`` then
    has nothing to prove it from."""
    names = {name for name, value in nsdfg_node.symbol_mapping.items() if str(value) == name}
    outer = state.sdfg
    while names:
        for name in sorted(names & standalone.symbols.keys()):
            inherited = frozenset(outer.symbol_repo.params.predicates.get(name, ()))
            if inherited:
                declared = frozenset(standalone.symbol_repo.params.predicates.get(name, ()))
                standalone.set_symbol_predicates(name, declared | inherited)
        enclosing = outer.parent_nsdfg_node
        if enclosing is None or outer.parent_sdfg is None:
            return
        names = {name for name in names if str(enclosing.symbol_mapping.get(name)) == name}
        outer = outer.parent_sdfg


def iterator_range(loop: LoopRegion) -> tuple[sympy.Expr, sympy.Expr] | None:
    """``(low, high)`` with ``low <= iterator <= high`` in every iteration of ``loop``, or ``None`` for a loop that is
    not a counted range with a constant, nonzero step."""
    start = loop_analysis.get_init_assignment(loop)
    end = loop_analysis.get_loop_end(loop)
    stride = loop_analysis.get_loop_stride(loop)
    if start is None or end is None or stride is None:
        return None
    step = sympy.sympify(stride)
    if not step.is_number or step == 0:
        return None
    low, high = sympy.sympify(start), sympy.sympify(end)
    return (low, high) if step > 0 else (high, low)


def inherit_loop_ranges(standalone: dace.SDFG, nsdfg_node: nodes.NestedSDFG, state: SDFGState) -> None:
    """Assume on ``standalone`` the range of every counted loop around the nest whose iterator the nest receives under
    its own name (``0 <= _loop_it_0 <= K - 1``). Cut from the loop, the iterator is a plain argument, and DaCe can no
    longer prove an exponent such as ``K - _loop_it_0 - 1`` nonnegative: ``R**e`` then stays a libm ``pow``, which an
    index truncates to one less than the power when the device's ``pow`` rounds down."""
    names = {name for name, value in nsdfg_node.symbol_mapping.items() if str(value) == name}
    declared = set(standalone.symbols.keys())
    for loop in enclosing_loops(state):
        bounds = iterator_range(loop)
        if loop.loop_variable not in names & declared or bounds is None:
            continue
        iterator = dace.symbolic.symbol(loop.loop_variable)
        low, high = bounds
        for relation in (Relation(RelationKind.LE, low, iterator), Relation(RelationKind.LE, iterator, high)):
            if {str(s) for s in relation.lhs.free_symbols | relation.rhs.free_symbols} <= declared:
                standalone.add_symbol_relation(relation)


def boundary_from_nsdfg(nsdfg_node: nodes.NestedSDFG, state: SDFGState) -> Boundary:
    separate_reductions(nsdfg_node, state)
    inputs = sorted(nsdfg_node.in_connectors.keys())
    outputs = sorted(nsdfg_node.out_connectors.keys())
    symbols = sorted(str(s) for s in nsdfg_node.symbol_mapping.keys())
    standalone = detach(nsdfg_node.sdfg)
    inherit_symbol_predicates(standalone, nsdfg_node, state)
    inherit_loop_ranges(standalone, nsdfg_node, state)
    return Boundary(
        inputs=inputs,
        outputs=outputs,
        symbols=symbols,
        nsdfg_node=nsdfg_node,
        state=state,
        standalone_sdfg=standalone,
    )


def extract_map_nest(parent_sdfg: dace.SDFG, map_entry: nodes.MapEntry, name: str | None = None) -> Boundary:
    """Outline a map scope into a nested SDFG over whole boundary arrays. A shrunk connector would change the
    kernel's C signature."""
    state = find_state_of_node(parent_sdfg, map_entry)
    return extract_state_nodes(parent_sdfg, state, state.scope_subgraph(map_entry).nodes(), name or "nest")


def extract_state_nodes(parent_sdfg: dace.SDFG, state: SDFGState, members: Sequence[nodes.Node], name: str) -> Boundary:
    """Outline ``members`` of ``state``, a convex set of whole map scopes and the access nodes between them, into
    one nested SDFG over whole boundary arrays."""
    before = dict(parent_sdfg.arrays)
    subgraph = SubgraphView(state, list(members))
    nsdfg_node = helpers.nest_state_subgraph(parent_sdfg, state, subgraph, name=name)
    export_outside_reads(parent_sdfg, before, nsdfg_node, state)
    return boundary_from_nsdfg(nsdfg_node, state)


def read_outside(sdfg: dace.SDFG) -> set[str]:
    """The names ``sdfg`` reads outside its nested SDFGs: on interstate edges and in loop and branch conditions, and
    in the access nodes of its states."""
    return {str(s) for s in sdfg.used_symbols(all_symbols=True)} | {
        n.data for state in sdfg.states() for n in state.data_nodes()
    }


def export_outside_reads(
    parent_sdfg: dace.SDFG, before: Mapping[str, dace.data.Data], nsdfg_node: nodes.NestedSDFG, state: SDFGState
) -> None:
    """Re-export any container moved into ``nsdfg_node`` that is still read outside the nest."""
    inner = nsdfg_node.sdfg
    for name in sorted((set(before) - set(parent_sdfg.arrays)) & read_outside(parent_sdfg)):
        assert name in inner.arrays, f"{name} left the program without entering the nest"
        parent_sdfg.add_datadesc(name, copy.deepcopy(before[name]))
        inner.arrays[name].transient = False
        nsdfg_node.add_out_connector(name)
        state.add_edge(nsdfg_node, name, state.add_write(name), None, dace.Memlet.from_array(name, before[name]))


def assignment_dtype(rhs: str, table: dict[str, dace.dtypes.typeclass]) -> dace.dtypes.typeclass:
    """dtype of an interstate assignment's right-hand side over ``table``, ``int64`` when it cannot be inferred."""
    try:
        inferred = infer_expr_type(rhs, table)
    except (TypeError, SyntaxError, ValueError, KeyError, AttributeError):
        # inference walks arbitrary expression ASTs; an untypeable RHS keeps the default
        return INT64
    return inferred if isinstance(inferred, dace.dtypes.typeclass) else INT64


def symbol_table(sdfg: dace.SDFG) -> dict[str, dace.dtypes.typeclass]:
    """Every symbol and container of ``sdfg`` with its dtype, the names an assignment's right-hand side reads."""
    return dict(sdfg.symbols) | {name: desc.dtype for name, desc in sdfg.arrays.items()}


def define_symbol(
    defined: dict[str, dace.dtypes.typeclass], table: dict[str, dace.dtypes.typeclass], target: str, rhs: str
) -> None:
    """Type ``target = rhs`` into ``defined`` and ``table``, widening an earlier assignment's dtype: an int first
    value then a float one is a double, or the float would be truncated."""
    inferred = assignment_dtype(rhs, table)
    if target in defined:
        inferred = dace.dtypes.result_type_of(defined[target], inferred)
    defined[target] = table[target] = inferred


def nest_defined_symbol_dtypes(
    sdfg: dace.SDFG, region: CfgNest, earlier: Mapping[str, dace.dtypes.typeclass] | None = None
) -> dict[str, dace.dtypes.typeclass]:
    """Each symbol an interstate assignment inside the nest defines, with its dtype, reading the ``earlier`` blocks'
    definitions. Loop iterators are scope symbols, typed by DaCe's nesting helper, so they are left out."""
    loop_variables = {
        b.loop_variable
        for b in [region, *region.all_control_flow_blocks()]
        if isinstance(b, LoopRegion) and b.loop_variable
    }
    table = symbol_table(sdfg) | dict(earlier or {})
    dtypes: dict[str, dace.dtypes.typeclass] = {}
    for e in region.all_interstate_edges():
        for target, rhs in e.data.assignments.items():
            if target not in loop_variables:
                define_symbol(dtypes, table, target, str(rhs))  # a later right-hand side may read this target
    return dtypes


def blocks_defined_symbol_dtypes(
    parent_sdfg: dace.SDFG, blocks: Sequence[ControlFlowBlock]
) -> dict[str, dace.dtypes.typeclass]:
    """Each symbol assigned inside ``blocks`` or on an edge between two of them, with its dtype."""
    defined: dict[str, dace.dtypes.typeclass] = {}
    table = symbol_table(parent_sdfg)
    graph = blocks[0].parent_graph
    # in program order: a later block reads what an earlier block or edge defined
    for block in blocks:
        if isinstance(block, CfgNest):
            nested = nest_defined_symbol_dtypes(parent_sdfg, block, defined)
            defined |= nested
            table |= nested
        for edge in graph.out_edges(block):
            if edge.dst in blocks:
                for target, rhs in edge.data.assignments.items():
                    define_symbol(defined, table, target, str(rhs))
    return defined


def extract_blocks(parent_sdfg: dace.SDFG, blocks: Sequence[ControlFlowBlock], name: str | None = None) -> Boundary:
    """Outline a single-entry, single-exit run of blocks of one region of ``parent_sdfg`` into one nested SDFG."""
    if len(blocks) == 1 and isinstance(blocks[0], SDFGState):
        # DaCe nests a lone state as itself, so its contents are nested instead
        return extract_state_nodes(parent_sdfg, blocks[0], blocks[0].nodes(), name or "nest")
    # declare with the inferred dtype: int64 would truncate a float staged across an edge
    for s, dtype in blocks_defined_symbol_dtypes(parent_sdfg, blocks).items():
        if s not in parent_sdfg.symbols:
            parent_sdfg.add_symbol(s, dtype)
    before = dict(parent_sdfg.arrays)
    subgraph = SubgraphView(blocks[0].parent_graph, list(blocks))
    inner_state = helpers.nest_sdfg_subgraph(parent_sdfg, subgraph, start=blocks[0])
    nsdfg_node = next(n for n in inner_state.nodes() if isinstance(n, nodes.NestedSDFG))
    # nest_sdfg_subgraph takes no name, and unnamed nests collide in the build cache
    if name:
        nsdfg_node.sdfg.name = name  # pyright: ignore[reportAttributeAccessIssue]  # a DaCe Property, not read-only
    export_outside_reads(parent_sdfg, before, nsdfg_node, inner_state)
    return boundary_from_nsdfg(nsdfg_node, inner_state)
