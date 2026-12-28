# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Fusion and fission of loops and doalls: the planners, each with what it refuses."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any, cast

import dace
import sympy
from dace import symbolic_facts
from dace.data import Scalar
from dace.sdfg import nodes
from dace.sdfg.graph import SubgraphView
from dace.sdfg.propagation import propagate_memlets_state
from dace.sdfg.state import LoopRegion, SDFGState
from dace.sdfg.utils import set_nested_sdfg_parent_references
from dace.transformation.dataflow.map_fission import MapFission
from dace.transformation.dataflow.map_fusion_horizontal import MapFusionHorizontal
from dace.transformation.dataflow.map_fusion_vertical import MapFusionVertical
from dace.transformation.dataflow.otf_map_fusion import OTFMapFusion
from dace.transformation.helpers import nest_state_subgraph, replicate_scope
from dace.transformation.interstate import SubgraphFission
from dace.transformation.interstate.loop_fusion import LoopFusion
from dace.transformation.interstate.state_fusion import StateFusion
from dace.transformation.pass_pipeline import Pipeline
from dace.transformation.passes.dead_dataflow_elimination import DeadDataflowElimination
from dace.transformation.passes.loop_fission import LoopFission
from networkx.utils import UnionFind
from ordered_set import OrderedSet

from tactics.ir.introspect import Row
from tactics.ir.names import top_level_map_entries
from tactics.records import Refusal, Refused
from tactics.stages.categories import MoveName
from tactics.stages.rewrite import Rewrite, map_body, map_if_trial, pattern, region_rewrite

STATE_BARRIER = Refused(
    "nests are in different states, a control-flow dependency map fusion never crosses; fuse the loops around "
    "them, or define one scope over their blocks.",
    Refusal.WRONG_ROW_KIND,
)
LOOP_FISSION_REFUSED = Refused(
    "blocked by LoopFission: the loop body has no two independent statement groups.", Refusal.DEPENDENCE
)
MAP_FISSION_REFUSED = Refused(
    "blocked by MapFission: the map body is not one nested SDFG with independent output groups.", Refusal.DEPENDENCE
)
SUBGRAPH_FISSION_REFUSED = Refused(
    "blocked by SubgraphFission: the body branches, the edge after the cut assigns or branches, or MapFission "
    "refuses (a half holds a conditional, or an interstate assignment reads a map parameter).",
    Refusal.DEPENDENCE,
)


def intermediates(state: SDFGState, producer: nodes.MapEntry, consumer: nodes.MapEntry) -> list[nodes.AccessNode]:
    """The access nodes the ``producer`` map writes and the ``consumer`` map reads. An edge with an empty memlet only
    orders the two maps and reads nothing."""
    written = OrderedSet(e.dst for e in state.out_edges(state.exit_node(producer)) if not e.data.is_empty())
    return [
        a
        for a in written
        if isinstance(a, nodes.AccessNode)
        and any(e.dst is consumer and not e.data.is_empty() for e in state.out_edges(a))
    ]


#: LoopFusion without its guard against serializing a parallel loop, for loops whose parallelism is in maps inside.
UNGUARDED_LOOP_FUSION = {"defer_doall": False}


def body_states(loop: LoopRegion) -> list[SDFGState]:
    return [block for block in loop.all_control_flow_blocks() if isinstance(block, SDFGState)]


def keeps_a_doall(loop: LoopRegion) -> bool:
    """Whether a map runs inside ``loop``'s body: fused and sequential, the loop keeps that map's parallelism."""
    return any(top_level_map_entries(state) for state in body_states(loop))


def fuse_body_states(loop: LoopRegion) -> int:
    """Merge consecutive states directly in ``loop`` while ``StateFusion`` allows, so the maps the two bodies brought
    meet in one state, where ``doall-fusion`` takes them. How many merges."""
    merged = 0
    while True:
        pair = next(
            (
                (edge.src, edge.dst)
                for edge in loop.edges()
                if isinstance(edge.src, SDFGState)
                and isinstance(edge.dst, SDFGState)
                and StateFusion.can_be_applied_to(loop.sdfg, first_state=edge.src, second_state=edge.dst)
            ),
            None,
        )
        if pair is None:
            return merged
        StateFusion.apply_to(loop.sdfg, first_state=pair[0], second_state=pair[1], verify=False)
        merged += 1


def plan_loop_fusion(first: Row, second: Row) -> Rewrite | Refused:
    """The two loops become one, then the states of the merged body become one where ``StateFusion`` allows. Loops
    that each hold a map fuse even when LoopFusion would rather leave one to ``LoopToMap``: sequential, the loop keeps
    the maps' parallelism (``doall-to-for`` makes such loops on purpose)."""
    loop_a, loop_b = first.loop(), second.loop()
    if loop_a.parent_graph is not loop_b.parent_graph:
        return Refused(
            "loops are in different control-flow regions; fuse the enclosing loops first.", Refusal.WRONG_ROW_KIND
        )
    out = loop_a.parent_graph.out_edges(loop_a)
    if len(out) != 1 or out[0].dst is not loop_b:
        return Refused(
            "loops are not adjacent: exactly one sequencing edge must lead from the first to the second.",
            Refusal.WRONG_ROW_KIND,
        )
    sdfg, where = loop_a.sdfg, {"first": loop_a, "second": loop_b}
    move = pattern(LoopFusion, sdfg, where)
    if move is None and keeps_a_doall(loop_a) and keeps_a_doall(loop_b):
        move = pattern(LoopFusion, sdfg, where, options=UNGUARDED_LOOP_FUSION)
    if move is None:
        return Refused(
            "blocked by LoopFusion: different iteration ranges, or a loop-carried dependency between the two.",
            Refusal.DEPENDENCE,
        )
    fused = move
    return region_rewrite(fused.name, sdfg, lambda: (fused.commit(), fuse_body_states(loop_a)))


def vertical_refusal(state: SDFGState, producer: nodes.MapEntry, arr: nodes.AccessNode) -> str:
    """Why ``MapFusionVertical`` likely refused to fuse through ``arr``, from the shape DaCe's checks reject."""
    if any(isinstance(e.src, nodes.AccessNode) and e.src.data == arr.data for e in state.in_edges(producer)):
        return (
            f"the first map also reads '{arr.data}' (a recurrence); DaCe fuses through a container only when the "
            "first map reads and writes the same elements of it"
        )
    if not state.sdfg.arrays[arr.data].transient:
        return f"'{arr.data}' is also a program output, which the fused map would have to write as well"
    return (
        f"the second map reads elements of '{arr.data}' that another iteration of the first map writes, or the two "
        "map ranges differ"
    )


def read_anywhere(sdfg: dace.SDFG, name: str) -> bool:
    """Whether any state of ``sdfg`` reads container ``name``, or an interstate edge names it."""
    if any(st.out_degree(n) > 0 for st in sdfg.states() for n in st.data_nodes() if n.data == name):
        return True
    return any(name in edge.data.free_symbols for edge in sdfg.all_interstate_edges())


def dropping_dead_writes(move: Rewrite, sdfg: dace.SDFG, name: str) -> Rewrite:
    """``move``, then DaCe's dead-dataflow elimination when the fusion left the intermediate ``name`` a transient no
    one reads: the fused map would otherwise still store the whole array (its last reader fused into the same map)."""

    def commit() -> None:
        move.commit()
        desc = sdfg.arrays.get(name)
        if desc is not None and desc.transient and not read_anywhere(sdfg, name):
            Pipeline([DeadDataflowElimination()]).apply_pass(sdfg, {})

    return Rewrite(move.name, commit)


def plan_map_fusion(first: Row, second: Row) -> Rewrite | Refused:
    """Vertical through the data linking the maps in either data-flow order (in place when the first map updates
    it), else on the fly (the second map recomputes what it reads of the first), else horizontal when no data links
    the maps."""
    (a, state), (b, other_state) = first.doall(), second.doall()
    if other_state is not state:
        return STATE_BARRIER
    sdfg = state.sdfg
    reasons: list[str] = []
    for producer, consumer in ((a, b), (b, a)):
        for arr in intermediates(state, producer, consumer):
            where = {"first_map_exit": state.exit_node(producer), "array": arr, "second_map_entry": consumer}
            move = pattern(MapFusionVertical, sdfg, where) or pattern(
                OTFMapFusion, sdfg, where, options={"recompute_windows": True}
            )
            if move is not None:
                return dropping_dead_writes(move, sdfg, arr.data)
            reasons.append(
                f"blocked by MapFusionVertical and OTFMapFusion on '{arr.data}': {vertical_refusal(state, producer, arr)}"
            )
    if reasons:
        return Refused("; ".join(reasons) + ".", Refusal.DEPENDENCE)
    if state.entry_node(a) is not state.entry_node(b):
        return Refused("maps are in different scopes with no shared data; not a fusion pair.", Refusal.WRONG_ROW_KIND)
    move = pattern(MapFusionHorizontal, sdfg, {"first_parallel_map_entry": a, "second_parallel_map_entry": b})
    if move is not None:
        return move
    if a.map.range != b.map.range:
        return Refused(
            f"different map ranges {a.map.range} and {b.map.range}; horizontal fusion needs one range.",
            Refusal.DEPENDENCE,
        )
    return Refused(
        "blocked by MapFusionHorizontal: not both parallel-compatible, or a data dependency links them.",
        Refusal.DEPENDENCE,
    )


def statement_groups(state: SDFGState) -> list[list[nodes.Node]]:
    """The independent computations of a map body's state: its code nodes, joined through the locals (transients)
    they exchange, with those locals. A statement lowered to a chain of tasklets is one group."""
    members: OrderedSet[nodes.Node] = OrderedSet(
        n
        for n in state.nodes()
        if isinstance(n, nodes.CodeNode) or (isinstance(n, nodes.AccessNode) and n.desc(state.sdfg).transient)
    )
    sets = UnionFind(members)
    for edge in state.edges():
        if edge.src in members and edge.dst in members:
            sets.union(edge.src, edge.dst)
    groups: dict[nodes.Node, list[nodes.Node]] = {}
    for node in members:
        groups.setdefault(sets[node], []).append(node)
    return [group for group in groups.values() if any(isinstance(n, nodes.CodeNode) for n in group)]


def computations(body: dace.SDFG) -> int:
    """The computations of a map body MapFission gives a map each: its control-flow regions, and the statement
    groups of its states."""
    return sum(1 if not isinstance(block, SDFGState) else len(statement_groups(block)) for block in body.nodes())


def shared_load(state: SDFGState, node: nodes.Node) -> bool:
    """Whether ``node`` is a load ``__out = __in`` into a transient scalar more than one statement reads: the one read
    per element DaCe's ``MergeDuplicateReads`` makes of a fused body's repeated reads."""
    if not isinstance(node, nodes.Tasklet) or len(node.in_connectors) != 1 or len(node.out_connectors) != 1:
        return False
    ((inp,), (out,)) = (list(node.in_connectors), list(node.out_connectors))
    if node.code.as_string.strip() != f"{out} = {inp}" or state.in_degree(node) != 1 or state.out_degree(node) != 1:
        return False
    scalar = state.out_edges(node)[0].dst
    if not isinstance(scalar, nodes.AccessNode) or state.in_degree(scalar) != 1:
        return False
    desc = scalar.desc(state.sdfg)
    readers = state.out_edges(scalar)
    return (
        isinstance(desc, Scalar)
        and desc.transient
        and len(readers) > 1
        and all(isinstance(e.dst, nodes.CodeNode) and not e.data.is_empty() for e in readers)
    )


def split_shared_loads(state: SDFGState) -> None:
    """Every reader of a :func:`shared_load` in ``state`` but the first gets a load of its own, so each statement keeps
    the element it reads and MapFission splits per statement without turning a load into an array of its own."""
    body = state.sdfg
    for load in [n for n in state.nodes() if shared_load(state, n)]:
        (source,) = state.in_edges(load)
        (stored,) = state.out_edges(load)
        scalar = cast(nodes.AccessNode, stored.dst)
        for reader in list(state.out_edges(scalar))[1:]:
            name = body.add_scalar(scalar.data, scalar.desc(body).dtype, transient=True, find_new_name=True)[0]
            clone = copy.deepcopy(load)
            state.add_node(clone)
            state.add_edge(source.src, source.src_conn, clone, source.dst_conn, copy.deepcopy(source.data))
            access = state.add_access(name)
            state.add_edge(clone, stored.src_conn, access, None, dace.Memlet(data=name, subset="0"))
            state.add_edge(access, None, reader.dst, reader.dst_conn, dace.Memlet(data=name, subset="0"))
            state.remove_edge(reader)


def group_statements(body: dace.SDFG) -> None:
    """Nest every statement group of more than one code node, so MapFission splits per statement, since splitting per
    tasklet would turn its locals into arrays."""
    for state in body.states():
        for group in statement_groups(state):
            if sum(isinstance(n, nodes.CodeNode) for n in group) > 1:
                nest_state_subgraph(body, state, SubgraphView(state, group))


def nests_scalar_output(body: dace.SDFG) -> bool:
    """Whether :func:`group_statements` would nest a group writing a scalar the map passes out: MapFission gives
    ``body`` an array for that scalar and leaves the new nest's connector a scalar, which memlet propagation refuses."""
    for state in body.states():
        for group in statement_groups(state):
            if sum(isinstance(n, nodes.CodeNode) for n in group) < 2:
                continue
            for node in group:
                for edge in state.out_edges(node):
                    written = edge.dst.desc(body) if isinstance(edge.dst, nodes.AccessNode) else None
                    if written is not None and isinstance(written, Scalar) and not written.transient:
                        return True
    return False


def derives_from_params(body: nodes.NestedSDFG, entry: nodes.MapEntry) -> bool:
    """Whether ``body`` binds a symbol of its own to an expression of the map's parameters (OTF fusion's ``_i0: i -
    1``). MapFission rebinds only a parameter passed under its own name, so the binding would outlive the map defining
    it."""
    params = set(entry.map.params)
    return any(
        name not in params and params & {str(s) for s in dace.symbolic.pystr_to_symbolic(str(value)).free_symbols}
        for name, value in body.symbol_mapping.items()
    )


def copies_own_constant(body: dace.SDFG) -> bool:
    """Whether a state of ``body`` copies out of a constant of ``body`` itself: MapFission moves the constant out of the
    map but not the copy, which runs once outside every new map, with the map's parameter in its memlet unbound."""
    return any(
        isinstance(edge.src, nodes.AccessNode)
        and isinstance(edge.dst, nodes.AccessNode)
        and edge.src.data in body.constants_prop
        for state in body.states()
        for edge in state.edges()
    )


def is_run_of_nests(state: SDFGState, entry: nodes.MapEntry) -> bool:
    """Whether the flat body of ``entry`` is two or more nests and no statement of its own."""
    nests = [node for node in state.scope_children()[entry] if isinstance(node, (nodes.CodeNode, nodes.MapEntry))]
    return len(nests) > 1 and all(
        isinstance(node, nodes.MapEntry)
        or (
            isinstance(node, nodes.NestedSDFG)
            and any(isinstance(inner, nodes.MapEntry) for inner, _ in node.sdfg.all_nodes_recursive())
        )
        for node in nests
    )


def plan_map_fission(row: Row) -> Rewrite | Refused:
    """Split a map by its independent output groups: a nested-SDFG body by ``MapFission``'s nested pattern, a flat
    body writing two or more outputs by its component pattern (not per tasklet, which would turn locals into
    arrays). A flat body of several nests splits per nest: a temporary one nest hands the next gets an element per
    iteration."""
    entry, state = row.doall()
    body = map_body(state, entry)
    if body is not None and computations(body.sdfg) < 2:
        return Refused("the map body is one computation; there is nothing to split.", Refusal.WRONG_ROW_KIND)
    if body is not None:
        where = {"map_entry": entry, "nested_sdfg": body}
        nested = pattern(MapFission, state.sdfg, where, expr_index=1)
        if nested is None or derives_from_params(body, entry) or nests_scalar_output(body.sdfg):
            return MAP_FISSION_REFUSED
        if copies_own_constant(body.sdfg):
            return Refused(
                "blocked by MapFission: the map body copies out of a constant of its own, a copy MapFission would "
                "leave outside every new map.",
                Refusal.DEPENDENCE,
            )
        nested_body = body.sdfg

        def split() -> None:
            for nested_state in nested_body.states():
                split_shared_loads(nested_state)
            group_statements(nested_body)
            nested.commit()

        return Rewrite(nested.name, split)
    if is_run_of_nests(state, entry):
        return pattern(MapFission, state.sdfg, {"map_entry": entry}, expr_index=0) or MAP_FISSION_REFUSED
    outputs = OrderedSet(e.data.data for e in state.in_edges(state.exit_node(entry)) if not e.data.is_empty())
    if len(outputs) < 2:
        return MAP_FISSION_REFUSED
    # the commit groups the statements first, so MapFission is checked on a trial copy grouped the same way
    trial_state, trial_entry = map_if_trial(entry, state)
    group_flat_statements(trial_state, trial_entry)
    if pattern(MapFission, trial_state.sdfg, {"map_entry": trial_entry}, expr_index=0) is None:
        return MAP_FISSION_REFUSED

    def split_flat() -> None:
        group_flat_statements(state, entry)
        flat = pattern(MapFission, state.sdfg, {"map_entry": entry}, expr_index=0)
        if flat is None:
            raise RuntimeError(f"MapFission refused {entry.map.label} after grouping, which its trial copy accepted")
        flat.commit()

    return Rewrite(MapFission.__name__, split_flat)


def group_flat_statements(state: SDFGState, entry: nodes.MapEntry) -> None:
    """Nest each independent statement group of ``entry``'s flat body that holds several statements, so MapFission
    splits by computation, never per tasklet."""
    split_shared_loads(state)
    scopes = state.scope_dict()
    for group in statement_groups(state):
        if sum(isinstance(n, nodes.CodeNode) for n in group) > 1 and all(scopes[n] is entry for n in group):
            nest_state_subgraph(state.sdfg, state, SubgraphView(state, group))


def split_point(entry: nodes.MapEntry, state: SDFGState, at: Mapping[str, str] | None) -> tuple[int, Any] | Refused:
    """The dimension of ``entry`` that ``at`` names and the expression it splits at, or why ``at`` is no split."""
    label = entry.map.label
    if not at or len(at) != 1:
        return Refused(f'pass at, one parameter of {label} and where to split it, e.g. {{"i": "2"}}.', Refusal.ARGUMENT)
    ((param, text),) = at.items()
    if param not in entry.map.params:
        return Refused(f"{param} is not a parameter of {label}; it has {entry.map.params}.", Refusal.ARGUMENT)
    try:
        point = dace.symbolic.pystr_to_symbolic(str(text))
    except (TypeError, SyntaxError, ValueError, sympy.SympifyError) as err:
        return Refused(f"at[{param!r}] = {text!r} is no expression: {err}.", Refusal.ARGUMENT)
    if (
        not isinstance(point, sympy.Expr)
        or any(not number.is_Integer for number in point.atoms(sympy.Number))
        or any(power.exp.is_negative for power in point.atoms(sympy.Pow))
    ):
        return Refused(
            f"at[{param!r}] = {text!r} is no integer expression. Divide with //, as in (N + 1) // 2.", Refusal.ARGUMENT
        )
    defined = set(state.symbols_defined_at(entry)) | set(state.sdfg.symbols)
    unknown = sorted(str(s) for s in point.free_symbols if str(s) not in defined)
    if unknown:
        return Refused(f"at[{param!r}] = {text!r} names {unknown}, which are not defined at {label}.", Refusal.ARGUMENT)
    dim = entry.map.params.index(param)
    if dace.symbolic.equal(entry.map.range[dim][2], 1) is not True:
        return Refused(
            f"{label} steps {param} by {entry.map.range[dim][2]}; split-doall takes step 1.", Refusal.ARGUMENT
        )
    return dim, point


def plan_split_doall(row: Row, at: Mapping[str, str] | None = None) -> Rewrite | Refused:
    """``doall i in [lo, hi]`` -> ``doall i in [lo, at)`` and, beside it in the same state, ``doall i in [at, hi]``.
    The iterations are independent, so any cut of the range is the same computation. ``at`` is clamped to the range,
    so one part may be empty. A communication row moved next to one part (``lib-after``, ``lib-before``) splits the
    state between them."""
    entry, state = row.doall()
    if state.entry_node(entry) is not None:
        return Refused(
            f"{entry.map.label} is nested in a doall; split-doall takes a top-level doall.", Refusal.WRONG_ROW_KIND
        )
    found = split_point(entry, state, at)
    if isinstance(found, Refused):
        return found
    dim, point = found

    def commit() -> None:
        lo, hi, step = entry.map.range[dim]
        first_hi, second_lo = cut_bounds(lo, hi, point, state.sdfg.facts())
        copied = cast(nodes.MapEntry, replicate_scope(state.sdfg, state, state.scope_subgraph(entry)).entry)
        entry.map.range[dim] = (lo, first_hi, step)
        copied.map.range[dim] = (second_lo, hi, step)
        set_nested_sdfg_parent_references(state.sdfg)
        propagate_memlets_state(state.sdfg, state)

    return Rewrite(MoveName.SPLIT_DOALL, commit)


def cut_bounds(lo: Any, hi: Any, point: Any, facts: symbolic_facts.Facts) -> tuple[Any, Any]:
    """The last iteration of ``[lo, point)`` and the first of ``[point, hi]``, clamped to ``[lo, hi]`` (``Min``,
    ``Max``) only where ``facts`` do not prove the clamp changes nothing. Either way an empty range splits into two
    empty parts, and any other into a partition of it."""

    def proven(expr: Any) -> bool:
        relation = dace.symbolic.predicate_relation(dace.symbolic.Predicate.NONNEGATIVE, expr)
        return symbolic_facts.prove(relation, facts) is dace.symbolic.Truth.TRUE

    if proven(point - (hi + 1)):  # at or past the end: all of it stays
        return hi, hi + 1
    if proven(lo - point):  # at or before the start: all of it follows
        return lo - 1, lo
    first_hi = point - 1 if proven(hi - (point - 1)) else sympy.Min(point - 1, hi)
    second_lo = point if proven(point - lo) else sympy.Max(point, lo)
    return first_hi, second_lo


def plan_loop_fission(row: Row) -> Rewrite | Refused:
    loop = row.loop()
    if not LoopFission.can_fission(loop):
        return LOOP_FISSION_REFUSED
    return region_rewrite("LoopFission", loop.sdfg, lambda: LoopFission.fission(loop))


def plan_subgraph_fission(entry_row: Row, cut_row: Row) -> Rewrite | Refused:
    """``map i: A; B`` -> ``map i: A; map i: B``, cut after the block ``cut`` of the map's body."""
    (entry, state), cut = entry_row.doall(), cut_row.obj
    body = map_body(state, entry)
    if body is None or cut.parent_graph is not body.sdfg:
        return Refused(
            f"{cut.label} is not a top-level block of the body of {entry.map.label}.", Refusal.WRONG_ROW_KIND
        )
    if not body.sdfg.out_edges(cut):
        return Refused(
            f"{cut.label} is the last block of the body of {entry.map.label}; name a block before the last.",
            Refusal.WRONG_ROW_KIND,
        )
    where = {"map_entry": entry, "nested_sdfg": body}
    return pattern(SubgraphFission, state.sdfg, where, options={"cut": cut.label}) or SUBGRAPH_FISSION_REFUSED
