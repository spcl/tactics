# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Interchange of loops and doalls, and merging nested doalls (untile, flatten) or splitting one: the planners, each
with what it refuses."""

from __future__ import annotations

import copy
from itertools import chain
from typing import Any

import dace
from dace.sdfg import nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.propagation import propagate_memlets_sdfg
from dace.sdfg.state import LoopRegion, SDFGState
from dace.subsets import Range
from dace.transformation.dataflow.map_collapse import MapCollapse
from dace.transformation.dataflow.map_expansion import MapExpansion
from dace.transformation.dataflow.map_interchange import MapInterchange
from dace.transformation.dataflow.trivial_map_elimination import TrivialMapElimination
from dace.transformation.helpers import nest_state_subgraph
from dace.transformation.interstate import InlineSDFG, MapLoopInterchange
from dace.transformation.interstate.loop_to_map import build_lift_context, live_after_loop
from dace.transformation.interstate.move_loop_into_map import MoveLoopIntoMap, analyze_lanes, single_map_body
from dace.transformation.passes.canonicalize.untile_loops import (
    MapTilePair,
    eliminate_pinned_maps,
    enclosing_loop_variables,
    map_tile_pairs,
    untile_map_pair,
)
from dace.transformation.passes.cpu_specialization.interchange_loops_into_lane_maps import lane_axis_of
from ordered_set import OrderedSet

from tactics.ir.extract import detached_twin
from tactics.ir.introspect import Row
from tactics.ir.names import inside_map, top_level_map_entries
from tactics.records import Refusal, Refused
from tactics.stages.loop_interchange import interchange_refusal, swap
from tactics.stages.rewrite import MIN_TILING_SIZE, Rewrite, map_body, pattern, region_rewrite, relink

MAP_INTERCHANGE_REFUSED = Refused(
    "blocked by MapInterchange: the inner range reads the outer parameter, or the outer map holds more than the "
    "inner map.",
    Refusal.DEPENDENCE,
)
LOOP_INTO_MAP_REFUSED = Refused(
    "blocked by MoveLoopIntoMap: the loop bounds are not analyzable, the body is more than one state around the map, "
    "or a dependence would cross map iterations once the map is outer.",
    Refusal.DEPENDENCE,
)


def loop_maps(loop: LoopRegion) -> list[nodes.MapEntry]:
    """The outermost maps of the states directly inside ``loop``."""
    return [n for block in loop.nodes() if isinstance(block, SDFGState) for n in top_level_map_entries(block)]


def scope_copies(state: SDFGState, entry: nodes.MapEntry) -> list[str]:
    """The arrays of access nodes inside ``entry``'s scope that no inner map reads or writes: a copy beside the map."""
    children = state.scope_children()[entry]
    inner = [n for n in children if isinstance(n, nodes.MapEntry)]
    ends = set(inner) | {state.exit_node(m) for m in inner}
    return [
        n.data
        for n in children
        if isinstance(n, nodes.AccessNode) and not any(e.src in ends or e.dst in ends for e in state.all_edges(n))
    ]


def pin_single_step(entry: nodes.MapEntry) -> None:
    """Pin every dimension of ``entry`` to the single value its range takes (its bound): a range of one iteration
    reads ``begin`` whatever its step, so ``(begin, end, step)`` becomes ``begin:begin`` and the elimination below,
    which only sees dimensions whose bounds meet, removes the map. Only called when every dimension holds exactly
    one iteration."""
    entry.map.range = Range(
        [
            (begin, begin, 1, tile)
            for (begin, end, step), tile in zip(entry.map.range.ranges, entry.map.range.tile_sizes, strict=True)
        ]
    )


def flatten_map_body(state: SDFGState, entry: nodes.MapEntry) -> list[nodes.MapEntry]:
    """Inline the nested SDFG that is the body of ``entry`` and drop the one-iteration dimensions of its maps (a map
    left with none goes). The maps now directly inside ``entry``."""
    body = map_body(state, entry)
    assert body is not None, "the caller checked the body"
    InlineSDFG.apply_to(state.sdfg, nested_sdfg=body, verify=False)
    relink(state.sdfg)
    for inner in [n for n in state.scope_children()[entry] if isinstance(n, nodes.MapEntry)]:
        if all(size == 1 for size in inner.map.range.size()):
            # a stepped range holds one iteration without meeting bounds: pin it to its single value first
            pin_single_step(inner)
        if inner.map.range.num_elements_exact() == 1 or TrivialMapElimination.can_be_applied_to(
            state.sdfg, map_entry=inner
        ):
            TrivialMapElimination.apply_to(state.sdfg, map_entry=inner, verify=False)
    return [n for n in state.scope_children()[entry] if isinstance(n, nodes.MapEntry)]


def body_swap_blocker(state: SDFGState, entry: nodes.MapEntry) -> Refused | None:
    """Why the map directly inside the body of ``entry`` cannot be swapped with it, or ``None``. This inlines the body
    in ``state``, so it runs on a detached twin."""
    body = map_body(state, entry)
    if body is None or not InlineSDFG.can_be_applied_to(state.sdfg, nested_sdfg=body):
        return Refused(f"blocked by InlineSDFG: the body of {entry.map.label} cannot be inlined.", Refusal.DEPENDENCE)
    inner = flatten_map_body(state, entry)
    beside = (nodes.MapEntry, nodes.MapExit, nodes.AccessNode)
    holds = [n for n in state.scope_children()[entry] if not isinstance(n, beside)]
    if len(inner) != 1 or holds or scope_copies(state, entry):
        return Refused(
            f"the body of {entry.map.label} holds more than one map or a computation or copy beside it; "
            "doall-fission or subgraph-fission it first.",
            Refusal.WRONG_ROW_KIND,
        )
    where = {"outer_map_entry": entry, "inner_map_entry": inner[0]}
    return None if pattern(MapInterchange, state.sdfg, where) else MAP_INTERCHANGE_REFUSED


def plan_body_map_map(state: SDFGState, outer: nodes.MapEntry, inner_row: Row) -> Rewrite | Refused:
    """``map j: {nested SDFG: map k}`` -> ``map k: map j``: the body is inlined first (and its one-iteration maps
    dropped), so the maps are directly nested. Legality is read on a copy."""
    inner, inner_state = inner_row.doall()
    body = map_body(state, outer)
    if body is None or inner_state.sdfg is not body.sdfg or len(body.sdfg.nodes()) != 1:
        return Refused(
            f"{inner.map.label} is not directly inside {outer.map.label}, nor the one map in its body; name a map, "
            "then the map directly inside it.",
            Refusal.WRONG_ROW_KIND,
        )
    twin_sdfg, twin_state, twin_entry = detached_twin(state.sdfg, state, outer)
    reason = body_swap_blocker(twin_state, twin_entry)
    if reason is not None:
        return reason

    def commit() -> None:
        (flat,) = flatten_map_body(state, outer)
        MapInterchange.apply_to(state.sdfg, outer_map_entry=outer, inner_map_entry=flat, verify=False)
        relink(state.sdfg)

    return Rewrite("MapInterchange", commit)


def plan_map_map(outer_row: Row, inner_row: Row) -> Rewrite | Refused:
    (outer, state), (inner, inner_state) = outer_row.doall(), inner_row.doall()
    if inner_state is not state:
        return plan_body_map_map(state, outer, inner_row)
    if state.entry_node(inner) is not outer:
        return Refused(
            f"{inner.map.label} is not directly inside {outer.map.label}; name a map, then the map directly inside it.",
            Refusal.WRONG_ROW_KIND,
        )
    if any(begin == end for begin, end, step in inner.map.range):
        return plan_trimmed_map_map(state, outer, inner)
    where = {"outer_map_entry": outer, "inner_map_entry": inner}
    return pattern(MapInterchange, state.sdfg, where) or MAP_INTERCHANGE_REFUSED


def plan_trimmed_map_map(state: SDFGState, outer: nodes.MapEntry, inner: nodes.MapEntry) -> Rewrite | Refused:
    """``map j: map k, jj in j:j`` -> ``map k: map j``: the inner map's one-iteration dimensions (the one-column map a
    fission leaves, whose range reads ``j``) are dropped first, since ``MapInterchange`` refuses a range that reads
    the outer parameter. Legality is read on a copy."""
    twin, twin_state, twin_outer = detached_twin(state.sdfg, state, outer)
    twin_inner = twin_state.node(state.node_id(inner))
    assert isinstance(twin_inner, nodes.MapEntry), "a deep copy keeps node ids"
    TrivialMapElimination.apply_to(twin, map_entry=twin_inner, verify=False)
    if twin_inner not in twin_state.nodes():
        return Refused(
            f"{inner.map.label} has one iteration only; there is nothing to swap with {outer.map.label}.",
            Refusal.WRONG_ROW_KIND,
        )
    where = {"outer_map_entry": twin_outer, "inner_map_entry": twin_inner}
    if pattern(MapInterchange, twin, where) is None:
        return MAP_INTERCHANGE_REFUSED

    def commit() -> None:
        TrivialMapElimination.apply_to(state.sdfg, map_entry=inner, verify=False)
        MapInterchange.apply_to(state.sdfg, outer_map_entry=outer, inner_map_entry=inner, verify=False)

    return Rewrite("MapInterchange", commit)


#: MoveLoopIntoMap's control-flow body: the maps of the loop's body, behind ifs or in several states, share one axis.
LANE_BODY = {"cfg_body": True, "lane_axis": True}


def loop_map_refusal(loop: LoopRegion, inside: list[nodes.MapEntry]) -> Refused:
    if inside_map(loop.sdfg):
        return Refused(
            f"{loop.label} is inside a doall; move the loop of the outermost doall's body instead.",
            Refusal.WRONG_ROW_KIND,
        )
    if len(inside) > 1:
        if lane_axis_of(loop) is None:
            return Refused(
                f"the doalls inside {loop.label} share no axis; doall-fusion or doall-fission them first.",
                Refusal.WRONG_ROW_KIND,
            )
        lanes = analyze_lanes(loop, loop.sdfg, True)
        if lanes.refusal is not None:
            return Refused(f"blocked by MoveLoopIntoMap: {lanes.refusal}", Refusal.DEPENDENCE)
    return LOOP_INTO_MAP_REFUSED


def plan_loop_loop(outer_row: Row, inner_row: Row) -> Rewrite | Refused:
    """``for i: for j: B`` -> ``for j: for i: B`` (:mod:`tactics.stages.loop_interchange`)."""
    outer, inner = outer_row.loop(), inner_row.loop()
    refused = interchange_refusal(outer, inner)
    if refused is not None:
        return refused

    def rewrite() -> None:
        if not swap(outer, inner):
            raise RuntimeError(f"{outer.label} and {inner.label} did not swap, which planning showed they do")
        propagate_memlets_sdfg(outer.sdfg.root_sdfg)

    return region_rewrite("interchange-for-for", outer.sdfg, rewrite)


def plan_loop_map(loop_row: Row, map_row: Row) -> Rewrite | Refused:
    """``for t: doall i: B`` -> ``doall i: for t: B``. A body of several maps over one shared axis, in several states
    or behind ifs, takes the same move (the lane analysis of ``MoveLoopIntoMap``): ``doall i: for t: {A; B; ...}``.
    ``map_row`` names one of the maps."""
    loop, entry = loop_row.loop(), map_row.obj
    inside = loop_maps(loop)
    if entry not in inside:
        return Refused(f"{entry.map.label} is not a doall directly inside {loop.label}.", Refusal.WRONG_ROW_KIND)
    # MoveLoopIntoMap passes a nest only the SDFG's symbols and data, and raises on an outer loop's iterator
    read = {str(s) for s in loop.free_symbols} - set(loop.sdfg.symbols)
    if read & enclosing_loop_variables(loop):
        return Refused(
            f"blocked by MoveLoopIntoMap: {loop.label} reads the iterator of a loop around it; untile-for it first.",
            Refusal.DEPENDENCE,
        )
    refused = iterator_refusal(loop)
    if refused is not None:
        return refused
    sdfg = loop.sdfg
    move = pattern(MoveLoopIntoMap, sdfg, {"loop": loop}, options=LANE_BODY)
    if move is None:
        return loop_map_refusal(loop, inside)
    if single_map_body(loop) is not None:
        return move
    return region_rewrite(move.name, sdfg, lambda: (move.commit(), propagate_memlets_sdfg(sdfg)))


def plan_map_loop(entry_row: Row, loop_row: Row) -> Rewrite | Refused:
    """``map i: for t: B`` -> ``for t: map i: B``, when the loop is the whole body of the map."""
    (entry, state), loop = entry_row.doall(), loop_row.loop()
    body = map_body(state, entry)
    if body is None or body.sdfg.nodes() != [loop]:
        return Refused(
            f"the body of {entry.map.label} is not exactly the loop {loop.label}; subgraph-fission the map around the "
            "loop first, so the loop is the whole body of a map of its own.",
            Refusal.WRONG_ROW_KIND,
        )
    if state.entry_node(entry) is not None:
        return plan_nested_map_loop(state, entry)
    xform = map_loop_interchange(state, entry, body)
    reason = xform.refusal(state)
    if reason is not None:
        return Refused(f"blocked by MapLoopInterchange: {reason}.", Refusal.DEPENDENCE)
    return Rewrite("MapLoopInterchange", lambda: xform.apply(state, state.sdfg))


def map_loop_interchange(state: SDFGState, entry: nodes.MapEntry, body: nodes.NestedSDFG) -> MapLoopInterchange:
    xform = MapLoopInterchange()
    match = {MapLoopInterchange.map_entry: state.node_id(entry), MapLoopInterchange.nested_sdfg: state.node_id(body)}
    xform.setup_match(state.sdfg, state.parent_graph.cfg_id, state.block_id, match, 0)
    return xform


def nest_map(state: SDFGState, entry: nodes.MapEntry) -> tuple[SDFGState, nodes.MapEntry, nodes.NestedSDFG]:
    """Wrap the map at ``entry`` (inside another map) and its body in a nested SDFG of its own, whose one state holds
    the map and its access nodes alone. That state, the map and its body there."""
    nest = nest_state_subgraph(state.sdfg, state, state.scope_subgraph(entry))
    relink(state.sdfg)
    (inner,) = nest.sdfg.states()
    (inner_entry,) = top_level_map_entries(inner)
    inner_body = map_body(inner, inner_entry)
    assert inner_body is not None, "nesting keeps the map's body"
    return inner, inner_entry, inner_body


def plan_nested_map_loop(state: SDFGState, entry: nodes.MapEntry) -> Rewrite | Refused:
    """``map i0: map i: for t: B`` -> ``map i0: for t: map i: B`` (the point map of a tile): ``MapLoopInterchange``
    splits the state around the map it moves, which a map inside another map cannot be, so the inner map is nested
    first. Legality is read on a copy."""
    twin, twin_state, twin_entry = detached_twin(state.sdfg, state, entry)
    twin_inner, twin_inner_entry, twin_body = nest_map(twin_state, twin_entry)
    reason = map_loop_interchange(twin_inner, twin_inner_entry, twin_body).refusal(twin_inner)
    if reason is not None:
        return Refused(f"blocked by MapLoopInterchange: {reason}.", Refusal.DEPENDENCE)

    def commit() -> None:
        inner, inner_entry, body = nest_map(state, entry)
        map_loop_interchange(inner, inner_entry, body).apply(inner, inner.sdfg)

    return Rewrite("MapLoopInterchange", commit)


def tile_pair(outer: nodes.MapEntry, inner: nodes.MapEntry, state: SDFGState) -> MapTilePair | None:
    return next((pair for pair in map_tile_pairs(state) if pair.outer is outer and pair.inner is inner), None)


def plan_untile_doall(outer_row: Row, inner_row: Row) -> Rewrite | Refused:
    (outer, state), (inner, inner_state) = outer_row.doall(), inner_row.doall()
    pair = tile_pair(outer, inner, state) if inner_state is state else None
    if pair is None:
        return Refused(
            f"{outer.map.label} is not a tile doall whose points are {inner.map.label}: name the doall stepping over "
            "tiles, then the doall over one tile's points.",
            Refusal.WRONG_ROW_KIND,
        )

    def commit() -> None:
        # one tile dimension per pair: repeat until no tile kernel of these points is left
        current: MapTilePair | None = pair
        while current is not None:
            untile_map_pair(state.sdfg, state, current)
            eliminate_pinned_maps(state.sdfg, state, {current.outer})
            current = next((p for p in map_tile_pairs(state) if p.inner is inner), None)
        propagate_memlets_sdfg(state.sdfg.root_sdfg)

    return Rewrite("untile_map_pair", commit)


def handed_out(state: SDFGState, node: nodes.Node) -> list[MultiConnectorEdge[dace.Memlet]]:
    """The edges out of ``node`` that carry data: an empty memlet only orders."""
    return [edge for edge in state.out_edges(node) if not edge.data.is_empty()]


def forwarded_outputs(state: SDFGState, outer: nodes.MapEntry, inner: nodes.MapEntry) -> list[nodes.AccessNode]:
    """The access nodes between the exits of two nested doalls that only hand on what the inner one wrote, each with one
    edge to the outer exit, then the nodes of the same arrays with none: a zero fill beside the sum it starts."""
    inner_exit, outer_exit = state.exit_node(inner), state.exit_node(outer)
    written = [
        node
        for node in OrderedSet(edge.dst for edge in state.out_edges(inner_exit))
        if isinstance(node, nodes.AccessNode)
        and all(edge.src is inner_exit for edge in state.in_edges(node))
        and all(edge.dst is outer_exit for edge in state.out_edges(node))
        and all(
            edge.data.data == node.data and edge.data.other_subset is None
            for edge in [*state.in_edges(node), *handed_out(state, node)]
        )
    ]
    handing = [node for node in written if len(handed_out(state, node)) == 1]
    arrays = {node.data for node in handing}
    if len(arrays) < len(handing):  # bypass_outputs could not tell which outer edge a fill of the array belongs to
        return []
    return handing + [node for node in written if not handed_out(state, node) and node.data in arrays]


def bypass_outputs(state: SDFGState, between: list[nodes.AccessNode], outer_exit: nodes.MapExit) -> None:
    """Hand each write of the inner doall into the nodes ``between`` (:func:`forwarded_outputs`) straight to
    ``outer_exit``. The iterations write what they wrote, so no new pair of them conflicts."""
    handed_on = {node.data: edge for node in between for edge in handed_out(state, node)}
    outside = {
        name: list(state.out_edges_by_connector(outer_exit, edge.dst_conn.replace("IN_", "OUT_", 1)))
        for name, edge in handed_on.items()
    }
    for node in between:
        for write in state.in_edges(node):
            name = outer_exit.next_connector()
            outer_exit.add_in_connector(f"IN_{name}")
            outer_exit.add_out_connector(f"OUT_{name}")
            state.add_edge(write.src, write.src_conn, outer_exit, f"IN_{name}", write.data)
            for edge in outside[node.data]:
                memlet = copy.deepcopy(edge.data)
                memlet.wcr = write.data.wcr
                state.add_edge(outer_exit, f"OUT_{name}", edge.dst, edge.dst_conn, memlet)
    for edge in [*handed_on.values(), *chain.from_iterable(outside.values())]:
        state.remove_edge_and_connectors(edge)
    state.remove_nodes_from(between)


def is_perfect_but_for(state: SDFGState, outer: nodes.MapEntry, inner: nodes.MapEntry, between: list[Any]) -> bool:
    """Whether MapCollapse takes the pair once the nodes ``between`` their exits are bypassed."""
    inner_exit, outer_exit = state.exit_node(inner), state.exit_node(outer)
    ranges_read = {str(symbol) for symbol in inner.map.range.free_symbols}
    return (
        inner.map.schedule == outer.map.schedule
        and not ranges_read & set(outer.map.params)
        and all(conn.startswith("IN_") for conn in inner.in_connectors)
        and all(edge.dst is inner for edge in state.out_edges(outer))
        and all(edge.src is outer for edge in state.in_edges(inner))
        and all(edge.dst is outer_exit or edge.dst in between for edge in state.out_edges(inner_exit))
        and all(edge.src is inner_exit or edge.src in between for edge in state.in_edges(outer_exit))
    )


def plan_flatten_body(state: SDFGState, outer: nodes.MapEntry) -> Rewrite | Refused:
    """``doall i: {nested SDFG: doall j: B}`` becomes ``doall (i, j): B``: the body is inlined first. Legality is read
    on a copy."""

    def flattened(state: SDFGState, entry: nodes.MapEntry) -> Rewrite | Refused:
        """Inline the body of ``entry`` in ``state`` and plan the two doalls, now directly nested."""
        body = map_body(state, entry)
        if body is None or not InlineSDFG.can_be_applied_to(state.sdfg, nested_sdfg=body):
            return Refused(
                f"blocked by InlineSDFG: the body of {entry.map.label} cannot be inlined.", Refusal.DEPENDENCE
            )
        inside = flatten_map_body(state, entry)
        if len(inside) != 1:
            return Refused(f"the body of {entry.map.label} is not one doall.", Refusal.WRONG_ROW_KIND)
        return plan_flatten_doalls(Row(entry, state), Row(inside[0], state))

    _, twin_state, twin_entry = detached_twin(state.sdfg, state, outer)
    tried = flattened(twin_state, twin_entry)
    if not isinstance(tried, Rewrite):
        return tried

    def commit() -> None:
        planned = flattened(state, outer)
        if not isinstance(planned, Rewrite):
            raise RuntimeError(f"{outer.map.label} did not flatten, which its copy did: {planned}")
        planned.commit()

    return Rewrite("InlineSDFG, MapCollapse", commit)


def plan_flatten_doalls(outer_row: Row, inner_row: Row) -> Rewrite | Refused:
    (outer, state), (inner, inner_state) = outer_row.doall(), inner_row.doall()
    body = map_body(state, outer)
    if body is not None and inner_state.sdfg is body.sdfg and body.sdfg.nodes() == [inner_state]:
        return plan_flatten_body(state, outer)
    if inner_state is not state or state.entry_node(inner) is not outer:
        return Refused(
            f"{inner.map.label} is not directly inside {outer.map.label}; name a doall, then the one inside it.",
            Refusal.WRONG_ROW_KIND,
        )
    where = {"outer_map_entry": outer, "inner_map_entry": inner}
    between = forwarded_outputs(state, outer, inner)
    if between and is_perfect_but_for(state, outer, inner, between):

        def commit() -> None:
            bypass_outputs(state, between, state.exit_node(outer))
            MapCollapse.apply_to(state.sdfg, annotate=False, save=False, **where)
            propagate_memlets_sdfg(state.sdfg.root_sdfg)

        return Rewrite("MapCollapse", commit)
    return pattern(MapCollapse, state.sdfg, where) or Refused(
        "blocked by MapCollapse: the outer doall holds more than the inner one, or the inner range reads the outer "
        "parameter.",
        Refusal.DEPENDENCE,
    )


def plan_unflatten_doall(row: Row) -> Rewrite | Refused:
    entry, state = row.doall()
    if len(entry.map.params) < MIN_TILING_SIZE:
        return Refused(f"{entry.map.label} has one dimension; there is nothing to expand.", Refusal.WRONG_ROW_KIND)
    # every nested kernel keeps the kernel's own schedule: MapExpansion's default runs the inner ones sequentially
    options = {"inner_schedule": entry.map.schedule}
    move = pattern(MapExpansion, state.sdfg, {"map_entry": entry}, options=options)
    if move is None:
        raise RuntimeError(f"MapExpansion refused {entry.map.label}, which has two dimensions or more")
    return move


def iterator_refusal(loop: LoopRegion) -> Refused | None:
    """Why no move may drop the variable of ``loop``: something reads it after the loop, before it is assigned again.
    ``None`` when nothing does."""
    name = loop.loop_variable
    leaving = [edge.data for edge in loop.parent_graph.out_edges(loop)]
    read = any(name in edge.read_symbols() for edge in leaving)
    if not read and (not leaving or any(name not in edge.assignments for edge in leaving)):
        read = bool(live_after_loop(build_lift_context(loop.sdfg), loop, {name}))
    if not read:
        return None
    return Refused(f"the program reads {name} after {loop.label}, which the move would drop.", Refusal.DEPENDENCE)
