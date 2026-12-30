# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Prepare a copy of an SDFG for :mod:`tactics.ir.emit_python`: :func:`lower` expands the library nodes with no
:func:`~tactics.ir.emit_python.spelling`, binds nested SDFGs' connectors to the outer arrays, turns connectors into
direct array accesses with DaCe's ``InlineTaskletConnectors``, and names the rest uniquely (:func:`unique_connectors`),
since a Python function has one flat scope. Lowering changes the SDFG, and emission only reads it."""

from __future__ import annotations

import ast
import copy
from collections.abc import Iterable, Mapping
from typing import Any

import dace
import sympy
from dace import data as dt
from dace import dtypes, subsets
from dace.codegen.exceptions import CodegenError
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg.replace import replace_dict
from dace.sdfg.state import LoopRegion, ReturnBlock, SDFGState
from dace.sdfg.utils import get_view_edge, inline_sdfgs, map_view_to_array
from dace.transformation.interstate.expand_nested_sdfg_inputs import ExpandNestedSDFGInputs
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.canonicalize.normalization.normalize_wcr import resolve_nested_output_wcr
from dace.transformation.passes.inline_tasklet_connectors import InlineTaskletConnectors
from dace.transformation.passes.remove_views import RemoveViews
from dace.utils import find_new_name
from ordered_set import OrderedSet

from tactics.ir.dace_types import strings
from tactics.ir.emit_python import memlet_parts, scratch_arrays, spelling
from tactics.ir.extract import Boundary
from tactics.ir.names import rename_connectors
from tactics.ir.python_text import UnsupportedNest, names_of


class RuntimeSizedScratch(UnsupportedNest):
    """A kernel temporary is sized by a value the kernel reads or computes while it runs (``lavamd``'s
    ``neighbor_counts[l]``), so no caller can allocate it: the kernel has no NumPy oracle and allocates it itself."""

    __slots__ = ("arrays",)
    arrays: tuple[str, ...]

    def __init__(self, message: str, arrays: tuple[str, ...]) -> None:
        super().__init__(message)
        self.arrays = arrays


#: How often library nodes are expanded again: an expansion may produce further library nodes.
EXPANSION_ROUNDS = 16


def placed[N: nodes.Node](sdfg: dace.SDFG, kind: type[N]) -> list[tuple[N, SDFGState]]:
    """Every ``kind`` node of ``sdfg`` and its nested SDFGs, with its state."""
    return [(n, s) for n, s in sdfg.all_nodes_recursive() if isinstance(n, kind) and isinstance(s, SDFGState)]


def expand_unspelled(sdfg: dace.SDFG) -> None:
    """Expand every library node with no :func:`spelling`, choosing its ``pure`` implementation where it has one. Every
    other node stays the library call it is."""
    for round_number in range(EXPANSION_ROUNDS):
        libraries = [(node, state) for node, state in placed(sdfg, nodes.LibraryNode) if spelling(node) is None]
        if not libraries:
            return
        for node, state in libraries:
            # dace.library.node erases the class type, hiding its implementations from pyright
            if "pure" in node.implementations:  # pyright: ignore[reportAttributeAccessIssue]
                node.implementation = "pure"
            node.expand(state, *([node.implementation] if node.implementation else []))
    raise UnsupportedNest(f"library nodes of {sdfg.name} still expand to library nodes after {EXPANSION_ROUNDS} rounds")


def view_nest_edge(
    view: nodes.AccessNode, state: SDFGState
) -> tuple[dace.sdfg.graph.MultiConnectorEdge[dace.Memlet], nodes.NestedSDFG, bool] | None:
    """The nest a slice View alone feeds or drains, with its edge and whether the View feeds the nest."""
    desc = state.sdfg.arrays[view.data]
    if not isinstance(desc, dt.ArrayView):
        return None
    view_edge = get_view_edge(state, view)
    if view_edge is None or view_edge.data.data == view.data:
        return None
    others = [e for e in state.all_edges(view) if e is not view_edge]
    if len(others) != 1:
        return None
    (edge,) = others
    reads = view_edge.dst is view
    nest = edge.dst if reads else edge.src
    if not isinstance(nest, nodes.NestedSDFG):
        return None
    array, window, other_subset = memlet_parts(view_edge.data)
    if not isinstance(window, subsets.Range) or edge.data.subset != subsets.Range.from_array(desc):
        return None
    mapping = map_view_to_array(desc, state.sdfg.arrays[array], window)
    if mapping is None or mapping[1]:  # a View that adds axes is no slice of the array
        return None
    return view_edge, nest, reads


def rewire_view_nest(
    view: nodes.AccessNode,
    state: SDFGState,
    view_edge: dace.sdfg.graph.MultiConnectorEdge[dace.Memlet],
    nest: nodes.NestedSDFG,
    edge: dace.sdfg.graph.MultiConnectorEdge[dace.Memlet],
    reads: bool,
) -> None:
    """Bind ``nest`` straight to the window ``view`` views, removing ``view`` when nothing else uses it."""
    array, window, other_subset = memlet_parts(view_edge.data)
    assert isinstance(window, subsets.Range), "a bound view shows a range window"
    bound = dace.Memlet(data=array, subset=copy.deepcopy(window))
    if reads:
        state.add_edge(view_edge.src, view_edge.src_conn, nest, edge.dst_conn, bound)
    else:
        state.add_edge(nest, edge.src_conn, view_edge.dst, view_edge.dst_conn, bound)
    state.remove_node(view)
    if not any(n.data == view.data for s in state.sdfg.states() for n in s.data_nodes()):
        state.sdfg.remove_data(view.data, validate=False)


def bind_nests_through_views(sdfg: dace.SDFG) -> None:
    """Bind each nested SDFG that a slice View alone feeds or drains straight to the viewed window. A multi-state
    nest inside a map (an expansion's init then update) does not inline, RemoveViews keeps a View that binds a
    nest, and a transient View left behind would be scratch the caller allocates. ``ExpandNestedSDFGInputs`` then
    widens the connector to the whole array."""
    for view, state in placed(sdfg, nodes.AccessNode):
        found = view_nest_edge(view, state)
        if found is None:
            continue
        view_edge, nest, reads = found
        others = [e for e in state.all_edges(view) if e is not get_view_edge(state, view)]
        (edge,) = others
        rewire_view_nest(view, state, view_edge, nest, edge, reads)


def check_binding(inner: dace.SDFG, outer: dace.SDFG, conn: str, data: str, bound: Mapping[str, str]) -> None:
    """Refuse binding the nest ``inner``'s connector ``conn`` to ``outer``'s ``data`` (``bound``: every binding of the
    nest): the shapes differ, or the nest has a private ``data`` of its own."""
    inner_desc, outer_desc = inner.arrays[conn], outer.arrays[data]
    same = [str(d) for d in inner_desc.shape] == [str(d) for d in outer_desc.shape]
    if not same and not (inner_desc.total_size == 1 and outer_desc.total_size == 1):
        raise UnsupportedNest(f"nested connector {conn!r} is {inner_desc.shape}, but {data!r} is {outer_desc.shape}")
    if data in inner.arrays and data not in bound:
        raise UnsupportedNest(f"nested SDFG {inner.name} has a private {data!r} that shadows the outer array")


def bind_nested_data(sdfg: dace.SDFG) -> None:
    """Rename each nested SDFG's connector arrays to the outer arrays they bind, with the outer descriptors. The
    connectors cover whole arrays after ``ExpandNestedSDFGInputs``."""
    for node, state in placed(sdfg, nodes.NestedSDFG):
        outer, inner = state.sdfg, node.sdfg
        bound = {e.dst_conn: memlet_parts(e.data)[0] for e in state.in_edges(node) if e.dst_conn and e.data.data}
        bound |= {e.src_conn: memlet_parts(e.data)[0] for e in state.out_edges(node) if e.src_conn and e.data.data}
        for conn, data in bound.items():
            check_binding(inner, outer, conn, data, bound)
        named: OrderedSet[str] = OrderedSet([])
        for conn, data in bound.items():
            if data in named:  # an array read and written through two connectors is one array inside
                inner.remove_data(conn, validate=False)
            named.add(data)
        inner.replace_dict({conn: data for conn, data in bound.items() if conn != data})
        for data in bound.values():
            inner.arrays[data] = copy.deepcopy(outer.arrays[data])


def program_names(sdfg: dace.SDFG) -> OrderedSet[str]:
    """Every data, symbol, map parameter and loop variable name of ``sdfg`` and its nested SDFGs."""
    taken: OrderedSet[str] = OrderedSet([])
    for sd in sdfg.all_sdfgs_recursive():
        taken.update([*sd.arrays, *sd.symbols])
    for entry, state in placed(sdfg, nodes.MapEntry):
        taken.update(strings(entry.map.params))
    for region in sdfg.all_control_flow_regions(recursive=True):
        if isinstance(region, LoopRegion) and region.loop_variable:
            taken.add(region.loop_variable)
    return taken


def own_bindings(sdfg: dace.SDFG) -> OrderedSet[str]:
    """The symbols ``sdfg`` itself binds, nested SDFGs excluded: interstate assignment targets and loop variables."""
    bound = OrderedSet(k for e in sdfg.all_interstate_edges() for k in e.data.assignments)
    for region in sdfg.all_control_flow_regions():
        if isinstance(region, LoopRegion) and region.loop_variable:
            bound.add(region.loop_variable)
    return bound


def fresh_name(base: str, taken: OrderedSet[str]) -> str:
    """``base_<k>`` for the first ``k`` not in ``taken``, which it then joins."""
    name = next(f"{base}_{k}" for k in range(len(taken) + 1) if f"{base}_{k}" not in taken)
    taken.add(name)
    return name


def own_names(sdfg: dace.SDFG) -> OrderedSet[str]:
    """The data, symbols, bindings and map parameters of ``sdfg`` itself, nested SDFGs excluded."""
    names = OrderedSet([*sdfg.arrays, *sdfg.symbols, *own_bindings(sdfg)])
    names.update([p for e, s in placed(sdfg, nodes.MapEntry) if s.sdfg is sdfg for p in strings(e.map.params)])
    return names


def enclosing_names(sdfg: dace.SDFG) -> OrderedSet[str]:
    """The :func:`own_names` of every SDFG enclosing ``sdfg``."""
    enclosing: OrderedSet[str] = OrderedSet([])
    parent = sdfg.parent_sdfg
    while parent is not None:
        enclosing.update(own_names(parent))
        parent = parent.parent_sdfg
    return enclosing


def unique_nested_bindings(sdfg: dace.SDFG) -> None:
    """Rename a symbol a nested SDFG binds itself when an enclosing SDFG uses the name: in one flat Python
    function the nested binding would overwrite the outer value."""
    taken = program_names(sdfg)
    for sd in list(sdfg.all_sdfgs_recursive()):  # parents first, so a renamed parent is what a child sees
        node = sd.parent_nsdfg_node
        if node is None:
            continue
        enclosing = enclosing_names(sd)
        clashes = [n for n in own_bindings(sd) if n in enclosing and n not in node.symbol_mapping]
        if clashes:
            sd.replace_dict({name: fresh_name(name, taken) for name in clashes})


def unique_nested_map_params(sdfg: dace.SDFG) -> None:
    """Rename a nested SDFG's map parameter when an enclosing SDFG uses the name, inside that map's scope only. A
    map parameter is scoped in the SDFG, but in one flat Python function the inner ``for`` would overwrite the outer
    iterator (a CloudSC nest inside a map over ``__i0`` maps over ``__i0`` again)."""
    taken = program_names(sdfg)
    for sd in list(sdfg.all_sdfgs_recursive()):
        if sd.parent_nsdfg_node is None:
            continue
        enclosing = enclosing_names(sd)
        for entry, state in placed(sd, nodes.MapEntry):
            if state.sdfg is not sd:  # a deeper nest's map: its own turn checks it
                continue
            renames = {p: fresh_name(p, taken) for p in strings(entry.map.params) if p in enclosing}
            if not renames:
                continue
            replace_dict(state.scope_subgraph(entry), renames)
            entry.map.params = [renames.get(p, p) for p in strings(entry.map.params)]


def unique_connectors(sdfg: dace.SDFG) -> None:
    """Rename every connector a tasklet body still reads or writes to a name unique across the program."""
    taken = program_names(sdfg)
    for node, state in placed(sdfg, nodes.Tasklet):
        if node.code.language != dtypes.Language.Python:
            continue
        tree = ast.parse(node.code.as_string)
        used = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        renames: dict[str, str] = {}
        for conn in dict.fromkeys([*node.in_connectors, *node.out_connectors]):
            if conn in used:
                renames[conn] = fresh_name(conn.strip("_") or "c", taken)
        if not renames:
            continue
        for name_node in ast.walk(tree):
            if isinstance(name_node, ast.Name) and name_node.id in renames:
                name_node.id = renames[name_node.id]
        node.code = CodeBlock(ast.unparse(tree), node.code.language)
        rename_connectors(state, node, renames)


def lower(sdfg: dace.SDFG, expand: bool = True) -> None:
    """Prepare ``sdfg`` for emission, in place. ``expand=False`` leaves every library node, and emission refuses one
    with no spelling."""
    if expand:
        expand_unspelled(sdfg)
    # as DaCe's code generation does, and before the inlining, which drops a resolution that only the nest's edge has
    try:
        resolve_nested_output_wcr(sdfg)
    except CodegenError as err:
        raise UnsupportedNest(str(err)) from err
    if placed(sdfg, nodes.LibraryNode) and not placed(sdfg, nodes.NestedSDFG):
        for nested in list(sdfg.all_sdfgs_recursive()):
            RemoveViews().apply_pass(nested, {})  # a call reads the window itself, not a transient view of it
    if placed(sdfg, nodes.NestedSDFG):
        inline_sdfgs(sdfg)
        bind_nests_through_views(sdfg)
        # an expansion over a window binds a View of it; folded into the viewed array, a strided window with a
        # symbolic step becomes index arithmetic rather than a NumPy slice whose step sign is unknown. A nest that
        # stays nested (its outputs share an access node) views its whole-array connectors the same way.
        for nested in list(sdfg.all_sdfgs_recursive()):
            RemoveViews().apply_pass(nested, {})
    # before nested data takes outer names, which a nested tasklet's connector may carry
    unique_connectors(sdfg)
    unique_nested_bindings(sdfg)
    unique_nested_map_params(sdfg)
    if placed(sdfg, nodes.NestedSDFG):
        sdfg.apply_transformations_repeated(ExpandNestedSDFGInputs, validate=False)
        bind_nested_data(sdfg)
    InlineTaskletConnectors().apply_pass(sdfg, {})


def simplify_as_sizes(extent: sympy.Expr) -> sympy.Expr:
    """``extent`` simplified with every symbol a positive integer, as sizes are. Drops a ``Max`` against zero."""
    sizes = {s: sympy.Symbol(str(s), integer=True, positive=True) for s in extent.free_symbols}
    simple = sympy.simplify(extent.xreplace(sizes))
    return simple.xreplace({size: s for s, size in sizes.items()})


def loop_ranges(sdfg: dace.SDFG) -> dict[str, tuple[Any, Any]]:
    """``(start, end)`` of every loop variable of ``sdfg`` whose bounds loop analysis finds."""
    ranges: dict[str, tuple[Any, Any]] = {}
    for region in sdfg.all_control_flow_regions():
        if isinstance(region, LoopRegion) and region.loop_variable:
            start, end = loop_analysis.get_init_assignment(region), loop_analysis.get_loop_end(region)
            if start is not None and end is not None:
                ranges[region.loop_variable] = (start, end)
    return ranges


def widest(dim: Any, ranges: dict[str, tuple[Any, Any]]) -> sympy.Expr:
    """``dim`` with each loop variable at its extreme value."""
    extent = sympy.sympify(dim)
    for iteration in range(len(ranges) + 1):  # a bound may itself name an outer loop's variable
        loop_vars = [s for s in extent.free_symbols if str(s) in ranges]
        if not loop_vars:
            break
        for var in loop_vars:
            lo, hi = ranges[str(var)]
            extent = sympy.Max(extent.subs(var, lo), extent.subs(var, hi))  # monotone in var
    return simplify_as_sizes(extent)


def widen_scratch(sdfg: dace.SDFG, symbols: Iterable[str]) -> None:
    """Size each transient shaped by a loop variable at that variable's extreme value, so the caller can allocate it.
    Refuse, naming every one, the transients whose extent the caller cannot evaluate (:class:`RuntimeSizedScratch`)."""
    known, ranges = set(symbols), loop_ranges(sdfg)
    refused: dict[str, str] = {}
    for name in scratch_arrays(sdfg):
        desc = sdfg.arrays[name]
        shape = []
        for dim in desc.shape:
            extent = widest(dim, ranges)
            unknown = sorted(str(s) for s in extent.free_symbols if str(s) not in known)
            if unknown:
                refused.setdefault(name, f"scratch buffer {name!r} has extent {dim}, which depends on {unknown}")
            shape.append(extent)
        if name not in refused and shape != list(desc.shape):
            sdfg.arrays[name] = dt.Array(desc.dtype, shape, transient=True, storage=desc.storage)
    if refused:
        raise RuntimeSizedScratch("; ".join(refused.values()), tuple(refused))


def factored_inputs(sdfg: dace.SDFG) -> list[str]:
    """The containers a Cholesky of the lowered ``sdfg`` factors, which must be positive definite."""
    return [
        memlet_parts(edge.data)[0]
        for node, state in placed(sdfg, nodes.LibraryNode)
        if type(node).__name__ == "Cholesky"
        for edge in state.in_edges_by_connector(node, "_a")
    ]


def oracle_sdfg(boundary: Boundary) -> dace.SDFG:
    """The lowered copy of a nest the oracle is emitted from. Its scratch is sized for the caller to allocate."""
    if any(isinstance(b, ReturnBlock) for b in boundary.standalone_sdfg.all_control_flow_blocks()):
        raise UnsupportedNest("the nest returns early, out of its enclosing SDFG; it cannot stand alone")
    sdfg = copy.deepcopy(boundary.standalone_sdfg)
    lower(sdfg)
    hoist_nested_scratch(sdfg)
    widen_scratch(sdfg, boundary.symbols)
    return sdfg


def rename_bound(sdfg: dace.SDFG, name: str, fresh: str) -> None:
    """Rename the array ``name`` of ``sdfg`` and of every nest below it is bound to, where :func:`bind_nested_data`
    gave it the same name."""
    sdfg.replace(name, fresh)
    for state in sdfg.states():
        for node in state.nodes():
            if isinstance(node, nodes.NestedSDFG) and any(e.data.data == fresh for e in state.all_edges(node)):
                rename_bound(node.sdfg, name, fresh)


def hoist_nested_scratch(sdfg: dace.SDFG) -> None:
    """Make the transient arrays of every nest :func:`lower` left nested (a multi-state body of a map) scratch of
    the kernel, which the caller allocates: the emitted body writes them, and a kernel allocates nothing. The oracle
    runs serially, so one buffer serves every iteration of the enclosing map. DaCe numbers each SDFG's temporaries
    (``__tmp3``) on its own, so a nest's scratch can share a name with an unrelated array of the kernel. That one is
    renamed in its nest and hoisted under the new name."""
    taken = {name for each in sdfg.all_sdfgs_recursive() for name in each.arrays}
    hoisted: set[str] = set()  # nests share scratch with each other only, never with a kernel array
    for nested in list(sdfg.all_sdfgs_recursive()):
        if nested is sdfg:
            continue
        local = names_of(nested).locals
        # Skip connector-bound parent arrays; only hoist scratch arrays local to the nested SDFG.
        node, state = nested.parent_nsdfg_node, nested.parent
        bound = {e.data.data for e in state.all_edges(node) if e.data.data} if node is not None else set()
        for name, desc in list(nested.arrays.items()):
            if not desc.transient or name in local or name in bound:
                continue
            outer = sdfg.arrays.get(name)
            if outer is None:
                sdfg.arrays[name] = copy.deepcopy(desc)
                hoisted.add(name)
            elif (
                name not in hoisted
                or outer.dtype != desc.dtype
                or [str(d) for d in outer.shape] != [str(d) for d in desc.shape]
            ):
                fresh = find_new_name(name, taken)
                taken.add(fresh)
                hoisted.add(fresh)
                rename_bound(nested, name, fresh)
                sdfg.arrays[fresh] = copy.deepcopy(nested.arrays[fresh])
