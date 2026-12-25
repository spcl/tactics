# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``interchange-for-for``: ``for i: for j: B`` becomes ``for j: for i: B``.

DaCe's wavefront analysis gives the exact dependences of the nest. The interchange is legal when none of them runs
backward along the inner loop. DaCe's stride pass gives the rewrite: the loops' headers trade places, and a triangular
nest gets new bounds."""

import dace
from dace.sdfg.state import LoopRegion, SymbolResolver
from dace.transformation.interstate.loop_to_map import control_flow_reads, symbols_assigned_before_use
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.passes.minimize_access_strides import (
    bounds_independent,
    loop_meta,
    set_loop_meta,
    swap_loop_control,
    swap_loop_trapezoid,
)
from dace.transformation.passes.parallelization.wavefront.dependences import Dependences
from dace.transformation.passes.parallelization.wavefront.skew import names_read_outside
from dace.transformation.passes.parallelization.wavefront.statements import extract_body, occurrence_index

from tactics.ir.comm import comm_class
from tactics.records import Refusal, Refused


def swap(outer: LoopRegion, inner: LoopRegion) -> bool:
    """Trade the headers of ``outer`` and ``inner``. Whether it was done: a nest that is neither rectangular nor
    starts its inner loop at a rising function of the outer one stays as it is."""
    if bounds_independent(outer, inner):
        swap_loop_control(outer, inner)
        return True
    return bool(swap_loop_trapezoid(outer, inner))


def swappable(outer: LoopRegion, inner: LoopRegion) -> bool:
    """Whether :func:`swap` takes the nest, which is left as it was."""
    before = loop_meta(outer), loop_meta(inner)
    done = swap(outer, inner)
    set_loop_meta(outer, before[0])
    set_loop_meta(inner, before[1])
    return done


def interchange_refusal(outer: LoopRegion, inner: LoopRegion) -> Refused | None:
    """Why ``outer`` and ``inner`` may not trade places, or ``None``."""
    if outer.nodes() != [inner]:
        return Refused(
            f"{outer.label} does not hold {inner.label} alone: fission or hoist what else is in its body first.",
            Refusal.WRONG_ROW_KIND,
        )
    if any(comm_class(node) is not None for node, _ in outer.all_nodes_recursive()):
        return Refused(f"{outer.label} communicates: its messages keep their order.", Refusal.COMMUNICATION)
    nest = f"{outer.label}, {inner.label}"
    if loop_analysis.ordered_side_effects(outer):
        return Refused(f"{nest}: a node in the body has a side effect, which keeps its order.", Refusal.EFFECTS)
    sdfg: dace.SDFG = outer.sdfg
    body = extract_body(outer, sdfg, occurrence_index(sdfg))
    if body is None:
        return Refused(
            f"{nest}: DaCe cannot model the nest. It takes counted loops of stride 1 without a break, over arrays.",
            Refusal.DEPENDENCE,
        )
    if body.assigned and any(symbols_assigned_before_use(loop, loop.loop_variable) is None for loop in (outer, inner)):
        return Refused(f"{nest}: one iteration assigns a symbol the next one reads.", Refusal.DEPENDENCE)
    written = {access.data for statement in body.statements for access in statement.accesses if access.write}
    if written & control_flow_reads(outer):
        return Refused(f"{nest}: the body writes what its own loops or ifs read.", Refusal.DEPENDENCE)
    if {outer.loop_variable, inner.loop_variable, *body.assigned} & names_read_outside(outer, sdfg):
        return Refused(f"{nest}: an iterator or a symbol of the nest is read after it.", Refusal.DEPENDENCE)
    dependences = Dependences(body, SymbolResolver().facts_at(outer))
    if not dependences.complete:
        return Refused(f"{nest}: an array is read or written at an index DaCe cannot analyze.", Refusal.DEPENDENCE)
    if not dependences.permutable({}, 0):
        return Refused(
            f"{nest}: an iteration of {outer.label} may need a value an earlier one makes at a later {inner.label}, "
            "which the interchange would make too late.",
            Refusal.DEPENDENCE,
        )
    if not swappable(outer, inner):
        return Refused(
            f"{nest}: the bounds of {inner.label} depend on {outer.loop_variable} in a way that has no interchanged "
            "form. Its start may rise with it, and nothing else.",
            Refusal.DEPENDENCE,
        )
    return None
