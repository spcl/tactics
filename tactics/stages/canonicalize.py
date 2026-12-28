# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage 1: DaCe canonicalization to the canonical parallel form. It stops after ``fuse``, so stage 2 decides the
fusions."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass

import dace
from dace.sdfg import nodes
from dace.sdfg.graph import MultiConnectorEdge, SubgraphView
from dace.sdfg.propagation import propagate_memlets_nested_sdfg, propagate_memlets_state
from dace.sdfg.state import SDFGState
from dace.transformation.helpers import nest_state_subgraph
from dace.transformation.passes.assignment_and_copy_kernel_to_memset_and_memcpy import (
    AssignmentAndCopyKernelToMemsetAndMemcpy,
)
from dace.transformation.passes.canonicalize.normalization.normalize_map_body import NormalizeMapBody
from dace.transformation.passes.canonicalize.normalization.normalize_wcr import NormalizeWCR
from dace.transformation.passes.canonicalize.pipeline import (
    StructuralCleanup,
    after_fusion_units,
    prepared,
    stage_labels,
)
from dace.transformation.passes.canonicalize.pipeline import canonicalize as dace_canonicalize
from dace.transformation.passes.canonicalize.value_forwarding import ForwardValues
from dace.transformation.passes.insert_explicit_copies import InsertExplicitCopies
from dace.transformation.passes.parallelization.wavefront.skew import WavefrontSkew
from dace.transformation.passes.symbol_propagation import SymbolPropagation

from tactics.answer_models import Device
from tactics.ir.comm import isolate_communication
from tactics.ir.names import inline_top_level_nsdfgs, is_copy

FUSE_STAGE = "fuse"

#: A parallel map with more statements (tasklets) than this is split before it becomes a kernel.
MAX_STATEMENTS = 200


@dataclass(frozen=True, slots=True)
class Targets:
    """Devices the program may run on (the CPU always, the GPU opt-in), and the largest default scope."""

    gpu: bool = False
    max_statements: int = MAX_STATEMENTS
    #: Whether canonicalization skews wavefronts itself. It is off for a session: the ``skew-wavefront`` move does it,
    #: and the default moves apply it everywhere.
    wavefront: bool = False

    @property
    def canon_target(self) -> Device:
        return Device.GPU if self.gpu else Device.CPU


def stage_labels_checked(target: str) -> list[str]:
    """DaCe's canonicalization stage labels for ``target``.

    :raises RuntimeError: DaCe renamed the fuse stage."""
    labels = stage_labels(target)
    if FUSE_STAGE not in labels:
        raise RuntimeError(f"DaCe's canonicalization has no {FUSE_STAGE!r} stage; stages are {labels}.")
    return list(labels)


def canonicalize(sdfg: dace.SDFG, targets: Targets) -> dace.SDFG:
    """Canonicalize ``sdfg`` in place up to the fusion stage and clean its structure. Every agent starts from this
    program."""
    labels = stage_labels_checked(targets.canon_target)
    return canonicalize_stages(sdfg, targets, labels[: labels.index(FUSE_STAGE) + 1])


def canonicalize_stages(sdfg: dace.SDFG, targets: Targets, stages: list[str]) -> dace.SDFG:
    """Run ``stages`` of DaCe's canonicalization, its first ones, on ``sdfg`` in place, then the structural cleanup."""
    # the frontend binds derived loop bounds to fresh interstate symbols that extraction cannot pass in
    SymbolPropagation().apply_pass(sdfg, {})
    dace_canonicalize(sdfg, target=targets.canon_target, stages=stages, wavefront=targets.wavefront)
    copy_maps_to_copies(sdfg)
    # the moves and the tree reach no nested SDFG at the top of a state: what canonicalization left there is inlined
    inline_top_level_nsdfgs(sdfg)
    structural_cleanup(sdfg)
    narrow_nested_memlets(sdfg)
    # after the cleanup, which folds the copies it can: the ones left are rows
    explicit_copies(sdfg)
    # every communication row alone in its state: the motion rules and invariant I3 rely on it
    isolate_communication(sdfg)
    return sdfg


def copy_maps_to_copies(sdfg: dace.SDFG) -> None:
    """Turn every top-level map with one copy tasklet back into a copy library node. Canonicalization expands copies
    before fusion (``ExpandFillCopy``). A copy that fusion left alone is a row for the ``lib-*`` moves. A map that also
    computes stays."""
    lift = AssignmentAndCopyKernelToMemsetAndMemcpy()
    for state in sdfg.states():
        copies = [
            entry
            for entry, children in state.scope_children().items()
            if isinstance(entry, nodes.MapEntry)
            and state.entry_node(entry) is None
            and [one_to_one_tasklet(n) for n in children if n is not state.exit_node(entry)] == [True]
        ]
        for entry in copies:
            lift.remove_memcpy_from_kernel(state, entry, verbose=False)


def one_to_one_tasklet(node: nodes.Node) -> bool:
    """Whether ``node`` is a tasklet of one input and one output, the shape of the expanded copy's ``_out = _in``."""
    return isinstance(node, nodes.Tasklet) and len(node.in_connectors) == 1 and len(node.out_connectors) == 1


def skew_wavefronts(sdfg: dace.SDFG, targets: Targets) -> int:
    """Skew every wavefront loop nest, innermost first. Returns the number skewed."""
    return WavefrontSkew(target=targets.canon_target).apply_pass(sdfg, {}) or 0


def structural_cleanup(sdfg: dace.SDFG, forward_copies: bool = True, normalize_bodies: bool = True) -> None:
    """DaCe's ``StructuralCleanup``, then ``normalize_map_bodies`` with ``normalize_bodies``. It runs after
    canonicalization and after every move.

    ``forward_copies`` off skips DaCe's ``ForwardValues``: it would undo a copy that a move made (``snapshot-reads``).
    """
    if forward_copies:
        StructuralCleanup().apply_pass(sdfg, {})
    else:
        for unit in StructuralCleanup().units():
            if not isinstance(unit, ForwardValues):
                unit.apply_pass(sdfg, {})
    if normalize_bodies:
        normalize_map_bodies(sdfg)


def move_cleanup(sdfg: dace.SDFG, normalize_bodies: bool = True) -> None:
    """:func:`structural_cleanup` after a move, without copy forwarding. ``normalize_bodies`` off keeps the map bodies
    that the stages after fusion flattened."""
    structural_cleanup(sdfg, forward_copies=False, normalize_bodies=normalize_bodies)


def explicit_copies(sdfg: dace.SDFG) -> None:
    """Turn every copy between access nodes outside a map into a ``CopyLibraryNode``, a ``lib_copy`` row.
    :func:`implicit_copies` is the inverse."""
    InsertExplicitCopies(only=lambda state, edge: state.sdfg is sdfg and state.entry_node(edge.src) is None).apply_pass(
        sdfg, {}
    )


def carrying_edges(state: SDFGState, node: nodes.Node) -> Iterator[MultiConnectorEdge]:
    """Every edge into or out of ``node`` that carries data: an ordering-only empty memlet copies nothing."""
    for edge in (*state.in_edges(node), *state.out_edges(node)):
        if not edge.data.is_empty():
            yield edge


def implicit_copies(sdfg: dace.SDFG) -> int:
    """Turn copies outside a map back into copy edges, so canonicalization folds them and no scope makes a kernel of
    one. Both arrays need one element type. Returns how many."""
    count = 0
    for state in sdfg.states():
        for node in [n for n in state.nodes() if is_copy(n) and state.entry_node(n) is None]:
            count += int(copy_edge_again(state, node))
    return count


def copy_edge_again(state: SDFGState, node: nodes.Node) -> bool:
    """Turn the copy ``node`` back into a copy edge and keep its ordering edges. Returns whether it did."""
    ins = [edge for edge in carrying_edges(state, node) if edge.dst is node]
    outs = [edge for edge in carrying_edges(state, node) if edge.src is node]
    if len(ins) != 1 or len(outs) != 1:
        return False
    src, dst = ins[0].src, outs[0].dst
    if not isinstance(src, nodes.AccessNode) or not isinstance(dst, nodes.AccessNode) or src.data == dst.data:
        return False
    if src.desc(state.sdfg).dtype != dst.desc(state.sdfg).dtype:  # a casting copy is no copy edge
        return False
    for edge in state.in_edges(node):
        if edge.data.is_empty():
            state.add_nedge(edge.src, dst, dace.Memlet())
    for edge in state.out_edges(node):
        if edge.data.is_empty():
            state.add_nedge(src, edge.dst, dace.Memlet())
    memlet = dace.Memlet(data=src.data, subset=ins[0].data.subset, other_subset=outs[0].data.subset)
    state.remove_node(node)
    state.add_edge(src, None, dst, None, memlet)
    return True


def innermost_bodies(state: SDFGState) -> list[list[nodes.Node]]:
    """The bodies of ``state``'s innermost maps that are not one nested SDFG. A nested SDFG with access nodes beside it
    stays. Nesting would add a level after every move."""
    bodies = []
    for entry, children in state.scope_children().items():
        if not isinstance(entry, nodes.MapEntry):
            continue
        exit_node = state.exit_node(entry)
        body = [n for n in children if n is not exit_node and not reduces_into(state, n, exit_node)]
        if not body or any(isinstance(n, nodes.EntryNode) for n in body):  # only the reduction's access node
            continue
        if [type(n) for n in body if not isinstance(n, nodes.AccessNode)] != [nodes.NestedSDFG]:
            bodies.append(body)
    return bodies


def reduces_into(state: SDFGState, node: nodes.Node, exit_node: nodes.MapExit) -> bool:
    """Whether ``node`` is the access node a reduction leaves the map body through."""
    return isinstance(node, nodes.AccessNode) and any(e.dst is exit_node and e.data.wcr for e in state.out_edges(node))


def normalize_map_bodies(sdfg: dace.SDFG) -> None:
    """Make every innermost map body one nested SDFG. ``subgraph-fission`` cuts at its states. A reduction leaves it
    through an access node: ``map { nested SDFG } -> access node -wcr->``. Sibling bodies under one map merge. A map
    that holds maps stays, so interchange still sees the nest."""
    NormalizeWCR().apply_pass(sdfg, {})  # also sources each reduction from an access node
    NormalizeMapBody().apply_pass(sdfg, {})
    for nsdfg in [sdfg, *(n.sdfg for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.NestedSDFG))]:
        for state in nsdfg.states():
            for body in innermost_bodies(state):
                nest_state_subgraph(nsdfg, state, SubgraphView(state, body))


def narrow_nested_memlets(sdfg: dace.SDFG) -> None:
    """Narrow the outer memlets of a nest in a map to one iteration. A fusion across the map then sees the access of one
    iteration."""
    for state in sdfg.states():
        nests = [n for n in state.nodes() if isinstance(n, nodes.NestedSDFG) and state.entry_node(n) is not None]
        for nest in nests:
            propagate_memlets_nested_sdfg(state.sdfg, state, nest)
        if nests:
            propagate_memlets_state(state.sdfg, state)


def after_fusion(targets: Targets) -> list[str]:
    labels = stage_labels_checked(targets.canon_target)
    return list(labels[labels.index(FUSE_STAGE) + 1 :])


def finish_with(sdfg: dace.SDFG, targets: Targets, stages: list[str], lifts: bool) -> dace.SDFG:
    """The lifts (when ``lifts``) and cleanup closing each fusion round, then ``stages`` of canonicalization."""
    implicit_copies(sdfg)
    if lifts:
        for unit in prepared(after_fusion_units(targets.canon_target)):
            unit.apply_pass(sdfg, {})
    dace_canonicalize(sdfg, target=targets.canon_target, stages=stages)
    explicit_copies(sdfg)
    return sdfg


def fuse_and_finish(sdfg: dace.SDFG, targets: Targets) -> dace.SDFG:
    """Stage 2 default: canonicalization's own fusion stage, then the stages after it."""
    # map fusion never descends into a nested SDFG, and a re-inlined kernel arrives nested
    inline_top_level_nsdfgs(sdfg)
    return finish_with(sdfg, targets, [FUSE_STAGE, *after_fusion(targets)], lifts=False)


def finish(sdfg: dace.SDFG, targets: Targets) -> dace.SDFG:
    """The lifts and cleanup that close a fusion round, then the stages after fusion."""
    return finish_with(sdfg, targets, after_fusion(targets), lifts=True)
