# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Manual synchronization phase (``TACTICS_SYNC_MODE=manual``, ``docs/phases.rst``): GPU stream assignment, sync
insertion/removal, persistent-CPU ``nowait``, and static happens-before validation (:func:`check_happens_before`)."""

from __future__ import annotations

import copy
import enum
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import cast

import dace
from dace import dtypes, nodes
from dace.libraries.standard.nodes.sync import (
    Sync,
    SyncScope,
    has_explicit_barriers,
    has_grid_sync,
    nowait_violations,
    omp_nowait,
    reached,
)
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import ConditionalBlock, ControlFlowBlock, ControlFlowRegion, LoopRegion
from dace.transformation.interstate.loop_to_map import control_flow_reads
from dace.transformation.passes.analysis.analysis import StateReachability
from dace.transformation.passes.gpu_specialization.helpers.gpu_helpers import is_gpu_copy_or_fill_libnode
from dace.transformation.passes.megakernel.discovery import TARGETS, linear_chain
from dace.transformation.passes.megakernel.grid_sync import (
    NO_ACCESSES,
    Accesses,
    add_grid_sync,
    conflict,
    is_grid_sync,
    shared_accesses,
    union,
)
from ordered_set import OrderedSet

from tactics.records import Refusal, Refused
from tactics.stages.categories import MoveName
from tactics.wire import SCHEDULE_STREAMS


class SyncMode(enum.StrEnum):
    """How streams and synchronization are made: by DaCe's scheduler, or by the agent in the ``schedule`` phase."""

    AUTO = "auto"
    MANUAL = "manual"


ASSIGN_STREAM = MoveName.ASSIGN_STREAM
INSERT_SYNC = MoveName.INSERT_SYNC
REMOVE_SYNC = MoveName.REMOVE_SYNC
#: The move kinds of the ``schedule`` phase.
SCHEDULE_KINDS = (ASSIGN_STREAM, INSERT_SYNC, REMOVE_SYNC)
#: The schedule kinds whose ordering the agent asserts (``because``): the static check refuses only what it proves
#: wrong.
ASSUMED_KINDS = frozenset(SCHEDULE_KINDS)
#: The ``sync`` an ``insert-sync`` takes, and the :class:`Sync` scope it adds.
SYNC_SCOPES: dict[str, SyncScope] = {"stream": SyncScope.STREAM, "device": SyncScope.DEVICE, "grid": SyncScope.GRID}


@dataclass(frozen=True, slots=True)
class ScheduleEdit:
    """One applied schedule move of kernel ``kernel``: ``label`` as the listing named it then, and ``what`` that label
    stood for, which must still hold when the edit is applied again."""

    kernel: str
    kind: MoveName
    label: str
    what: str
    stream: int | None = None
    sync: SyncScope | None = None


@dataclass(frozen=True, slots=True)
class Violation:
    """An order the schedule lacks: ``where`` names the edge (or the pair) and the arrays, ``reason`` what is
    missing."""

    where: str
    reason: str

    def text(self) -> str:
        return f"{self.where}: {self.reason}"


# Items of a scheduled body the moves take, by kind


@dataclass(frozen=True, slots=True)
class Doall:
    """A GPU kernel the host launches (``persistent`` false) or a worksharing doall of a persistent CPU kernel."""

    entry: nodes.MapEntry
    state: dace.SDFGState
    persistent: bool


@dataclass(frozen=True, slots=True)
class SyncNode:
    """A host wait (``state`` issues GPU work) or the barrier state ``state`` of a persistent kernel."""

    node: Sync
    state: dace.SDFGState
    persistent: bool


@dataclass(frozen=True, slots=True)
class DataEdge:
    """An edge leaving GPU work in a state the host issues it from: a host wait goes after its destination."""

    edge: MultiConnectorEdge[dace.Memlet]
    state: dace.SDFGState


@dataclass(frozen=True, slots=True)
class StageEdge:
    """Where a grid barrier can go in a persistent body: after ``after`` (before ``before``, or at the end of
    ``region``, the wrap into the next iteration of a loop)."""

    region: ControlFlowRegion
    after: ControlFlowBlock
    before: ControlFlowBlock | None


Item = Doall | SyncNode | DataEdge | StageEdge


def node_name(state: dace.SDFGState, node: nodes.Node) -> str:
    if isinstance(node, nodes.AccessNode):
        return str(node.data)
    if isinstance(node, nodes.ExitNode):
        return str(state.entry_node(node).map.label)
    if isinstance(node, nodes.MapEntry):
        return str(node.map.label)
    return str(node.label)


def item_text(item: Item) -> str:
    """What an item is, for the listing and for :attr:`ScheduleEdit.what`."""
    if isinstance(item, Doall):
        where = "persistent CPU kernel" if item.persistent else "GPU stream"
        if item.persistent:
            barrier = "nowait" if omp_nowait(item.state.sdfg, item.state, item.entry) else "implicit barrier"
            return f"doall {item.entry.map.label} in {item.state.label} ({where}, {barrier})"
        return f"doall {item.entry.map.label} in {item.state.label} ({where} {stream_of(item.entry)})"
    if isinstance(item, SyncNode):
        stream = f" {stream_of(item.node)}" if item.node.scope == SyncScope.STREAM else ""
        return f"{item.node.scope.value}{stream} sync {item.state.label} in {item.state.parent_graph.label}"
    if isinstance(item, DataEdge):
        edge = item.edge
        src, dst = node_name(item.state, edge.src), node_name(item.state, edge.dst)
        return f"edge {src} -> {dst} in {item.state.label}"
    end = item.before.label if item.before is not None else "next iteration"
    return f"edge {item.after.label} -> {end} in {item.region.label}"


def stream_of(node: nodes.Node) -> int:
    """The stream ``node`` issues on: its ``gpu_stream_id``, else 0, where DaCe's scheduler puts it."""
    stream = node.gpu_stream_id
    return 0 if stream is None else int(stream)


def host_states(sdfg: dace.SDFG) -> Iterator[dace.SDFGState]:
    """The states the host runs as a program: those of ``sdfg`` and of the nested SDFGs outside every map."""
    for state in sdfg.states():
        yield state
        for node in state.nodes():
            if isinstance(node, nodes.NestedSDFG) and state.entry_node(node) is None:
                yield from host_states(node.sdfg)


def persistent_bodies(sdfg: dace.SDFG) -> Iterator[tuple[dace.SDFG, dtypes.DeviceType, bool]]:
    """The bodies of the persistent kernels in ``sdfg``: the nested SDFG of a ``CPU_Persistent`` team or of a
    cooperative ``GPU_Device`` launch (one holding a grid barrier), with the device whose rules order its stages and
    whether its producer placed every barrier (each worksharing doall then ends without its implicit one)."""
    for node, state in sdfg.all_nodes_recursive():
        if not isinstance(node, nodes.NestedSDFG):
            continue
        entry = state.entry_node(node)
        if entry is None:
            continue
        if entry.map.schedule == dtypes.ScheduleType.CPU_Persistent:
            yield node.sdfg, dtypes.DeviceType.CPU, has_explicit_barriers(state, entry)
        elif entry.map.schedule == dtypes.ScheduleType.GPU_Device and has_grid_sync(state, entry):
            yield node.sdfg, dtypes.DeviceType.GPU, True


def chain_of(region: ControlFlowRegion) -> list[ControlFlowBlock]:
    """``region``'s blocks in order.

    :raises NotImplementedError: They are no linear chain, which a persistent body is by construction."""
    chain = linear_chain(region)
    if chain is None:
        raise NotImplementedError(
            f"region {region.label} of a persistent body is no linear chain: MegakernelLoops builds only those"
        )
    return list(chain)


def body_regions(region: ControlFlowRegion) -> Iterator[ControlFlowRegion]:
    """``region`` and every region below it whose blocks run in sequence (loop bodies, branches)."""
    yield region
    for block in chain_of(region):
        if isinstance(block, LoopRegion):
            yield from body_regions(block)
        elif isinstance(block, ConditionalBlock):
            for _, branch in block.branches:
                yield from body_regions(branch)


def schedule_items(sdfg: dace.SDFG) -> dict[str, Item]:
    """Every item of the scheduled body ``sdfg`` a schedule move takes, by its listing label (``doall<k>``,
    ``sync<k>``, ``edge<k>``), numbered in one sweep in program order."""
    doalls: list[Item] = []
    syncs: list[Item] = []
    edges: list[Item] = []
    for state in host_states(sdfg):
        for node in state.nodes():
            if state.entry_node(node) is not None:
                continue
            if isinstance(node, nodes.MapEntry) and node.map.schedule == dtypes.ScheduleType.GPU_Device:
                if not has_grid_sync(state, node):
                    doalls.append(Doall(node, state, False))
                edges += [DataEdge(e, state) for e in state.out_edges(state.exit_node(node)) if not e.data.is_empty()]
            elif isinstance(node, Sync) and node.scope in (SyncScope.STREAM, SyncScope.DEVICE):
                syncs.append(SyncNode(node, state, False))
            elif isinstance(node, nodes.LibraryNode) and is_gpu_copy_or_fill_libnode(node, state.sdfg, state):
                edges += [DataEdge(e, state) for e in state.out_edges(node) if not e.data.is_empty()]
    for body, device, _ in persistent_bodies(sdfg):
        for region in body_regions(body):
            chain = chain_of(region)
            for after, before in zip(chain, [*chain[1:], None], strict=True):
                if is_grid_sync(after):
                    (barrier,) = [n for n in after.nodes() if isinstance(n, Sync)]
                    syncs.append(SyncNode(barrier, after, True))
                    continue
                if device is dtypes.DeviceType.CPU and isinstance(after, dace.SDFGState):
                    doalls += [Doall(n, after, True) for n in after.nodes() if worksharing(after, n)]
                # the end of a body or branch is the enclosing chain's next edge; a barrier needs no second one
                wraps = before is None and isinstance(region, LoopRegion)
                if wraps or (before is not None and not is_grid_sync(before)):
                    edges.append(StageEdge(region, after, before))
    labeled = [(f"doall{i}", item) for i, item in enumerate(doalls)]
    labeled += [(f"sync{i}", item) for i, item in enumerate(syncs)]
    labeled += [(f"edge{i}", item) for i, item in enumerate(edges)]
    return dict(labeled)


def worksharing(state: dace.SDFGState, node: nodes.Node) -> bool:
    """Whether ``node`` is an ``omp for`` of a persistent CPU body: a top-level ``CPU_Multicore`` doall."""
    return (
        isinstance(node, nodes.MapEntry)
        and node.map.schedule == dtypes.ScheduleType.CPU_Multicore
        and state.entry_node(node) is None
    )


# The edits


def apply_edit(sdfg: dace.SDFG, edit: ScheduleEdit, items: Mapping[str, Item] | None = None) -> Refused | None:
    """Apply ``edit`` to the scheduled body ``sdfg``. Why it does not apply (nothing changed), or ``None``.

    :param items: :func:`schedule_items` of ``sdfg``, when the caller has them."""
    found = (items if items is not None else schedule_items(sdfg)).get(edit.label)
    if found is None:
        return Refused(
            f"{edit.kernel} has no schedule item {edit.label}; list_schedule_moves names them.", Refusal.UNKNOWN_LABEL
        )
    if edit.what and item_text(found) != edit.what:
        return Refused(
            f"{edit.label} of {edit.kernel} is now {item_text(found)!r}, not {edit.what!r}: a later move changed the "
            "kernel; return_to_phase schedule and schedule it again.",
            Refusal.UNKNOWN_LABEL,
        )
    match edit.kind:
        case MoveName.ASSIGN_STREAM:
            return assign_stream(found, edit.stream)
        case MoveName.INSERT_SYNC:
            return insert_sync(found, edit.sync)
        case MoveName.REMOVE_SYNC:
            return remove_sync(found)
    raise ValueError(f"no schedule move {edit.kind!r}; the moves are {', '.join(SCHEDULE_KINDS)}")


def wrong_item(kind: str, item: Item, takes: str) -> Refused:
    return Refused(f"{kind} takes {takes}; {item_text(item)} is not one.", Refusal.WRONG_ROW_KIND)


def assign_stream(item: Item, stream: int | None) -> Refused | None:
    """Put the GPU doall ``item`` and everything connected to it in its state on ``stream``."""
    if not isinstance(item, Doall) or item.persistent:
        return wrong_item(ASSIGN_STREAM, item, "a GPU doall the host launches")
    if stream is None or not 0 <= stream < SCHEDULE_STREAMS:
        return Refused(f"assign-stream takes stream 0 to {SCHEDULE_STREAMS - 1}, not {stream}.", Refusal.ARGUMENT)
    for node in component(item.state, item.entry):
        node.gpu_stream_id = stream
    return None


def component(state: dace.SDFGState, start: nodes.Node) -> list[nodes.Node]:
    """The weakly connected component of ``start`` in ``state``: what DaCe's per-component scheduler puts on one
    stream."""
    return [start, *(n for n in reached(start, state.neighbors) if n is not start)]


def unknown_sync(sync: str | SyncScope | None) -> Refused:
    return Refused(f"insert-sync takes sync {', '.join(SYNC_SCOPES)}, not {sync}.", Refusal.ARGUMENT)


def insert_sync(item: Item, sync: SyncScope | None) -> Refused | None:
    """A host wait (``stream`` or ``device``) after a data edge leaving GPU work, or a grid barrier on a stage edge."""
    if sync not in SYNC_SCOPES.values():  # DaCe's scopes inside a thread block order no kernels
        return unknown_sync(sync)
    if isinstance(item, StageEdge):
        if sync is not SyncScope.GRID:
            return Refused(
                "an edge of a persistent kernel takes sync grid: a host wait cannot run inside it.", Refusal.ARGUMENT
            )
        add_grid_sync(item.region, item.after, item.before)
        return None
    if not isinstance(item, DataEdge):
        return wrong_item(INSERT_SYNC, item, "an edge")
    if sync is SyncScope.GRID:
        return Refused(
            "sync grid orders the stages of a persistent kernel; this edge leaves a launch.", Refusal.ARGUMENT
        )
    state, edge = item.state, item.edge
    source = edge.src
    issuer = state.entry_node(source) if isinstance(source, nodes.MapExit) else source
    waits = Sync(f"wait_{node_name(state, source)}", scope=sync)
    state.add_node(waits)
    if sync is SyncScope.STREAM:
        # the wiring of the streams gives it the connector of this stream, as it does every stream user
        waits.gpu_stream_id = stream_of(issuer)
    after = edge.dst
    for successor in list(OrderedSet(state.successors(after))):
        state.add_nedge(waits, successor, dace.Memlet())
    state.add_nedge(after, waits, dace.Memlet())
    return None


def remove_sync(item: Item) -> Refused | None:
    """Take the sync ``item`` out: a host wait's neighbours stay ordered as through it, a barrier state's edges join."""
    if not isinstance(item, SyncNode):
        return wrong_item(REMOVE_SYNC, item, "a sync")
    state = item.state
    if not item.persistent:
        for before in OrderedSet(state.predecessors(item.node)):
            for after in OrderedSet(state.successors(item.node)):
                state.add_nedge(before, after, dace.Memlet())
        state.remove_node(item.node)
        return None
    region = state.parent_graph
    if region.start_block is state:
        return Refused(
            f"{item_text(item)} starts {region.label}; only a barrier after a stage can go.", Refusal.WRONG_ROW_KIND
        )
    (into,) = region.in_edges(state)
    leaving = region.out_edges(state)
    for edge in leaving:
        region.add_edge(into.src, edge.dst, copy.deepcopy(edge.data))
    region.remove_node(state)
    return None


def apply_edits(sdfg: dace.SDFG, edits: Sequence[ScheduleEdit]) -> None:
    """Apply ``edits`` in order, as they were applied when made.

    :raises ValueError: One does not apply any more (a later move changed its kernel)."""
    for edit in edits:
        refused = apply_edit(sdfg, edit)
        if refused is not None:
            raise ValueError(f"the schedule move {edit.kind} {edit.label} of {edit.kernel} does not apply: {refused}")


# The static check


@dataclass(frozen=True, slots=True)
class Op:
    """Top-level work of a host state: on GPU stream ``stream``, or on the host (``None``). ``drained``: it is GPU
    work of a nested SDFG that waits for it itself."""

    first: nodes.Node
    last: nodes.Node
    stream: int | None
    reads: frozenset[str]
    writes: frozenset[str]
    name: str
    drained: bool = False


def nested_ops(state: dace.SDFGState, node: nodes.NestedSDFG) -> list[Op]:
    """The work the host issues inside the nested SDFG ``node``, as work of ``state`` at ``node``: its arrays under
    the names ``state`` passes them by, its own temporaries under names no other work has."""
    passed = {e.dst_conn: e.data.data for e in state.in_edges(node) if not e.data.is_empty()}
    passed |= {e.src_conn: e.data.data for e in state.out_edges(node) if not e.data.is_empty()}

    def outside(names: Iterable[str]) -> frozenset[str]:
        return frozenset(passed.get(name, f"{node.label}.{name}") for name in names)

    decided_on = control_flow_reads(cast(LoopRegion, node.sdfg)) & node.sdfg.arrays.keys()  # it reads any region
    found = [Op(node, node, None, outside(decided_on), frozenset(), node.label)] if decided_on else []
    for inner in node.sdfg.states():
        ops, waits = state_ops(inner)
        found += [
            replace(
                op,
                first=node,
                last=node,
                reads=outside(op.reads),
                writes=outside(op.writes),
                name=f"{op.name} of {node.label}",
                drained=op.drained or bool(draining(inner, op, waits)),
            )
            for op in ops
        ]
    return found


def draining(state: dace.SDFGState, op: Op, waits: Sequence[Sync]) -> list[Sync]:
    """Those of the host waits ``waits`` of ``state`` that wait for ``op``."""
    if op.stream is None:
        return []
    after = descendants(state, op.last)
    return [w for w in waits if w in after and waits_for(w, op.stream)]


def state_ops(state: dace.SDFGState) -> tuple[list[Op], list[Sync]]:
    """The work and the host waits of ``state``, at its top level."""
    ops: list[Op] = []
    waits: list[Sync] = []
    for node in state.nodes():
        if state.entry_node(node) is not None or isinstance(node, (nodes.AccessNode, nodes.ExitNode)):
            continue
        if isinstance(node, Sync):
            if node.scope in (SyncScope.STREAM, SyncScope.DEVICE):
                waits.append(node)
            continue
        if isinstance(node, nodes.NestedSDFG):
            ops += nested_ops(state, node)
            continue
        last = state.exit_node(node) if isinstance(node, nodes.EntryNode) else node
        reads = frozenset(e.data.data for e in state.in_edges(node) if not e.data.is_empty())
        writes = frozenset(e.data.data for e in state.out_edges(last) if not e.data.is_empty())
        gpu = (isinstance(node, nodes.MapEntry) and node.map.schedule in dtypes.GPU_SCHEDULES) or (
            isinstance(node, nodes.LibraryNode) and is_gpu_copy_or_fill_libnode(node, state.sdfg, state)
        )
        ops.append(Op(node, last, stream_of(node) if gpu else None, reads, writes, node_name(state, node)))
    for edge in state.edges():
        src, dst = edge.src, edge.dst
        if isinstance(src, nodes.AccessNode) and isinstance(dst, nodes.AccessNode) and state.entry_node(src) is None:
            if on_gpu(state, src) or on_gpu(state, dst):
                # a copy the offloading turns into a copy node later, which DaCe issues on stream 0 when it reaches
                # the destination: a wait before the destination orders it
                name = f"copy {src.data} -> {dst.data}"
                ops.append(Op(dst, dst, 0, frozenset({src.data}), frozenset({dst.data}), name))
    return ops, waits


def on_gpu(state: dace.SDFGState, access: nodes.AccessNode) -> bool:
    return access.desc(state.sdfg).storage in dtypes.GPU_KERNEL_ACCESSIBLE_STORAGES


def descendants(state: dace.SDFGState, node: nodes.Node) -> OrderedSet[nodes.Node]:
    return cast("OrderedSet[nodes.Node]", reached(node, state.successors))


def touches(first: Op, then: Op) -> frozenset[str]:
    """The arrays ``first`` and ``then`` both touch, one of them writing."""
    return first.writes & (then.reads | then.writes) | first.reads & then.writes


def races(first: Op, then: Op) -> bool:
    """Whether ``then`` must wait for ``first``, GPU work: another stream, or the host after a stream DaCe does not
    wait for (stream 0 it does)."""
    assert first.stream is not None, "only GPU work runs ahead of the host"
    return then.stream != first.stream and (then.stream is not None or first.stream != 0)


def waits_for(wait: Sync, stream: int) -> bool:
    return wait.scope == SyncScope.DEVICE or stream_of(wait) == stream


def stream_violations(sdfg: dace.SDFG) -> list[Violation]:
    """The unordered stream accesses of the states the host issues GPU work from: GPU work needs a stream or device
    wait before conflicting work on another stream, and after a stream other than 0 before conflicting host work."""
    found: list[Violation] = []
    undrained: list[tuple[dace.SDFGState, Op, OrderedSet[nodes.Node]]] = []
    every: list[tuple[dace.SDFGState, Op]] = []
    reach = StateReachability().apply_pass(sdfg, None)
    for state in host_states(sdfg):
        ops, waits = state_ops(state)
        behind = {wait: descendants(state, wait) for wait in waits}
        for first in ops:
            if first.stream is None or first.drained:
                continue
            after = descendants(state, first.last)
            drains = draining(state, first, waits)
            if not drains:
                undrained.append((state, first, after))
            for then in ops:
                shared = touches(first, then)
                if then is first or not shared or then.first not in after or not races(first, then):
                    continue
                if not any(then.first in behind[w] for w in drains):
                    found.append(unordered(state, first, then, shared))
        every += [(state, op) for op in ops]
    for state, first, after in undrained:
        later = reach[state.sdfg.cfg_id][state]
        for other, then in every:
            if then is first or other not in later:
                continue
            # in a state that runs again (a loop), work the pass above did not order meets the next iteration's
            if other is state and then.first in after:
                continue
            shared = touches(first, then) | touches(then, first)
            if shared and races(first, then):
                found.append(
                    Violation(
                        f"{first.name} (stream {first.stream}) in {state.label} -> {then.name} in {other.label} "
                        f"({', '.join(sorted(shared))})",
                        f"no sync drains stream {first.stream} in {state.label} before {then.name} touches the arrays",
                    )
                )
    return found


def unordered(state: dace.SDFGState, first: Op, then: Op, shared: frozenset[str]) -> Violation:
    where = "the host" if then.stream is None else f"stream {then.stream}"
    return Violation(
        f"{first.name} -> {then.name} in {state.label} ({', '.join(sorted(shared))})",
        f"{first.name} on stream {first.stream} and {then.name} on {where}: no sync of stream {first.stream} or the "
        "device lies between them",
    )


class BarrierCheck:
    """Walks a persistent body in program order, as DaCe's ``GridSyncPlacer`` places barriers, and records the stage
    pairs no barrier separates. An existing barrier (or an ``omp for`` that keeps its implicit one) clears what is
    pending."""

    __slots__ = ("found", "nowait", "target")

    def __init__(self, device: dtypes.DeviceType, nowait: bool) -> None:
        self.target = TARGETS[device]
        self.nowait = nowait
        self.found: list[Violation] = []

    def barrier(self, block: ControlFlowBlock) -> bool:
        """Whether every thread waits at the end of ``block``: a grid barrier, or an ``omp for`` with its implicit
        one."""
        if is_grid_sync(block):
            return True
        return (
            not self.nowait and isinstance(block, dace.SDFGState) and any(worksharing(block, n) for n in block.nodes())
        )

    def missing(
        self, region: ControlFlowRegion, after: ControlFlowBlock | None, before: str, crossed: Accesses, now: Accesses
    ) -> None:
        names = sorted((crossed[1] & (now[0] | now[1])) | (crossed[0] & now[1]))
        start = after.label if after is not None else f"start of {region.label}"
        self.found.append(
            Violation(
                f"edge {start} -> {before} in {region.label} ({', '.join(names)})",
                "no grid barrier separates the stages that touch the arrays",
            )
        )

    def walk(self, region: ControlFlowRegion, pending: Accesses) -> Accesses:
        previous: ControlFlowBlock | None = None
        for block in chain_of(region):
            if isinstance(block, LoopRegion):
                pending = self.loop(block, pending)
            elif isinstance(block, ConditionalBlock):
                ends = [self.walk(branch, pending) for _, branch in block.branches]
                otherwise = [] if any(cond is None for cond, _ in block.branches) else [pending]
                pending = union(*ends, *otherwise)
            else:
                accesses = shared_accesses(block, self.target)
                if conflict(pending, accesses):
                    self.missing(region, previous, block.label, pending, accesses)
                    pending = accesses
                else:
                    pending = union(pending, accesses)
            if self.barrier(block):
                pending = NO_ACCESSES
            previous = block
        return pending

    def head(self, loop: LoopRegion) -> Accesses:
        """What a loop iteration touches before its first barrier: what the previous iteration must be done with."""
        seen = NO_ACCESSES
        for block in chain_of(loop):
            if is_grid_sync(block):
                break
            seen = union(seen, shared_accesses(block, self.target))
            if self.barrier(block):
                break
        return seen

    def loop(self, loop: LoopRegion, pending: Accesses) -> Accesses:
        end = self.walk(loop, pending)
        head = self.head(loop)
        if conflict(end, head):
            self.missing(loop, chain_of(loop)[-1], "next iteration", end, head)
            end = NO_ACCESSES
        return union(pending, end)  # the loop may run no iteration


def team_nowait_violations(body: dace.SDFG) -> list[Violation]:
    """DaCe's :func:`nowait_violations` of every state of the persistent CPU ``body`` whose doalls end without their
    implicit barrier."""
    return [
        Violation(f"edge {entry.map.label} -> {node_name(state, later)} in {state.label} ({array})", why)
        for state in body.states()
        for entry, later, array, why in nowait_violations(state)
    ]


def check_happens_before(sdfg: dace.SDFG) -> list[Violation]:
    """Every order the scheduled body ``sdfg`` lacks: between streams (:func:`stream_violations`), and a grid barrier
    between conflicting stages of a persistent kernel. Empty: every race is ordered."""
    found = stream_violations(sdfg)
    for body, device, nowait in persistent_bodies(sdfg):
        check = BarrierCheck(device, nowait)
        check.walk(body, NO_ACCESSES)
        found += check.found
        if device is dtypes.DeviceType.CPU and nowait:
            found += team_nowait_violations(body)
    return found


def violations_text(found: Sequence[Violation]) -> str:
    return "; ".join(v.text() for v in found)
