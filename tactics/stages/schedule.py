# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The ``schedule`` phase of the manual synchronization mode (``TACTICS_SYNC_MODE=manual``, ``docs/phases.md``): the
agent assigns GPU streams, inserts and removes syncs, and drops the implicit barrier of a doall in a persistent CPU
kernel. Each move is an edit of a kernel's scheduled body (the SDFG its unit is rendered from), kept by the session
and applied again in order at every build, so rollback, the phase undo and a journal's replay need nothing of their own.

:func:`check_happens_before` is the static gate after every move and before every build of the manual mode:

- In a state the host issues GPU work from, two accesses of one array, one of them a write, by GPU work on two
  streams (or by stream-``s`` GPU work and the host, ``s`` > 0) are ordered only by a :class:`Sync` on a path between
  them that waits for the first's stream (``stream``) or for the device. GPU work no such sync drains in its state
  must not touch what another stream or the host touches in a state that can run after it (DaCe's
  ``StateReachability``, loops included). Stream 0 and the host are DaCe's: its
  scheduler waits for stream 0 before every host read.
- In a persistent kernel's body, two stages touching one array, one of them writing, need a grid barrier between them
  (an ``omp for`` without ``nowait`` is one), the wrap from one loop iteration into the next included.
- A ``nowait`` doall may share data with a doall after it in its state only at distance zero: the same iterations
  (same range, static schedules) and the same element at the same iteration.
"""

from __future__ import annotations

import copy
import enum
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass

import dace
from dace import dtypes, nodes
from dace.libraries.standard.nodes.sync import Sync, SyncScope
from dace.sdfg.state import ConditionalBlock, ControlFlowBlock, ControlFlowRegion, LoopRegion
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
from tactics.wire import SCHEDULE_STREAMS


class SyncMode(enum.StrEnum):
    """How streams and synchronization are made: by DaCe's scheduler, or by the agent in the ``schedule`` phase."""

    AUTO = "auto"
    MANUAL = "manual"


def checked_sync_mode(name: str) -> SyncMode:
    """``name`` as a mode; empty: ``auto``.

    :raises ValueError: ``name`` is no mode."""
    if not name:
        return SyncMode.AUTO
    if name not in tuple(SyncMode):
        raise ValueError(f"TACTICS_SYNC_MODE is {name!r}; it takes {', '.join(SyncMode)}")
    return SyncMode(name)


ASSIGN_STREAM = "assign-stream"
INSERT_SYNC = "insert-sync"
REMOVE_SYNC = "remove-sync"
MARK_NOWAIT = "mark-nowait"
#: The move kinds of the ``schedule`` phase.
SCHEDULE_KINDS = (ASSIGN_STREAM, INSERT_SYNC, REMOVE_SYNC, MARK_NOWAIT)
#: The schedule kinds whose ordering the agent asserts (``because``): the static check refuses only what it proves
#: wrong. Merged into the central registry of assumed and proved moves later (design doc, section 13).
ASSUMED_KINDS = frozenset(SCHEDULE_KINDS)
#: The ``sync`` an ``insert-sync`` takes, and the :class:`Sync` scope it adds.
SYNC_SCOPES: dict[str, SyncScope] = {"stream": SyncScope.STREAM, "device": SyncScope.DEVICE, "grid": SyncScope.GRID}


@dataclass(frozen=True, slots=True)
class ScheduleEdit:
    """One applied schedule move of kernel ``kernel``: ``label`` as the listing named it then, and ``what`` that label
    stood for, which must still hold when the edit is applied again."""

    kernel: str
    kind: str
    label: str
    what: str
    stream: int | None = None
    sync: str | None = None


@dataclass(frozen=True, slots=True)
class Violation:
    """An order the schedule lacks: ``where`` names the edge (or the pair) and the arrays, ``reason`` what is missing."""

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

    edge: object  # a MultiConnectorEdge of ``state``
    state: dace.SDFGState


@dataclass(frozen=True, slots=True)
class StageEdge:
    """Where a grid barrier can go in a persistent body: after ``after`` (before ``before``, or at the end of ``region``,
    the wrap into the next iteration of a loop)."""

    region: ControlFlowRegion
    after: ControlFlowBlock
    before: ControlFlowBlock | None


Item = Doall | SyncNode | DataEdge | StageEdge


def node_name(state: dace.SDFGState, node: nodes.Node) -> str:
    if isinstance(node, nodes.AccessNode):
        return node.data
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
            barrier = "nowait" if item.entry.map.omp_nowait else "implicit barrier"
            return f"doall {item.entry.map.label} in {item.state.label} ({where}, {barrier})"
        return f"doall {item.entry.map.label} in {item.state.label} ({where} {stream_of(item.entry)})"
    if isinstance(item, SyncNode):
        stream = f" {stream_of(item.node)}" if item.node.scope == SyncScope.STREAM else ""
        return f"{item.node.scope.value}{stream} sync {item.state.label} in {item.state.parent_graph.label}"
    if isinstance(item, DataEdge):
        edge = item.edge
        src, dst = node_name(item.state, edge.src), node_name(item.state, edge.dst)  # type: ignore[attr-defined]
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


def persistent_bodies(sdfg: dace.SDFG) -> Iterator[tuple[dace.SDFG, dtypes.DeviceType]]:
    """The bodies of the persistent kernels in ``sdfg``: the nested SDFG of a ``CPU_Persistent`` team or of a
    cooperative ``GPU_Device`` launch, with the device whose rules order its stages."""
    for node, state in sdfg.all_nodes_recursive():
        if not isinstance(node, nodes.NestedSDFG):
            continue
        entry = state.entry_node(node)
        if entry is None:
            continue
        if entry.map.schedule == dtypes.ScheduleType.CPU_Persistent:
            yield node.sdfg, dtypes.DeviceType.CPU
        elif entry.map.schedule == dtypes.ScheduleType.GPU_Device and entry.map.cooperative:
            yield node.sdfg, dtypes.DeviceType.GPU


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
                if not node.map.cooperative:
                    doalls.append(Doall(node, state, False))
                edges += [DataEdge(e, state) for e in state.out_edges(state.exit_node(node)) if not e.data.is_empty()]
            elif isinstance(node, Sync) and node.scope in (SyncScope.STREAM, SyncScope.DEVICE):
                syncs.append(SyncNode(node, state, False))
            elif isinstance(node, nodes.LibraryNode) and is_gpu_copy_or_fill_libnode(node, state.sdfg, state):
                edges += [DataEdge(e, state) for e in state.out_edges(node) if not e.data.is_empty()]
    for body, device in persistent_bodies(sdfg):
        for region in body_regions(body):
            chain = chain_of(region)
            for after, before in zip(chain, [*chain[1:], None], strict=True):
                if is_grid_sync(after):
                    (barrier,) = [n for n in after.nodes() if isinstance(n, Sync)]  # type: ignore[union-attr]
                    syncs.append(SyncNode(barrier, after, True))  # type: ignore[arg-type]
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
    """Apply ``edit`` to the scheduled body ``sdfg``; why it does not apply (nothing changed), or ``None``.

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
        case "assign-stream":
            return assign_stream(found, edit.stream)
        case "insert-sync":
            return insert_sync(found, edit.sync)
        case "remove-sync":
            return remove_sync(found)
        case "mark-nowait":
            return mark_nowait(found)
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


def insert_sync(item: Item, sync: str | None) -> Refused | None:
    """A host wait (``stream`` or ``device``) after a data edge leaving GPU work, or a grid barrier on a stage edge."""
    scope = SYNC_SCOPES.get(sync or "")
    if scope is None:
        return Refused(f"insert-sync takes sync {', '.join(SYNC_SCOPES)}, not {sync}.", Refusal.ARGUMENT)
    if isinstance(item, StageEdge):
        if scope != SyncScope.GRID:
            return Refused(
                "an edge of a persistent kernel takes sync grid: a host wait cannot run inside it.", Refusal.ARGUMENT
            )
        add_grid_sync(item.region, item.after, item.before)
        return None
    if not isinstance(item, DataEdge):
        return wrong_item(INSERT_SYNC, item, "an edge")
    if scope == SyncScope.GRID:
        return Refused(
            "sync grid orders the stages of a persistent kernel; this edge leaves a launch.", Refusal.ARGUMENT
        )
    state, edge = item.state, item.edge
    source = edge.src  # type: ignore[attr-defined]
    issuer = state.entry_node(source) if isinstance(source, nodes.MapExit) else source
    waits = Sync(f"wait_{node_name(state, source)}", scope=scope)
    state.add_node(waits)
    if scope == SyncScope.STREAM:
        # the wiring of the streams gives it the connector of this stream, as it does every stream user
        waits.gpu_stream_id = stream_of(issuer)
    after = edge.dst  # type: ignore[attr-defined]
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


def mark_nowait(item: Item) -> Refused | None:
    """Drop the implicit barrier of a worksharing doall of a persistent CPU kernel; the checker decides if it is legal."""
    if not isinstance(item, Doall) or not item.persistent:
        return wrong_item(MARK_NOWAIT, item, "a doall of a persistent CPU kernel")
    if item.entry.map.omp_nowait:
        return Refused(f"{item_text(item)} has no implicit barrier to drop.", Refusal.ARGUMENT)
    item.entry.map.omp_nowait = True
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
    """Top-level work of a host state: on GPU stream ``stream``, or on the host (``None``)."""

    first: nodes.Node
    last: nodes.Node
    stream: int | None
    reads: frozenset[str]
    writes: frozenset[str]
    name: str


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
    return reached(node, state.successors)


def ancestors(state: dace.SDFGState, node: nodes.Node) -> OrderedSet[nodes.Node]:
    return reached(node, state.predecessors)


def reached(node: nodes.Node, step: Callable[[nodes.Node], Iterable[nodes.Node]]) -> OrderedSet[nodes.Node]:
    """Every node ``step`` leads to from ``node``, transitively."""
    seen: OrderedSet[nodes.Node] = OrderedSet()
    pending = [node]
    while pending:
        for neighbour in step(pending.pop()):
            if neighbour not in seen:
                seen.add(neighbour)
                pending.append(neighbour)
    return seen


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
    """The unordered stream accesses of the states the host issues GPU work from (module docstring)."""
    found: list[Violation] = []
    undrained: list[tuple[dace.SDFGState, Op, OrderedSet[nodes.Node]]] = []
    every: list[tuple[dace.SDFGState, Op]] = []
    reach = StateReachability().apply_pass(sdfg, None)
    for state in host_states(sdfg):
        ops, waits = state_ops(state)
        behind = {wait: descendants(state, wait) for wait in waits}
        for first in ops:
            if first.stream is None:
                continue
            after = descendants(state, first.last)
            draining = [w for w in waits if w in after and waits_for(w, first.stream)]
            if not draining:
                undrained.append((state, first, after))
            for then in ops:
                shared = touches(first, then)
                if then is first or not shared or then.first not in after or not races(first, then):
                    continue
                if not any(then.first in behind[w] for w in draining):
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
    pairs no barrier separates; an existing barrier (or ``omp for`` without ``nowait``) clears what is pending."""

    __slots__ = ("found", "target")

    def __init__(self, device: dtypes.DeviceType) -> None:
        self.target = TARGETS[device]
        self.found: list[Violation] = []

    def barrier(self, block: ControlFlowBlock) -> bool:
        """Whether every thread waits at the end of ``block``: a grid barrier, or an ``omp for`` with its implicit one."""
        if is_grid_sync(block):
            return True
        return isinstance(block, dace.SDFGState) and any(
            worksharing(block, n) and not n.map.omp_nowait for n in block.nodes()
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


def nowait_violations(body: dace.SDFG) -> list[Violation]:
    """The ``nowait`` doalls of a persistent CPU ``body`` that share an array with work that can run after them in
    their state (it reads what they write, or writes what they read or write) at another element than the same
    iteration touched: no implicit barrier orders them."""
    found: list[Violation] = []
    for state in body.states():
        for entry in [n for n in state.nodes() if worksharing(state, n) and n.map.omp_nowait]:
            reads, writes = top_level_access(state, entry)
            before = ancestors(state, entry)
            for later in state.nodes():
                if later in before or later is entry or not runs_after(state, entry, later):
                    continue
                their_reads, their_writes = top_level_access(state, later)
                shared = writes & (their_reads | their_writes) | reads & their_writes
                for array in sorted(shared):
                    why = distance_zero_refusal(state, entry, later, array)
                    if why is not None:
                        where = f"edge {entry.map.label} -> {node_name(state, later)} in {state.label} ({array})"
                        found.append(Violation(where, why))
    return found


def runs_after(state: dace.SDFGState, entry: nodes.MapEntry, node: nodes.Node) -> bool:
    """Whether ``node`` is top-level work of ``state`` (no access node, no part of a scope) besides ``entry``'s."""
    return (
        state.entry_node(node) is None
        and not isinstance(node, (nodes.AccessNode, nodes.ExitNode))
        and node is not state.exit_node(entry)
    )


def top_level_access(state: dace.SDFGState, node: nodes.Node) -> tuple[frozenset[str], frozenset[str]]:
    """The arrays top-level work ``node`` (a doall by its entry) reads and writes."""
    last = state.exit_node(node) if isinstance(node, nodes.EntryNode) else node
    reads = frozenset(e.data.data for e in state.in_edges(node) if not e.data.is_empty())
    writes = frozenset(e.data.data for e in state.out_edges(last) if not e.data.is_empty())
    return reads, writes


def inner_subsets(state: dace.SDFGState, entry: nodes.MapEntry, array: str) -> list[str]:
    """The subsets of ``array`` the body of doall ``entry`` reads and writes, per iteration."""
    edges = [*state.out_edges(entry), *state.in_edges(state.exit_node(entry))]
    return [str(e.data.subset) for e in edges if e.data.data == array]


def distance_zero_refusal(state: dace.SDFGState, entry: nodes.MapEntry, later: nodes.Node, array: str) -> str | None:
    """Why ``later`` may touch ``array`` before every thread finished ``entry``'s doall, or ``None``: it is a doall over
    the same range, both static, each touching ``array`` at one element, the same one at the same iteration (distance
    zero along the doall's parameters); nothing else is provably independent."""
    if not worksharing(state, later):
        return f"{node_name(state, later)} is no doall of the same iterations: the nowait doall needs a barrier"
    first, then = entry.map, later.map  # type: ignore[union-attr]
    static = dtypes.OMPScheduleType.Static
    if first.omp_schedule != static or then.omp_schedule != static:
        return "a thread takes the same iterations of both only under static schedules"
    if len(first.params) != len(then.params) or str(first.range) != str(then.range):
        return f"{then.label} runs other iterations than {first.label}"
    renamed = {
        dace.symbolic.pystr_to_symbolic(theirs): dace.symbolic.pystr_to_symbolic(ours)
        for theirs, ours in zip(then.params, first.params, strict=True)
    }
    ours = frozenset(inner_subsets(state, entry, array))
    theirs: list[str] = []
    edges = [*state.out_edges(later), *state.in_edges(state.exit_node(later))]
    for edge in [e for e in edges if e.data.data == array]:
        subset = copy.deepcopy(edge.data.subset)
        subset.replace(renamed)
        theirs.append(str(subset))
    if len(ours) != 1 or frozenset(theirs) != ours:
        return (
            f"{then.label} touches {array}{sorted(frozenset(theirs))}, {first.label} touches {array}{sorted(ours)}: "
            "not distance zero"
        )
    return None


def check_happens_before(sdfg: dace.SDFG) -> list[Violation]:
    """Every order the scheduled body ``sdfg`` lacks (module docstring); empty: every race is ordered."""
    found = stream_violations(sdfg)
    for body, device in persistent_bodies(sdfg):
        check = BarrierCheck(device)
        check.walk(body, NO_ACCESSES)
        found += check.found
        if device is dtypes.DeviceType.CPU:
            found += nowait_violations(body)
    return found


def violations_text(found: Sequence[Violation]) -> str:
    return "; ".join(v.text() for v in found)
