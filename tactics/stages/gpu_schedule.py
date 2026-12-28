# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The schedule of a GPU kernel's doalls, as ``set-schedule-gpu`` chooses it: the kernel's own doall, or one inside
it."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from math import prod
from typing import cast

import dace
from dace import dtypes
from dace.libraries.standard.nodes.external_call import external_calls
from dace.sdfg import nodes
from dace.sdfg.state import SDFGState

from tactics.ir.introspect import Row
from tactics.records import Name, Refusal, Refused
from tactics.stages.expand import in_doall
from tactics.stages.rewrite import MIN_TILE_SIZE


class GpuSchedule(Name):
    """The schedules ``set-schedule-gpu`` takes on a doall inside a kernel."""

    SEQUENTIAL = "sequential"
    STATIC = "static"
    DYNAMIC = "dynamic"
    GUIDED = "guided"


class GpuRole(Name):
    """What a doall of a GPU kernel's body is: the kernel doall, or one directly inside it."""

    KERNEL = "kernel"
    INNER = "inner"


#: The schedules of a doall inside a kernel as DaCe schedules. ``guided`` is the dynamic queue with batches that halve
#: (the map's ``omp_schedule``).
GPU_INNER_SCHEDULES = {
    GpuSchedule.SEQUENTIAL: dtypes.ScheduleType.Sequential,
    GpuSchedule.STATIC: dtypes.ScheduleType.GPU_ThreadBlock,
    GpuSchedule.DYNAMIC: dtypes.ScheduleType.GPU_ThreadBlock_Dynamic,
    GpuSchedule.GUIDED: dtypes.ScheduleType.GPU_ThreadBlock_Dynamic,
}
#: The schedules of ``set-schedule-gpu`` that run a shared queue and take a ``chunk``.
GPU_QUEUE_SCHEDULES = (GpuSchedule.DYNAMIC, GpuSchedule.GUIDED)
#: The most threads a block has on every GPU Tactics targets.
MAX_BLOCK_THREADS = 1024
#: Dimensions of a GPU thread block: a shorter block reads as CUDA reads dim3, the missing sizes 1.
MAX_BLOCK_DIMS = 3
#: The smallest chunk a queued GPU schedule takes in one round: 0 takes a whole range.
MIN_QUEUE_CHUNK = 0


@dataclass(frozen=True, slots=True)
class GpuChoice:
    """What ``set-schedule-gpu`` chose for one doall: the thread block of a kernel doall, or the schedule of a doall
    inside one. The session keeps it per kernel and sets it after every placement, which resets both."""

    block: tuple[int, ...] = ()
    schedule: GpuSchedule = GpuSchedule.SEQUENTIAL
    #: For a queue schedule, how many round widths a block or warp takes from a range at once. 0 takes all of it.
    chunk: int = 0

    def text(self) -> str:
        if self.block:
            return f"block={list(self.block)}"
        return f"{self.schedule}, chunk={self.chunk}" if self.chunk else self.schedule


def gpu_role(state: SDFGState, entry: nodes.MapEntry) -> GpuRole | None:
    """``kernel`` for an outermost doall of a GPU kernel's body, ``inner`` for a doall directly inside one, else
    ``None``: deeper doalls run in order on each thread."""
    if in_doall(entry, state):
        outer = state.entry_node(entry)
        if isinstance(outer, nodes.MapEntry) and not in_doall(outer, state):
            return GpuRole.INNER
        return None
    return GpuRole.KERNEL


def plan_set_schedule_gpu(
    row: Row, block: Sequence[int], schedule: str | None, chosen: Mapping[str, GpuChoice], chunk: int | None = None
) -> GpuChoice | Refused:
    """The choice ``set-schedule-gpu`` makes for the doall ``row`` of a GPU kernel's body, given what the kernel's
    other doalls hold (``chosen``, by label), or why it is refused. DaCe's GPU code generator takes a kernel's thread
    block either from the kernel doall or from the doalls its threads share, never both. A dynamic doall's block size
    comes from DaCe's configuration (``compiler.cuda.dynamic_map_block_size``), and static and dynamic doalls cannot
    share a kernel."""
    entry, state = row.doall()
    label, role = entry.map.label, gpu_role(state, entry)
    if role is None:
        return Refused(
            f"{label} runs inside a doall inside the kernel, in order on each thread; set-schedule-gpu takes the kernel "
            "doall or a doall directly inside it.",
            Refusal.WRONG_ROW_KIND,
        )
    if role is GpuRole.KERNEL:
        if chunk is not None:
            return Refused(
                f"{entry.map.label} is the kernel doall: chunk goes with a queue schedule.", Refusal.ARGUMENT
            )
        return kernel_doall_choice(entry, state, block, schedule, chosen)
    return inner_doall_choice(entry, state, block, schedule, chosen, chunk)


def kernel_doall_choice(
    entry: nodes.MapEntry,
    state: SDFGState,
    block: Sequence[int],
    schedule: str | None,
    chosen: Mapping[str, GpuChoice],
) -> GpuChoice | Refused:
    """:func:`plan_set_schedule_gpu` on a kernel doall: a thread block, unless a doall inside it shares the threads."""
    label = entry.map.label
    inner = [
        other.map.label
        for other in state.scope_children()[entry]
        if isinstance(other, nodes.MapEntry)
        and chosen.get(other.map.label, GpuChoice()).schedule is not GpuSchedule.SEQUENTIAL
    ]
    if schedule is not None:
        return Refused(
            f"{label} is the kernel doall: it takes block, the threads of one block; schedule goes "
            "on a doall inside it.",
            Refusal.ARGUMENT,
        )
    last = int(dace.Config.get("compiler", "cuda", "block_size_lastdim_limit"))
    if (
        not 1 <= len(block) <= MAX_BLOCK_DIMS
        or any(size < MIN_TILE_SIZE for size in block)
        or prod(block) > MAX_BLOCK_THREADS
        or (len(block) == MAX_BLOCK_DIMS and block[2] > last)
    ):
        return Refused(
            f"block takes one to three positive sizes of at most {MAX_BLOCK_THREADS} threads in all, the third of "
            f"at most {last}; not {list(block)}.",
            Refusal.ARGUMENT,
        )
    if inner:
        return Refused(
            f"{', '.join(inner)} in {label} share the block's threads, so their schedule fixes the block; set them "
            "to sequential first.",
            Refusal.ARGUMENT,
        )
    # Pad shorter block specs with 1s to match CUDA dim3 semantics.
    rank = min(len(entry.map.params), MAX_BLOCK_DIMS)
    if len(block) > rank:
        return Refused(
            f"block takes one size per dimension of {label}, at most {rank}; not {list(block)}.",
            Refusal.ARGUMENT,
        )
    return GpuChoice(block=(*block, *(1,) * (rank - len(block))))


def sibling_clash(
    entry: nodes.MapEntry, state: SDFGState, schedule: GpuSchedule, chosen: Mapping[str, GpuChoice]
) -> str | None:
    """Why ``schedule`` on ``entry`` clashes with a sibling doall in the same kernel doall: static and dynamic doalls
    cannot share a kernel. ``None`` when every sibling shares it the same way."""
    kernel = cast(nodes.MapEntry, state.entry_node(entry))
    siblings = {
        other.map.label: chosen.get(other.map.label, GpuChoice()).schedule
        for other in state.scope_children()[kernel]
        if isinstance(other, nodes.MapEntry) and other is not entry
    }
    kind = GPU_INNER_SCHEDULES[schedule]
    clash = [
        name
        for name, held in siblings.items()
        if held is not GpuSchedule.SEQUENTIAL and GPU_INNER_SCHEDULES[held] is not kind
    ]
    if not clash:
        return None
    return (
        f"{', '.join(clash)} in the same kernel is shared another way; static and dynamic doalls cannot share a kernel."
    )


def static_extent_refusal(entry: nodes.MapEntry) -> str | None:
    """Why a static inner doall ``entry`` cannot give each thread of the block one iteration: its extent is unbounded
    or above :data:`MAX_BLOCK_THREADS`. ``None`` when it fits."""
    # bounded the way DaCe sizes a thread block: min(N, (i + 1) * 32) - i * 32 is 32, its last block guarded
    extent = prod(dace.symbolic.overapproximate(size) for size in entry.map.range.size())
    if dace.symbolic.issymbolic(extent) or int(extent) > MAX_BLOCK_THREADS:
        return (
            f"a static doall gives each thread of the block one iteration, so its extent ({extent}) must be "
            f"bounded by a constant of at most {MAX_BLOCK_THREADS}; tile it first, or take dynamic."
        )
    return None


def inner_doall_choice(
    entry: nodes.MapEntry,
    state: SDFGState,
    block: Sequence[int],
    schedule: str | None,
    chosen: Mapping[str, GpuChoice],
    chunk: int | None,
) -> GpuChoice | Refused:
    """:func:`plan_set_schedule_gpu` on a doall directly inside the kernel doall: how its threads share it."""
    label = entry.map.label
    kernel = cast(nodes.MapEntry, state.entry_node(entry))
    if block:
        return Refused(f"{label} is inside the kernel doall {kernel.map.label}; block goes on that.", Refusal.ARGUMENT)
    if schedule not in GPU_INNER_SCHEDULES:
        return Refused(
            f"set-schedule-gpu takes schedule, one of {list(GPU_INNER_SCHEDULES)}, on {label}; not {schedule!r}.",
            Refusal.ARGUMENT,
        )
    shared = GpuSchedule(schedule)
    if chunk is not None and (shared not in GPU_QUEUE_SCHEDULES or chunk < MIN_QUEUE_CHUNK):
        return Refused(
            f"chunk is a number of round widths, at least 0, and goes with {' or '.join(GPU_QUEUE_SCHEDULES)}; not "
            f"chunk={chunk} with {shared}.",
            Refusal.ARGUMENT,
        )
    if shared is GpuSchedule.SEQUENTIAL:
        return GpuChoice()
    if chosen.get(kernel.map.label, GpuChoice()).block:
        return Refused(
            f"the kernel doall {kernel.map.label} has a block of its own; set-schedule-gpu takes the block from one "
            "place only. Roll that move back first.",
            Refusal.ARGUMENT,
        )
    clash = sibling_clash(entry, state, shared, chosen)
    if clash is not None:
        return Refused(clash, Refusal.ARGUMENT)
    if shared in GPU_QUEUE_SCHEDULES and len(entry.map.params) != 1:
        return Refused(f"a {shared} doall has one dimension; {label} has {len(entry.map.params)}.", Refusal.ARGUMENT)
    if shared is GpuSchedule.STATIC:
        refused = static_extent_refusal(entry)
        if refused is not None:
            return Refused(refused, Refusal.ARGUMENT)
    return GpuChoice(schedule=shared, chunk=chunk or 0)


def set_gpu_choices(sdfg: dace.SDFG, choices: Mapping[str, Mapping[str, GpuChoice]]) -> None:
    """Set the choices of ``set-schedule-gpu`` on the placed GPU kernels of ``sdfg``, by kernel name and doall label.
    A label a later move retired is skipped."""
    for ext in external_calls(sdfg):
        held = choices.get(ext.name)
        if not held or ext.schedule not in dtypes.GPU_SCHEDULES or ext.standalone_sdfg is None:
            continue
        for node, owner in ext.standalone_sdfg.all_nodes_recursive():
            if isinstance(node, nodes.MapEntry) and node.map.label in held:
                choice = held[node.map.label]
                if choice.block:
                    node.map.gpu_block_size = list(choice.block)
                elif choice.schedule is not GpuSchedule.SEQUENTIAL:
                    node.map.schedule = GPU_INNER_SCHEDULES[choice.schedule]
                    if choice.schedule in GPU_QUEUE_SCHEDULES:
                        guided = choice.schedule is GpuSchedule.GUIDED
                        node.map.omp_schedule = (
                            dtypes.OMPScheduleType.Guided if guided else dtypes.OMPScheduleType.Default
                        )
                        node.map.omp_chunk_size = choice.chunk
