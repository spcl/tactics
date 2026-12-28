# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The ``numerics`` moves: ``set-fp-mode`` sets the floating-point flags of every kernel, ``change-precision`` stores
one array in another type.

An argument is cast through the bench's requests. Both change results within rounding, so neither is proven.
``get_performance`` checks them against the reference."""

from collections.abc import Iterator

import dace
from dace.sdfg import nodes
from dace.sdfg.state import SDFGState
from relayout.ops import Precision

from tactics.build.flags import DEVICE_FP, FpMode
from tactics.build.toolchain import Backend
from tactics.records import Refusal, Refused
from tactics.stages.fp_arena import PRECISION_TYPES, compute_halves_in_float

#: The precisions ``change-precision`` takes, by the element type the agent writes.
DTYPES: dict[str, Precision] = {precision.element: precision for precision in PRECISION_TYPES}

#: What an applied precision move tells the agent: its result is tested, not proven.
PRECISION_WARNING = (
    "changes results within rounding: get_performance checks them against the reference; a wrong result is not kept"
)


def mixed_products(sdfg: dace.SDFG) -> list[str]:
    """The BLAS nodes whose arrays differ in element type. Such a call does not compile."""
    found = []
    for node, state in sdfg.all_nodes_recursive():
        if isinstance(node, nodes.LibraryNode) and type(node).__module__.startswith("dace.libraries.blas"):
            arrays = state.sdfg.arrays
            if len({arrays[e.data.data].dtype for e in state.all_edges(node) if not e.data.is_empty()}) > 1:
                found.append(node.label)
    return found


def fp_modes(gpu: bool) -> tuple[FpMode, ...]:
    """The modes of ``set-fp-mode``: those that every device of the target builds."""
    return tuple(mode for mode in FpMode if not gpu or mode in DEVICE_FP[Backend.CUDA])


def bindings(sdfg: dace.SDFG, name: str) -> Iterator[tuple[SDFGState, nodes.AccessNode]]:
    """Every access node of ``name`` in the states of ``sdfg`` (not of its nests)."""
    for state in sdfg.states():
        for node in state.data_nodes():
            if node.data == name:
                yield state, node


def nested_arrays(sdfg: dace.SDFG, name: str) -> Iterator[tuple[dace.SDFG, str]]:
    """Every nested SDFG ``name`` of ``sdfg`` passes into, with its name there, transitively."""
    seen: set[tuple[int, str]] = set()
    for state, node in bindings(sdfg, name):
        for edge in state.all_edges(node):
            path = state.memlet_path(edge)
            for end, conn in ((path[-1].dst, path[-1].dst_conn), (path[0].src, path[0].src_conn)):
                if isinstance(end, nodes.NestedSDFG) and conn in end.sdfg.arrays and (id(end.sdfg), conn) not in seen:
                    seen.add((id(end.sdfg), conn))
                    yield end.sdfg, conn
                    yield from nested_arrays(end.sdfg, conn)


def use_refusal(sdfg: dace.SDFG, name: str) -> str:
    """Empty when only statements use ``name``, else what else does. A copy or library call would read the old type."""
    for state, node in bindings(sdfg, name):
        for edge in state.all_edges(node):
            path = state.memlet_path(edge)
            other = path[-1].dst if path[0].src is node else path[0].src
            if isinstance(other, (nodes.Tasklet, nodes.NestedSDFG)):
                continue
            return f"{name} is copied to or read by {other.label}, not only by statements"
    for nested_sdfg, local in nested_arrays(sdfg, name):
        reason = use_refusal(nested_sdfg, local)
        if reason:
            return reason
    return ""


def precision_refusal(sdfg: dace.SDFG, container: str | None, dtype: str | None, gpu: bool) -> Refused | None:
    """Why ``change-precision`` cannot store ``container`` as ``dtype`` on the target (``gpu``), or ``None``."""
    if dtype in {precision.element for precision in Precision} - set(DTYPES):
        return Refused(
            f"Tactics cannot compute in {dtype}: it is a storage format the statements have no arithmetic for.",
            Refusal.ARGUMENT,
        )
    if gpu and dtype == "float16":
        return Refused("a GPU target has no float16: DaCe's CPF cannot emit it in CUDA or HIP.", Refusal.ARGUMENT)
    if container is None or dtype not in DTYPES:
        return Refused(f"change-precision takes container and dtype, one of {list(DTYPES)}.", Refusal.ARGUMENT)
    desc = sdfg.arrays.get(container)
    if desc is None:
        return Refused(f"the program has no array {container!r}.", Refusal.ARGUMENT)
    if desc.dtype not in PRECISION_TYPES.values():
        return Refused(f"{container} holds {desc.dtype.to_string()}, not a floating-point type.", Refusal.ARGUMENT)
    if desc.dtype == PRECISION_TYPES[DTYPES[dtype]]:
        return Refused(f"{container} is stored as {dtype} already.", Refusal.ARGUMENT)
    if not desc.transient:  # a cast request converts it, whatever reads it
        return None
    reason = use_refusal(sdfg, container)
    return Refused(reason + ".", Refusal.ARGUMENT) if reason else None


def set_precision(sdfg: dace.SDFG, container: str, precision: Precision) -> None:
    """Store ``container`` at ``precision``, in ``sdfg`` and in every nest it is passed to."""
    dtype = PRECISION_TYPES[precision]
    sdfg.arrays[container].dtype = dtype
    for nested_sdfg, local in nested_arrays(sdfg, container):
        nested_sdfg.arrays[local].dtype = dtype
    compute_halves_in_float(sdfg)


def precision_candidates(sdfg: dace.SDFG) -> list[str]:
    """The float64 arrays that may become float32: every argument, and internal arrays that only statements use."""
    return [
        name
        for name, desc in sdfg.arrays.items()
        if isinstance(desc, dace.data.Array)
        and not isinstance(desc, dace.data.View)
        and desc.dtype == dace.float64
        and (not desc.transient or not use_refusal(sdfg, name))
        and any(True for binding in bindings(sdfg, name))
    ]
