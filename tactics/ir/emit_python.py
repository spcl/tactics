# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Emit an SDFG or an extracted nest as one plain Python function, the kernel's correctness oracle.

Tasklets and interstate code are already Python (:mod:`tactics.ir.python_text`). A library call stays a library call:
NumPy's, which runs the BLAS and LAPACK the reference runs (:data:`LIBRARY_CALLS`). The SDFG is a copy
:func:`tactics.ir.lower.lower` prepared. Every array is a caller-allocated buffer. A transient scalar is a local
variable."""

from __future__ import annotations

import ast
import atexit
import functools
import hashlib
import re
import shutil
import tempfile
from collections.abc import Callable, Iterable, Mapping
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import dace
import numpy as np
import sympy
from dace import data as dt
from dace import dtypes, subsets, symbolic
from dace.frontend.operations import detect_reduction_type
from dace.sdfg import nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import (
    BreakBlock,
    ConditionalBlock,
    ContinueBlock,
    ControlFlowBlock,
    ControlFlowRegion,
    LoopRegion,
    ReturnBlock,
    SDFGState,
)
from dace.sdfg.utils import dfs_topological_sort
from dace.transformation.passes.analysis.loop_analysis import innermost_loop

from tactics.ir.dace_types import strings
from tactics.ir.extract import Boundary
from tactics.ir.names import passes_through
from tactics.ir.python_text import INT_FLOOR_SOURCE, ROUND, Names, UnsupportedNest, expr, names_of, python
from tactics.paths import module_from_file

#: Reduction -> how a write-conflict resolution combines accumulator and value.
COMBINE = {
    dtypes.ReductionType.Sum: "{0} + {1}",
    dtypes.ReductionType.Product: "{0} * {1}",
    dtypes.ReductionType.Min: "np.minimum({0}, {1})",
    dtypes.ReductionType.Max: "np.maximum({0}, {1})",
}

#: Reduction -> the NumPy ufunc whose ``reduce`` is that library call.
REDUCTION_UFUNCS = {
    dtypes.ReductionType.Sum: "np.add",
    dtypes.ReductionType.Product: "np.multiply",
    dtypes.ReductionType.Min: "np.minimum",
    dtypes.ReductionType.Max: "np.maximum",
}


#: Marks the loop of a map, whose iterations are independent. A sequential loop carries no mark.
PARALLEL = "# parallel"
#: Hex digits of the source hash that name an emitted module's file.
HASH_DIGITS = 16
#: The one-trip loop a nested SDFG's early return breaks out of.
ONCE = "nested_once"


def memlet_parts(memlet: dace.Memlet) -> tuple[str, subsets.Subset | None, subsets.Subset | None]:
    """A data memlet's container, subset and other subset. DaCe annotates the subsets as possibly strings."""
    data, subset, other = memlet.data, memlet.subset, memlet.other_subset
    assert isinstance(data, str), f"memlet {memlet} moves no data"
    assert not isinstance(subset, str) and not isinstance(other, str), f"memlet {memlet} has an unparsed subset"
    return data, subset, other


def positive_as_sizes(expr: sympy.Expr) -> bool:
    """Whether ``expr`` is positive with every symbol a positive integer, as sizes are. A bare symbol such as a
    kernel size has no sign in sympy, and ``N - M`` stays unproven."""
    sizes = {s: sympy.Symbol(str(s), integer=True, positive=True) for s in expr.free_symbols}
    return expr.xreplace(sizes).is_positive is True


def scratch_arrays(sdfg: dace.SDFG) -> list[str]:
    """Transient arrays the caller must pre-allocate. A transient scalar is a local instead, and a constant of the
    program is defined in the module with its value, as the kernel's C source fixes it."""
    locals_, constants = names_of(sdfg).locals, sdfg.constants_prop.keys()
    return sorted(
        name for name, desc in sdfg.arrays.items() if desc.transient and name not in locals_ and name not in constants
    )


def index(subset: subsets.Subset) -> str:
    """A subset as a NumPy index: an integer for a single element (the axis drops), else a slice."""
    ranges: list[tuple[Any, Any, Any]] = as_range(subset).ranges
    parts: list[str] = []
    for begin, end, step in ranges:
        begin_text = symbolic.symstr(begin, cpp_mode=False)
        if symbolic.pystr_to_symbolic(end - begin) == 0:
            parts.append(begin_text)
            continue
        if not positive_as_sizes(symbolic.pystr_to_symbolic(step)):
            raise UnsupportedNest(f"subset step {step} is not provably positive; no sound NumPy slice")
        stop = symbolic.symstr(end + 1, cpp_mode=False)
        parts.append(f"{begin_text}:{stop}" if step == 1 else f"{begin_text}:{stop}:{symbolic.symstr(step)}")
    return ", ".join(parts)


def as_range(subset: subsets.Subset) -> subsets.Range:
    """``subset`` as a range. NumPy indexing needs one."""
    if not isinstance(subset, subsets.Range):
        raise UnsupportedNest(f"subset {subset} is not a range")
    return subset


def indexed_shape(subset: subsets.Subset) -> str:
    """The shape ``index(subset)`` selects, as a tuple literal: single-element axes drop, as in NumPy."""
    selected = as_range(subset)
    kept = [extent for (begin, end, step), extent in zip(selected.ranges, selected.size()) if begin != end]
    return "(" + "".join(f"{symbolic.symstr(extent, cpp_mode=False)}, " for extent in kept) + ")"


def access(scope: Scope, name: str, subset: subsets.Subset | None) -> str:
    """How the function reads or writes ``name[subset]``."""
    if name in scope.names.locals:
        return name
    whole = subsets.Range.from_array(scope.sdfg.arrays[name])
    return f"{name}[{index(subset if subset is not None else whole)}]"


def combine(wcr: str | ast.AST, target: str, value: str) -> str:
    """``target`` combined with ``value`` by a write-conflict resolution."""
    kind = detect_reduction_type(wcr)
    text = wcr if isinstance(wcr, str) else ast.unparse(wcr)
    return COMBINE[kind].format(target, value) if kind in COMBINE else f"({text})({target}, {value})"


def wcr_identity(desc: dt.Data, wcr: str | ast.AST) -> str:
    """The value a write-conflict resolution on ``desc`` leaves unchanged."""
    identity = dtypes.reduction_identity(desc.dtype, detect_reduction_type(wcr) or dtypes.ReductionType.Custom)
    if identity is None:
        raise UnsupportedNest(f"write-conflict resolution {wcr!r} has no identity to start a partial write from")
    return identity_text(identity)


@dataclass(frozen=True, slots=True)
class Scope:
    """Where emission is: the SDFG whose names are in use, and the iterators and outer names a write must not hit."""

    sdfg: dace.SDFG
    names: Names
    active: frozenset[str]
    #: What a return block emits: ``return``, or ``break`` out of the one-trip loop an inlined nested SDFG sits in.
    leave: str = "return"


def scope_of(sdfg: dace.SDFG, active: frozenset[str] = frozenset(), leave: str = "return") -> Scope:
    return Scope(sdfg, names_of(sdfg), active, leave)


def assign(scope: Scope, target: str, value: str) -> str:
    if target in scope.active:
        raise UnsupportedNest(f"assignment to {target!r} would overwrite an enclosing iterator or outer name")
    return f"{target} = {expr(value, scope.names, compiled=True)}"


def tasklet_input_lines(scope: Scope, state: SDFGState, node: nodes.Tasklet, used: set[str]) -> list[str]:
    """The reads of the connectors ``node`` still has, before its body."""
    before: list[str] = []
    for edge in state.in_edges(node):
        if edge.dst_conn not in used or edge.data.is_empty():
            continue
        value = edge.src_conn if isinstance(edge.src, nodes.Tasklet) else access(scope, *memlet_parts(edge.data)[:2])
        before.append(f"{edge.dst_conn} = {value}")
    return before


def tasklet_output_lines(
    scope: Scope, state: SDFGState, node: nodes.Tasklet, used: set[str]
) -> tuple[list[str], list[str]]:
    """The ``before`` seeds and ``after`` stores of the outputs ``node`` still has."""
    before: list[str] = []
    after: list[str] = []
    for edge in state.out_edges(node):
        if edge.src_conn not in used or edge.data.is_empty() or isinstance(edge.dst, nodes.Tasklet):
            continue
        seed, store = output_lines(scope, edge)
        before += seed
        after += store
    return before, after


def connector_types(state: SDFGState, node: nodes.Tasklet) -> dict[str, dtypes.typeclass]:
    """The dtype of each connector of ``node``: its own, else that of the container behind it."""
    declared = {**node.in_connectors, **node.out_connectors}
    types = {conn: dtype for conn, dtype in declared.items() if dtype.type is not None}
    ends = [(e.dst_conn, e.data) for e in state.in_edges(node)] + [(e.src_conn, e.data) for e in state.out_edges(node)]
    for conn, memlet in ends:
        if conn is not None and conn not in types and memlet.data is not None:
            types[conn] = state.sdfg.arrays[memlet.data].dtype
    return types


def tasklet_lines(scope: Scope, state: SDFGState, node: nodes.Tasklet) -> list[str]:
    """A tasklet's body between the reads and writes of the connectors it still has."""
    if node.code.language != dtypes.Language.Python:
        raise UnsupportedNest(f"tasklet {node.label} is {node.code.language.name}, not Python")
    body = python(node.code.as_string, scope.names, compiled=True, connectors=connector_types(state, node))
    used = {n.id for n in ast.walk(ast.parse(node.code.as_string)) if isinstance(n, ast.Name)}
    before = tasklet_input_lines(scope, state, node, used)
    seed, after = tasklet_output_lines(scope, state, node, used)
    before += seed
    return (
        [line for text in before for line in python(text, scope.names)]
        + body
        + [line for text in after for line in python(text, scope.names)]
    )


def output_lines(scope: Scope, edge: MultiConnectorEdge[dace.Memlet]) -> tuple[list[str], list[str]]:
    """What a tasklet's output ``edge`` adds before its body (the connector's start value) and after it (the store)."""
    data, subset, other = memlet_parts(edge.data)
    target = access(scope, data, subset)
    single = subset is None or not isinstance(subset, subsets.Range) or subset.num_elements() == 1
    seed: list[str] = []
    # the body writes some elements of a range, or may skip a dynamic write: start from what is there, or from the
    # identity of a write-conflict resolution, which combines with what is there after
    if edge.data.dynamic or not single:
        start = target if edge.data.wcr is None else wcr_identity(scope.sdfg.arrays[data], edge.data.wcr)
        start = start if single or edge.data.wcr is None else f"np.full_like({target}, {start})"
        seed.append(f"{edge.src_conn} = {start}")
    if not single and edge.data.wcr is None:  # a range is written through its view
        return seed, []
    value = edge.src_conn if edge.data.wcr is None else combine(edge.data.wcr, target, edge.src_conn)
    return seed, [f"{target} = {value}"]


def copy_line(scope: Scope, src: nodes.AccessNode, dst: nodes.AccessNode, memlet: dace.Memlet) -> str:
    """``dst[..] = src[..]`` for one copy. A subset missing on one side mirrors the other between equal shapes."""
    data, subset, other = memlet_parts(memlet)
    if data == src.data:
        src_sub, dst_sub = subset, other
    elif data == dst.data:
        dst_sub, src_sub = subset, other
    else:
        raise UnsupportedNest(f"copy memlet {memlet.data!r} names neither {src.data!r} nor {dst.data!r}")
    src_shape, dst_shape = scope.sdfg.arrays[src.data].shape, scope.sdfg.arrays[dst.data].shape
    if [str(d) for d in src_shape] == [str(d) for d in dst_shape]:
        src_sub, dst_sub = src_sub or dst_sub, dst_sub or src_sub
    target, value = access(scope, dst.data, dst_sub), access(scope, src.data, src_sub)
    if len(src_shape) != len(dst_shape) and dst.data not in scope.names.locals:
        # a copy between ranks moves elements in row-major order
        shape = indexed_shape(dst_sub if dst_sub is not None else subsets.Range.from_array(scope.sdfg.arrays[dst.data]))
        value = f"np.reshape({value}, {shape})"
    value = value if memlet.wcr is None else combine(memlet.wcr, target, value)
    return python(f"{target} = {value}", scope.names)[0]


def copy_lines(scope: Scope, state: SDFGState, node: nodes.AccessNode) -> list[str]:
    """Copies into ``node`` from an access node, and copies out of ``node`` through a map exit."""
    lines: list[str] = []
    for edge in state.in_edges(node):
        path = [] if edge.data.is_empty() else state.memlet_path(edge)
        # a copy leaving a map is emitted where its source is written, below
        if (
            path
            and isinstance(path[0].src, nodes.AccessNode)
            and not any(isinstance(e.src, nodes.MapExit) for e in path)
        ):
            lines.append(copy_line(scope, path[0].src, node, edge.data))
    for edge in state.out_edges(node):
        if isinstance(edge.dst, nodes.MapExit) and not edge.data.is_empty():
            last = state.memlet_path(edge)[-1].dst
            if isinstance(last, nodes.AccessNode) and not (last.data == node.data and edge.data.wcr is None):
                lines.append(copy_line(scope, node, last, edge.data))
    return lines


def indent(lines: list[str]) -> list[str]:
    return ["    " + line for line in lines] if lines else ["    pass"]


def map_lines(scope: Scope, state: SDFGState, entry: nodes.MapEntry, order: list[nodes.Node]) -> list[str]:
    """A map as nested ``for`` loops. Its dynamic range inputs are read first."""
    lines = [
        f"{e.dst_conn} = {access(scope, *memlet_parts(e.data)[:2])}"
        for e in state.in_edges(entry)
        if e.dst_conn and not e.dst_conn.startswith("IN_") and not e.data.is_empty()
    ]
    headers: list[str] = []
    for param, (begin, end, step) in zip(entry.map.params, entry.map.range.ranges):
        if param in scope.active:
            raise UnsupportedNest(f"map parameter {param!r} shadows an enclosing iterator")
        sign = sympy.sign(symbolic.pystr_to_symbolic(step))
        if sign not in (1, -1):
            raise UnsupportedNest(f"map parameter {param!r} has step {step} of undecidable sign")
        bounds = [expr(begin, scope.names), expr(end + sign, scope.names)]
        stepped = bounds if step == 1 else [*bounds, expr(step, scope.names)]
        headers.append(f"for {param} in range({', '.join(stepped)}):  {PARALLEL}")
    inner = Scope(scope.sdfg, scope.names, scope.active | set(strings(entry.map.params)))
    body = scope_lines(inner, state, entry, order)
    for header in reversed(headers):
        body = [header, *indent(body)]
    return [*python("\n".join(lines), scope.names), *body] if lines else body


def kernel_scratch(name: str, desc: dt.Data, sdfg: dace.SDFG) -> bool:
    """Whether the transient ``name`` of a nest inside ``sdfg`` is the scratch
    :func:`~tactics.ir.lower.hoist_nested_scratch` made of it at the top: a transient of the outermost SDFG with the same name, shape and type."""
    top = sdfg
    while top.parent_sdfg is not None:
        top = top.parent_sdfg
    outer = top.arrays.get(name)
    return (
        desc.transient
        and outer is not None
        and outer.transient
        and outer.dtype == desc.dtype
        and [str(d) for d in outer.shape] == [str(d) for d in desc.shape]
    )


def nest_bindings(scope: Scope, node: nodes.NestedSDFG, outer_names: AbstractSet[str]) -> dict[str, str]:
    """The symbols ``node`` binds, as expressions over ``scope``. Refused when the nest would rebind an outer name."""
    binds = {str(k): expr(v, scope.names) for k, v in node.symbol_mapping.items() if not passes_through(str(k), v)}
    private = [
        n
        for n, desc in node.sdfg.arrays.items()
        if n not in scope.sdfg.arrays and n in outer_names and not kernel_scratch(n, desc, scope.sdfg)
    ]
    if private or binds.keys() & outer_names:
        raise UnsupportedNest(
            f"nested SDFG {node.label} rebinds outer names {sorted(private or binds.keys() & outer_names)}"
        )
    return binds


def binding_lines(binds: dict[str, str]) -> list[str]:
    """``binds`` as assignments: one tuple assignment when a value reads another bound name, so all read the old."""
    reads = {str(s) for value in binds.values() for s in symbolic.pystr_to_symbolic(value).free_symbols}
    if binds.keys() & reads:
        return [f"{', '.join(binds)} = {', '.join(binds.values())}"]
    return [f"{k} = {v}" for k, v in binds.items()]


def inlined_lines(scope: Scope, node: nodes.NestedSDFG) -> list[str]:
    """A nested SDFG inlined: its symbols bound, then its body. An early return ends a one-trip loop. The body writes
    the outer arrays itself, so a write-conflict resolution on an edge leaving the nest has no effect, as in the
    compiled program."""
    inner_sdfg = node.sdfg
    outer_names = scope.active | set(scope.sdfg.arrays) | set(scope.sdfg.symbols)
    binds = nest_bindings(scope, node, outer_names)
    lines = binding_lines(binds)
    returns = [b for b in inner_sdfg.all_control_flow_blocks() if isinstance(b, ReturnBlock)]
    inner = scope_of(inner_sdfg, frozenset(outer_names | binds.keys()), "break" if returns else "return")
    body = region_lines(inner, inner_sdfg, None)
    if not returns:
        return lines + body
    if any(innermost_loop(r) is not None for r in returns) or ONCE in outer_names:
        raise UnsupportedNest(f"nested SDFG {node.label} returns from inside a loop, or {ONCE!r} is taken")
    return [*lines, f"for {ONCE} in range(1):", *indent(body)]


def read_of(scope: Scope, state: SDFGState, node: nodes.Node, connector: str) -> str:
    """What ``node`` reads through ``connector``."""
    (edge,) = state.in_edges_by_connector(node, connector)
    return access(scope, *memlet_parts(edge.data)[:2])


def write_of(scope: Scope, state: SDFGState, node: nodes.Node, connector: str) -> str:
    """What ``node`` writes through ``connector``. DaCe's expansions of most library nodes ignore a write-conflict
    resolution there, so only the spellings that combine one themselves read the edge."""
    (edge,) = state.out_edges_by_connector(node, connector)
    if edge.data.wcr is not None:
        raise UnsupportedNest(f"{type(node).__name__} {node} writes {connector!r} through {edge.data.wcr!r}")
    return access(scope, *memlet_parts(edge.data)[:2])


def transposed(text: str, flag: bool) -> str:
    return f"({text}).T" if flag else text


def cholesky_lines(scope: Scope, state: SDFGState, node: nodes.LibraryNode) -> list[str]:
    factor = f"np.linalg.cholesky({read_of(scope, state, node, '_a')})"
    return [f"{write_of(scope, state, node, '_b')} = {factor if node.lower else f'({factor}).conj().T'}"]


def matmul_lines(scope: Scope, state: SDFGState, node: nodes.LibraryNode) -> list[str]:
    """``c = alpha op(a) op(b) + beta c``. ``beta`` reads ``c`` itself, or the ``_cin`` a Gemm takes it from."""
    (out,) = state.out_edges_by_connector(node, "_c")
    target, wcr = access(scope, *memlet_parts(out.data)[:2]), out.data.wcr
    a = transposed(read_of(scope, state, node, "_a"), node.transA)
    b = transposed(read_of(scope, state, node, "_b"), node.transB)
    product = f"({node.alpha}) * np.matmul({a}, {b})"
    if str(node.beta) in ("0", "0.0"):
        return [f"{target} = {product if wcr is None else combine(wcr, target, product)}"]
    if wcr is not None:
        raise UnsupportedNest(f"{type(node).__name__} {node} adds beta * _c and combines it through {wcr!r}")
    before = read_of(scope, state, node, "_cin") if "_cin" in node.in_connectors else target
    return [f"{target} = {product} + ({node.beta}) * {before}"]


def kept_axes(subset: subsets.Subset, axes: Iterable[int]) -> tuple[int, ...]:
    """``axes`` of ``subset`` as axes of what :func:`index` selects, which drops the single-element ones."""
    ranges: list[tuple[Any, Any, Any]] = as_range(subset).ranges
    kept = [axis for axis, (begin, end, step) in enumerate(ranges) if begin != end]
    return tuple(kept.index(axis) for axis in axes if axis in kept)


def identity_text(identity: object) -> str:
    """A reduction's identity as Python: an integer stays one, so an integer reduction stays exact. An infinity is
    ``inf``, which :class:`~tactics.ir.python_text.Normalize` spells as NumPy's."""
    text = str(identity)
    return text if text.lstrip("-").isdigit() else repr(float(text))


def reduce_lines(scope: Scope, state: SDFGState, node: nodes.LibraryNode) -> list[str]:
    (edge,) = state.in_edges_by_connector(node, node.INPUT_CONNECTOR_NAME)
    data, subset, other_subset = memlet_parts(edge.data)
    arguments = [access(scope, data, subset), "axis=None"]
    if node.axes is not None:
        assert subset is not None, "a reduction over axes reads a range"
        arguments[1] = f"axis={kept_axes(subset, node.axes)}"
    if node.identity is not None:
        arguments.append(f"initial={identity_text(node.identity)}")
    ufunc = REDUCTION_UFUNCS[detect_reduction_type(node.wcr)]
    (out,) = state.out_edges_by_connector(node, node.OUTPUT_CONNECTOR_NAME)
    target, value = access(scope, *memlet_parts(out.data)[:2]), f"{ufunc}.reduce({', '.join(arguments)})"
    if node.identity is None or out.data.wcr is not None:  # DaCe reduces into what the output holds
        value = combine(node.wcr if out.data.wcr is None else out.data.wcr, target, value)
    return [f"{target} = {value}"]


def fill_lines(scope: Scope, state: SDFGState, node: nodes.LibraryNode) -> list[str]:
    connector = node.VALUE_CONNECTOR_NAME
    edges = list(state.in_edges_by_connector(node, connector))
    value = read_of(scope, state, node, connector) if edges else repr(node.value)
    return [f"{write_of(scope, state, node, node.OUTPUT_CONNECTOR_NAME)} = {value}"]


def transpose_lines(scope: Scope, state: SDFGState, node: nodes.LibraryNode) -> list[str]:
    return [f"{write_of(scope, state, node, '_out')} = np.transpose({read_of(scope, state, node, '_inp')})"]


def copy_node_lines(scope: Scope, state: SDFGState, node: nodes.LibraryNode) -> list[str]:
    value = read_of(scope, state, node, node.INPUT_CONNECTOR_NAME)
    return [f"{write_of(scope, state, node, node.OUTPUT_CONNECTOR_NAME)} = {value}"]


def fft_lines(scope: Scope, state: SDFGState, node: nodes.LibraryNode) -> list[str]:
    """NumPy's transform over the node's axes, scaled by the node's factor: the node's own transform is unnormalized in
    both directions, which ``norm="forward"`` makes of NumPy's inverse. A half spectrum's real side sets the lengths."""
    (edge,) = state.in_edges_by_connector(node, "_inp")
    data, subset, other_subset = memlet_parts(edge.data)
    assert subset is not None, "a transform reads a range"
    axes = kept_axes(subset, range(subset.dims()) if node.axes is None else node.axes)
    target = write_of(scope, state, node, "_out")
    inverse = type(node).__name__ == "IFFT"
    arguments = [access(scope, data, subset), f"axes={axes}"]
    if inverse:
        arguments.append('norm="forward"')
    if inverse and node.half_spectrum:
        arguments.append("s=(" + "".join(f"{target}.shape[{axis}], " for axis in axes) + ")")
    call = f"np.fft.{'i' if inverse else ''}{'r' if node.half_spectrum else ''}fftn({', '.join(arguments)})"
    return [f"{target} = ({node.factor}) * {call}"]


def scatter_conflict_lines(scope: Scope, state: SDFGState, node: nodes.LibraryNode) -> list[str]:
    """The node's flag as NumPy: 1 when two in-range values of the index array are equal, else 0. A negative value is
    skipped, and so is one at or past a wired ``_owner_out`` tag array's length. Unwired, the node sizes its own tags
    from ``max(idx) + 1``, a data-dependent extent the caller cannot allocate, so the pure expansion has no spelling."""
    values = read_of(scope, state, node, node.INPUT_CONNECTOR_NAME)
    mask = f"({values} >= 0)"
    owned = list(state.out_edges_by_connector(node, node.SCRATCH_CONNECTOR_NAME))
    if owned:
        mask = f"({mask} & ({values} < {write_of(scope, state, node, node.SCRATCH_CONNECTOR_NAME)}.size))"
    flag = f"np.unique(({values})[{mask}]).size != np.count_nonzero({mask})"
    return [f"{write_of(scope, state, node, node.OUTPUT_CONNECTOR_NAME)} = int({flag})"]


#: A library node type's spelling: the lines of its library call.
LIBRARY_CALLS = {
    "ScatterConflictCheck": scatter_conflict_lines,
    "Cholesky": cholesky_lines,
    "MatMul": matmul_lines,
    "Gemm": matmul_lines,
    "Transpose": transpose_lines,
    "Reduce": reduce_lines,
    "FillLibraryNode": fill_lines,
    "CopyLibraryNode": copy_node_lines,
    "FFT": fft_lines,
    "IFFT": fft_lines,
}


def spelling(node: nodes.LibraryNode) -> Callable[[Scope, SDFGState, nodes.LibraryNode], list[str]] | None:
    """How ``node`` is emitted as a library call, ``None`` when it has no such spelling."""
    if type(node).__name__ == "Reduce" and detect_reduction_type(node.wcr) not in REDUCTION_UFUNCS:
        return None
    return LIBRARY_CALLS.get(type(node).__name__)


def node_lines(scope: Scope, state: SDFGState, node: nodes.Node, order: list[nodes.Node]) -> list[str]:
    if isinstance(node, nodes.Tasklet):
        return tasklet_lines(scope, state, node)
    if isinstance(node, nodes.LibraryNode):
        lines = spelling(node)
        if lines is not None:  # a subset prints SymPy's spellings
            return [line for text in lines(scope, state, node) for line in python(text, scope.names)]
    if isinstance(node, nodes.AccessNode):
        return copy_lines(scope, state, node)
    if isinstance(node, nodes.MapEntry):
        return map_lines(scope, state, node, order)
    if isinstance(node, nodes.NestedSDFG):
        return inlined_lines(scope, node)
    if isinstance(node, nodes.MapExit):
        return []
    raise UnsupportedNest(f"{type(node).__name__} {node} is not emitted")


def scope_lines(scope: Scope, state: SDFGState, entry: nodes.MapEntry | None, order: list[nodes.Node]) -> list[str]:
    """The nodes directly inside ``entry`` (the state's top level for ``None``), in dataflow order."""
    parents = state.scope_dict()
    return [line for node in order if parents[node] is entry for line in node_lines(scope, state, node, order)]


def state_lines(scope: Scope, state: SDFGState) -> list[str]:
    return scope_lines(scope, state, None, list(dfs_topological_sort(state)))


def interstate_lines(scope: Scope, region: ControlFlowRegion, block: ControlFlowBlock) -> list[str]:
    """The assignments on the one edge entering ``block`` that carries any."""
    carrying = []
    for edge in region.in_edges(block):
        if not edge.data.is_unconditional():
            raise UnsupportedNest(f"conditional interstate edge into {block.label}: unstructured control flow")
        if edge.data.assignments:
            carrying.append(edge)
    if len(carrying) > 1:
        raise UnsupportedNest(f"{len(carrying)} interstate edges into {block.label} carry assignments")
    return [assign(scope, k, v) for edge in carrying for k, v in edge.data.assignments.items()]


def loop_lines(scope: Scope, loop: LoopRegion) -> list[str]:
    """A loop as ``while``. A do-while tests its condition at the end of the body."""
    var = loop.loop_variable
    if var and var in scope.active:
        raise UnsupportedNest(f"loop variable {var!r} shadows an enclosing iterator")
    cond = expr(loop.loop_condition.as_string, scope.names, compiled=True)
    init = [] if loop.init_statement is None else python(loop.init_statement.as_string, scope.names, compiled=True)
    update = (
        [] if loop.update_statement is None else python(loop.update_statement.as_string, scope.names, compiled=True)
    )
    continues = any(isinstance(b, ContinueBlock) and innermost_loop(b) is loop for b in loop.all_control_flow_blocks())
    if loop.inverted and continues:
        raise UnsupportedNest(f"do-while loop {loop.label} holds a continue, which would skip its exit test")
    inner = Scope(scope.sdfg, scope.names, scope.active | ({var} if var else set()))
    body = region_lines(inner, loop, None if loop.inverted else "\n".join(update))
    if not loop.inverted:
        return [*init, f"while {cond}:", *indent(body + update)]
    test = [f"if not ({cond}):", "    break"]
    return [*init, "while True:", *indent(body + (update + test if loop.update_before_condition else test + update))]


def conditional_lines(scope: Scope, block: ConditionalBlock, update: str | None) -> list[str]:
    lines: list[str] = []
    for position, (condition, branch) in enumerate(block.branches):
        if condition is None and position != len(block.branches) - 1:
            raise UnsupportedNest(f"conditional {block.label} has an unconditional branch before its last")
        keyword = "else" if condition is None else ("if" if position == 0 else "elif")
        test = "" if condition is None else " " + expr(condition.as_string, scope.names, compiled=True)
        lines += [f"{keyword}{test}:", *indent(region_lines(scope, branch, update))]
    return lines


def block_lines(scope: Scope, block: ControlFlowBlock, update: str | None) -> list[str]:
    if isinstance(block, SDFGState):
        return state_lines(scope, block)
    if isinstance(block, LoopRegion):
        return loop_lines(scope, block)
    if isinstance(block, ConditionalBlock):
        return conditional_lines(scope, block, update)
    if isinstance(block, BreakBlock):
        return ["break"]
    if isinstance(block, ContinueBlock):
        return [*([] if update is None else update.splitlines()), "continue"]
    if isinstance(block, ReturnBlock):
        return [scope.leave]
    if isinstance(block, ControlFlowRegion):
        return region_lines(scope, block, update)
    raise UnsupportedNest(f"control-flow block {type(block).__name__} is not emitted")


def region_lines(scope: Scope, region: ControlFlowRegion, update: str | None) -> list[str]:
    """Every block of ``region`` in execution order. ``update`` is the enclosing loop's, run before a continue."""
    lines: list[str] = []
    for block in dfs_topological_sort(region, [region.start_block]):
        lines += interstate_lines(scope, region, block) + block_lines(scope, block, update)
    return lines


def constant_line(name: str, value: object) -> str:
    """``name = value`` for one program constant, an array with its element type."""
    if isinstance(value, np.ndarray):
        elements = expr(repr(value.tolist()), Names(frozenset(), frozenset()))
        return f"{name} = np.array({elements}, dtype=np.{value.dtype.name})"
    return f"{name} = {expr(repr(value), Names(frozenset(), frozenset()))}"


def module(fn_name: str, args: list[str], body: list[str], constants: Mapping[str, object] | None = None) -> str:
    """The standalone module defining ``fn_name(args)`` with ``body``, the program ``constants`` it reads defined
    before it. Refuses code Python rejects."""
    function = "\n".join([f"def {fn_name}({', '.join(args)}):", *indent(body)])
    if constants:
        function = "\n".join(constant_line(name, value) for name, value in constants.items()) + "\n\n\n" + function
    imports = "import math\n\nimport numpy as np\n" if re.search(r"\bmath\.", function) else "import numpy as np\n"
    # a DaCe precondition guard calls abort()
    guard = f"\n\n{INT_FLOOR_SOURCE}" if "int_floor(" in function else ""
    guard += "\n\ndef abort():\n    raise RuntimeError('DaCe precondition violated')\n" if "abort(" in function else ""
    if f"{ROUND}(" in function:
        guard += f"\n\ndef {ROUND}(x):\n    whole = np.trunc(x)\n    return whole + np.copysign(np.abs(x - whole) >= 0.5, x)\n"
    source = f"{imports}{guard}\n\n{function}\n"
    try:
        compile(source, fn_name, "exec")
    except SyntaxError as exc:
        raise UnsupportedNest(f"emitted {fn_name} is not valid Python: {exc}") from exc
    return source


def render(fn_name: str, args: list[str], sdfg: dace.SDFG) -> str:
    """The module defining ``fn_name(args)`` over a lowered ``sdfg``. A constant of the program it reads is defined
    in the module with its value, as the kernel's C source fixes it, never taken as an argument."""
    constants = {name: value for name, (prop, value) in sdfg.constants_prop.items() if name not in args}
    return module(fn_name, args, region_lines(scope_of(sdfg), sdfg, None), constants)


def map_python(state: SDFGState, entry: nodes.MapEntry, body_only: bool = False) -> list[str]:
    """One map of a lowered SDFG as ``for`` loops, or only what one iteration computes."""
    params = frozenset(strings(entry.map.params))
    scope = Scope(state.sdfg, names_of(state.sdfg), params if body_only else frozenset())
    order = list(dfs_topological_sort(state))
    return scope_lines(scope, state, entry, order) if body_only else map_lines(scope, state, entry, order)


# extracted nests


def kernel_arrays(boundary: Boundary, sdfg: dace.SDFG, scratch: bool = True) -> list[str]:
    """Array arguments in signature order: inputs, further outputs, then scratch, since a kernel allocates nothing.
    Without ``scratch`` for a kernel that allocates its own (:class:`~tactics.ir.lower.RuntimeSizedScratch`)."""
    names = list(boundary.inputs) + [o for o in boundary.outputs if o not in boundary.inputs]
    return names + [s for s in scratch_arrays(sdfg) if s not in names] if scratch else names


def kernel_args(boundary: Boundary, arrays: list[str]) -> list[str]:
    """Every argument in signature order: :func:`kernel_arrays`, then the symbols."""
    return [*arrays, *(s for s in boundary.symbols if s not in arrays)]


@functools.lru_cache(maxsize=1, typed=True)
def emitted_dir() -> Path:
    """Process-lifetime directory of emitted sources: ``linecache`` reads a traceback's source lazily."""
    path = Path(tempfile.mkdtemp(prefix="tactics-emitted-"))
    atexit.register(shutil.rmtree, path, ignore_errors=True)
    return path


def load_emitted(source: str, name: str) -> ModuleType:
    """Import emitted ``source`` as a module. The file name hashes the source, since bytecode caching keys on mtime."""
    path = emitted_dir() / f"{name}_{hashlib.sha256(source.encode()).hexdigest()[:HASH_DIGITS]}.py"
    path.write_text(source)
    return module_from_file(f"tactics_emitted.{name}", path)
