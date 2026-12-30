# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``cast``: an array in another element type, by FP-Arena's type change. Tactics owns the callback of relayout's
``apply_requests``, so relayout needs no FP-Arena."""

import ast
from typing import cast

import dace
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.state import SDFGState
from relayout.ops import Precision
from relayout.passes.sdfg.common import LayoutError, array_desc

__all__ = ["PRECISION_TYPES", "cast_array", "compute_halves_in_float"]

#: The element type a ``cast`` asks for, as dace has it.
PRECISION_TYPES = {
    Precision.FP64: dace.float64,
    Precision.FP32: dace.float32,
    Precision.FP16: dace.float16,
}


class HalfOperands(ast.NodeTransformer):
    """Reads each input of ``halves`` as a float32. A statement that only copies one to an output keeps it."""

    def __init__(self, halves: set[str], outputs: set[str]) -> None:
        self.halves = halves
        self.outputs = outputs

    def visit_Assign(self, node: ast.Assign) -> ast.Assign:
        copied = isinstance(node.value, ast.Name) and isinstance(node.targets[0], ast.Name)
        if not (copied and cast("ast.Name", node.targets[0]).id in self.outputs):
            node.value = self.visit(node.value)
        return node

    def visit_Call(self, node: ast.Call) -> ast.Call:
        if ast.unparse(node.func) not in {f"dace.{dtype.to_string()}" for dtype in PRECISION_TYPES.values()}:
            node.args = [self.visit(arg) for arg in node.args]
        return node

    def visit_Subscript(self, node: ast.Subscript) -> ast.expr:
        return self.in_float(node, node.value)

    def visit_Name(self, node: ast.Name) -> ast.expr:
        return self.in_float(node, node)

    def in_float(self, read: ast.Name | ast.Subscript, array: ast.expr) -> ast.expr:
        if not (isinstance(array, ast.Name) and array.id in self.halves and isinstance(read.ctx, ast.Load)):
            return read
        return ast.Call(ast.parse("dace.float32", mode="eval").body, [read], [])


def compute_halves_in_float(sdfg: dace.SDFG) -> None:
    """Make every statement of ``sdfg`` read a half as a float32: a half is only a storage type. Without it the result
    depends on the CPU's half instructions."""
    for node, state in sdfg.all_nodes_recursive():
        if not isinstance(node, nodes.Tasklet) or node.language != dace.Language.Python:
            continue
        assert isinstance(state, SDFGState)
        halves = {
            str(edge.dst_conn)
            for edge in state.in_edges(node)
            if edge.data.data is not None and state.sdfg.arrays[edge.data.data].dtype == dace.float16
        }
        if halves:
            tree = HalfOperands(halves, set(node.out_connectors)).visit(ast.parse(node.code.as_string))
            node.code = CodeBlock(ast.unparse(ast.fix_missing_locations(tree)))


def cast_array(sdfg: dace.SDFG, name: str, precision: Precision, convert: bool = True) -> str:
    """Give array ``name`` the element type of ``precision`` through FP-Arena's type change and propagation (group
    ``fparena``).

    Other floating-point arguments keep their type. Reached transients take the propagated type. A transient is cast in
    place. An argument is converted in and out through a transient, or, without ``convert``, the caller passes the new
    type. Returns the name the program now uses."""
    from fp_arena.transformations import change_and_propagate_fp_types  # the checkout group fparena

    target = PRECISION_TYPES.get(precision)
    if target is None or name not in sdfg.arrays:
        raise LayoutError(f"cast of {name!r} to {precision.value}: no such array, or no such element type in dace")
    desc = array_desc(sdfg, name)
    if desc.dtype == target:
        return name
    pins = {
        other: other_desc.dtype
        for other, other_desc in sdfg.arrays.items()
        if other != name and not other_desc.transient and other_desc.dtype in PRECISION_TYPES.values()
    }
    pins[name] = target
    argument = not desc.transient  # FP-Arena makes this descriptor the transient working copy
    change_and_propagate_fp_types(sdfg, pins, preserve_interface=convert)
    compute_halves_in_float(sdfg)
    if not argument or not convert:
        return name
    # Rename FP-Arena's transient ``fp_casted_<name>_<type>`` as the Python pass does, to a fresh name.
    internal = f"fp_casted_{name}_{target.to_string()}"
    working = cast("str", sdutil.find_new_name_avoiding_connectors(sdfg, f"{name}_{target.to_string()}"))
    sdfg.replace_dict({internal: working})
    return working
