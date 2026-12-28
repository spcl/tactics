# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tasklet code, interstate expressions and SymPy text as NumPy-flavored Python: the spelling of each name, constant and
call (:class:`Normalize`), and of an SDFG's data names (:class:`Names`)."""

from __future__ import annotations

import ast
import copy
import functools
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field

import dace
import numpy as np
from dace import data as dt
from dace import dtypes, symbolic
from dace.sdfg import nodes
from dace.sdfg.type_inference import condition_types, infer_expr_type, infer_types
from dace.sdfg.utils import dfs_topological_sort


class UnsupportedNest(Exception):
    """The program uses a construct the Python emitter does not handle."""

    __slots__ = ()


#: Math intrinsic in tasklet code -> its NumPy spelling.
NP_FUNCTIONS = {
    **{fn: fn for fn in ("sqrt", "cbrt", "exp", "exp2", "expm1", "log", "log2", "log10", "log1p", "sin", "cos")},
    **{fn: fn for fn in ("tan", "sinh", "cosh", "tanh", "floor", "ceil", "sign", "power", "abs", "arctan2")},
    **{fn: fn for fn in ("copysign", "fmin", "fmax", "hypot", "trunc", "conj", "real", "imag")},
    **{"asin": "arcsin", "acos": "arccos", "atan": "arctan", "atan2": "arctan2", "fabs": "abs", "pow": "power"},
    **{"re": "real", "im": "imag"},  # the frontend spells z.real and z.imag as SymPy's re and im
    **{"CMod": "fmod", "FtnMod": "fmod", "bitwise_invert": "invert"},  # C's truncating modulo is fmod
}
#: Constant names tasklet code may use bare (a max reduction starts at ``-inf``) -> their NumPy spelling.
NP_CONSTANTS = {"inf": "inf", "nan": "nan"}
NP_DTYPES = {name: name for name in ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64")}
NP_DTYPES |= {"float16": "float16", "float32": "float32", "float64": "float64", "bool": "bool_"}
NP_DTYPES |= {"complex64": "complex64", "complex128": "complex128", "double": "float64", "float": "float32"}
NP_DTYPES |= {f"{name}_t": name for name in ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64")}

#: SymPy function heads DaCe prints in symbolic expressions -> a Python operator.
#: ``int_floor_ni`` is DaCe's runtime ``int_floor_ni`` (dace/math.h), which rounds toward minus infinity: Python's ``//``.
BINARY_OPS = {"int_floor_ni": ast.FloorDiv, "ipow": ast.Pow}
BINARY_OPS |= {"py_floor": ast.FloorDiv, "PyFloor": ast.FloorDiv, "FtnModulo": ast.Mod}  # Fortran's MODULO floors
BINARY_OPS |= {"Mod": ast.Mod, "PyMod": ast.Mod, "py_mod": ast.Mod, "left_shift": ast.LShift, "right_shift": ast.RShift}
BINARY_OPS |= {"bitwise_and": ast.BitAnd, "bitwise_or": ast.BitOr, "bitwise_xor": ast.BitXor}
#: DaCe's ``int_floor`` is C's ``/``, which truncates toward zero (``__int_floor`` is its operator-derived variant).
TRUNCATING_DIVISIONS = frozenset({"int_floor", "__int_floor"})
#: The module's ``int_floor``: exact on integer scalars and arrays, where Python's ``//`` would floor.
INT_FLOOR_SOURCE = "def int_floor(a, b):\n    return np.sign(a) * np.sign(b) * (np.abs(a) // np.abs(b))\n"
BUILTINS = {"Min": "min", "Max": "max", "Abs": "abs"}
#: The emitted helper that rounds as ``std::round``: a half away from zero, where NumPy rounds it to even.
ROUND = "round_half_away"


def numpy_attr(name: str) -> ast.Attribute:
    return ast.Attribute(value=ast.Name(id="np", ctx=ast.Load()), attr=name, ctx=ast.Load())


@dataclass(frozen=True, slots=True)
class Names:
    """How data names of one SDFG are spelled: a transient scalar is a local, a scalar argument a 1-element buffer."""

    locals: frozenset[str]
    scalars: frozenset[str]
    #: The containers, for their offsets and dtypes.
    arrays: Mapping[str, dt.Data] = field(default_factory=dict)
    #: The dtypes of the names an expression may read, computed on demand: only a division needs them.
    types: Callable[[], Mapping[str, dtypes.typeclass]] = dict


def operand_types(sdfg: dace.SDFG) -> dict[str, dtypes.typeclass]:
    """The dtype of every container, symbol, loop variable and map parameter of ``sdfg``, as the compiled program
    declares them."""
    types: dict[str, dtypes.typeclass] = condition_types(sdfg)
    for state in sdfg.states():
        for node in dfs_topological_sort(state):  # an inner map's bounds may name an outer parameter
            if isinstance(node, nodes.MapEntry):
                types |= node.new_symbols(sdfg, state, types)
    return types


def names_of(sdfg: dace.SDFG) -> Names:
    single = {name for name, desc in sdfg.arrays.items() if isinstance(desc, dt.Scalar) or desc.total_size == 1}
    local = frozenset(name for name in single if sdfg.arrays[name].transient)
    scalars = frozenset(n for n in single - local if isinstance(sdfg.arrays[n], dt.Scalar))
    return Names(local, scalars, sdfg.arrays, functools.partial(operand_types, sdfg))


def plus(value: ast.expr, offset: object) -> ast.expr:
    return ast.BinOp(value, ast.Add(), ast.parse(symbolic.symstr(offset, cpp_mode=False), mode="eval").body)


def shifted(index: ast.expr, desc: dt.Data | None) -> ast.expr:
    """``index`` into ``desc`` moved by its offset, which DaCe adds to every index."""
    if desc is None or not isinstance(desc, dt.Array) or all(o == 0 for o in desc.offset):
        return index
    parts = index.elts if isinstance(index, ast.Tuple) else [index]
    moved: list[ast.expr] = []
    for part, offset in zip(parts, desc.offset):
        if isinstance(part, ast.Slice):
            lower, upper = (None if b is None else plus(b, offset) for b in (part.lower, part.upper))
            moved.append(ast.Slice(lower, upper, part.step))
        else:
            moved.append(plus(part, offset))
    return ast.Tuple(moved, ast.Load()) if isinstance(index, ast.Tuple) else moved[0]


#: What DaCe's type inference raises on an expression it cannot walk.
INFERENCE_FAILURES = (TypeError, SyntaxError, ValueError, KeyError, AttributeError)

#: Dtypes a Python float or complex already holds exactly, so a local of one needs no cast.
PYTHON_EXACT = frozenset({"float64", "complex128"})


def binary_call(node: ast.Call) -> ast.AST | None:
    """``node`` as a binary operator: the SymPy function heads DaCe prints in symbolic expressions."""
    name = node.func.id if isinstance(node.func, ast.Name) else ""
    if name in TRUNCATING_DIVISIONS and len(node.args) == 2:
        return ast.copy_location(
            ast.Call(func=ast.Name(id="int_floor", ctx=ast.Load()), args=node.args, keywords=[]), node
        )
    if name in BINARY_OPS and len(node.args) == 2:
        return ast.copy_location(ast.BinOp(node.args[0], BINARY_OPS[name](), node.args[1]), node)
    return None


def ceiling_call(node: ast.Call) -> ast.AST | None:
    """``node`` as a ceiling: SymPy's ``ceiling`` in a size printed into a loop bound, or ``int_ceil(a / b)``."""
    name = node.func.id if isinstance(node.func, ast.Name) else ""
    if name == "ceiling" and len(node.args) == 1:
        rounded = ast.Call(func=numpy_attr("ceil"), args=node.args, keywords=[])
        return ast.copy_location(ast.Call(func=ast.Name(id="int", ctx=ast.Load()), args=[rounded], keywords=[]), node)
    if name == "int_ceil" and len(node.args) == 2:  # ceil(a / b) == -((-a) // b)
        neg = ast.BinOp(ast.UnaryOp(ast.USub(), node.args[0]), ast.FloorDiv(), node.args[1])
        return ast.copy_location(ast.UnaryOp(ast.USub(), neg), node)
    return None


def choice_call(node: ast.Call) -> ast.AST | None:
    """``node`` as a conditional expression: ``ITE``, SymPy's name for a choice in an index or a size."""
    if not isinstance(node.func, ast.Name) or node.func.id != "ITE" or len(node.args) != 3:
        return None
    return ast.copy_location(ast.IfExp(*node.args), node)


def round_call(node: ast.Call) -> ast.AST | None:
    """``node`` as a rounding: ``round`` and ``iround`` round half away from zero, as ``std::round`` does."""
    name = node.func.id if isinstance(node.func, ast.Name) else ""
    if name in ("round", "iround") and len(node.args) == 1:
        rounded = ast.Call(func=ast.Name(id=ROUND, ctx=ast.Load()), args=node.args, keywords=[])
        whole = ast.Call(func=ast.Name(id="int", ctx=ast.Load()), args=[rounded], keywords=[])
        return ast.copy_location(whole if name == "iround" else rounded, node)
    return None


class Normalize(ast.NodeTransformer):
    """Rewrite DaCe spellings to NumPy and Python, and data names to how the emitted function holds them. With the
    dtypes of the names the code reads (``types``), it divides and takes remainders as C does. ``doubles``: a literal
    is a double as in C, where NumPy would keep ``float32 + 1.0`` a ``float32``."""

    __slots__ = ("doubles", "names", "types")
    names: Names
    types: Mapping[str, dtypes.typeclass] | None
    doubles: bool

    def __init__(
        self, names: Names, types: Mapping[str, dtypes.typeclass] | None = None, doubles: bool = False
    ) -> None:
        self.names, self.types, self.doubles = names, types, doubles

    def visit_Constant(self, node: ast.Constant) -> ast.AST:
        if not self.doubles or not isinstance(node.value, float):
            return node
        return ast.copy_location(ast.Call(func=numpy_attr("float64"), args=[node], keywords=[]), node)

    def visit_Subscript(self, node: ast.Subscript) -> ast.AST:
        base = node.value
        if isinstance(base, ast.Name) and base.id in self.names.locals:
            return ast.copy_location(ast.Name(id=base.id, ctx=node.ctx), node)
        if isinstance(base, ast.Name):  # the base is a buffer, never a scalar to index
            node.slice = shifted(self.visit(node.slice), self.names.arrays.get(base.id))
            return node
        return self.generic_visit(node)

    def integral(self, operand: ast.expr) -> bool:
        try:
            dtype = infer_expr_type(ast.unparse(operand), self.types)
        except INFERENCE_FAILURES:  # an untypeable operand is not integral
            return False
        return isinstance(dtype, dtypes.typeclass) and np.issubdtype(dtype.as_numpy_dtype(), np.integer)

    def visit_BinOp(self, node: ast.BinOp) -> ast.AST:
        if self.types is None or not isinstance(node.op, (ast.Div, ast.Mod)):
            return self.generic_visit(node)
        integral = isinstance(node.op, ast.Div) and self.integral(node.left) and self.integral(node.right)
        self.generic_visit(node)
        fmod = ast.Call(func=numpy_attr("fmod"), args=[node.left, node.right], keywords=[])
        if isinstance(node.op, ast.Mod):  # C's % truncates
            return ast.copy_location(fmod, node)
        if integral:  # C's integer / truncates; a - fmod(a, b) is a multiple of b
            return ast.copy_location(ast.BinOp(ast.BinOp(node.left, ast.Sub(), fmod), ast.FloorDiv(), node.right), node)
        return node

    def visit_AugAssign(self, node: ast.AugAssign) -> ast.AST:
        base = node.target.value if isinstance(node.target, ast.Subscript) else node.target
        local = isinstance(base, ast.Name) and base.id in self.names.locals
        if not local and (self.types is None or not isinstance(node.op, (ast.Div, ast.Mod))):
            return self.generic_visit(node)
        value = ast.BinOp(copy.deepcopy(node.target), node.op, node.value)
        for each in ast.walk(value.left):
            if isinstance(each, (ast.Name, ast.Subscript)):
                each.ctx = ast.Load()
        assigned: ast.AST = self.visit(ast.copy_location(ast.Assign(targets=[node.target], value=value), node))
        return assigned

    def visit_Assign(self, node: ast.Assign) -> ast.AST:
        literal = isinstance(node.value, ast.Constant)  # stored as it is: nothing is computed with it
        value = node.value
        self.generic_visit(node)
        if literal:
            node.value = value
        target = node.targets[0]
        name = target.id if isinstance(target, ast.Name) and len(node.targets) == 1 else ""
        if name in self.names.locals and name in self.names.arrays:  # a local is a C variable of its dtype
            dtype = np.dtype(self.names.arrays[name].dtype.as_numpy_dtype()).name
            if dtype not in PYTHON_EXACT:
                node.value = ast.Call(func=numpy_attr(dtype), args=[node.value], keywords=[])
        return node

    def visit_Name(self, node: ast.Name) -> ast.AST:
        if node.id in self.names.scalars and isinstance(node.ctx, ast.Load):
            return ast.copy_location(ast.Subscript(value=node, slice=ast.Constant(0), ctx=node.ctx), node)
        if node.id in NP_CONSTANTS and node.id not in self.names.locals and isinstance(node.ctx, ast.Load):
            return ast.copy_location(numpy_attr(NP_CONSTANTS[node.id]), node)
        return node

    def visit_Attribute(self, node: ast.Attribute) -> ast.AST:
        owner = ast.unparse(node.value)
        if owner in ("math", "dace.math") and node.attr in NP_FUNCTIONS:
            return ast.copy_location(numpy_attr(NP_FUNCTIONS[node.attr]), node)
        if owner == "dace" and node.attr in NP_DTYPES:
            return ast.copy_location(numpy_attr(NP_DTYPES[node.attr]), node)
        return self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> ast.AST:
        cast = ast.unparse(node.func).removeprefix("dace.") in NP_DTYPES
        if not (cast and all(isinstance(arg, ast.Constant) for arg in node.args)):
            self.generic_visit(node)
        elif isinstance(node.func, ast.Attribute):
            named = self.visit_Attribute(node.func)
            assert isinstance(named, ast.expr)
            node.func = named
        for spelling in (binary_call(node), ceiling_call(node), choice_call(node), round_call(node)):
            if spelling is not None:
                return spelling
        name = node.func.id if isinstance(node.func, ast.Name) else ""
        if name == "round_to_half" and len(node.args) == 1:  # NumPy rounds a double to a half once by itself
            return node.args[0]
        if name in BUILTINS:
            node.func = ast.Name(id=BUILTINS[name], ctx=ast.Load())
        elif name in NP_FUNCTIONS:
            node.func = numpy_attr(NP_FUNCTIONS[name])
        elif name in NP_DTYPES:
            node.func = numpy_attr(NP_DTYPES[name])
        return node


def c_types(
    tree: ast.AST, names: Names, connectors: Mapping[str, dtypes.typeclass] | None
) -> Mapping[str, dtypes.typeclass]:
    """The dtypes C arithmetic in ``tree`` depends on, its own locals included. Empty without a division."""
    if not any(isinstance(node, (ast.Div, ast.Mod)) for node in ast.walk(tree)):
        return {}
    types = {**names.types(), **(connectors or {})}
    try:
        return {**infer_types(tree, types), **types}
    except INFERENCE_FAILURES:  # the locals stay untyped
        return types


def python(
    code: str, names: Names, compiled: bool = False, connectors: Mapping[str, dtypes.typeclass] | None = None
) -> list[str]:
    """``code`` (statements or an expression) as emitted Python lines. ``compiled`` code (a tasklet's, an interstate
    edge's, a condition's) has C arithmetic. ``connectors`` types the connectors a tasklet still has."""
    try:
        tree = ast.parse(code.strip())
    except SyntaxError as exc:
        raise UnsupportedNest(f"not Python: {code!r}") from exc
    types = c_types(tree, names, connectors) if compiled else None
    read = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
    known = [desc.dtype for name, desc in names.arrays.items() if name in read]
    known += [dtype for name, dtype in (connectors or {}).items() if name in read]
    doubles = compiled and any(dtype in (dtypes.float16, dtypes.float32) for dtype in known)
    return ast.unparse(ast.fix_missing_locations(Normalize(names, types, doubles).visit(tree))).splitlines()


def expr(value: object, names: Names, compiled: bool = False) -> str:
    """A symbolic value or a code string as one Python expression."""
    text = value if isinstance(value, str) else symbolic.symstr(value, cpp_mode=False)
    return " ".join(python(text, names, compiled))
