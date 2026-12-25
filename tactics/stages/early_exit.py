# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``early-exit``: a sequential loop stops once a condition holds, ``for i: B`` becomes ``for i: B; if c: break``.

The condition is the agent's, over the values the body holds when an iteration ends. That the iterations it skips
change nothing beyond the task's tolerance is the agent's assumption: nothing here checks it."""

from __future__ import annotations

import ast
from collections.abc import Iterator

import dace
from dace import data
from dace.libraries.standard.helper import GPU_RESIDENT_STORAGES
from dace.libraries.standard.nodes.external_call import data_name, in_conn, out_conn
from dace.properties import CodeBlock
from dace.sdfg.state import BreakBlock, ConditionalBlock, ControlFlowRegion, LoopRegion
from ordered_set import OrderedSet

from tactics.ir.comm import comm_class
from tactics.records import Refusal, Refused

#: What a condition is made of, besides names, elements, numbers and ``abs``. No division: DaCe's C++ divides two
#: integers as C does, not as the Python it prints in the tree. No ``min`` or ``max``: DaCe compiles neither on an
#: integer and a float.
OPERATORS = (ast.And, ast.Or, ast.Not, ast.USub, ast.Add, ast.Sub, ast.Mult)
COMPARISONS = (ast.Lt, ast.LtE, ast.Gt, ast.GtE, ast.Eq, ast.NotEq)


class Unreadable(Exception):
    """The condition is no test over values the loop body holds. The message says why."""


def before(loop: LoopRegion) -> tuple[OrderedSet[str], OrderedSet[str]]:
    """The symbols and containers that have a value when an iteration of ``loop`` ends: what the program takes, and
    what the loop, the blocks before it and the loops around it assign and write."""
    sdfg = loop.sdfg
    symbols = OrderedSet([*sorted(map(str, sdfg.free_symbols)), *sdfg.constants])
    written = OrderedSet(name for name, desc in sdfg.arrays.items() if not desc.transient)
    block = loop
    while True:
        if isinstance(block, LoopRegion):
            symbols.update([block.loop_variable] if block.loop_variable else [])
        region = block.parent_graph
        if block is loop:
            symbols.update([name for edge in loop.edges() for name in edge.data.assignments])
            written.update(sorted(loop.read_and_write_sets()[1]))
        # a conditional's branch has no edges: it is entered through the conditional
        if isinstance(region, ControlFlowRegion):
            seen, todo = OrderedSet([block]), [block]
            while todo:
                for edge in region.in_edges(todo.pop()):
                    symbols.update(edge.data.assignments)
                    if edge.src not in seen:
                        seen.add(edge.src)
                        todo.append(edge.src)
                        written.update(sorted(edge.src.read_and_write_sets()[1]))
        if region is sdfg:
            return symbols, written
        block = region


def check_index(index: ast.expr, symbols: OrderedSet[str]) -> None:
    """:raises Unreadable: ``index`` is no integer expression over symbols and numbers."""
    for node in ast.walk(index):
        if isinstance(node, ast.Name) and node.id not in symbols:
            raise Unreadable(f"the index {ast.unparse(index)} reads {node.id}, which is no symbol here")
        if isinstance(node, ast.Constant) and type(node.value) is not int:
            raise Unreadable(f"the index {ast.unparse(index)} is no integer")
        if not isinstance(node, (ast.Name, ast.Constant, ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.expr_context)):
            raise Unreadable(f"the index {ast.unparse(index)} takes symbols, integers, +, - and * only")


def check_data(name: str, sdfg: dace.SDFG, written: OrderedSet[str]) -> data.Data:
    """:raises Unreadable: container ``name`` cannot be read on the host when an iteration ends."""
    held = out_conn(data_name(name))
    if name == in_conn(data_name(name)) and held in sdfg.arrays:  # the kernel's other name for one array
        raise Unreadable(f"{name} is what the kernel is called with: read {held}, which its body writes")
    desc = sdfg.arrays[name]
    if type(desc) not in (data.Scalar, data.Array):
        raise Unreadable(f"{name} is a {type(desc).__name__}, not a scalar or an array")
    if desc.storage in GPU_RESIDENT_STORAGES:
        raise Unreadable(f"{name} lives in GPU memory ({desc.storage.name}), which the host's test cannot read")
    if name not in written:
        raise Unreadable(f"{name} is a temporary nothing has written when an iteration ends")
    return desc


def check(node: ast.expr, sdfg: dace.SDFG, symbols: OrderedSet[str], written: OrderedSet[str]) -> None:
    """:raises Unreadable: ``node`` is no expression over ``symbols`` and the containers ``written``."""
    match node:
        case ast.Constant(value=bool() | int() | float()):
            return
        case ast.Name(id=name) if name in sdfg.arrays:
            if not isinstance(check_data(name, sdfg, written), data.Scalar):
                raise Unreadable(f"{name} is an array: name one element, {name}[...]")
        case ast.Name(id=name):
            if name not in symbols:
                raise Unreadable(f"{name} is no scalar, symbol or array that has a value here")
        case ast.Subscript(value=ast.Name(id=name), slice=index):
            if name not in sdfg.arrays:
                raise Unreadable(f"{name} is no array here: the tree's reads and writes name them")
            desc = check_data(name, sdfg, written)
            if isinstance(desc, data.Scalar):
                raise Unreadable(f"{name} is a scalar: write {name}, without an index")
            indices = index.elts if isinstance(index, ast.Tuple) else [index]
            if len(indices) != len(desc.shape):
                raise Unreadable(f"{ast.unparse(node)} does not name one element of {name}, of shape {desc.shape}")
            for one, extent in zip(indices, desc.shape, strict=True):
                check_index(one, symbols)
                if (
                    isinstance(one, ast.Constant)
                    and isinstance(one.value, int)
                    and isinstance(extent, int)
                    and one.value >= extent
                ):
                    raise Unreadable(f"{ast.unparse(node)} is outside {name}, of shape {desc.shape}")
        case ast.Call(func=ast.Name(id="abs"), args=[arg], keywords=[]):
            check(arg, sdfg, symbols, written)
        case ast.BoolOp(op=op, values=operands) if isinstance(op, OPERATORS):
            for operand in operands:
                check(operand, sdfg, symbols, written)
        case ast.UnaryOp(op=op, operand=operand) if isinstance(op, OPERATORS):
            check(operand, sdfg, symbols, written)
        case ast.BinOp(left=left, op=op, right=right) if isinstance(op, OPERATORS):
            check(left, sdfg, symbols, written)
            check(right, sdfg, symbols, written)
        case ast.Compare(left=left, ops=[op], comparators=[right]) if isinstance(op, COMPARISONS):
            check(left, sdfg, symbols, written)
            check(right, sdfg, symbols, written)
        case _:
            raise Unreadable(
                f"{ast.unparse(node)} is not supported: a condition takes names, elements, numbers, one comparison per "
                "pair, and, or, not, + - * and abs (no division: write x < tol * y)"
            )


def parse_condition(text: str, loop: LoopRegion) -> ast.expr:
    """``text`` as the Python expression it is.

    :raises Unreadable: it does not parse, is no test, or reads what has no value when an iteration of ``loop`` ends."""
    try:
        node = ast.parse(text.strip(), mode="eval").body
    except SyntaxError as err:
        raise Unreadable(f"it does not parse ({err.msg})") from err
    if not isinstance(node, (ast.Compare, ast.BoolOp)) and not (
        isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not)
    ):
        raise Unreadable("it is no test: write a comparison, or comparisons joined by and, or, not")
    check(node, loop.sdfg, *before(loop))
    return node


def read_after(loop: LoopRegion) -> Iterator[str]:
    """The symbols read where the program goes on after ``loop``: in the blocks that follow it, and, inside a loop, in
    every other block of that loop, which its next iteration runs."""
    block = loop
    while block is not loop.sdfg:
        region = block.parent_graph
        if isinstance(region, ControlFlowRegion):
            if isinstance(region, LoopRegion):
                for code in region.get_meta_codeblocks():
                    yield from code.get_free_symbols()
                later = [other for other in region.nodes() if other is not block]
                edges = region.edges()
            else:
                later, edges, todo = [], [], [block]
                while todo:
                    for edge in region.out_edges(todo.pop()):
                        edges.append(edge)
                        if edge.dst not in later:
                            later.append(edge.dst)
                            todo.append(edge.dst)
            for edge in edges:
                yield from map(str, edge.data.free_symbols)
            for other in later:
                yield from map(str, other.used_symbols(all_symbols=True))
        block = region


def counters(loop: LoopRegion) -> OrderedSet[str]:
    """The symbols whose value says how many iterations ran: the loop variable, and every symbol the body advances
    from its own value."""
    found = OrderedSet([loop.loop_variable] if loop.loop_variable else [])
    for edge, _ in loop.all_edges_recursive():
        if isinstance(edge.data, dace.InterstateEdge):
            assigned = edge.data.assignments.items()
            found.update([k for k, v in assigned if k in dace.symbolic.free_symbols_and_functions(v)])
    return found


def loop_exit_refusal(loop: LoopRegion) -> Refused | None:
    """Why no condition gives ``loop`` an early exit, or ``None``."""
    if any(comm_class(node) is not None for node, _ in loop.all_nodes_recursive()):
        return Refused(
            f"{loop.label} communicates: ranks leaving it at different iterations would wait for each other.",
            Refusal.COMMUNICATION,
        )
    if loop.has_continue or loop.has_return:
        return Refused(
            f"{loop.label} holds a continue or return, so a test at the end of its body would not run after every "
            "iteration.",
            Refusal.WRONG_ROW_KIND,
        )
    ends = [block for block in loop.nodes() if loop.out_degree(block) == 0]
    if len(ends) != 1 or isinstance(ends[0], BreakBlock):
        return Refused(f"{loop.label}'s body has no single end to test at.", Refusal.WRONG_ROW_KIND)
    after = set(read_after(loop))
    counted = [name for name in counters(loop) if name in after]
    if counted:
        return Refused(
            f"{loop.label}: what follows the loop reads {', '.join(counted)}, which counts the iterations that ran.",
            Refusal.DEPENDENCE,
        )
    return None


def has_exit(loop: LoopRegion, test: ast.expr) -> bool:
    """Whether a top-level block of ``loop``'s body already breaks on ``test``."""
    return any(
        condition is not None
        and len(branch.nodes()) == 1
        and isinstance(branch.nodes()[0], BreakBlock)
        and ast.dump(condition.code[0].value) == ast.dump(test)
        for block in loop.nodes()
        if isinstance(block, ConditionalBlock)
        for condition, branch in block.branches
    )


def add_exit(region: ControlFlowRegion, test: ast.expr, label: str = "early_exit") -> None:
    """``if test: break`` after the last block of ``region``, a loop's body or a part of it."""
    (end,) = [block for block in region.nodes() if region.out_degree(block) == 0]
    guard = ConditionalBlock(label, sdfg=region.sdfg)
    region.add_node(guard, ensure_unique_name=True)
    branch = ControlFlowRegion(f"{guard.label}_taken", sdfg=region.sdfg)
    guard.add_branch(CodeBlock([ast.Expr(value=test)]), branch)
    branch.add_node(BreakBlock(f"{guard.label}_break", sdfg=region.sdfg), is_start_block=True)
    region.add_edge(end, guard, dace.InterstateEdge())
    region.sdfg.root_sdfg.reset_cfg_list()
