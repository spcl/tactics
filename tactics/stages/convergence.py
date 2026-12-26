# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``exit-on-convergence``: a sequential loop stops once the state it carries no longer changes.

``for t: B`` becomes ``for t: before = watch; B; if nothing in watch differs from before: break``. With ``every`` k,
the copy and the test run in each k-th iteration only, and both compare the two ends of that one iteration.

The exit is proven when, without a tolerance, the watched containers hold everything one iteration hands to the next
and the body reads neither the loop counter nor a symbol the last iteration assigned: every later iteration then
repeats this one. Elements are compared with ``==``. A NaN never equals itself, so it always counts as moved. A state
0.0 counts as equal to -0.0: DaCe builds with ``-fno-signed-zeros``, so no program can rely on the sign of a zero."""

from __future__ import annotations

import ast
import copy
import math
import re
from collections.abc import Iterator
from typing import cast

import dace
import numpy as np
from dace import data, dtypes, subsets, symbolic
from dace.libraries.standard.helper import GPU_RESIDENT_STORAGES
from dace.libraries.standard.nodes.external_call import ExternalCall
from dace.memlet import Memlet
from dace.properties import CodeBlock, ListProperty, Property, make_properties
from dace.sdfg import graph as gr
from dace.sdfg import nodes
from dace.sdfg import utils as sdutil
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import ConditionalBlock, ControlFlowBlock, ControlFlowRegion, LoopRegion, SDFGState
from dace.transformation import transformation as xf
from dace.transformation.interstate.loop_to_map import read_before_written, symbols_assigned_before_use
from dace.transformation.passes.analysis import loop_analysis
from dace.transformation.transformation import explicit_cf_compatible
from ordered_set import OrderedSet

from tactics.records import Refusal, Refused
from tactics.stages.early_exit import add_exit, loop_exit_refusal

#: The flag an exit reduces into. A loop whose body breaks on such a flag has this exit already.
MOVED = "converged_moved"
#: The prefix of the copy of a watched container, taken before the body runs.
BEFORE = "converged_before_"


def written(loop: LoopRegion) -> OrderedSet[str]:
    return OrderedSet(sorted(loop.read_and_write_sets()[1]))


def adds_onto_output(edge: MultiConnectorEdge[Memlet]) -> bool:
    """Whether what ``edge`` writes may be added onto what was there, which no read of the container shows."""
    if edge.data.wcr is not None:
        return True
    if isinstance(edge.src, ExternalCall):  # a kernel: what its body does, and without a body it may do anything
        body = edge.src.standalone_sdfg
        return body is None or any(
            isinstance(inner.data, Memlet) and adds_onto_output(inner) for inner, _ in body.all_edges_recursive()
        )
    return isinstance(edge.src, nodes.LibraryNode) and edge.src.folds_onto_output()


def accumulations(loop: LoopRegion) -> list[tuple[SDFGState, MultiConnectorEdge[Memlet]]]:
    """Where the body adds onto a container of ``loop``'s SDFG: through a WCR edge, or as the output of a library node
    that folds onto it (a contraction with a ``beta``, a reduction without an identity) or a kernel that may. Each as a
    state of that SDFG and the edge into the access node written."""
    found: dict[tuple[SDFGState, nodes.Node], MultiConnectorEdge[Memlet]] = {}
    for edge, state in loop.all_edges_recursive():
        if not isinstance(state, SDFGState) or not isinstance(edge.data, Memlet):
            continue
        if not adds_onto_output(edge):
            continue
        last = state.memlet_path(edge)[-1]
        while state.sdfg is not loop.sdfg and isinstance(last.dst, nodes.AccessNode):
            node, parent = state.sdfg.parent_nsdfg_node, state.sdfg.parent
            assert node is not None and isinstance(parent, SDFGState), "a nested SDFG has its node in a state"
            out = [other for other in parent.out_edges(node) if other.src_conn == last.dst.data]
            if not out:  # the nested SDFG's own temporary, which the loop's SDFG does not see
                break
            state, last = parent, parent.memlet_path(out[0])[-1]
        if state.sdfg is loop.sdfg and isinstance(last.dst, nodes.AccessNode):
            found[state, last.dst] = last
    return [(state, edge) for (state, _), edge in found.items()]


def with_reads_of_accumulations(loop: LoopRegion) -> LoopRegion:
    """A copy of ``loop`` in which each addition onto a container reads it first, after what the state writes to it
    before. :func:`read_before_written` sees reads only, and then judges whether the body set the container itself."""
    sdfg = loop.sdfg
    twin = copy.deepcopy(sdfg)
    blocks = list(sdfg.all_control_flow_blocks())
    twins = list(twin.all_control_flow_blocks())
    for state, edge in accumulations(loop):
        where = twins[blocks.index(state)]
        assert isinstance(where, SDFGState), "a deep copy keeps the order of blocks and of nodes"
        target = where.node(state.node_id(edge.dst))
        assert isinstance(target, nodes.AccessNode)
        subset = edge.data.get_dst_subset(edge, state) or subsets.Range.from_array(sdfg.arrays[target.data])
        read = where.add_access(target.data)
        task = where.add_tasklet("converged_read", {"_in"}, {}, "")
        where.add_edge(read, None, task, "_in", Memlet(data=target.data, subset=copy.deepcopy(subset)))
        earlier = [n for n in where.data_nodes() if n.data == target.data and n is not target and n is not read]
        for node in earlier:
            if target in where.bfs_nodes(node):
                where.add_nedge(node, read, Memlet())
        scope = where.entry_node(target) if where.in_degree(target) else None
        if scope is not None:
            where.add_nedge(scope, read, Memlet())
            where.add_nedge(task, where.exit_node(scope), Memlet())
    found = twins[blocks.index(loop)]
    assert isinstance(found, LoopRegion)
    return found


def carried(loop: LoopRegion) -> OrderedSet[str]:
    """The containers one iteration of ``loop`` hands to the next."""
    if not accumulations(loop):
        return cast("OrderedSet[str]", read_before_written(loop, written(loop)))
    return cast("OrderedSet[str]", read_before_written(with_reads_of_accumulations(loop), written(loop)))


def body_blocks(region: ControlFlowRegion) -> Iterator[ControlFlowBlock]:
    """The blocks of ``region``'s body, those in its conditionals included, those of loops inside it left out."""
    for block in region.nodes():
        yield block
        if isinstance(block, ConditionalBlock):
            for _, branch in block.branches:
                yield from body_blocks(branch)
        elif isinstance(block, ControlFlowRegion) and not isinstance(block, LoopRegion):
            yield from body_blocks(block)


def has_convergence_exit(loop: LoopRegion) -> bool:
    return any(
        name.startswith(MOVED)
        for block in body_blocks(loop)
        if isinstance(block, ConditionalBlock)
        for condition, _ in block.branches
        if condition is not None
        for name in condition.get_free_symbols()
    )


def assigned_symbols(loop: LoopRegion) -> OrderedSet[str]:
    """The symbols an iteration of ``loop`` gives a value: its counter, those of its edges and of loops inside it."""
    found = OrderedSet([loop.loop_variable] if loop.loop_variable else [])
    for edge in loop.all_interstate_edges():
        found.update(list(edge.data.assignments))
    for region in loop.all_control_flow_regions():
        if isinstance(region, LoopRegion) and region.loop_variable:
            found.add(region.loop_variable)
    return found


def body_symbols(loop: LoopRegion) -> set[str]:
    """What the body of ``loop`` reads by name: in its blocks, nested SDFGs' symbol mappings included, and on its
    interstate edges. The loop's own header is no part of it. Every word of a tasklet that is not Python counts, since
    DaCe finds a loop counter in none."""
    found = {str(name) for block in loop.nodes() for name in block.used_symbols(all_symbols=True)}
    for node, _ in loop.all_nodes_recursive():
        if isinstance(node, nodes.Tasklet) and node.code.language is not dtypes.Language.Python:
            found |= set(re.findall(r"\w+", node.code.as_string))
    return found | {str(name) for edge in loop.edges() for name in edge.data.free_symbols}


def number_of_iteration(loop: LoopRegion) -> str | None:
    """How many iterations of ``loop`` ran before this one, as an expression, or ``None`` for a loop that does not
    count in steps of 1 from a start that stays."""
    start, stride = loop_analysis.get_init_assignment(loop), loop_analysis.get_loop_stride(loop)
    if not loop.loop_variable or start is None or stride not in (1, -1):
        return None
    if {str(name) for name in start.free_symbols} & set(assigned_symbols(loop)):
        return None
    return str(symbolic.symstr(symbolic.simplify(stride * (symbolic.pystr_to_symbolic(loop.loop_variable) - start))))


@make_properties
@explicit_cf_compatible
class ExitOnConvergence(xf.MultiStateTransformation):  # type: ignore[misc]  # DaCe is untyped to mypy
    """A sequential loop breaks after an iteration that left ``watch`` as it found it (see the module's docstring)."""

    loop = xf.PatternNode(LoopRegion)

    watch = ListProperty(element_type=str, desc="Containers compared. Empty: everything the loop carries")
    tolerance = Property(
        dtype=float,
        default=None,
        allow_none=True,
        desc="Largest change of one element that counts as none. None: elements must be equal",
    )
    every = Property(dtype=int, default=1, desc="Compare in each every-th iteration only")

    @classmethod
    def expressions(cls) -> list[gr.SubgraphView]:
        return [sdutil.node_path_graph(cls.loop)]

    def can_be_applied(
        self, graph: ControlFlowRegion, expr_index: int, sdfg: dace.SDFG, permissive: bool = False
    ) -> bool:
        return self.refusal() is None

    def watched(self) -> OrderedSet[str]:
        return OrderedSet(self.watch) if self.watch else carried(self.loop)

    def loop_refusal(self) -> Refused | None:
        """Why the loop takes no convergence exit, whatever the arguments."""
        loop: LoopRegion = self.loop
        refused = loop_exit_refusal(loop)
        if refused is not None:
            return refused
        ordered = loop_analysis.ordered_side_effects(loop)
        if ordered:
            return Refused(
                f"{loop.label} holds {ordered[0]}, whose side effects the skipped iterations would not have.",
                Refusal.EFFECTS,
            )
        if has_convergence_exit(loop):
            return Refused(f"{loop.label} exits on convergence already.", Refusal.ARGUMENT)
        if not carried(loop):
            return Refused(f"{loop.label} carries no container from one iteration to the next.", Refusal.WRONG_ROW_KIND)
        return None

    def refusal(self) -> Refused | None:
        """Why the loop takes no exit with these arguments, or ``None``."""
        loop: LoopRegion = self.loop
        if self.every < 1:
            return Refused(f"every is a number of iterations, 1 or more, got {self.every}.", Refusal.ARGUMENT)
        if self.tolerance is not None and not (math.isfinite(self.tolerance) and self.tolerance >= 0):
            return Refused(f"tolerance is a finite bound, 0 or more, got {self.tolerance}.", Refusal.ARGUMENT)
        refused = self.loop_refusal()
        if refused is not None:
            return refused
        if self.every > 1 and number_of_iteration(loop) is None:
            return Refused(
                f"{loop.label} does not count in steps of 1 from a fixed start, so no iteration is every "
                f"{self.every}th. Leave every at 1.",
                Refusal.WRONG_ROW_KIND,
            )
        sdfg, out, assigned = loop.sdfg, written(loop), assigned_symbols(loop)
        for name in self.watched():
            desc = sdfg.arrays.get(name)
            if desc is None:
                return Refused(f"containers: {name} is no array or scalar here.", Refusal.ARGUMENT)
            if type(desc) not in (data.Array, data.Scalar) or not issubclass(desc.dtype.type, (np.number, np.bool_)):
                return Refused(
                    f"containers: {name} is a {type(desc).__name__} of {desc.dtype}. Only numeric arrays and scalars "
                    "are compared.",
                    Refusal.ARGUMENT,
                )
            if name not in out:
                return Refused(f"containers: {loop.label} does not write {name}.", Refusal.ARGUMENT)
            if desc.storage in GPU_RESIDENT_STORAGES:
                return Refused(f"containers: {name} lives in GPU memory ({desc.storage.name}).", Refusal.ARGUMENT)
            moving = sorted({str(symbol) for symbol in desc.free_symbols} & set(assigned))
            if moving:
                return Refused(
                    f"containers: the shape of {name} depends on {', '.join(moving)}, which the loop assigns.",
                    Refusal.DEPENDENCE,
                )
        return None

    def unproven(self) -> str | None:
        """Why the exit may leave out iterations that would change something, or ``None`` when it is proven."""
        loop: LoopRegion = self.loop
        if self.tolerance is not None:
            return "with a tolerance the elements may still move, and later iterations may move them further"
        missing = carried(loop) - self.watched()
        if missing:
            return f"one iteration hands {', '.join(missing)} to the next, which containers leaves out"
        if loop.loop_variable and loop.loop_variable in body_symbols(loop):
            return f"the body reads the loop counter {loop.loop_variable}"
        if symbols_assigned_before_use(loop, loop.loop_variable or "") is None:
            return "one iteration hands a symbol to the next"
        return None

    def apply(self, graph: ControlFlowRegion, sdfg: dace.SDFG) -> None:
        loop: LoopRegion = self.loop
        sdfg = loop.sdfg
        watch = self.watched()
        start = loop.start_block
        (end,) = [block for block in loop.nodes() if loop.out_degree(block) == 0]
        moved, _ = sdfg.add_array(
            MOVED, [1], dace.int32, transient=True, find_new_name=True, lifetime=dtypes.AllocationLifetime.SDFG
        )

        keep = SDFGState("converged_keep", sdfg=sdfg)
        copies: dict[str, str] = {}
        at_entry = {str(name) for name in sdfg.free_symbols} | set(sdfg.constants)
        for name in watch:
            desc = sdfg.arrays[name]
            fits = {str(symbol) for symbol in desc.free_symbols} <= at_entry
            lifetime = dtypes.AllocationLifetime.SDFG if fits else dtypes.AllocationLifetime.Scope
            if isinstance(desc, data.Scalar):
                copies[name], _ = sdfg.add_scalar(
                    BEFORE + name, desc.dtype, transient=True, find_new_name=True, lifetime=lifetime
                )
            else:
                copies[name], _ = sdfg.add_transient(
                    BEFORE + name, desc.shape, desc.dtype, find_new_name=True, lifetime=lifetime
                )
        zero = SDFGState("converged_zero", sdfg=sdfg)
        compare = SDFGState("converged_compare", sdfg=sdfg)

        # the states join the graph first: building their maps looks the containers up through the SDFG
        if self.every == 1:
            loop.add_node(keep, is_start_block=True, ensure_unique_name=True)
            loop.add_edge(keep, start, dace.InterstateEdge())
            checked: ControlFlowRegion = loop
            loop.add_node(zero, ensure_unique_name=True)
            loop.add_edge(end, zero, dace.InterstateEdge())
        else:
            due = f"(({number_of_iteration(loop)}) % {self.every}) == {self.every - 1}"
            snapshot, kept = self.guarded("converged_snapshot", due, sdfg)
            loop.add_node(snapshot, is_start_block=True, ensure_unique_name=True)
            loop.add_edge(snapshot, start, dace.InterstateEdge())
            kept.add_node(keep, is_start_block=True, ensure_unique_name=True)
            test, checked = self.guarded("converged_check", due, sdfg)
            loop.add_node(test, ensure_unique_name=True)
            loop.add_edge(end, test, dace.InterstateEdge())
            checked.add_node(zero, is_start_block=True, ensure_unique_name=True)
        checked.add_node(compare, ensure_unique_name=True)
        checked.add_edge(zero, compare, dace.InterstateEdge())

        clear = zero.add_tasklet("converged_clear", {}, {"_moved"}, "_moved = 0")
        zero.add_edge(clear, "_moved", zero.add_write(moved), None, Memlet(f"{moved}[0]"))
        flag = compare.add_write(moved)
        for name in watch:
            keep.add_nedge(
                keep.add_read(name), keep.add_write(copies[name]), Memlet.from_array(name, sdfg.arrays[name])
            )
            self.compare_elements(compare, name, copies[name], moved, flag)
        add_exit(checked, ast.parse(f"{moved}[0] == 0", mode="eval").body, label="converged_exit")
        sdutil.set_nested_sdfg_parent_references(sdfg.root_sdfg)
        sdfg.root_sdfg.reset_cfg_list()

    def guarded(self, label: str, condition: str, sdfg: dace.SDFG) -> tuple[ConditionalBlock, ControlFlowRegion]:
        """An ``if condition`` block and the region it runs."""
        block = ConditionalBlock(label, sdfg=sdfg)
        branch = ControlFlowRegion(f"{label}_taken", sdfg=sdfg)
        block.add_branch(CodeBlock(condition), branch)
        return block, branch

    def compare_elements(self, state: SDFGState, name: str, before: str, moved: str, flag: nodes.AccessNode) -> None:
        """Reduce into ``moved`` whether an element of ``name`` differs from ``before``. A flag and no largest
        difference, in which a NaN could vanish."""
        desc = state.sdfg.arrays[name]
        if self.tolerance is None:
            same = "_now == _before"
        else:
            # without abs: unsigned differences wrap. Equal infinities have no difference to bound.
            gap = (
                "abs(_now - _before)"
                if desc.dtype.type in (np.complex64, np.complex128)
                else "(_now - _before if _now > _before else _before - _now)"
            )
            same = f"_now == _before or {gap} <= {self.tolerance!r}"
        code = f"_moved = 0 if {same} else 1"
        out = Memlet(f"{moved}[0]", wcr="lambda x, y: max(x, y)")
        if isinstance(desc, data.Scalar):
            task = state.add_tasklet(f"compare_{name}", {"_now", "_before"}, {"_moved"}, code)
            state.add_edge(state.add_read(name), None, task, "_now", Memlet(f"{name}[0]"))
            state.add_edge(state.add_read(before), None, task, "_before", Memlet(f"{before}[0]"))
            state.add_edge(task, "_moved", flag, None, out)
            return
        index = [f"cv{axis}" for axis in range(len(desc.shape))]
        element = ",".join(index)
        state.add_mapped_tasklet(
            f"compare_{name}",
            {i: f"0:{symbolic.symstr(extent)}" for i, extent in zip(index, desc.shape, strict=True)},
            {"_now": Memlet(f"{name}[{element}]"), "_before": Memlet(f"{before}[{element}]")},
            code,
            {"_moved": out},
            external_edges=True,
            output_nodes={moved: flag},
        )
