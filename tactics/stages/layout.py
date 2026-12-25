# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The bench's ``requests``: what a program asks of its arguments, as relayout's operations. ``relayout`` lays an
argument out, and ``change-precision`` casts one. The program is rewritten to work on the argument as requested
(relayout's ``apply_requests``, converting nothing), and the operations go to the bench as the submission's
``requests``: the harness converts every such argument before the call and reads the outputs back after it, as
Tactics does when it times the program."""

import copy
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, cast

import dace
import numpy as np
from dace import data
from dace.codegen.common import get_gpu_backend
from relayout.convert import from_layout, to_layout
from relayout.expr import eval_index
from relayout.layout import IndexMap
from relayout.ops import Action, ArraySpec, Operation, Requests
from relayout.passes.sdfg.apply_requests import apply_requests
from relayout.passes.single_node import unapplied
from relayout.requests import parse_operation

from tactics.stages.categories import MoveName
from tactics.stages.finalize import BenchTarget
from tactics.stages.fp_arena import cast_array

__all__ = [
    "LAYOUT_ACTIONS",
    "LOCAL_ACTIONS",
    "RELAYOUT",
    "ArgumentLayout",
    "argument_layouts",
    "argument_operation",
    "judge_refusal",
    "laid_out",
    "layout_operation",
    "local_operation",
    "locally_laid_out",
    "names_locals",
    "logical_outputs",
    "physical_inputs",
    "requests_of",
    "transposes",
]

#: The move kind, on no row, that lays an argument out. It takes ``operation``.
RELAYOUT = MoveName.RELAYOUT

#: The operations the move takes: every single-node operation relayout rewrites a program's digits for, except ``zip``
#: and ``unzip``, which change the argument list (``format``, ``distribute``, ``replicate`` and ``place`` are the
#: caller's, and ``cast`` is ``change-precision``'s).
LAYOUT_ACTIONS: tuple[Action, ...] = (
    Action.BLOCK,
    Action.UNBLOCK,
    Action.SPLIT,
    Action.UNSPLIT,
    Action.PERMUTE,
    Action.PAD,
    Action.UNPAD,
    Action.SHUFFLE,
    Action.LINEAR_SHUFFLE,
)


#: The operations the move takes on an array the program makes itself: every digit operation, and ``zip`` / ``unzip``
#: (array of structs, struct of arrays), which change no argument list there.
LOCAL_ACTIONS: tuple[Action, ...] = (*LAYOUT_ACTIONS, Action.ZIP, Action.UNZIP)


def arrays(program: dace.SDFG, transient: bool) -> dict[str, data.Array]:
    """The array containers ``program`` holds (never views), by name: the ones it makes itself when ``transient``,
    its arguments otherwise."""
    return {
        name: desc
        for name, desc in program.arrays.items()
        if isinstance(desc, data.Array) and not isinstance(desc, data.View) and desc.transient == transient
    }


def locals_of(program: dace.SDFG) -> dict[str, data.Array]:
    """The arrays the program makes itself (transients without views), by name."""
    return arrays(program, True)


def names_locals(raw: Mapping[str, object], program: dace.SDFG) -> bool:
    """Whether the operation ``raw`` names only arrays ``program`` makes itself (else it lays out arguments)."""
    try:
        op = parse_operation(dict(raw), "operation")
    except ValueError:
        return False
    existing = Requests(operations=(op,)).named() & set(program.arrays)
    return bool(existing) and existing <= set(locals_of(program))


def checked_operation(raw: Mapping[str, object], allowed: tuple[Action, ...], scope: str) -> Operation:
    """``raw`` as an operation in ``allowed``: one relayout rewrites the program for."""
    op = parse_operation(dict(raw), "operation")
    if op.action not in allowed:
        other = " (an array's type changes with change-precision)" if op.action is Action.CAST else ""
        raise ValueError(f"relayout takes one of {[a.value for a in allowed]}{scope}; not {op.action.value!r}{other}.")
    return op


def local_operation(raw: Mapping[str, object], program: dace.SDFG) -> Operation:
    """``raw`` as an operation on arrays ``program`` makes itself."""
    return checked_operation(raw, LOCAL_ACTIONS, " on an internal array")


def apply(program: dace.SDFG, operations: Sequence[Operation]) -> dace.SDFG:
    """A copy of ``program`` working on its arrays as ``operations`` lay them out: nothing is converted, since no
    caller sees the laid-out containers.

    :raises ValueError: relayout refuses ``operations`` on ``program``, with the reason."""
    requests = Requests(operations=tuple(operations))
    refusal = unapplied(requests)
    if refusal is not None:
        raise ValueError(refusal)
    laid = copy.deepcopy(program)
    apply_requests(laid, requests, convert=False, cast=cast_array)
    return laid


def locally_laid_out(program: dace.SDFG, op: Operation) -> dace.SDFG:
    """A copy of ``program`` with its own array(s) ``op`` names laid out in place: nothing is converted, since no
    caller sees them."""
    return apply(program, (op,))


def arguments(program: dace.SDFG) -> dict[str, data.Array]:
    """The program's array arguments, by name."""
    return arrays(program, False)


def layout_operation(
    raw: Mapping[str, object], program: dace.SDFG, distributed: frozenset[str] = frozenset()
) -> Operation:
    """``raw`` as a ``relayout`` operation on an argument of ``program`` (:func:`argument_operation`)."""
    return argument_operation(checked_operation(raw, LAYOUT_ACTIONS, ""), program, distributed)


def argument_operation(op: Operation, program: dace.SDFG, distributed: frozenset[str] = frozenset()) -> Operation:
    """``op``, which names an argument of ``program`` (the program before its first request), none of
    ``distributed``: the bench splits those over the ranks along their own axes, and a permutation would have to
    permute its split too (``docs/design/comm-nodes.rst``, section 6)."""
    names = set(arguments(program))
    named = Requests(operations=(op,)).named()
    if not named <= names:
        raise ValueError(
            f"a request names one of the program's array arguments {sorted(names)}; not {sorted(named - names)}."
        )
    split = sorted(named & distributed)
    if split:
        raise ValueError(f"the bench splits {split[0]} over the ranks; its layout stays the one the bench splits.")
    return op


def transposes(program: dace.SDFG, distributed: frozenset[str] = frozenset()) -> Iterator[dict[str, object]]:
    """The operations ``relayout`` may be listed with, on ``program`` before its first layout: each array argument of
    two or more dimensions with its two innermost digits swapped (what a strided read wants). Any other operation is
    the agent's to pass."""
    for name, desc in arguments(program).items():
        rank = len(desc.shape)
        if rank >= 2 and name not in distributed:
            order = [f"i{digit}" for digit in range(rank)]
            order[-2], order[-1] = order[-1], order[-2]
            yield {"action": Action.PERMUTE.value, "array": name, "order": order}


def laid_out(program: dace.SDFG, operations: Sequence[Operation]) -> dace.SDFG:
    """A copy of ``program`` working on its arguments as ``operations`` lay them out.

    :raises ValueError: relayout refuses ``operations`` on ``program``, with the reason."""
    return apply(program, operations)


@dataclass(frozen=True, slots=True)
class ArgumentLayout:
    """How the harness passes one argument the program's requests name: laid out as ``index``, its elements as
    ``stored``, and read back as ``declared``, the type the program declared it in."""

    index: IndexMap
    stored: np.dtype
    declared: np.dtype


def argument_layouts(program: dace.SDFG, operations: Sequence[Operation]) -> dict[str, ArgumentLayout]:
    """Each argument ``operations`` touch, of ``program`` before its first request: how the harness passes it."""
    args = arguments(program)
    specs = [ArraySpec(n, len(d.shape), element=np.dtype(d.dtype.as_numpy_dtype()).name) for n, d in args.items()]
    requests = Requests(operations=tuple(operations))
    state = requests.run(specs)
    return {
        name: ArgumentLayout(
            state.layout(name, [str(e) for e in args[name].shape]),
            np.dtype(state.arrays[name].element_type),
            np.dtype(args[name].dtype.as_numpy_dtype()),
        )
        for name in sorted(requests.named())
    }


def physical_inputs(
    inputs: Mapping[str, np.ndarray], layouts: Mapping[str, ArgumentLayout], sizes: Mapping[str, int]
) -> dict[str, np.ndarray]:
    """``inputs`` as the harness passes them: every requested argument laid out and cast."""
    return {
        name: to_layout(np.asarray(value), layouts[name].index, sizes, layouts[name].stored)
        if name in layouts
        else value
        for name, value in inputs.items()
    }


def logical_outputs(
    buffers: Mapping[str, np.ndarray], layouts: Mapping[str, ArgumentLayout], sizes: Mapping[str, int]
) -> dict[str, np.ndarray]:
    """The flat ``buffers`` a run left, every requested argument read back into its logical shape and declared type:
    the judge grades at the declared type's band, whatever narrower type the program computed in."""
    out = dict(buffers)
    for name, held in layouts.items():
        if name in out:
            shape = tuple(eval_index(extent, sizes, f"array {name!r}") for extent in held.index.extents())
            out[name] = from_layout(out[name].reshape(shape), held.index, sizes, held.declared)
    return out


def requests_of(operations: Sequence[Operation], names: Mapping[str, str]) -> Requests:
    """The submission's ``requests`` for ``operations``, each argument by its name in ``names`` (the program's -> the
    bench's) where it has one."""
    # every operation an argument takes names one array (LAYOUT_ACTIONS, and cast)
    laid = cast("Sequence[Any]", operations)
    return Requests(operations=tuple(replace(op, array=names.get(op.array, op.array)) for op in laid))


def judge_refusal(bench: BenchTarget, operations: Sequence[Operation]) -> str | None:
    """Why the judge of this setup would refuse a submission with ``operations``, or None: the setup allows no layout
    or cast request (or not that precision), the kernel takes no cast, or the bench passes that argument as it is (an
    index array)."""
    from hpcagent_bench.categories import Language
    from hpcagent_bench.harness.service_refusals import requests_check

    language = Language[get_gpu_backend().upper()] if bench.gpu else Language.CPP
    check = requests_check(bench.kernel, language, requests_of(operations, bench.names), bench.datatype)
    return None if check.refusal is None else str(check.refusal)
