# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The bench's ``requests``: what a program asks of its arguments, as relayout's operations. ``relayout`` lays an
argument out, ``change-precision`` casts one and ``complex-to-real`` splits a complex one into its real and imaginary
array (``unzip``). The program is rewritten to work on the argument as requested, and the operations go to the bench as
the submission's ``requests``: the harness converts every such argument before the call and reads the outputs back after
it, as Tactics does when it times the program.

``complex-to-real`` stores every complex array so (relayout's ``split_complex``). A complex argument the judge takes no
``unzip`` of keeps its complex buffer at the call, and the program copies it into the parts and back."""

import copy
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Any, cast

import dace
import numpy as np
from dace import data
from dace.codegen.common import get_gpu_backend
from dace.libraries.blas.nodes.einsum import Einsum
from dace.sdfg.state import SDFGState
from relayout.convert import from_layout, to_layout
from relayout.expr import eval_index
from relayout.layout import IndexMap
from relayout.ops import Action, ArraySpec, Operation, Requests, Unzip, UnzipComplex, Zip, ZipComplex, complex_parts
from relayout.passes.sdfg.apply_requests import apply_requests
from relayout.passes.sdfg.split_complex import complex_arrays, split_complex, with_copies
from relayout.passes.single_node import unapplied
from relayout.requests import parse_operation

from tactics.stages.categories import MoveName
from tactics.stages.finalize import BenchTarget
from tactics.stages.fp_arena import cast_array

__all__ = [
    "COMPLEX_TO_REAL",
    "LAYOUT_ACTIONS",
    "LOCAL_ACTIONS",
    "RELAYOUT",
    "ArgumentLayout",
    "complex_arguments",
    "argument_layouts",
    "argument_operation",
    "judge_refusal",
    "laid_out",
    "layout_operation",
    "planar",
    "local_operation",
    "locally_laid_out",
    "names_locals",
    "logical_outputs",
    "physical_inputs",
    "requests_of",
    "transposes",
    "unzipped",
]

#: The move kind, on no row, that lays an argument out. It takes ``operation``.
RELAYOUT = MoveName.RELAYOUT
#: The move kind, on no row, that stores every complex array as real parts.
COMPLEX_TO_REAL = MoveName.COMPLEX_TO_REAL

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


def arrays_named(op: Operation, program: dace.SDFG) -> set[str]:
    """The arrays ``op`` names. An operation on complex arrays names the ones it takes, by default every one of
    ``program``: which of them ``Requests.named`` lists depends on the relayout release."""
    if isinstance(op, UnzipComplex):
        return set(complex_arrays(program) if op.arrays is None else op.arrays)
    if isinstance(op, ZipComplex):
        stems = {name.removesuffix("_re") for name in program.arrays} if op.arrays is None else op.arrays
        parts = [complex_parts(stem) for stem in stems]
        return {part for pair in parts if op.arrays is not None or set(pair) <= program.arrays.keys() for part in pair}
    return Requests(operations=(op,)).named()


def names_locals(raw: Mapping[str, object], program: dace.SDFG) -> bool:
    """Whether the operation ``raw`` names only arrays ``program`` makes itself (else it lays out arguments)."""
    try:
        op = parse_operation(dict(raw), "operation")
    except ValueError:
        return False
    existing = arrays_named(op, program) & set(program.arrays)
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


def locally_laid_out(program: dace.SDFG, op: Operation) -> dace.SDFG:
    """A copy of ``program`` with its own array(s) ``op`` names laid out in place: nothing is converted, since no
    caller sees them."""
    return laid_out(program, (op,))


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
    named = arrays_named(op, program)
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
    """A copy of ``program`` working on its arrays, arguments or its own, as ``operations`` lay them out. Nothing is
    converted.

    :raises ValueError: relayout refuses ``operations`` on ``program``, with the reason."""
    requests = Requests(operations=tuple(operations))
    refusal = unapplied(requests)
    if refusal is not None:
        raise ValueError(refusal)
    laid = copy.deepcopy(program)
    apply_requests(laid, requests, convert=False, cast=cast_array)
    return laid


def complex_arguments(program: dace.SDFG, operations: Sequence[Operation]) -> list[Unzip]:
    """The ``unzip`` of each complex array argument of ``program`` that ``operations`` leave as it is."""
    args = arguments(program)
    named = {name for op in operations for name in arrays_named(op, program)}
    return [Unzip(name, complex_parts(name)) for name in complex_arrays(program) if name in args and name not in named]


def complex_einsums(program: dace.SDFG) -> list[tuple[Einsum, SDFGState]]:
    """Every einsum of ``program``, at any depth, with a complex operand."""
    return [
        (node, state)
        for node, state in program.all_nodes_recursive()
        if isinstance(node, Einsum) and {e.data.data for e in state.all_edges(node)} & set(complex_arrays(state.sdfg))
    ]


def lower_einsums(program: dace.SDFG) -> None:
    """Expand every complex einsum of ``program`` into the products it lowers to, which have split forms; an expansion
    may leave einsums of its own.

    :raises ValueError: an einsum's expansion leaves it as it was."""
    left = complex_einsums(program)
    while left:
        for node, state in left:
            node.expand(state, "specialize")
        again = complex_einsums(program)
        if {id(n) for n, _ in again} & {id(n) for n, _ in left}:
            raise ValueError(f"einsum {again[0][0].einsum_str!r} on complex values has no lowering to real products")
        left = again


def planar(program: dace.SDFG, passed: Sequence[Unzip]) -> dace.SDFG:
    """A copy of ``program`` with every complex container stored as its real and its imaginary part, computing in
    real arithmetic, every complex product as real ones. The caller passes the parts of each argument ``passed``
    names; another complex argument is copied into its parts and back.

    :raises ValueError: a use of complex data has no split form, with the reason."""
    split = copy.deepcopy(program)
    lower_einsums(split)
    into = with_copies(split, {name: complex_parts(name) for name in complex_arrays(split)})
    split_complex(split, into, passed=tuple(op.array for op in passed))
    split.validate()
    return split


def unzipped(operations: Sequence[Operation]) -> dict[str, tuple[str, ...]]:
    """Each argument ``operations`` split into real parts, with the parts' names.

    :raises ValueError: an ``unzip_complex`` names no arrays."""
    parts: dict[str, tuple[str, ...]] = {}
    for op in operations:
        if isinstance(op, Unzip):
            parts[op.array] = op.into
        elif isinstance(op, UnzipComplex):
            if op.arrays is None:
                raise ValueError("an unzip_complex of the arguments has to name its arrays")
            parts |= {name: complex_parts(name) for name in op.arrays}
    return parts


@dataclass(frozen=True, slots=True)
class ArgumentLayout:
    """How the harness passes one argument the program's requests name: laid out as ``index``, its elements as
    ``stored``, and read back as ``declared``, the type the program declared it in."""

    index: IndexMap
    stored: np.dtype
    declared: np.dtype


def argument_layouts(program: dace.SDFG, operations: Sequence[Operation]) -> dict[str, ArgumentLayout]:
    """Each argument a digit operation or a cast of ``operations`` touches, of ``program`` before its first
    request: how the harness passes it. An argument split into parts is :func:`unzipped`.

    :raises ValueError: an operation joins arguments, which no single argument's layout describes."""
    joined = [op.action.value for op in operations if isinstance(op, (Zip, ZipComplex))]
    if joined:
        raise ValueError(f"{joined[0]} joins arguments: the harness passes each argument on its own")
    operations = [op for op in operations if not isinstance(op, (Unzip, UnzipComplex))]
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
    inputs: Mapping[str, np.ndarray],
    layouts: Mapping[str, ArgumentLayout],
    sizes: Mapping[str, int],
    parts: Mapping[str, Sequence[str]],
) -> dict[str, np.ndarray]:
    """``inputs`` as the harness passes them: every requested argument laid out and cast, every argument of ``parts``
    as its real and its imaginary array."""
    out: dict[str, np.ndarray] = {}
    for name, value in inputs.items():
        if name in parts:
            re, im = parts[name]
            out[re], out[im] = np.real(value).copy(), np.imag(value).copy()
        elif name in layouts:
            out[name] = to_layout(np.asarray(value), layouts[name].index, sizes, layouts[name].stored)
        else:
            out[name] = value
    return out


def logical_outputs(
    buffers: Mapping[str, np.ndarray],
    layouts: Mapping[str, ArgumentLayout],
    sizes: Mapping[str, int],
    parts: Mapping[str, Sequence[str]],
) -> dict[str, np.ndarray]:
    """The flat ``buffers`` a run left, every requested argument read back into its logical shape and declared type, and
    every argument of ``parts`` joined: the judge grades at the declared type's band, whatever narrower type the program
    computed in."""
    out = dict(buffers)
    for name, (re, im) in parts.items():
        if re in out:
            real, imag = out.pop(re), out.pop(im)
            out[name] = real.astype(np.result_type(real.dtype, np.complex64))
            out[name].imag = imag  # real + 1j * imag would turn an infinite part into NaN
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
