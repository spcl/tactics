# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations take sizes (dace.float64[N]), which are not classes.
# pyright: reportGeneralTypeIssues=false
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""``early-exit``: a sequential loop leaves once the agent's condition holds. What it runs, what it refuses, and that
every other loop move on such a loop is refused or keeps the results."""

import copy
import itertools
from collections.abc import Iterator
from pathlib import Path

import dace
import numpy as np
import pytest
from comm_programs import residual_in_time_loop
from dace import dtypes
from dace.config import set_temporary
from dace.frontend.python.parser import DaceProgram
from dace.sdfg import nodes
from dace.sdfg.state import ContinueBlock, LoopRegion
from helpers import run_emitted, sdfg_to_python

from tactics.ir.introspect import tree_rows
from tactics.records import MoveStatus, Refusal
from tactics.session import Session
from tactics.stages.canonicalize import Targets
from tactics.stages.early_exit import loop_exit_refusal
from tactics.stages.moves import MOVE_SHAPES
from tactics.stages.performance import Reference

N = dace.symbol("N", dtype=dace.int64)
T = dace.symbol("T", dtype=dace.int64)
SIZE, ITERATIONS, TOLERANCE = 64, 200, 1e-10
EXIT = "early-exit"
BECAUSE = "the later iterations change nothing"


@dace.program
def conjugate_gradient(x: dace.float64[N], b: dace.float64[N], tol: dace.float64, steps: dace.float64[1]) -> None:
    """CG on the 1-D operator tridiag(-1, 4, -1), for T iterations. ``steps`` counts the ones that ran."""
    r = np.zeros_like(b)
    p = np.zeros_like(b)
    q = np.zeros_like(b)
    x[:] = 0.0
    r[:] = b
    p[:] = b
    rs = 0.0
    for i in dace.map[0:N]:
        rs += r[i] * r[i]
    for _ in range(T):
        for i in dace.map[0:N]:
            q[i] = 4.0 * p[i]
        for i in dace.map[1:N]:
            q[i] += -p[i - 1]
        for i in dace.map[0 : N - 1]:
            q[i] += -p[i + 1]
        pq = 0.0
        for i in dace.map[0:N]:
            pq += p[i] * q[i]
        alpha = rs / pq
        rs_new = 0.0
        for i in dace.map[0:N]:
            x[i] += alpha * p[i]
            r[i] -= alpha * q[i]
        for i in dace.map[0:N]:
            rs_new += r[i] * r[i]
        beta = rs_new / rs
        for i in dace.map[0:N]:
            p[i] = r[i] + beta * p[i]
        rs = rs_new
        steps[0] += 1.0


@dace.program
def relaxation(d: dace.float64[N], w: dace.float64[N], changed: dace.int64[1], steps: dace.float64[1]) -> None:
    """Bellman-Ford on a chain: a sweep lowers each distance through its predecessor, and counts what it lowered."""
    lowered = np.zeros_like(d)
    for _ in range(T):
        changed[0] = 0
        lowered[:] = d
        for i in dace.map[1:N]:
            lowered[i] = min(d[i], d[i - 1] + w[i])
        for i in dace.map[0:N]:
            changed[0] += dace.int64(lowered[i] != d[i])
        d[:] = lowered
        steps[0] += 1.0


@dace.program
def sweeps(a: dace.float64[N], b: dace.float64[N]) -> None:
    """Two loops of coupled sweeps over different ranges, which canonicalization keeps as loops."""
    new_a = np.zeros_like(a)
    new_b = np.zeros_like(b)
    for _ in range(10):
        for i in dace.map[1 : N - 1]:
            new_a[i] = 0.25 * (a[i - 1] + a[i + 1]) + 1.0
        for i in dace.map[1 : N - 1]:
            a[i] = new_a[i]
    for _ in range(9):
        for i in dace.map[1 : N - 1]:
            new_b[i] = 0.25 * (b[i - 1] + b[i + 1]) + 1.0
        for i in dace.map[1 : N - 1]:
            b[i] = new_b[i]


@dace.program
def gauss_seidel(a: dace.float64[N, N]) -> None:
    for i in range(1, N - 1):
        for j in range(1, N - 1):
            a[i, j] = 0.25 * (a[i - 1, j] + a[i, j - 1] + a[i + 1, j] + a[i, j + 1])


@dace.program
def guarded(a: dace.float64[N], flag: dace.int64) -> None:
    smoothed = np.zeros_like(a)
    if flag > 0:
        for _ in range(T):
            for i in dace.map[1 : N - 1]:
                smoothed[i] = 0.25 * (a[i - 1] + a[i + 1]) + 1.0
            for i in dace.map[1 : N - 1]:
                a[i] = smoothed[i]


@dace.program
def per_lane(a: dace.float64[N]) -> None:
    for i in dace.map[0:N]:
        for _ in range(T):
            a[i] = 0.5 * a[i] + i


def counting_loop(last: dace.sdfg.state.ControlFlowBlock | None = None) -> tuple[dace.SDFG, LoopRegion]:
    """A loop over ``t``, ending in ``last`` if given. The frontend writes neither a ``continue`` nor a read of the loop
    variable after the loop, so these programs are built by hand."""
    sdfg = dace.SDFG("counting")
    sdfg.add_symbol("T", dace.int64)
    loop = LoopRegion("loop", "t < T", "t", "t = 0", "t = t + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    if last is not None:
        loop.add_node(last)
        loop.add_edge(body, last, dace.InterstateEdge())
    return sdfg, loop


def session(program: DaceProgram, tmp_path: Path, gpu: bool = False) -> Session:
    sizes = {"N": SIZE, "T": ITERATIONS}
    sut = Session(program.to_sdfg(simplify=True), targets=Targets(gpu=gpu), work_dir=str(tmp_path), sizes=sizes)
    sut.canonicalize()
    sut.describe()
    return sut


def labels(sut: Session, kind: type) -> list[str]:
    return [label for label, (obj, _) in sut.row_index().items() if isinstance(obj, kind)]


def the_loop(sut: Session) -> str:
    (loop,) = labels(sut, LoopRegion)
    return loop


def leave(sut: Session, condition: str, loop: str | None = None, scope: str | None = None) -> None:
    done = sut.apply_move(EXIT, [loop or the_loop(sut)], scope=scope, condition=condition, because=BECAUSE)
    assert done.status is MoveStatus.APPLIED, done
    assert done.warning == f"assumes: {BECAUSE}"


def arguments(sdfg: dace.SDFG) -> dict[str, np.ndarray | float]:
    """Seeded values for every argument of ``sdfg``: arrays in [0, 1), a scalar 1."""
    rng = np.random.default_rng(7)
    out: dict[str, np.ndarray | float] = {}
    for name, desc in sdfg.arrays.items():
        if desc.transient:
            continue
        if isinstance(desc, dace.data.Scalar):
            out[name] = desc.dtype.type(1)
        else:
            shape = [SIZE if str(extent) == "N" else int(extent) for extent in desc.shape]
            out[name] = rng.random(shape).astype(desc.dtype.type)
    return out


def outputs(sdfg: dace.SDFG) -> dict[str, np.ndarray | float]:
    """What ``sdfg`` leaves in the arguments :func:`arguments` passes, run as a copy under its own name."""
    values = arguments(sdfg)
    twin = copy.deepcopy(sdfg)
    twin.name = f"{sdfg.name}_{sdfg.hash_sdfg()[:12]}"
    symbols = {name: {"N": SIZE, "T": 12}[name] for name in map(str, twin.free_symbols)}
    twin(**values, **symbols)
    return values


def assert_same(got: dict[str, np.ndarray | float], want: dict[str, np.ndarray | float]) -> None:
    for name, value in want.items():
        np.testing.assert_allclose(got[name], value, rtol=1e-12, err_msg=name)


def solved(sdfg: dace.SDFG) -> tuple[np.ndarray, float]:
    """The solution and the iterations of :func:`conjugate_gradient` for a seeded right-hand side."""
    x, steps = np.zeros(SIZE), np.zeros(1)
    b = np.random.default_rng(1).random(SIZE)
    sdfg(x=x, b=b, tol=TOLERANCE, steps=steps, N=SIZE, T=ITERATIONS)
    return x, float(steps[0])


def test_a_converged_solver_leaves_its_loop_with_the_same_solution(tmp_path: Path) -> None:
    sut = session(conjugate_gradient, tmp_path)
    matrix = 4.0 * np.eye(SIZE) - np.eye(SIZE, k=1) - np.eye(SIZE, k=-1)
    exact = np.linalg.solve(matrix, np.random.default_rng(1).random(SIZE))

    leave(sut, "rs < tol * tol")
    x, steps = solved(sut.sdfg)

    np.testing.assert_allclose(x, exact, rtol=1e-8)
    assert 1 < steps < 40, f"of {ITERATIONS} iterations"


def test_a_relaxation_leaves_after_the_first_sweep_that_changes_nothing(tmp_path: Path) -> None:
    sut = session(relaxation, tmp_path)
    w = np.random.default_rng(2).random(SIZE)
    start = np.full(SIZE, 1e9)
    start[0] = 0.0
    start[1:5] = w[1:5].cumsum()  # four distances are final already
    shortest = np.concatenate([[0.0], w[1:].cumsum()])

    def relax(sdfg: dace.SDFG) -> tuple[np.ndarray, float]:
        d, steps = start.copy(), np.zeros(1)
        sdfg(d=d, w=w, changed=np.zeros(1, np.int64), steps=steps, N=SIZE, T=ITERATIONS)
        return d, float(steps[0])

    full = relax(copy.deepcopy(sut.sdfg))
    leave(sut, "changed[0] == 0")
    early = relax(sut.sdfg)

    np.testing.assert_allclose(early[0], shortest, rtol=1e-12)
    np.testing.assert_allclose(full[0], shortest, rtol=1e-12)
    assert full[1] == ITERATIONS
    assert early[1] == SIZE - 4  # one sweep per distance still open, and the one that changes nothing


def test_the_emitted_python_leaves_the_loop_too(tmp_path: Path) -> None:
    sut = session(conjugate_gradient, tmp_path)
    leave(sut, "rs < tol * tol")
    source, lowered = sdfg_to_python(sut.sdfg)
    b = np.random.default_rng(1).random(SIZE)
    inputs: dict[str, np.ndarray | float] = {"x": np.zeros(SIZE), "b": b, "tol": TOLERANCE, "steps": np.zeros(1)}

    got = run_emitted(source, "kernel", lowered, inputs, {"N": SIZE, "T": ITERATIONS})

    assert got["steps"][0] == solved(sut.sdfg)[1]


def test_rollback_takes_the_exit_back(tmp_path: Path) -> None:
    sut = session(conjugate_gradient, tmp_path)
    before = sut.view()
    leave(sut, "rs < tol * tol")

    assert sut.apply_move("rollback", []).status is MoveStatus.APPLIED

    assert sut.view() == before
    assert solved(sut.sdfg)[1] == ITERATIONS


def test_the_move_is_listed_without_a_condition(tmp_path: Path) -> None:
    sut = session(conjugate_gradient, tmp_path)

    (move,) = sut.list_moves(EXIT)

    assert (move.labels, move.condition, move.because) == ((the_loop(sut),), None, "")


def test_an_exit_without_because_is_refused(tmp_path: Path) -> None:
    sut = session(conjugate_gradient, tmp_path)

    done = sut.apply_move(EXIT, [the_loop(sut)], condition="rs < tol")

    assert done.status is MoveStatus.ILLEGAL and "because" in done.reason, done


#: A condition the host cannot test, and what the refusal says about it.
UNTESTABLE: list[tuple[str | None, str]] = [
    (None, "takes condition"),
    ("rs <", "does not parse"),
    ("rs", "is no test"),
    ("residual < tol", "no scalar, symbol or array"),
    ("y[0] < tol", "is no array"),
    ("x < tol", "is an array"),
    ("rs[0] < tol", "is a scalar"),
    ("x[0, 0] < tol", "does not name one element"),
    ("x[0:2] < tol", "takes symbols"),
    ("x[rs] < tol", "no symbol"),
    ("x[-1] < tol", "takes symbols"),
    ("rs / tol < 1", "not supported"),
    ("min(rs, tol) < 1", "not supported"),
    ("x.sum() < tol", "not supported"),
    ("0 < rs < tol", "not supported"),
]


def test_a_condition_the_host_cannot_test_is_refused_and_changes_nothing(tmp_path: Path) -> None:
    sut = session(conjugate_gradient, tmp_path)
    before = sut.view()

    for condition, why in UNTESTABLE:
        done = sut.apply_move(EXIT, [the_loop(sut)], condition=condition, because=BECAUSE)

        assert (done.status, done.refusal) == (MoveStatus.ILLEGAL, Refusal.ARGUMENT), (condition, done)
        assert why in done.reason, (condition, done.reason)
        assert sut.view() == before, condition


def test_an_array_in_gpu_memory_is_not_read(tmp_path: Path) -> None:
    sut = session(conjugate_gradient, tmp_path)
    sut.sdfg.arrays["x"].storage = dtypes.StorageType.GPU_Global

    done = sut.apply_move(EXIT, [the_loop(sut)], condition="x[0] < tol", because=BECAUSE)

    assert done.status is MoveStatus.ILLEGAL and "GPU memory" in done.reason, done


def test_the_same_exit_twice_is_refused_and_another_one_is_not(tmp_path: Path) -> None:
    sut = session(conjugate_gradient, tmp_path)
    leave(sut, "rs < tol * tol")

    again = sut.apply_move(EXIT, [the_loop(sut)], condition="rs<tol*tol", because=BECAUSE)

    assert again.status is MoveStatus.ILLEGAL and "already breaks" in again.reason, again
    leave(sut, "steps[0] > 3")
    assert solved(sut.sdfg)[1] == 4


def test_a_loop_that_communicates_takes_no_exit(tmp_path: Path) -> None:
    sut = session(residual_in_time_loop, tmp_path)

    done = sut.apply_move(EXIT, [the_loop(sut)], condition="r[0] < 1", because=BECAUSE)

    assert (done.status, done.refusal) == (MoveStatus.ILLEGAL, Refusal.COMMUNICATION), done
    assert sut.list_moves(EXIT) == []


def test_a_loop_whose_count_is_read_after_it_takes_no_exit() -> None:
    sdfg, loop = counting_loop()
    assert loop_exit_refusal(loop) is None
    sdfg.add_symbol("last", dace.int64)
    sdfg.add_edge(loop, sdfg.add_state("after"), dace.InterstateEdge(assignments={"last": "t"}))

    refused = loop_exit_refusal(loop)

    assert refused is not None and refused.refusal is Refusal.DEPENDENCE, refused


def test_a_loop_that_skips_iterations_takes_no_exit() -> None:
    _, loop = counting_loop(ContinueBlock("skip"))

    refused = loop_exit_refusal(loop)

    assert refused is not None and refused.refusal is Refusal.WRONG_ROW_KIND, refused


def test_a_row_that_is_no_loop_is_refused(tmp_path: Path) -> None:
    sut = session(conjugate_gradient, tmp_path)
    state = labels(sut, dace.SDFGState)[0]

    done = sut.apply_move(EXIT, [state], condition="rs < tol", because=BECAUSE)

    assert (done.status, done.refusal) == (MoveStatus.ILLEGAL, Refusal.WRONG_ROW_KIND), done


#: Program, which of its loops leaves, and on what: each stops the loop before its last iteration.
LEAVING = {
    "first-of-two-loops": (sweeps, 0, "a[3] > 1.2"),
    "second-of-two-loops": (sweeps, 1, "b[3] > 1.2"),
    "outer-loop-of-a-nest": (gauss_seidel, 0, "a[1, 1] > 0.0"),
    "loop-under-a-guard": (guarded, 0, "a[3] > 1.2"),
    "loop-in-a-doall": (per_lane, 0, "a[i] > 0.9"),
    "count-alone": (sweeps, 0, "a[0] > -1.0"),
}
#: Every move kind that takes a loop, or moves a row past one.
LOOP_KINDS = sorted(
    kind
    for kind, shape in MOVE_SHAPES.items()
    if kind != EXIT and (any(LoopRegion in (t if isinstance(t, tuple) else (t,)) for t in shape) or "lib-" in kind)
)


def attempts(sut: Session) -> Iterator[tuple[str, tuple[str, ...], dict[str, object]]]:
    """Each loop kind on every choice of rows of the types it takes, with arguments that would let it apply."""
    rows = sut.row_index()
    extras: dict[str, list[dict[str, object]]] = {
        "tile-for": [{"tile_sizes": [4]}],
        "unroll-for": [{"max_iterations": 256}],
        "for-to-doall": [{}, {"force": True}],
        "sink-invariant-code": [{"container": name} for name in sut.sdfg.arrays],
    }
    for kind in LOOP_KINDS:
        if kind == "persistent-kernel":
            continue  # takes a kernel: test_a_persistent_kernel_and_an_exit_exclude_each_other
        slots = [[label for label, (obj, _) in rows.items() if isinstance(obj, wanted)] for wanted in MOVE_SHAPES[kind]]
        for chosen in itertools.product(*slots):
            if len(set(chosen)) == len(chosen):
                for extra in extras.get(kind, [{}]):
                    yield kind, chosen, extra


@pytest.mark.parametrize("name", LEAVING)
def test_every_loop_move_on_a_loop_with_an_exit_is_refused_or_keeps_the_results(name: str, tmp_path: Path) -> None:
    program, which, condition = LEAVING[name]
    sut = session(program, tmp_path)
    leave(sut, condition, labels(sut, LoopRegion)[which])
    want = outputs(sut.sdfg)

    tried = list(attempts(sut))
    for kind, chosen, extra in tried:
        done = sut.apply_move(kind, chosen, **extra)  # type: ignore[arg-type]
        if done.status is not MoveStatus.APPLIED:
            continue
        assert_same(outputs(sut.sdfg), want)
        assert sut.apply_move("rollback", []).status is MoveStatus.APPLIED, (kind, chosen)
    assert tried
    sut.default_moves()
    assert_same(outputs(sut.sdfg), want)


# Reproducer (never remove): lib-after put a doall's copy after the break, so the last iteration skipped it.
def test_a_call_does_not_move_past_the_break(tmp_path: Path) -> None:
    sut = session(sweeps, tmp_path)
    leave(sut, "a[0] > -1.0", labels(sut, LoopRegion)[0])
    (guard,) = labels(sut, dace.sdfg.state.ConditionalBlock)
    copies = [label for label, (obj, _) in sut.row_index().items() if isinstance(obj, nodes.LibraryNode)]

    refused = [sut.apply_move("lib-after", [call, guard]) for call in copies]

    assert refused and all(done.status is MoveStatus.ILLEGAL for done in refused), refused
    assert any("leave the loop early" in done.reason for done in refused)


# Reproducer (never remove): one break anywhere and DaCe's work-depth analysis costed no row of the program.
def test_a_loop_with_an_exit_is_costed_at_all_its_iterations(tmp_path: Path) -> None:
    sut = session(sweeps, tmp_path)
    loop = labels(sut, LoopRegion)[0]
    full = sut.work_depth([loop]).splitlines()[1].removeprefix(loop)
    leave(sut, "a[0] > -1.0", loop)
    loop = labels(sut, LoopRegion)[0]  # a move renames the rows

    assert sut.work_depth([loop]).splitlines()[1].removeprefix(loop) == full
    assert f"{loop}  work=" in sut.work_depth()
    assert "a loop with a break is costed at all its iterations" in sut.work_depth()


def test_a_loop_over_kernels_leaves_on_the_host(tmp_path: Path) -> None:
    sut = session(conjugate_gradient, tmp_path)
    leave(sut, "rs < tol * tol")
    x, steps = solved(sut.sdfg)
    sut.default_scopes()
    b = np.random.default_rng(1).random(SIZE)
    inputs = {"x": np.zeros(SIZE), "b": b, "tol": np.array(TOLERANCE), "steps": np.zeros(1)}

    report = sut.performance(inputs, Reference({"x": x, "steps": np.array([steps])}, 1e-12, 1e-12))

    assert report.structured.correct is True, report.structured


def kernel_loop(tmp_path: Path, gpu: bool = False) -> tuple[Session, str]:
    """:func:`sweeps`' first loop as one kernel: the session and the kernel."""
    sut = session(sweeps, tmp_path, gpu)
    done = sut.set_scope([labels(sut, LoopRegion)[0]])
    assert done.status is MoveStatus.APPLIED, done
    return sut, str(done.reason)


def test_a_loop_inside_a_kernel_leaves_on_the_kernels_own_names(tmp_path: Path) -> None:
    sut, kernel = kernel_loop(tmp_path)
    (move,) = sut.list_moves(EXIT, scope=kernel)

    stale = sut.apply_move(EXIT, move.labels, scope=kernel, condition="_in_a[3] > 1.2", because=BECAUSE)
    assert stale.status is MoveStatus.ILLEGAL and "_out_a" in stale.reason, stale
    leave(sut, "_out_a[3] > 1.2", move.labels[0], kernel)

    a, b = np.random.default_rng(7).random(SIZE), np.zeros(SIZE)
    want = a.copy()
    while True:
        want[1:-1] = 0.25 * (want[:-2] + want[2:]) + 1.0
        if want[3] > 1.2:
            break
    rest = b.copy()
    for _ in range(9):
        rest[1:-1] = 0.25 * (rest[:-2] + rest[2:]) + 1.0
    report = sut.performance({"a": a, "b": b}, Reference({"a": want, "b": rest}, 1e-12, 1e-12))
    assert report.structured.correct is True, report.structured


def test_a_persistent_kernel_and_an_exit_exclude_each_other(tmp_path: Path) -> None:
    sut, kernel = kernel_loop(tmp_path)
    (offer,) = sut.list_moves("persistent-kernel", scope=kernel)
    (move,) = sut.list_moves(EXIT, scope=kernel)

    assert sut.apply_move(offer.kind, offer.labels, scope=kernel).status is MoveStatus.APPLIED
    inside = sut.apply_move(EXIT, move.labels, scope=kernel, condition="_out_a[3] > 1.2", because=BECAUSE)
    assert inside.status is MoveStatus.ILLEGAL and "persistent" in inside.reason, inside

    assert sut.apply_move("rollback", []).status is MoveStatus.APPLIED
    leave(sut, "_out_a[3] > 1.2", move.labels[0], kernel)
    (loop,) = labels_in_kernel(sut, kernel)
    assert sut.list_moves("persistent-kernel", scope=kernel) == []
    refused = sut.apply_move("persistent-kernel", [loop], scope=kernel)
    assert refused.status is MoveStatus.ILLEGAL and "leaves early" in refused.reason, refused


def labels_in_kernel(sut: Session, kernel: str) -> list[str]:
    body = sut.move_programs(kernel)[0]
    return [label for label, (obj, _) in tree_rows(body).items() if isinstance(obj, LoopRegion)]


def test_a_gpu_kernel_under_an_exit_is_tested_on_the_host(tmp_path: Path) -> None:
    sut, kernel = kernel_loop(tmp_path, gpu=True)
    (move,) = sut.list_moves(EXIT, scope=kernel)
    leave(sut, "_out_a[3] > 1.2", move.labels[0], kernel)
    assert sut.apply_move("run-on-gpu", [kernel]).status is MoveStatus.APPLIED
    sut.finalize_scope()

    with set_temporary("compiler", "cuda", "backend", value="cuda"):
        source = sut.default_kernel(kernel)

    assert source.device_unit is not None
    assert "break;" in source.unit.read_text()
    assert "break;" not in source.device_unit.read_text()
