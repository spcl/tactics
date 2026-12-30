# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations take sizes (dace.float64[N]), which are not classes.
# pyright: reportGeneralTypeIssues=false
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""``exit-on-convergence``: a sequential loop leaves once the state it carries stops changing. When it is proven, what
it refuses, and that the program with the exit computes what the program without it computes."""

import copy
from collections.abc import Sequence
from pathlib import Path

import dace
import numpy as np
import pytest
from comm_programs import residual_in_time_loop
from dace import dtypes
from dace.frontend.python.parser import DaceProgram
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion

from tactics.answer_models import Legality
from tactics.records import MoveStatus, Refusal
from tactics.session import Codegen, Session
from tactics.stages.convergence import ExitOnConvergence, carried
from tactics.stages.performance import Reference

N = dace.symbol("N", dtype=dace.int64)
T = dace.symbol("T", dtype=dace.int64)
SIZE, ITERATIONS = 32, 100
#: The distances of :func:`relaxation` that are final from the start.
FINAL = 4
EXIT = "exit-on-convergence"
BECAUSE = "the later iterations change nothing"


@dace.program
def relaxation(dist: dace.float64[N], w: dace.float64[N]) -> None:
    """Bellman-Ford on a path, for a fixed count of sweeps."""
    relaxed = np.zeros_like(dist)
    for _ in range(T):
        for i in dace.map[0:N]:
            relaxed[i] = dist[i]
        for i in dace.map[1:N]:
            relaxed[i] = min(dist[i], dist[i - 1] + w[i])
        for i in dace.map[0:N]:
            dist[i] = relaxed[i]


@dace.program
def restarted(dist: dace.float64[N], w: dace.float64[N]) -> None:
    """The relaxation inside a loop that moves the source each time, so the inner loop has work again."""
    relaxed = np.zeros_like(dist)
    for _ in range(3):
        for i in dace.map[0:1]:
            dist[i] = dist[i] - 100.0
        for _ in range(T):
            for i in dace.map[0:N]:
                relaxed[i] = dist[i]
            for i in dace.map[1:N]:
                relaxed[i] = min(dist[i], dist[i - 1] + w[i])
            for i in dace.map[0:N]:
                dist[i] = relaxed[i]


@dace.program
def jacobi(a: dace.float64[N]) -> None:
    smoothed = np.zeros_like(a)
    for _ in range(20):
        for i in dace.map[1 : N - 1]:
            smoothed[i] = 0.5 * (a[i - 1] + a[i + 1])
        for i in dace.map[1 : N - 1]:
            a[i] = smoothed[i]


@dace.program
def clamp_to_step(a: dace.float64[N]) -> None:
    lowest = np.zeros_like(a)
    for t in range(T):
        for i in dace.map[1:N]:
            lowest[i] = min(a[i], a[i - 1], 50.0 - t)
        for i in dace.map[1:N]:
            a[i] = lowest[i]


@dace.program
def two_states(a: dace.float64[N], b: dace.float64[N]) -> None:
    for _ in range(T):
        for i in dace.map[0:N]:
            a[i] = min(a[i], b[i])
        for i in dace.map[0:N]:
            b[i] = max(b[i] - 1.0, 0.0)


@dace.program
def summing(a: dace.float64[N], total: dace.float64[1]) -> None:
    lowest = np.zeros_like(a)
    for _ in range(T):
        for i in dace.map[1:N]:
            lowest[i] = min(a[i], a[i - 1])
        for i in dace.map[1:N]:
            a[i] = lowest[i]
        for i in dace.map[0:N]:
            total[0] += a[i]


@dace.program
def resummed(a: dace.float64[N], total: dace.float64[1]) -> None:
    for _ in range(T):
        total[0] = 0.0
        for i in dace.map[0:N]:
            total[0] += a[i]
        for i in dace.map[0:N]:
            a[i] = min(a[i], total[0])


@dace.program
def adding_products(a: dace.float64[N], c: dace.float64[N, N], one: dace.float64[N, N]) -> None:
    lowest = np.zeros_like(a)
    for _ in range(T):
        for i in range(N):
            for j in range(N):
                for k in range(N):
                    c[i, j] += one[i, k] * one[k, j]
        for i in dace.map[1:N]:
            lowest[i] = min(a[i], a[i - 1])
        for i in dace.map[1:N]:
            a[i] = lowest[i]


@dace.program
def colliding(out: dace.float64[N], b: dace.float64[N]) -> None:
    for i in range(N):
        out[(i * i) % N] = b[i]


def session(program: DaceProgram, tmp_path: Path) -> Session:
    sut = Session(program.to_sdfg(simplify=True), work_dir=str(tmp_path), sizes={"N": SIZE, "T": ITERATIONS})
    sut.canonicalize()
    sut.describe()
    return sut


def loop_labels(sut: Session) -> list[str]:
    return [label for label, (obj, _) in sut.row_index().items() if isinstance(obj, LoopRegion)]


def the_loop(sut: Session) -> str:
    (label,) = loop_labels(sut)
    return label


def exit_loop(
    sut: Session, loop: str | None = None, tolerance: float | None = None, every: int = 1, because: str = ""
) -> str:
    """Apply the exit, which must apply, and the reason it answers."""
    done = sut.apply_move(EXIT, [loop or the_loop(sut)], tolerance=tolerance, every=every, because=because)
    assert done.status is MoveStatus.APPLIED, done
    return done.reason


def arguments(sdfg: dace.SDFG, **given: np.ndarray) -> dict[str, np.ndarray]:
    """Values in [0, 1), seeded per argument, for every array argument of ``sdfg`` that ``given`` leaves out."""
    out = dict(given)
    for seed, (name, desc) in enumerate(sorted((n, d) for n, d in sdfg.arrays.items() if not d.transient)):
        if name not in out:
            shape = [SIZE if str(extent) == "N" else int(extent) for extent in desc.shape]
            out[name] = np.random.default_rng(seed).random(shape)
    return out


def path_start() -> np.ndarray:
    """Distances on a path of :func:`arguments`' weights, the first :data:`FINAL` of them final already."""
    weights = arguments(relaxation.to_sdfg(simplify=True))["w"]
    dist = np.full(SIZE, 1e9)
    dist[0] = 0.0
    dist[1 : FINAL + 1] = weights[1 : FINAL + 1].cumsum()
    return dist


def run(sdfg: dace.SDFG, **given: np.ndarray) -> tuple[dict[str, np.ndarray], int]:
    """What a copy of ``sdfg`` leaves in its arguments, and the iterations its innermost loop ran. The counter is added
    to the copy, after the move, so it is no state the move saw."""
    twin = copy.deepcopy(sdfg)
    twin.add_array("iterations", [1], dace.int64)
    loop = [r for r in twin.all_control_flow_regions(recursive=True) if isinstance(r, LoopRegion)][-1]
    count = loop.add_state_before(loop.start_block, "count", is_start_block=True)
    task = count.add_tasklet("add", {"_before"}, {"_after"}, "_after = _before + 1")
    count.add_edge(count.add_read("iterations"), None, task, "_before", dace.Memlet("iterations[0]"))
    count.add_edge(task, "_after", count.add_write("iterations"), None, dace.Memlet("iterations[0]"))
    twin.name = f"{twin.name}_{twin.hash_sdfg()[:12]}"
    values = arguments(sdfg, **{name: value.copy() for name, value in given.items()})
    ran = np.zeros(1, np.int64)
    symbols = {name: {"N": SIZE, "T": ITERATIONS}[name] for name in map(str, twin.free_symbols)}
    twin(**values, iterations=ran, **symbols)
    return values, int(ran[0])


def assert_bitwise(got: dict[str, np.ndarray], want: dict[str, np.ndarray]) -> None:
    for name, value in want.items():
        np.testing.assert_array_equal(got[name], value, err_msg=name)


def test_a_settled_relaxation_leaves_early_with_bitwise_equal_distances_and_is_proven(tmp_path: Path) -> None:
    sut = session(relaxation, tmp_path)
    start = path_start()
    full, ran = run(sut.sdfg, dist=start)

    reason = exit_loop(sut)
    early, stopped = run(sut.sdfg, dist=start)

    assert "proven" in reason, reason
    assert ran == ITERATIONS
    # one sweep per distance still open, and the one that changes nothing
    assert stopped == SIZE - FINAL
    assert_bitwise(early, full)
    assert any(name.startswith("converged_before_") for name in sut.sdfg.arrays)


def test_the_transformation_applies_without_a_session() -> None:
    sdfg = relaxation.to_sdfg(simplify=True)
    (loop,) = [r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion)]
    start = path_start()
    full, _ = run(sdfg, dist=start)

    ExitOnConvergence.apply_to(sdfg, loop=loop)
    sdfg.validate()
    early, stopped = run(sdfg, dist=start)

    assert stopped == SIZE - FINAL
    assert_bitwise(early, full)


def test_a_loop_that_never_settles_runs_every_step(tmp_path: Path) -> None:
    sut = session(jacobi, tmp_path)
    full, ran = run(sut.sdfg)

    exit_loop(sut)
    early, stopped = run(sut.sdfg)

    assert (ran, stopped) == (20, 20)
    assert_bitwise(early, full)


def test_every_fourth_iteration_compares_only_then(tmp_path: Path) -> None:
    sut = session(relaxation, tmp_path)
    start = path_start()
    full, _ = run(sut.sdfg, dist=start)

    exit_loop(sut, every=4)
    early, stopped = run(sut.sdfg, dist=start)

    settled = SIZE - FINAL
    assert stopped == settled + (-settled % 4)
    assert_bitwise(early, full)


# Reproducer (never remove): a flag kept across iterations made an inner loop leave at once the second time it ran
def test_an_exit_inside_an_outer_loop_starts_over_each_time(tmp_path: Path) -> None:
    sut = session(restarted, tmp_path)
    start = path_start()
    full, ran = run(sut.sdfg, dist=start)
    inner = loop_labels(sut)[-1]

    exit_loop(sut, inner, every=3)
    early, stopped = run(sut.sdfg, dist=start)

    assert stopped < ran
    assert_bitwise(early, full)


def refused_without_because(
    sut: Session, why: str, containers: Sequence[str] = (), tolerance: float | None = None
) -> None:
    before = sut.view()

    done = sut.apply_move(EXIT, [the_loop(sut)], containers=containers, tolerance=tolerance)

    assert (done.status, done.refusal) == (MoveStatus.ILLEGAL, Refusal.ARGUMENT), done
    assert why in done.reason and "because" in done.reason, done.reason
    assert sut.view() == before
    assumed = sut.apply_move(EXIT, [the_loop(sut)], containers=containers, tolerance=tolerance, because=BECAUSE)
    assert (assumed.status, assumed.legality) == (MoveStatus.APPLIED, Legality.ASSUMED), assumed
    assert assumed.warning == f"assumes: {BECAUSE}"
    assert "proven" not in assumed.reason


def test_a_body_that_reads_the_counter_is_not_proven(tmp_path: Path) -> None:
    refused_without_because(session(clamp_to_step, tmp_path), "reads the loop counter")


def test_a_part_of_the_carried_state_is_not_proven(tmp_path: Path) -> None:
    refused_without_because(session(two_states, tmp_path), "hands b to the next", containers=["a"])


def test_a_tolerance_is_not_proven(tmp_path: Path) -> None:
    refused_without_because(session(relaxation, tmp_path), "tolerance", tolerance=1e-12)


@pytest.mark.parametrize("tolerance", [None, 1e9])
def test_a_nan_always_counts_as_moved(tolerance: float | None, tmp_path: Path) -> None:
    sut = session(jacobi, tmp_path)
    exit_loop(sut, tolerance=tolerance, because=BECAUSE)
    with_hole = np.ones(SIZE)
    with_hole[3] = np.nan

    _, settled = run(sut.sdfg, a=np.ones(SIZE))
    _, with_nan = run(sut.sdfg, a=with_hole)
    _, with_infinity = run(sut.sdfg, a=np.full(SIZE, np.inf))

    assert (settled, with_nan, with_infinity) == (1, 20, 1)


def test_a_tolerance_leaves_once_no_element_moves_further(tmp_path: Path) -> None:
    sut = session(jacobi, tmp_path)
    exit_loop(sut, tolerance=10.0, because=BECAUSE)

    _, stopped = run(sut.sdfg)

    assert stopped == 1


def test_a_total_the_body_adds_onto_is_carried_and_keeps_its_value(tmp_path: Path) -> None:
    sut = session(summing, tmp_path)
    (loop,) = [r for r in sut.sdfg.all_control_flow_regions() if isinstance(r, LoopRegion)]
    assert list(carried(loop)) == ["a", "total"]
    # Threads add up the total in any order, so its terms are multiples of 1/1024, whose sums never round
    given = {"a": np.random.default_rng(0).integers(1, 1024, SIZE) / 1024, "total": np.array([0.5])}
    full, _ = run(sut.sdfg, **given)

    reason = exit_loop(sut)
    early, stopped = run(sut.sdfg, **given)

    assert "proven" in reason, reason
    assert stopped == ITERATIONS
    assert_bitwise(early, full)


def test_a_total_the_body_starts_over_is_not_carried() -> None:
    sdfg = resummed.to_sdfg(simplify=True)
    (loop,) = [r for r in sdfg.all_control_flow_regions() if isinstance(r, LoopRegion)]

    assert list(carried(loop)) == ["a"]


# Reproducer (never remove): canonicalize lifts the product to a contraction with beta 1, which adds onto c without a
# read edge, so the exit was proven without c and c lost all but the first products
def test_a_total_a_contraction_adds_onto_is_carried_and_keeps_its_value(tmp_path: Path) -> None:
    sut = session(adding_products, tmp_path)
    ones = np.ones((SIZE, SIZE))
    given = {"c": np.zeros((SIZE, SIZE)), "one": ones}
    full, _ = run(sut.sdfg, **given)

    reason = exit_loop(sut)
    early, stopped = run(sut.sdfg, **given)

    assert "proven" in reason and "c" in reason.split("watching")[1], reason
    assert stopped == ITERATIONS
    assert_bitwise(early, full)


# Reproducer (never remove): the kernel of that contraction names c as an output only, which hid the addition again
def test_a_total_a_kernel_adds_onto_is_carried(tmp_path: Path) -> None:
    sut = session(adding_products, tmp_path)
    rows = sut.row_index().items()
    (call,) = [label for label, (obj, _) in rows if isinstance(obj, nodes.LibraryNode) and obj.folds_onto_output()]
    assert sut.set_scope([call]).status is MoveStatus.APPLIED
    (loop,) = [region for region in sut.sdfg.all_control_flow_regions() if isinstance(region, LoopRegion)]

    assert "c" in carried(loop)


def hand_loop(update: str = "t = t + 1") -> tuple[dace.SDFG, LoopRegion]:
    """A loop whose body doubles ``a``, built by hand for what the frontend does not write."""
    sdfg = dace.SDFG("by_hand")
    sdfg.add_array("a", [4], dace.float64)
    loop = LoopRegion("loop", "t < 10", "t", "t = 0", update)
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    task = body.add_tasklet("double", {"_in"}, {"_out"}, "_out = 2 * _in")
    body.add_edge(body.add_read("a"), None, task, "_in", dace.Memlet("a[0]"))
    body.add_edge(task, "_out", body.add_write("a"), None, dace.Memlet("a[0]"))
    return sdfg, loop


def exit_of(loop: LoopRegion, **properties: object) -> ExitOnConvergence:
    sut = ExitOnConvergence()
    sut.loop = loop
    for name, value in properties.items():
        setattr(sut, name, value)
    return sut


def test_a_counter_read_on_an_interstate_edge_is_not_proven() -> None:
    sdfg, loop = hand_loop()
    sdfg.add_symbol("k", dace.int64)
    loop.add_state_after(loop.start_block, "next", assignments={"k": "t"})

    assert exit_of(loop).unproven() == "the body reads the loop counter t"


# Reproducer (never remove): DaCe names no loop counter among the symbols of a C++ tasklet, so the exit was proven
def test_a_counter_read_in_a_cpp_tasklet_is_not_proven() -> None:
    sdfg, loop = hand_loop()
    sdfg.add_array("last", [1], dace.float64)
    state = loop.add_state_after(loop.start_block, "cpp")
    task = state.add_tasklet("keep", {}, {"_out"}, "_out = t;", language=dtypes.Language.CPP)
    state.add_edge(task, "_out", state.add_write("last"), None, dace.Memlet("last[0]"))

    assert exit_of(loop).unproven() == "the body reads the loop counter t"


def test_a_symbol_handed_to_the_next_iteration_is_not_proven() -> None:
    sdfg, loop = hand_loop()
    sdfg.add_symbol("k", dace.int64)
    sdfg.add_symbol("s", dace.int64)
    loop.add_state_after(loop.start_block, "next", condition="s > 0", assignments={"s": "a[0]"})

    assert exit_of(loop).unproven() == "one iteration hands a symbol to the next"


@pytest.mark.parametrize(
    ("properties", "why", "refusal"),
    [
        ({"tolerance": -1.0}, "tolerance", Refusal.ARGUMENT),
        ({"tolerance": float("inf")}, "tolerance", Refusal.ARGUMENT),
        ({"tolerance": float("nan")}, "tolerance", Refusal.ARGUMENT),
        ({"every": 0}, "every", Refusal.ARGUMENT),
        ({"watch": ["missing"]}, "no array or scalar", Refusal.ARGUMENT),
        ({"watch": ["read_only"]}, "does not write", Refusal.ARGUMENT),
    ],
)
def test_arguments_that_name_no_comparison_are_refused(
    properties: dict[str, object], why: str, refusal: Refusal
) -> None:
    sdfg, loop = hand_loop()
    sdfg.add_array("read_only", [4], dace.float64)

    refused = exit_of(loop, **properties).refusal()

    assert refused is not None and why in refused and refused.refusal is refusal, refused


def test_a_loop_with_a_stride_takes_an_exit_but_not_every_so_often() -> None:
    _, loop = hand_loop("t = t + 2")

    assert exit_of(loop).refusal() is None
    refused = exit_of(loop, every=2).refusal()

    assert refused is not None and refused.refusal is Refusal.WRONG_ROW_KIND, refused


def test_an_array_in_gpu_memory_is_not_compared() -> None:
    sdfg, loop = hand_loop()
    sdfg.arrays["a"].storage = dtypes.StorageType.GPU_Global

    refused = exit_of(loop).refusal()

    assert refused is not None and "GPU memory" in refused, refused


def test_an_array_whose_shape_the_loop_assigns_is_not_compared() -> None:
    sdfg, loop = hand_loop()
    sdfg.add_symbol("k", dace.int64)
    sdfg.arrays["a"].shape = (dace.symbolic.pystr_to_symbolic("k"),)
    loop.add_state_after(loop.start_block, "next", assignments={"k": "4"})

    refused = exit_of(loop).refusal()

    assert refused is not None and refused.refusal is Refusal.DEPENDENCE, refused


def test_a_loop_with_an_ordered_side_effect_takes_no_exit() -> None:
    _, loop = hand_loop()
    state = loop.start_block
    state.add_tasklet("log", {}, {}, "", side_effects=True)

    refused = exit_of(loop).refusal()

    assert refused is not None and refused.refusal is Refusal.EFFECTS, refused


def test_a_loop_that_carries_nothing_takes_no_exit() -> None:
    sdfg = dace.SDFG("nothing")
    loop = LoopRegion("loop", "t < 10", "t", "t = 0", "t = t + 1")
    sdfg.add_node(loop, is_start_block=True)
    loop.add_state("body", is_start_block=True)

    refused = exit_of(loop).refusal()

    assert refused is not None and refused.refusal is Refusal.WRONG_ROW_KIND, refused


def test_a_loop_that_communicates_takes_no_exit(tmp_path: Path) -> None:
    sut = session(residual_in_time_loop, tmp_path)

    done = sut.apply_move(EXIT, [the_loop(sut)], because=BECAUSE)

    assert (done.status, done.refusal) == (MoveStatus.ILLEGAL, Refusal.COMMUNICATION), done
    assert sut.list_moves(EXIT) == []


def test_a_loop_takes_the_exit_once(tmp_path: Path) -> None:
    sut = session(relaxation, tmp_path)
    exit_loop(sut)

    again = sut.apply_move(EXIT, [the_loop(sut)])

    assert again.status is MoveStatus.ILLEGAL and "already" in again.reason, again
    assert sut.list_moves(EXIT) == []


def test_the_move_is_listed_on_the_loop_without_values(tmp_path: Path) -> None:
    sut = session(relaxation, tmp_path)

    (move,) = sut.list_moves(EXIT)

    assert (move.labels, move.containers, move.tolerance, move.every) == ((the_loop(sut),), [], None, 1)


def test_a_loop_with_the_exit_is_costed_at_all_its_iterations(tmp_path: Path) -> None:
    sut = session(relaxation, tmp_path)
    loop = the_loop(sut)

    exit_loop(sut, every=4)
    (body,) = [r for r in sut.sdfg.nodes() if isinstance(r, LoopRegion)]

    assert body.has_break
    assert "no work or depth" not in sut.work_depth([loop_labels(sut)[0]])


def test_rollback_takes_the_exit_back(tmp_path: Path) -> None:
    sut = session(relaxation, tmp_path)
    before, arrays = sut.view(), set(sut.sdfg.arrays)
    exit_loop(sut)

    done = sut.apply_move("rollback", [])

    assert (done.status, done.legality) == (MoveStatus.APPLIED, Legality.CHECKED), done
    assert (sut.view(), set(sut.sdfg.arrays)) == (before, arrays)


def test_an_applied_move_says_who_answers_for_it(tmp_path: Path) -> None:
    sut = session(relaxation, tmp_path)
    loop = the_loop(sut)
    checked = sut.apply_move("tile-for", [loop], tile_sizes=[4])
    refused = sut.apply_move("tile-for", [loop_labels(sut)[0]], tile_sizes=[1])
    sut.apply_move("rollback", [])

    proven = sut.apply_move(EXIT, [the_loop(sut)])
    sut.apply_move("rollback", [])
    assumed = sut.apply_move("early-exit", [the_loop(sut)], condition="dist[0] < 0", because=BECAUSE)
    other = session(colliding, tmp_path / "colliding")
    forced = other.apply_move("for-to-doall", [the_loop(other)], force=True)

    assert [done.status for done in (checked, proven, assumed, forced)] == [MoveStatus.APPLIED] * 4
    assert [done.legality for done in (checked, refused, proven, assumed, forced)] == [
        Legality.CHECKED,
        None,
        Legality.CHECKED,
        Legality.ASSUMED,
        Legality.ASSUMED,
    ]
    assert proven.warning is None


def test_the_measured_program_with_the_exit_matches_the_reference(tmp_path: Path) -> None:
    sut = session(relaxation, tmp_path)
    inputs = {"dist": path_start(), "w": arguments(relaxation.to_sdfg(simplify=True))["w"]}
    want, _ = run(sut.sdfg, **inputs)
    exit_loop(sut)

    report = sut.performance(
        inputs, Reference({"dist": want["dist"]}, rtol=0.0, atol=0.0), codegen=Codegen.FIRST
    ).structured

    assert (report.correct, report.error) == (True, ""), report
