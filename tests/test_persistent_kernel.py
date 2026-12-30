# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""``persistent-kernel``: a time loop of doalls inside a kernel runs as one persistent kernel (DaCe's MegakernelLoops). On the
GPU that is one launch instead of one per doall and step; on the CPU, where code generation already runs the loop in
one OpenMP team, its doalls share the work without an implicit barrier each and synchronize explicitly."""

import re
from pathlib import Path

import dace
import numpy as np
import pytest
from dace.libraries.standard.nodes.external_call import external_calls
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion

from tactics.bench_data import Setup
from tactics.ir.extract import Boundary
from tactics.ir.introspect import tree_rows
from tactics.records import MoveStatus, Refusal
from tactics.server import started_session
from tactics.session import Codegen, Session
from tactics.stages.canonicalize import Targets
from tactics.stages.kernel import scheduled_kernel, with_megakernel_blocks
from tactics.stages.performance import Reference
from tactics.stages.scopes import node_boundary
from tactics.wire import Stage

N = dace.symbol("N", dtype=dace.int64)
T = dace.symbol("T", dtype=dace.int64)
SIZE, STEPS = 64, 5


@dace.program
def steps(a: dace.float64[N], b: dace.float64[N]) -> None:
    for _ in range(T):
        for i in dace.map[1 : N - 1]:
            b[i] = (a[i - 1] + a[i] + a[i + 1]) / 3.0
        for i in dace.map[1 : N - 1]:
            a[i] = b[i]


@dace.program
def two_loops(a: dace.float64[N], b: dace.float64[N]) -> None:
    for _ in range(T):
        for i in dace.map[1 : N - 1]:
            b[i] = (a[i - 1] + a[i] + a[i + 1]) / 3.0
        for i in dace.map[1 : N - 1]:
            a[i] = b[i]
    for _ in range(N):  # another trip count than the first loop's, so canonicalization keeps the two loops apart
        for i in dace.map[1 : N - 1]:
            b[i] = (a[i - 1] + a[i + 1]) / 2.0
        for i in dace.map[1 : N - 1]:
            a[i] = b[i]


@dace.program
def steps_with_if(a: dace.float64[N], b: dace.float64[N]) -> None:
    for t in range(T):
        if t > 0:
            for i in dace.map[0:N]:
                b[i] = a[i] + b[i]
            for i in dace.map[0:N]:
                a[i] = b[i] * 0.5
        else:
            for i in dace.map[0:N]:
                b[i] = a[i]


def offered(sut: Session, kernel: str) -> list[tuple[str, ...]]:
    """The rows of ``kernel`` that list_moves offers to persistent-kernel, one tuple per offer."""
    return [move.labels for move in sut.list_moves("persistent-kernel", scope=kernel)]


def loops(sut: Session, kernel: str) -> list[str]:
    return [label for label in tree_rows(sut.move_programs(kernel)[0]) if label.startswith("for")]


def tree_doalls(sut: Session, kernel: str) -> list[str]:
    return [label for label in tree_rows(sut.move_programs(kernel)[0]) if label.startswith("doall")]


def two_loops_scoped(tmp_path: Path) -> tuple[Session, str, str, str]:
    """``two_loops`` with both time loops in one kernel: the session, the kernel, the first and the second loop."""
    sut = Session(two_loops.to_sdfg(simplify=True), work_dir=str(tmp_path), sizes={"N": SIZE, "T": STEPS})
    sut.canonicalize()
    loops = [label for label in sut.row_index() if label.startswith("for")]
    assert len(loops) == 2 and sut.set_scope(loops).status is MoveStatus.APPLIED
    (ext,) = external_calls(sut.sdfg)
    first, second = sorted(run[0] for run in offered(sut, ext.name) if len(run) == 1)
    return sut, ext.name, first, second


def two_loops_data() -> tuple[dict[str, np.ndarray], Reference]:
    a = np.linspace(0.0, 1.0, SIZE)
    want = a.copy()
    for _ in range(STEPS):
        want[1:-1] = (want[:-2] + want[1:-1] + want[2:]) / 3.0
    for _ in range(SIZE):
        want[1:-1] = (want[:-2] + want[2:]) / 2.0
    return {"a": a, "b": np.zeros(SIZE)}, Reference({"a": want}, 1e-12, 1e-12)


def scoped(tmp_path: Path) -> tuple[Session, str]:
    """The program with its time loop as one kernel."""
    sut = Session(steps.to_sdfg(simplify=True), work_dir=str(tmp_path), sizes={"N": SIZE, "T": STEPS})
    sut.canonicalize()
    (loop,) = [label for label in sut.row_index() if label.startswith("for")]
    assert sut.set_scope([loop]).status is MoveStatus.APPLIED
    (ext,) = external_calls(sut.sdfg)
    return sut, ext.name


def parallel_regions(source: str) -> int:
    return len(re.findall(r"#pragma omp parallel\b", source))


def data(size: int = SIZE) -> tuple[dict[str, np.ndarray], Reference]:
    a = np.linspace(0.0, 1.0, size)
    want = a.copy()
    for _ in range(STEPS):
        b = want.copy()
        b[1:-1] = (want[:-2] + want[1:-1] + want[2:]) / 3.0
        want[1:-1] = b[1:-1]
    return {"a": a, "b": np.zeros(size)}, Reference({"a": want}, 1e-12, 1e-12)


def test_a_doall_and_its_persistent_kernel_do_not_both_set_a_schedule(tmp_path: Path) -> None:
    """Reproducer (never remove): the move applied by losing the persistent run, since DaCe's team shares the work of
    its doalls out statically."""
    sut, kernel = scoped(tmp_path)
    ((loop,),) = offered(sut, kernel)
    first = sut.list_moves("set-schedule-cpu", scope=kernel)[0]
    sut.apply_move("persistent-kernel", [loop], scope=kernel)

    inside = sut.apply_move("set-schedule-cpu", first.labels, scope=kernel, schedule="dynamic")

    assert (inside.status, inside.refusal) == (MoveStatus.ILLEGAL, Refusal.ARGUMENT), inside
    assert sut.list_moves("set-schedule-cpu", scope=kernel) == [], "what is refused is not offered"
    assert sut.persistent_of(kernel) == {loop}
    assert parallel_regions(sut.default_kernel(kernel).unit.read_text()) == 1

    sut.apply_move("rollback", [])
    scheduled = sut.apply_move("set-schedule-cpu", first.labels, scope=kernel, schedule="dynamic")
    assert offered(sut, kernel) == [], "what is refused is not offered"
    (loop,) = loops(sut, kernel)  # the move renamed the rows
    after = sut.apply_move("persistent-kernel", [loop], scope=kernel)

    assert scheduled.status is MoveStatus.APPLIED, scheduled
    assert (after.status, after.refusal) == (MoveStatus.ILLEGAL, Refusal.ARGUMENT), after
    # the pragma is the move's product
    assert sut.default_kernel(kernel).unit.read_text().count("schedule(dynamic)") == 1


def test_a_schedule_set_before_the_kernel_moved_to_the_gpu_still_counts(tmp_path: Path) -> None:
    """Reproducer (never remove): the kernel became persistent on the GPU, and back on the CPU its schedule was gone."""
    sut = Session(
        steps.to_sdfg(simplify=True), Targets(gpu=True), work_dir=str(tmp_path), sizes={"N": SIZE, "T": STEPS}
    )
    sut.canonicalize()
    assert sut.set_scope([label for label in sut.row_index() if label.startswith("for")]).status is MoveStatus.APPLIED
    (kernel,) = sut.kernels()
    first = sut.list_moves("set-schedule-cpu", scope=kernel)[0]
    sut.apply_move("set-schedule-cpu", first.labels, scope=kernel, schedule="dynamic")
    assert sut.apply_move("run-on-gpu", [kernel]).status is MoveStatus.APPLIED

    done = sut.apply_move("persistent-kernel", loops(sut, kernel), scope=kernel)

    assert (done.status, done.refusal) == (MoveStatus.ILLEGAL, Refusal.ARGUMENT), done


def test_a_persistent_loop_inside_another_keeps_its_schedule(tmp_path: Path) -> None:
    """Reproducer (never remove): the check looked at the outermost loop only, and tiling puts the persistent one in
    another."""
    sut, kernel = scoped(tmp_path)
    sut.apply_move("persistent-kernel", loops(sut, kernel), scope=kernel)

    tiled = sut.apply_move("tile-for", loops(sut, kernel), scope=kernel, tile_sizes=[2])

    assert tiled.status is MoveStatus.APPLIED, tiled
    assert len(loops(sut, kernel)) == 2
    assert sut.list_moves("set-schedule-cpu", scope=kernel) == []
    (doall, *_) = tree_doalls(sut, kernel)
    refused = sut.apply_move("set-schedule-cpu", [doall], scope=kernel, schedule="dynamic")
    assert (refused.status, refused.refusal) == (MoveStatus.ILLEGAL, Refusal.ARGUMENT), refused


@pytest.mark.parametrize("placed", [False, True], ids=["unplaced", "placed"])
def test_a_move_in_a_persistent_kernel_keeps_it_persistent(placed: bool, tmp_path: Path) -> None:
    """Reproducer (never remove): any later move relabeled the blocks, and the persistent run was silently lost. In a
    placed kernel the move was refused, since the check read the body from before it."""
    sut, kernel = scoped(tmp_path)
    if placed:
        assert sut.apply_move("run-on-cpu", [kernel]).status is MoveStatus.APPLIED
    ((loop,),) = offered(sut, kernel)
    sut.apply_move("persistent-kernel", [loop], scope=kernel)

    row = sut.list_moves("tile-doall", scope=kernel)[0]
    moved = sut.apply_move("tile-doall", row.labels, scope=kernel, tile_sizes=[8])

    assert moved.status is MoveStatus.APPLIED, moved
    assert len(sut.persistent_of(kernel)) == 1
    assert parallel_regions(sut.default_kernel(kernel).unit.read_text()) == 1
    assert sut.performance(*data()).structured.correct is True


def test_the_time_loop_runs_in_one_parallel_region_and_computes_the_same(tmp_path: Path) -> None:
    sut, kernel = scoped(tmp_path)
    before = sut.default_kernel(kernel).unit.read_text()

    ((loop,),) = offered(sut, kernel)
    done = sut.apply_move("persistent-kernel", [loop], scope=kernel)

    after = sut.default_kernel(kernel).unit.read_text()
    assert done.status is MoveStatus.APPLIED
    # unspecialized, each doall of the step (the copy too) opens its own team; the move runs them all in one
    assert parallel_regions(after) == 1 < parallel_regions(before), "one team runs the whole time loop"
    assert "nowait" not in before and "#pragma omp barrier" not in before
    assert after.count("nowait") == 2 and "#pragma omp barrier" in after, "each doall shares work, then synchronizes"
    assert sut.performance(*data()).structured.correct is True
    sut.expand([label for label in sut.row_index() if label.startswith("state")])
    (row,) = [line for line in sut.describe().splitlines() if f"{kernel}  LIBNODE" in line]
    assert row.endswith(f"persistent: {loop}"), "the tree names the loop that runs persistent"
    assert offered(sut, kernel) == [], "a kernel holds one persistent run"
    sut.apply_move("rollback", [])
    assert sut.persistent_of(kernel) == frozenset()


def test_only_the_named_loop_runs_persistent(tmp_path: Path) -> None:
    sut, kernel, first, second = two_loops_scoped(tmp_path)
    assert (first, second) in offered(sut, kernel), "the two consecutive loops are offered as one run"

    done = sut.apply_move("persistent-kernel", [second], scope=kernel)

    source = sut.default_kernel(kernel).unit.read_text()
    assert done.status is MoveStatus.APPLIED
    assert sut.persistent_of(kernel) == {second}
    assert source.count("nowait") == 2, "only the second loop's two doalls share work without an implicit barrier"


def test_two_consecutive_loops_run_as_one_persistent_kernel_and_compute_the_same(tmp_path: Path) -> None:
    sut, kernel, first, second = two_loops_scoped(tmp_path)

    done = sut.apply_move("persistent-kernel", [first, second], scope=kernel)

    source = sut.default_kernel(kernel).unit.read_text()
    assert done.status is MoveStatus.APPLIED
    assert sut.persistent_of(kernel) == {first, second}
    assert parallel_regions(source) == 1 and source.count("nowait") == 4, "one team runs both loops' four doalls"
    assert sut.performance(*two_loops_data()).structured.correct is True


def test_rows_of_two_regions_a_second_run_and_an_unknown_kernel_are_refused(tmp_path: Path) -> None:
    sut, kernel, first, second = two_loops_scoped(tmp_path)
    body = sut.kernel(kernel).standalone_sdfg
    inner = next(
        entry.map.label
        for entry, _ in next(
            r for r in body.all_control_flow_regions(recursive=True) if r.label == first
        ).all_nodes_recursive()
        if isinstance(entry, dace.nodes.MapEntry)
    )

    split = sut.apply_move("persistent-kernel", [inner, second], scope=kernel)
    unknown = sut.apply_move("persistent-kernel", [second], scope="no_such_kernel")
    sut.apply_move("persistent-kernel", [second], scope=kernel)
    again = sut.apply_move("persistent-kernel", [first], scope=kernel)

    assert (split.status, split.refusal) == (MoveStatus.ILLEGAL, Refusal.WRONG_ROW_KIND)
    assert (unknown.status, unknown.refusal) == (MoveStatus.NOT_FOUND, Refusal.UNKNOWN_LABEL)
    assert (again.status, again.refusal) == (MoveStatus.ILLEGAL, Refusal.ARGUMENT)


def gpu_steps(tmp_path: Path) -> tuple[Session, str, str, str]:
    """``steps``' time loop as one GPU kernel: the session, the kernel, the loop and one of its doalls."""
    sut = Session(steps.to_sdfg(simplify=True), targets=Targets(gpu=True), work_dir=str(tmp_path))
    sut.canonicalize()
    (loop,) = [label for label in sut.row_index() if label.startswith("for")]
    kernel = sut.set_scope([loop]).reason
    assert sut.apply_move("run-on-gpu", [kernel]).status is MoveStatus.APPLIED
    ((inner,),) = {run for run in sut.runs_of(kernel) if len(run) == 1}
    doall = sut.list_moves("set-schedule-gpu", scope=kernel)[0].labels[0]
    return sut, kernel, inner, doall


# Reproducer (never remove): a block chosen for a doall of a persistent run was kept and had no effect
def test_a_doall_takes_no_block_of_its_own_inside_a_persistent_gpu_kernel(tmp_path: Path) -> None:
    sut, kernel, loop, doall = gpu_steps(tmp_path)
    assert sut.apply_move("persistent-kernel", [loop], scope=kernel).status is MoveStatus.APPLIED

    refused = sut.apply_move("set-schedule-gpu", [doall], scope=kernel, block=[128])

    assert (refused.status, refused.refusal) == (MoveStatus.ILLEGAL, Refusal.ARGUMENT)
    assert "persistent kernel" in str(refused.reason)
    assert sut.list_moves("set-schedule-gpu", scope=kernel) == []


@pytest.mark.parametrize("persistent", ["persistent-kernel", "run-on-gpu-persistent"])
def test_a_loop_whose_doall_has_a_block_of_its_own_does_not_run_persistent(persistent: str, tmp_path: Path) -> None:
    sut, kernel, loop, doall = gpu_steps(tmp_path)
    assert sut.apply_move("set-schedule-gpu", [doall], scope=kernel, block=[128]).status is MoveStatus.APPLIED

    refused = (
        sut.apply_move(persistent, [loop], scope=kernel)
        if persistent == "persistent-kernel"
        else sut.apply_move(persistent, [kernel])
    )

    assert refused.status is MoveStatus.ILLEGAL
    assert doall in str(refused.reason) and sut.persistent_of(kernel) == frozenset()


# 2**20 doalls' iterations exceed the threads a GPU holds at once, so the size test takes the kernel-per-doall path
@pytest.mark.gpu
@pytest.mark.parametrize("size", [SIZE, 1 << 20])
def test_a_persistent_gpu_time_loop_computes_the_reference_on_both_sides_of_its_size_test(
    tmp_path: Path, size: int
) -> None:
    sut = Session(
        steps.to_sdfg(simplify=True), targets=Targets(gpu=True), work_dir=str(tmp_path), sizes={"N": size, "T": STEPS}
    )
    sut.canonicalize()
    (loop,) = [label for label in sut.row_index() if label.startswith("for")]
    kernel = sut.set_scope([loop]).reason

    done = sut.apply_move("run-on-gpu-persistent", [kernel])

    assert done.status is MoveStatus.APPLIED, done.reason
    assert sut.performance(*data(size)).structured.correct is True


# Reproducer: megakernel block conflicted with 16x16 thread blocks (#113, jacobi_2d)
def test_a_persistent_gpu_time_loop_of_2d_doalls_renders_as_one_megakernel(tmp_path: Path) -> None:
    """spcl/tactics#113: ``jacobi_2d``'s time loop on the GPU, persistent: its 2-D doalls take the megakernel's 1-D
    block, so the GPU tiling makes no 16x16 thread blocks that conflict with the megakernel's launch."""
    sut = started_session(
        Setup(kernel="jacobi_2d", preset="S", datatype="float64", gpu=True, shared_root=str(tmp_path)),
        codegen=Codegen.FIRST,
    )
    sut.run_defaults(Stage.MOVES)
    kernel = sut.set_scope(["for0"]).reason
    sut.run_defaults(Stage.SCOPES)

    done = sut.apply_move("run-on-gpu-persistent", [kernel])
    sut.finalize_scope()
    src = sut.default_kernel(kernel)

    assert done.status is MoveStatus.APPLIED, done.reason
    assert src.device == "gpu" and src.device_unit is not None
    assert len(re.findall(r"__global__[^;{]*run_megakernel", src.device_unit.read_text())) == 1


# Reproducer: list_moves raised KeyError: None on an if in a time loop (#110)
def test_a_kernel_whose_time_loop_holds_an_if_lists_its_moves(tmp_path: Path) -> None:
    """spcl/tactics#110: the walk over the kernel's regions yields the conditional, which has no start block."""
    sut = Session(steps_with_if.to_sdfg(simplify=True), work_dir=str(tmp_path), sizes={"N": SIZE, "T": STEPS})
    sut.canonicalize()
    (loop,) = [label for label in sut.row_index() if label.startswith("for")]
    assert sut.set_scope([loop]).status is MoveStatus.APPLIED
    (ext,) = external_calls(sut.sdfg)

    assert offered(sut, ext.name) == [(loop,)], "the time loop holding the if is offered whole"
    assert sut.list_scope_moves(scope=ext.name), "the kernel's scope moves are listed"
    assert sut.list_scope_moves(), "and so are every kernel's"


@pytest.mark.parametrize("blocks", [{"gone"}, {"gone", "loop"}])
def test_a_kernel_whose_persistent_blocks_are_gone_is_not_built_without_them(blocks: set[str], tmp_path: Path) -> None:
    """Reproducer (never remove): a move renamed the loop, and the kernel was built as if it had never been persistent."""
    sut, kernel = scoped(tmp_path)
    (loop,) = [run for run in offered(sut, kernel) if len(run) == 1]
    ext = sut.kernels()[kernel]
    named = frozenset(loop[0] if block == "loop" else block for block in blocks)

    with pytest.raises(ValueError, match="no persistent kernel any more"):
        scheduled_kernel(ext, node_boundary(ext), named)
    scheduled_kernel(ext, node_boundary(ext), frozenset(loop))


# Reproducer: a 0-D map got a 1-D thread block (stages review, kernel.py).
def test_with_megakernel_blocks_leaves_a_dimensionless_map_without_a_block() -> None:
    sdfg = dace.SDFG("zerod")
    sdfg.add_array("a", [1], dace.float64)
    loop = LoopRegion("loop", "loop_i < 4", "loop_i", "loop_i = 0", "loop_i = loop_i + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    (entry, _) = body.add_map("flat", {})
    boundary = Boundary(inputs=[], outputs=[], symbols=[], nsdfg_node=None, state=None, standalone_sdfg=sdfg)

    with_megakernel_blocks(boundary, {"loop"})

    assert not entry.map.gpu_block_size


# Reproducer: MAX_BLOCK_DIMS was defined twice (stages review, kernel.py).
def test_a_megakernel_block_of_a_four_dimensional_doall_has_the_three_dimensions_a_gpu_offers() -> None:
    sdfg = dace.SDFG("deep")
    loop = LoopRegion("loop", "i < 4", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    loop.add_state("body", is_start_block=True).add_map("deep", dict.fromkeys("abcd", "0:4"))
    boundary = Boundary(inputs=[], outputs=[], symbols=[], nsdfg_node=None, state=None, standalone_sdfg=sdfg)

    blocked = with_megakernel_blocks(boundary, {"loop"}).standalone_sdfg

    (entry,) = [node for node, _ in blocked.all_nodes_recursive() if isinstance(node, nodes.MapEntry)]
    assert len(entry.map.gpu_block_size) == 3
