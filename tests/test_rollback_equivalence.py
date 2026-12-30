# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``rollback`` after any move gives back the program before it: the same SDFG, the same row labels and the same tree
text. apply_move's description tells the agent to prefer ``rollback`` over an inverse move, so this must hold
for every move kind. One listed move of each kind is applied and rolled back on every fixture program of the session
tests."""

import inspect
from collections.abc import Callable
from pathlib import Path
from typing import Any

import comm_rank_programs
import dace
import pytest
import test_complex_to_real
import test_convergence
import test_doall_tiling
import test_early_exit
import test_hoist_invariant_moves as hoist_fixtures
import test_inline_library
import test_lib_motion_moves
import test_loop_interchange
import test_move_soundness
import test_persistent_kernel
import test_pipeline_depth
import test_run_on
import test_session_moves
import test_sink_invariant_code
import test_skew_wavefront
import test_split_doall
import test_storage_moves
import test_unroll_config_moves
import test_vectorize_doall_and_c_view as vectorize_fixtures
from dace.frontend.python.parser import DaceProgram
from helpers import (
    NOT_MOVE_ARGUMENTS,
    apply_listed,
    canonical_session_of,
    canonicalize_unfused,
    chain,
    listed_move,
    make_session,
    only_move,
    state_of,
    two_kernels,
    two_time_loops,
)

from tactics.answer_models import Move, MoveResult
from tactics.records import MoveStatus
from tactics.session import Session
from tactics.stages.categories import INVERSE, MoveName
from tactics.stages.moves import SIZED, SPECS, config_names

#: Why the assumed precision moves of these tests keep results correct.
ROUNDING = "the outputs stay within the check tolerance"

#: Kinds the fixture programs cannot apply as listed (they need values, a scope or a device); each has its own case
#: below, so every kind is applied and rolled back somewhere in this file.
OWN_CASES = {
    MoveName.ROLLBACK: "test_rollback_twice_takes_back_two_moves_and_with_nothing_kept_changes_nothing",
    "propagate-config": "test_rollback_after_propagate_config",
    "specialize-symbol": "test_rollback_after_specialize_symbol",
    "early-exit": "test_rollback_after_early_exit",
    "exit-on-convergence": "test_rollback_after_exit_on_convergence",
    "complex-to-real": "test_rollback_after_complex_to_real",
    "set-schedule-cpu": "test_rollback_after_a_scope_move",
    "set-schedule-gpu": "test_rollback_after_a_scope_move",
    "stage-loads-shared": "test_rollback_after_a_scope_move",
    "vectorize-doall": "test_rollback_after_vectorizing_a_doall",
    "persistent-kernel": "test_rollback_after_a_persistent_kernel",
    "drop-implied-guard": "test_rollback_after_drop_implied_guard",
    "set-fp-mode": "test_rollback_after_set_fp_mode",
    "copy-to-tma": "test_rollback_after_copy_to_tma",
    "set-pipeline-depth": "test_rollback_after_set_pipeline_depth",
    "split-doall": "test_rollback_after_split_doall",
    "split-blocking": "test_rollback_after_split_blocking",
    "run-on-cpu": "test_rollback_after_a_placement_move",
    "run-on-gpu": "test_rollback_after_a_placement_move",
    "run-on-cpu-persistent": "test_rollback_after_a_placement_move",
    "run-on-gpu-persistent": "test_rollback_after_a_placement_move",
    "untile-doall": "test_the_inverse_of_an_earlier_move_is_applied_as_a_move_and_rolled_back",
    "untile-for": "test_the_inverse_of_an_earlier_move_is_applied_as_a_move_and_rolled_back",
}

#: The test modules whose module-level programs are the fixtures here.
FIXTURE_MODULES = (
    test_session_moves,
    test_lib_motion_moves,
    test_skew_wavefront,
    test_unroll_config_moves,
    test_inline_library,
    test_doall_tiling,
    test_move_soundness,
    test_sink_invariant_code,
    test_loop_interchange,
)


def fixture_programs() -> list[tuple[str, dace.SDFG]]:
    """Every module-level program of the move tests, by module and name, and the hoisting tests' built SDFGs."""
    programs = [
        (f"{module.__name__}.{name}", value.to_sdfg(simplify=True))
        for module in FIXTURE_MODULES
        for name, value in inspect.getmembers(module)
        if isinstance(value, DaceProgram)
    ]
    programs += [
        ("product_in_a_loop", hoist_fixtures.product_in_a_loop(rewrites_a=False)),
        ("product_in_a_doall", hoist_fixtures.product_in_a_doall()),
        ("transient_in_a_doall_body", test_storage_moves.transient_in_a_doall_body()),
        ("transient_lifted_out_of_a_doall_body", test_storage_moves.transient_lifted_out_of_a_doall_body()),
    ]
    return programs


#: One applied move and rolled back: ``(program, kind, labels, what differed)``.
Outcome = tuple[str, str, tuple[str, ...], str]


def applied_then_rolled_back(
    session: Session, move: Move, inside: Callable[[], None] = lambda: None
) -> tuple[bool, str]:
    """Apply ``move``, run ``inside`` on the changed program, and roll ``move`` back; whether it applied, and what
    differs afterwards (empty: nothing)."""
    before = state_of(session)
    arguments = {k: v for k, v in move.model_dump().items() if k not in NOT_MOVE_ARGUMENTS}
    result = session.apply_move(move.kind, move.labels, **{**arguments, "because": ROUNDING})
    if result.status is not MoveStatus.APPLIED:
        return False, ""
    inside()
    session.apply_move(MoveName.ROLLBACK, [])
    after = state_of(session)
    parts = ("SDFG", "row labels", "tree text", "kernels")
    return True, ", ".join(part for part, a, b in zip(parts, before, after, strict=True) if a != b)


def uncovered_moves_after(session: Session, name: str, found: list[Outcome], outer: Move) -> None:
    """Apply and roll back one listed move of each kind not yet covered, on the program as it is now, after ``outer``:
    a kind only a move makes possible is covered one move deep. The exact inverse of ``outer`` is left out: the
    session answers it with ``rollback`` itself (its own test below)."""
    covered = {kind for _, kind, _, _ in found}
    if SPECS.keys() <= covered | OWN_CASES.keys():
        return
    for move in session.list_moves():
        answered_by_rollback = move.kind == INVERSE.get(outer.kind) and move.kind not in SIZED
        if move.kind in OWN_CASES or move.kind in covered or answered_by_rollback:
            continue
        applied, differs = applied_then_rolled_back(session, move)
        if applied:
            found.append((name, move.kind, move.labels, differs))
            covered.add(move.kind)


@pytest.fixture(scope="module")
def outcomes(tmp_path_factory: pytest.TempPathFactory) -> list[Outcome]:
    """The first listed move of each kind that applied, on every fixture program, and the uncovered kinds one move
    deep. ``rollback`` restores a kept copy, so a second row of a kind in one program repeats the first.

    Module-scoped and built once, by design: listing and rolling back every fixture program takes minutes, and both
    tests only read the found rows, never mutate them."""
    found: list[Outcome] = []
    for name, sdfg in fixture_programs():
        session = Session(sdfg, work_dir=str(tmp_path_factory.mktemp(name.replace(".", "_"))))
        tried: set[str] = set()
        for move in session.list_moves():
            if move.kind in OWN_CASES or move.kind in tried:
                continue
            applied, differs = applied_then_rolled_back(
                session, move, lambda: uncovered_moves_after(session, name, found, move)
            )
            if applied:
                found.append((name, move.kind, move.labels, differs))
                tried.add(move.kind)
    return found


# The fixtures apply every move kind, relayout's among them: its move reaches apply_requests, which takes Tactics' own
# cast callback from relayout's next release, so both consumers of the outcomes fixture wait for that release.
def test_rollback_after_any_move_gives_back_the_same_program_labels_and_tree(outcomes: list[Outcome]) -> None:
    broken = [(program, kind, labels, differs) for program, kind, labels, differs in outcomes if differs]

    assert outcomes, "no move applied"
    assert not broken, broken


def test_every_move_kind_is_applied_and_rolled_back_by_some_fixture(outcomes: list[Outcome]) -> None:
    covered = {kind for _, kind, _, _ in outcomes}

    missing = set(SPECS) - covered - OWN_CASES.keys()

    assert not missing, f"no fixture program here applies {sorted(missing)}; add one"
    assert set(OWN_CASES.values()) <= set(globals()), "a kind's own case is missing"


def differs_after_rollback(session: Session, apply: Callable[[], MoveResult]) -> str:
    """What differs once ``apply``'s change is rolled back (empty: nothing); it must have applied."""
    before = state_of(session)
    result = apply()
    assert result.status is MoveStatus.APPLIED, result
    session.apply_move(MoveName.ROLLBACK, [])
    parts = ("SDFG", "row labels", "tree text", "kernels")
    return ", ".join(part for part, a, b in zip(parts, before, state_of(session), strict=True) if a != b)


def test_rollback_after_drop_implied_guard(tmp_path: Path) -> None:
    """The guard reads a count only the canonical form makes, so the sweep before canonicalization never lists it."""
    session = make_session(test_session_moves.clip, tmp_path)
    canonicalize_unfused(session)
    move = listed_move(session, "drop-implied-guard")

    assert differs_after_rollback(session, lambda: session.apply_move(move.kind, move.labels)) == ""


def test_rollback_after_a_persistent_kernel(tmp_path: Path) -> None:
    session, kernel = test_persistent_kernel.scoped(tmp_path)
    ((loop,),) = test_persistent_kernel.offered(session, kernel)

    assert differs_after_rollback(session, lambda: session.apply_move("persistent-kernel", [loop], scope=kernel)) == ""


@pytest.mark.parametrize("kind", ["run-on-cpu", "run-on-gpu", "run-on-cpu-persistent", "run-on-gpu-persistent"])
def test_rollback_after_a_placement_move(tmp_path: Path, kind: str) -> None:
    session, kernels = test_run_on.scoped(two_time_loops, tmp_path, gpu=True)

    assert differs_after_rollback(session, lambda: session.apply_move(kind, kernels)) == ""


def test_rollback_twice_takes_back_two_moves_and_with_nothing_kept_changes_nothing(tmp_path: Path) -> None:
    session = make_session(test_session_moves.guarded_map, tmp_path)
    start = state_of(session)
    nothing = session.apply_move(MoveName.ROLLBACK, [])
    for move in session.list_moves()[:2]:
        session.apply_move(
            move.kind, move.labels, **{k: v for k, v in move.model_dump().items() if k not in NOT_MOVE_ARGUMENTS}
        )

    session.apply_move(MoveName.ROLLBACK, [])
    session.apply_move(MoveName.ROLLBACK, [])

    assert nothing.status is MoveStatus.APPLIED and "nothing to roll back" in nothing.reason
    assert state_of(session) == start


def test_rollback_after_propagate_config(tmp_path: Path) -> None:
    session = make_session(test_unroll_config_moves.repeat, tmp_path)
    values = {name: [3] for name in config_names(session.sdfg) if name == "K"}

    differs = differs_after_rollback(session, lambda: session.apply_move("propagate-config", [], config_values=values))

    assert not differs, differs


def test_rollback_after_specialize_symbol(tmp_path: Path) -> None:
    session = make_session(test_unroll_config_moves.repeat, tmp_path)

    differs = differs_after_rollback(
        session,
        lambda: session.apply_move("specialize-symbol", [], symbol="K", value=3, because="K is 3 on every call"),
    )

    assert not differs, differs


def test_rollback_after_exit_on_convergence(tmp_path: Path) -> None:
    session = test_convergence.session(test_convergence.relaxation, tmp_path)
    loop = test_convergence.the_loop(session)

    differs = differs_after_rollback(session, lambda: session.apply_move("exit-on-convergence", [loop]))

    assert not differs, differs


def test_rollback_after_early_exit(tmp_path: Path) -> None:
    session = test_early_exit.session(test_early_exit.relaxation, tmp_path)
    loop = test_early_exit.the_loop(session)

    differs = differs_after_rollback(
        session,
        lambda: session.apply_move(
            "early-exit", [loop], condition="changed[0] == 0", because="nothing changes any more"
        ),
    )

    assert not differs, differs


def test_rollback_after_complex_to_real(tmp_path: Path) -> None:
    session = make_session(test_complex_to_real.elementwise, tmp_path)

    assert differs_after_rollback(session, lambda: session.apply_move("complex-to-real", [])) == ""


@pytest.mark.parametrize(
    ("kind", "device", "arguments"),
    [
        ("set-schedule-cpu", "cpu", {"schedule": "dynamic", "chunk": 16, "threads": 4}),
        ("set-schedule-gpu", "gpu", {"block": [128]}),
        ("stage-loads-shared", "gpu", {"block": [64]}),
    ],
)
def test_rollback_after_a_scope_move(tmp_path: Path, kind: str, device: str, arguments: dict[str, Any]) -> None:
    session, first, second = two_kernels(tmp_path, gpu=device == "gpu")
    session.place({first: device, second: device})
    if device == "gpu":
        session.insert_copies()
    labels = only_move(session, kind, first)

    differs = differs_after_rollback(session, lambda: session.apply_move(kind, labels, scope=first, **arguments))

    assert not differs, differs


def test_rollback_after_set_fp_mode(tmp_path: Path) -> None:
    session, first, _ = two_kernels(tmp_path, gpu=False)

    differs = differs_after_rollback(
        session, lambda: session.apply_move("set-fp-mode", [], fp_mode="fast-math", scope=first, because=ROUNDING)
    )

    assert not differs, differs


def test_rollback_after_vectorizing_a_doall(tmp_path: Path) -> None:
    session = vectorize_fixtures.session(tmp_path)
    move = session.list_moves(MoveName.VECTORIZE_DOALL)[0]

    differs = differs_after_rollback(
        session, lambda: session.apply_move(MoveName.VECTORIZE_DOALL, move.labels, lanes=[4], isa="scalar")
    )

    assert not differs, differs


def test_the_inverse_of_the_last_move_on_the_rows_it_made_is_answered_by_rollback(tmp_path: Path) -> None:
    session = make_session(chain, tmp_path)
    before = state_of(session)
    first = session.list_moves("tile-doall")[0]
    assert session.apply_move("tile-doall", first.labels, tile_sizes=[8]).status is MoveStatus.APPLIED

    undone = apply_listed(session, "untile-doall")

    assert undone.status is MoveStatus.APPLIED and undone.reason.startswith("rollback:"), undone
    assert state_of(session) == before


@pytest.mark.parametrize(
    ("program", "tile", "untile"),
    [
        (chain, "tile-doall", "untile-doall"),
        (test_session_moves.calls_then_loops, "tile-for", "untile-for"),
    ],
)
def test_the_inverse_of_an_earlier_move_is_applied_as_a_move_and_rolled_back(
    tmp_path: Path, program: DaceProgram, tile: str, untile: str
) -> None:
    session = make_session(program, tmp_path)
    first, second = (move.labels for move in session.list_moves(tile)[:2])
    session.apply_move(tile, first, tile_sizes=[8])
    tiled_first = set(session.row_index())
    session.apply_move(tile, second, tile_sizes=[8])
    (pair,) = [move.labels for move in session.list_moves(untile) if set(move.labels) <= tiled_first]

    differs = differs_after_rollback(session, lambda: session.apply_move(untile, pair))

    assert session.applied[-1].kind == tile, "the untile was a move of its own, and only it was taken back"
    assert not differs, differs


def test_rollback_after_copy_to_tma(tmp_path: Path) -> None:
    session, first, second = two_kernels(tmp_path, gpu=True)
    session.place({first: "gpu", second: "gpu"})
    session.insert_copies()
    staging = only_move(session, "stage-loads-shared", first)
    session.apply_move("stage-loads-shared", staging, scope=first, block=[64])

    with dace.config.set_temporary("compiler", "cuda", "cuda_arch", value="90"):
        labels = only_move(session, "copy-to-tma", first)
        differs = differs_after_rollback(session, lambda: session.apply_move("copy-to-tma", labels, scope=first))

    assert not differs, differs


def test_rollback_after_set_pipeline_depth(tmp_path: Path) -> None:
    session, kernel = test_pipeline_depth.kernel_on(tmp_path, gpu=True)
    labels = only_move(session, "set-pipeline-depth", kernel)

    differs = differs_after_rollback(
        session, lambda: session.apply_move("set-pipeline-depth", labels, scope=kernel, depth=3)
    )

    assert not differs, differs


def test_rollback_after_split_doall(tmp_path: Path) -> None:
    session = canonical_session_of(test_split_doall.stencil, tmp_path, test_split_doall.SIZES)
    label, i = test_split_doall.only_doall(session)

    differs = differs_after_rollback(session, lambda: session.apply_move("split-doall", [label], at={i: "2"}))

    assert not differs, differs


def test_rollback_after_split_blocking(tmp_path: Path) -> None:
    session = Session(comm_rank_programs.ring.to_sdfg(simplify=True), work_dir=str(tmp_path))
    canonicalize_unfused(session)
    split = session.list_moves("split-blocking")

    assert len(split) == 2, split  # the ring's Send and Recv
    differs = differs_after_rollback(session, lambda: session.apply_move("split-blocking", split[0].labels))

    assert not differs, differs
