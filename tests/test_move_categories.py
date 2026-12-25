# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""The move table: every move kind has one row, and a run that switches a category or a kind off is offered none of
its moves, is refused each by name, and runs none of them by default."""

from typing import cast

import dace
import numpy as np
import pydantic
import pytest
from dace.sdfg import nodes
from helpers import dace_gpu_backend
from hpcagent_bench import config

from tactics.answer_models import Device, Legality, Move, MoveKind, Reach
from tactics.records import MoveStatus, Refusal
from tactics.run_settings import RunSettings
from tactics.server import CALLS, kind_phases
from tactics.session import Session
from tactics.stages.canonicalize import Targets
from tactics.stages.categories import (
    CATEGORIES,
    GROUPS,
    INVERSE,
    MOVES,
    Backend,
    Category,
    Group,
    MoveName,
    MoveTable,
    MoveTraits,
    category_of,
)
from tactics.stages.moves import MOVE_SHAPES, ROLLBACK, RUN_ON_KINDS
from tactics.stages.phases import PhaseName
from tactics.wire import Stage

N = dace.symbol("N", dtype=dace.int64)

#: What no run switches off.
ALWAYS_ON = {ROLLBACK, *RUN_ON_KINDS}
GPU_MOVES = {kind for kind, row in MOVES.items() if row.device is Device.GPU}
CUDA_MOVES = {kind for kind, row in MOVES.items() if row.backend == "cuda"}
FUSIONS = ("for-fusion", "doall-fusion", "snapshot-reads")


@dace.program
def vertical_pair(A: dace.float64[N], B: dace.float64[N], C: dace.float64[N]) -> None:
    tmp = np.empty_like(A)
    for i in dace.map[0:N]:
        tmp[i] = A[i] + B[i]
    for i in dace.map[0:N]:
        C[i] = tmp[i] * 2.0


def canonical(disabled: tuple[str, ...] = (), gpu: bool = False) -> Session:
    sut = Session(
        vertical_pair.to_sdfg(simplify=True),
        Targets(gpu=gpu),
        settings=RunSettings.model_validate({"disabled": disabled}),
    )
    sut.canonicalize()
    return sut


def unfused(disabled: tuple[str, ...] = ()) -> Session:
    """The pair as the program has it: canonicalization fuses it."""
    return Session(vertical_pair.to_sdfg(simplify=True), settings=RunSettings.model_validate({"disabled": disabled}))


def doalls(sut: Session) -> int:
    assert sut.sdfg is not None, "a session holds its program"
    return sum(isinstance(node, nodes.MapEntry) for node, _ in sut.sdfg.all_nodes_recursive())


def listed(sut: Session) -> set[str]:
    return {kind.kind for kind in cast(list[MoveKind], CALLS["list_move_kinds"](sut))}


def test_every_move_kind_has_exactly_one_row() -> None:
    assert sorted(MOVES) == sorted(MOVE_SHAPES)
    assert [kind for kind in MOVES if category_of(kind) is None] == [ROLLBACK]
    assert {kind for kind, row in MOVES.items() if row.always_on} == ALWAYS_ON
    assert {category_of(kind) for kind in MOVES} - {None} == set(Category)
    assert MOVES["doall-fusion"].legality is Legality.CHECKED and MOVES[ROLLBACK].legality is Legality.CHECKED
    assert MOVES["change-precision"].legality is Legality.ASSUMED


def test_only_a_gpu_move_names_a_backend() -> None:
    assert MoveTraits(kind=MoveName.COPY_TO_TMA, device=Device.GPU, backend=Backend.CUDA).backend == "cuda"
    with pytest.raises(pydantic.ValidationError, match="only a gpu move names a backend"):
        MoveTraits(kind=MoveName.UNROLL_FOR, backend=Backend.CUDA)


@pytest.mark.parametrize("second", [Category.ISA, Category.LAYOUT])
def test_the_table_lists_no_category_and_no_kind_twice(second: Category) -> None:
    isa = next(category for category in CATEGORIES if category.name is Category.ISA)

    with pytest.raises(pydantic.ValidationError, match="listed twice"):
        MoveTable(categories=(isa, isa.model_copy(update={"name": second})))


def test_inverse_pairs_are_symmetric_and_name_real_kinds() -> None:
    assert {kind: INVERSE.get(inverse) for kind, inverse in INVERSE.items() if INVERSE.get(inverse) != kind} == {}
    assert set(INVERSE) <= set(MOVE_SHAPES)
    assert INVERSE["tile-doall"] == "untile-doall" and "doall-fusion" not in INVERSE


def test_all_stands_for_every_category_and_the_authored_moves() -> None:
    assert (
        RunSettings.model_validate({"disabled": [Group.ALL]}).disabled
        == frozenset(GROUPS)
        == {*Category, Group.AUTHORED}
    )


@pytest.mark.parametrize("name", ["fusion", "precision", "run-on-cpu", ROLLBACK])
def test_a_name_that_switches_nothing_off_refuses_the_session(name: str) -> None:
    with pytest.raises(ValueError, match="no move category or kind"):
        unfused((name,))


@pytest.mark.parametrize(("disabled", "named"), [(FUSIONS, "doall-fusion"), (("locality",), "locality")])
def test_a_run_without_fusion_lists_none_refuses_one_by_name_and_fuses_nothing_by_default(
    disabled: tuple[str, ...], named: str
) -> None:
    sut = unfused(disabled)
    pair = unfused().list_moves("doall-fusion")
    assert pair, "the fixture offers a fusion with fusion on"

    offered = {move.kind for move in sut.list_moves()}
    refused = sut.apply_move("doall-fusion", list(pair[0].labels))
    sut.run_defaults(Stage.MOVES)

    assert offered.isdisjoint(FUSIONS)
    assert (refused.status, refused.refusal) == (MoveStatus.ILLEGAL, Refusal.CATEGORY_OFF)
    assert named in refused.reason
    assert doalls(sut) == 2, "the default stage fused nothing"


def test_the_default_moves_fuse_the_pair_when_fusion_is_on() -> None:
    sut = unfused()

    sut.run_defaults(Stage.MOVES)

    assert doalls(sut) == 1


def test_a_run_without_numerics_lists_none_and_refuses_one_by_name() -> None:
    sut = canonical(("numerics",))

    refused = sut.apply_move("change-precision", [], container="C", dtype="float32", because="test")

    assert listed(sut).isdisjoint({"set-fp-mode", "change-precision"})
    assert (refused.status, refused.refusal) == (MoveStatus.ILLEGAL, Refusal.CATEGORY_OFF)
    assert "the category numerics" in refused.reason


def test_a_single_kind_is_switched_off_alone() -> None:
    assert listed(canonical()) - listed(canonical(("tile-doall",))) == {"tile-doall"}


def test_a_trial_copy_keeps_what_is_switched_off() -> None:
    sut = canonical(("locality", "tile-doall"))

    assert sut.trial().disabled_moves == frozenset({"locality", "tile-doall"})


def test_with_everything_off_only_the_kinds_no_run_switches_off_stay_listed() -> None:
    sut = canonical((Group.ALL,))

    assert {move.kind for move in sut.list_moves()} <= ALWAYS_ON
    # a session without a GPU target lists no GPU move, the placement on the GPU included
    assert listed(sut) == ALWAYS_ON - GPU_MOVES


def test_reach_agrees_with_the_phases_of_every_kind() -> None:
    for kind, row in MOVES.items():
        phases = kind_phases(kind)
        match row.reach:
            case Reach.PROGRAM:
                assert phases == {PhaseName.STRUCTURED}, kind
            case Reach.KERNEL:
                assert PhaseName.STRUCTURED not in phases, kind
            case Reach.BOTH:
                assert PhaseName.STRUCTURED in phases and len(phases) > 1, kind


# Reproducer (never remove): a HIP session and its skill pages offered copy-to-tma, which needs NVIDIA's TMA unit
# (tactics/server.py kinds_offered, plugin/tactics/prompt/skill/no-precision.md, roadmap A5). A CPU-only run was told
# to place on the GPU and set GPU schedules (aa3 smoke run 5553620).
def test_device_and_backend_agree_with_what_a_cpu_a_hip_and_a_cuda_session_list() -> None:
    cpu, gpu = canonical(), canonical(gpu=True)

    with dace_gpu_backend("hip"):
        hip = listed(gpu)
    with dace_gpu_backend("cuda"):
        cuda = listed(gpu)

    assert CUDA_MOVES == {"copy-to-tma"} <= GPU_MOVES
    assert listed(cpu) == set(MOVE_SHAPES) - GPU_MOVES
    assert hip == set(MOVE_SHAPES) - CUDA_MOVES
    assert cuda == set(MOVE_SHAPES)


@pytest.mark.parametrize("distributed", [False, True])
def test_only_a_distributed_bench_episode_offers_communication_moves(distributed: bool) -> None:
    with config.overridden("mpi.grade_distributed", distributed):
        off = tuple(sorted(RunSettings.parse({"disabled_moves": ["numerics"]}).for_bench().disabled))

    assert off == (("numerics",) if distributed else ("communication", "numerics"))
    assert ("split-blocking" in listed(canonical(off))) is distributed


def phased(*phases: str, gpu: bool = False) -> Session:
    sut = Session(
        vertical_pair.to_sdfg(simplify=True), Targets(gpu=gpu), settings=RunSettings.model_validate({"phases": phases})
    )
    sut.canonicalize()
    return sut


# Reproducer (never remove): a session of tactics-phases arm 2 (agent phases structured) listed run-on-cpu,
# set-schedule-cpu, persistent-kernel and the other kinds of the scopes and scoped phases in list_move_kinds, and the
# skill page of its prompt named them: list_move_kinds filtered by family and GPU target only.
def test_a_session_lists_only_the_kinds_of_the_phases_its_agent_runs() -> None:
    structured = phased("structured")
    everything = phased("structured", "scopes", "scoped", "kernels", gpu=True)

    assert all(PhaseName.STRUCTURED in kind_phases(kind) for kind in listed(structured))
    assert {"run-on-cpu", "set-schedule-cpu", "persistent-kernel", "vectorize-doall"} - listed(structured) == {
        "run-on-cpu",
        "set-schedule-cpu",
        "persistent-kernel",
    }
    assert listed(everything) == set(MOVE_SHAPES)
    assert {move.kind for move in cast(list[Move], CALLS["list_moves"](structured))} <= listed(structured)


# Reproducer (never remove): same cause for arm 3 (structured, scopes, scoped): its kinds are those of its three
# phases, and no kind belongs to the kernels phase, which has no moves.
def test_a_session_of_arm_3_lists_no_kind_of_the_kernels_phase() -> None:
    sut = phased("structured", "scopes", "scoped", gpu=True)

    assert listed(sut) == set(MOVE_SHAPES)
    assert not [kind for kind in MOVE_SHAPES if PhaseName.KERNELS in kind_phases(kind)]


def test_an_unknown_kind_is_refused_without_naming_kinds_the_run_may_not_offer() -> None:
    sut = canonical()

    with pytest.raises(ValueError, match="unknown move kind") as refused:
        sut.apply_move("no-such-move", [])

    assert "run-on-gpu" not in str(refused.value) and "list_move_kinds" in str(refused.value)
