# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""Move families: every move kind is in exactly one, and a run that switches a family off is offered none of its
moves, is refused each with the family's name, and runs none of them by default."""

from typing import cast

import dace
import numpy as np
import pytest
from dace.sdfg import nodes
from helpers import dace_gpu_backend

from tactics.records import MoveStatus, Refusal
from tactics.server import CALLS, kind_phases
from tactics.session import Move, Session
from tactics.stages.canonicalize import Targets
from tactics.stages.families import (
    ALL,
    CUDA_ONLY,
    FAMILIES,
    FAMILY_FREE,
    GPU_ONLY,
    INVERSE,
    LEGALITY,
    Legality,
    checked_families,
    family_of,
)
from tactics.stages.moves import MOVE_SHAPES, ROLLBACK, MoveKind, move_kinds
from tactics.stages.phases import PhaseName

N = dace.symbol("N", dtype=dace.int64)


@dace.program
def vertical_pair(A: dace.float64[N], B: dace.float64[N], C: dace.float64[N]) -> None:
    tmp = np.empty_like(A)
    for i in dace.map[0:N]:
        tmp[i] = A[i] + B[i]
    for i in dace.map[0:N]:
        C[i] = tmp[i] * 2.0


def canonical(disabled: tuple[str, ...] = ()) -> Session:
    sut = Session(vertical_pair.to_sdfg(simplify=True), disabled_families=disabled)
    sut.canonicalize()
    return sut


def unfused(disabled: tuple[str, ...] = ()) -> Session:
    """The pair as the program has it: canonicalization fuses it."""
    return Session(vertical_pair.to_sdfg(simplify=True), disabled_families=disabled)


def doalls(sut: Session) -> int:
    assert sut.sdfg is not None, "a session holds its program"
    return sum(isinstance(node, nodes.MapEntry) for node, _ in sut.sdfg.all_nodes_recursive())


def test_every_move_kind_but_the_family_free_ones_is_in_exactly_one_family() -> None:
    placed = {kind: [name for name, kinds in FAMILIES.items() if kind in kinds] for kind in MOVE_SHAPES}

    assert {kind: names for kind, names in placed.items() if len(names) != (kind not in FAMILY_FREE)} == {}
    assert set().union(*FAMILIES.values()) <= set(MOVE_SHAPES), "a family names a kind that does not exist"
    assert FAMILY_FREE <= set(MOVE_SHAPES) and family_of(ROLLBACK) is None


def test_every_move_kind_has_exactly_one_legality_label() -> None:
    assert sorted(LEGALITY) == sorted(MOVE_SHAPES)
    assert LEGALITY["doall-fusion"] is Legality.CHECKED and LEGALITY["rollback"] is Legality.CHECKED
    assert LEGALITY["change-precision"] is Legality.ASSUMED


def test_inverse_pairs_are_symmetric_and_name_real_kinds() -> None:
    assert {kind: INVERSE.get(inverse) for kind, inverse in INVERSE.items() if INVERSE.get(inverse) != kind} == {}
    assert set(INVERSE) <= set(MOVE_SHAPES)
    assert INVERSE["tile-doall"] == "untile-doall" and "doall-fusion" not in INVERSE


def test_all_stands_for_every_family_and_an_unknown_name_refuses_the_session() -> None:
    assert checked_families([ALL]) == frozenset(FAMILIES)

    with pytest.raises(ValueError, match="no move family"):
        Session(vertical_pair.to_sdfg(simplify=True), disabled_families=["fusions"])


def test_a_run_without_fusion_lists_none_refuses_one_by_name_and_fuses_nothing_by_default() -> None:
    sut = unfused(("fusion",))
    pair = unfused().list_moves("doall-fusion")
    assert pair, "the fixture offers a fusion with the family on"

    listed = sut.list_moves()
    refused = sut.apply_move("doall-fusion", list(pair[0].labels))
    sut.run_defaults("moves")

    assert not [move for move in listed if family_of(move.kind) == "fusion"]
    assert (refused.status, refused.refusal) == (MoveStatus.ILLEGAL, Refusal.FAMILY_OFF)
    assert "the family fusion" in refused.reason
    assert doalls(sut) == 2, "the default stage fused nothing"


def test_the_default_moves_fuse_the_pair_when_fusion_is_on() -> None:
    sut = unfused()

    sut.run_defaults("moves")

    assert doalls(sut) == 1


def test_a_trial_copy_keeps_the_families_switched_off() -> None:
    sut = canonical(("fusion", "tiling"))

    assert sut.trial().disabled_families == frozenset({"fusion", "tiling"})


def test_with_every_family_off_only_the_family_free_kinds_stay_listed() -> None:
    sut = canonical((ALL,))

    assert {move.kind for move in sut.list_moves()} <= FAMILY_FREE
    # a session without a GPU target lists no GPU-only kind, the placement on the GPU included
    assert {kind.kind for kind in cast(list[MoveKind], CALLS["list_move_kinds"](sut))} == FAMILY_FREE - GPU_ONLY
    assert {kind.kind for kind in move_kinds() if family_of(kind.kind) is None} == FAMILY_FREE


def listed(sut: Session) -> set[str]:
    return {kind.kind for kind in cast(list[MoveKind], CALLS["list_move_kinds"](sut))}


def test_a_cpu_session_lists_no_gpu_only_kind_and_a_gpu_session_lists_them_all() -> None:
    """A CPU-only run is told no move it cannot use: placing on the GPU and the GPU kernel schedules stay off the
    list (aa3 smoke run 5553620 listed them); with a GPU target every one of them is offered."""
    cpu = canonical()
    gpu = Session(vertical_pair.to_sdfg(simplify=True), targets=Targets(gpu=True))
    gpu.canonicalize()

    assert GPU_ONLY <= set(MOVE_SHAPES)
    assert listed(cpu).isdisjoint(GPU_ONLY) and listed(cpu) == set(MOVE_SHAPES) - GPU_ONLY
    assert GPU_ONLY <= listed(gpu)


# Reproducer (never remove): a HIP session and its skill pages offered copy-to-tma, which needs NVIDIA's TMA unit
# (tactics/server.py kinds_offered, plugin/tactics/prompt/skill/no-precision.md, roadmap A5).
def test_a_hip_session_lists_no_cuda_only_kind_and_a_cuda_session_lists_them() -> None:
    gpu = Session(vertical_pair.to_sdfg(simplify=True), targets=Targets(gpu=True))
    gpu.canonicalize()

    with dace_gpu_backend("hip"):
        hip = listed(gpu)
    with dace_gpu_backend("cuda"):
        cuda = listed(gpu)

    assert CUDA_ONLY == {"copy-to-tma"}
    assert hip.isdisjoint(CUDA_ONLY) and hip == cuda - CUDA_ONLY
    assert CUDA_ONLY <= cuda


def phased(*phases: str, gpu: bool = False) -> Session:
    sut = Session(vertical_pair.to_sdfg(simplify=True), Targets(gpu=gpu), agent_phases=phases)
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
