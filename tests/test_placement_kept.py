# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""What a placed program keeps: its devices, GPU schedules and staging, through settings, authored moves and trials."""

from pathlib import Path

import dace
import pytest
from helpers import chain, only_move, two_kernels

from tactics.build.flags import FpMode
from tactics.records import MoveStatus
from tactics.server import answer, applied
from tactics.session import Session
from tactics.stages.kernel import KernelVerdict
from tactics.stages.precision import fp_modes

#: A mode every target builds.
FP_MODE = fp_modes(gpu=True)[0]


def first_on_cpu(tmp_path: Path) -> tuple[Session, str, str]:
    """The chain stencil with the agent's placement: the first kernel on the CPU, the second on the GPU."""
    session, first, second = two_kernels(tmp_path, gpu=True)
    session.place({first: "cpu", second: "gpu"})
    session.insert_copies()
    return session, first, second


def blocks(session: Session, name: str) -> list[list[int]]:
    """The thread blocks set on the maps of kernel ``name``."""
    body = session.kernel(name).standalone_sdfg
    maps = [node.map for node, _ in body.all_nodes_recursive() if isinstance(node, dace.sdfg.nodes.MapEntry)]
    return [list(m.gpu_block_size) for m in maps if m.gpu_block_size]


# Reproducer (never remove): a setting of a kernel forgot the placement, so finalize placed every kernel by default
# and a kernel the agent put on the CPU ran on the GPU (0.2.4).
def test_a_kernel_setting_keeps_the_devices_the_agent_chose(tmp_path: Path) -> None:
    session, first, second = first_on_cpu(tmp_path)

    done = session.apply_move("set-fp-mode", [], scope=second, fp_mode=FP_MODE, because="the bench grades it")
    trial = session.trial()
    trial.default_placement()

    assert done.status is MoveStatus.APPLIED, done
    assert session.devices() == {first: "cpu", second: "gpu"}
    assert trial.devices() == {first: "cpu", second: "gpu"}


# Reproducer (never remove): the GPU schedule after a kernel setting failed on the forgotten program (0.2.4).
def test_a_gpu_schedule_applies_after_a_kernel_setting(tmp_path: Path) -> None:
    session, _, second = first_on_cpu(tmp_path)
    assert (
        session.apply_move("set-fp-mode", [], scope=second, fp_mode=FP_MODE, because="the bench grades it").status
        is MoveStatus.APPLIED
    )

    done = session.apply_move(
        "set-schedule-gpu", only_move(session, "set-schedule-gpu", second), scope=second, block=[128]
    )

    assert done.status is MoveStatus.APPLIED, done
    assert blocks(session, second) == [[128]]


# Reproducer (never remove): a trial dropped the GPU schedules, so measuring or finalizing a program whose copies were
# not inserted yet used the default thread block (0.2.4).
def test_a_trial_builds_the_gpu_schedule_the_agent_set(tmp_path: Path) -> None:
    session, first, second = two_kernels(tmp_path, gpu=True)
    session.place({first: "gpu", second: "gpu"})
    session.apply_move("set-schedule-gpu", only_move(session, "set-schedule-gpu", second), scope=second, block=[128])

    trial = session.trial()
    trial.default_placement()

    assert blocks(session, second) == [[128]]
    assert blocks(trial, second) == [[128]]


# Reproducer (never remove): the default fusion moves and default scopes answer text and a list, which no journal
# kept, so a session rebuilt after a crash was the program without them (0.2.4).
@pytest.mark.parametrize("stage", ["moves", "scopes"])
def test_a_default_stage_counts_as_a_change_a_rebuild_repeats(tmp_path: Path, stage: str) -> None:
    session = Session(chain.to_sdfg(simplify=True), work_dir=str(tmp_path))
    if stage == "scopes":
        session.next_phase()

    reply = answer(session, "run_defaults", {"stage": stage}, None)

    assert not reply.error, reply.error
    assert applied("run_defaults", reply)


# Reproducer (never remove): a half-size measurement reported the full-size time a written kernel's check had kept,
# beside the half-size time of the program (0.2.4).
def test_a_measurement_at_other_sizes_times_every_kernel_again(tmp_path: Path) -> None:
    session, first, _ = two_kernels(tmp_path, gpu=False)
    session.sizes = {"N": 128}
    session.default_builds([first])
    session.builds[first].verdict = KernelVerdict(fp_mode=FpMode.STRICT_IEEE, md_rel=0.0, within=True, time_us=1.0)

    assert session.trial(sizes={"N": 64}).builds[first].verdict is None
    assert session.trial().builds[first].verdict == session.builds[first].verdict
    assert session.builds[first].verdict is not None
