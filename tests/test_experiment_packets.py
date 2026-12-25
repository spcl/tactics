# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""The packets of the tactics-phases experiment, pinned: each arm's tools, agent phases and switched-off
moves, so no arm offers more than its design (docs/phases.rst). Arm 1 is the bench's packet ``none``."""

from pathlib import Path

import dace
import pytest
from helpers import canonicalize_unfused
from hpcagent_agent.plugins import Plugin
from hpcagent_bench import packets

from tactics.records import MoveStatus
from tactics.run_settings import RunSettings
from tactics.session import Session
from tactics.stages.canonicalize import Targets

N = dace.symbol("N", dtype=dace.int64)
# More steps than canonicalization's unroll limit, so each time loop stays a loop a persistent kernel can run.
STEPS = 12

#: What every Tactics arm reads and finishes with.
COMMON = ("get_cpf", "view_tree", "get_performance", "applied_moves", "finalize", "profile", "score", "submit")
#: The moves of the structured phase.
MOVES = ("get_work_depth", "list_move_kinds", "list_moves", "apply_move", "apply_moves", "tune_move", "run_defaults")
#: The tools that move between phases.
PHASES = ("advance_phase", "undo_phase", "return_to_phase")
#: The tools of the scopes phase.
SCOPES = ("set_scope", "unset_scope", "list_scope_moves", "apply_scope_move", "finalize_scope")
#: The tools of the kernels phase.
KERNELS = ("list_kernels", "focus_kernel", "write_kernel", "time_kernel", "done_kernel")
#: Every study packet may ask for a transformation no move offers. The question for the missed
#: moves ends the answer of the step into kernels (design 12), as no packet of the study gates a phase.
REQUESTS = ("request_transformation",)

#: Packet -> (its launch language, its tools, its agent phases, what it switches off, its requests phase).
ARMS = {
    "tactics-cpu-offload": (
        "cpp",
        {*COMMON, *MOVES, *PHASES, *SCOPES, *REQUESTS},
        "structured,scopes",
        "numerics",
        "",
    ),
    "tactics-gpu": ("hip", {*COMMON, *MOVES, *PHASES, *SCOPES, *REQUESTS}, "structured,scopes,scoped", "numerics", ""),
    "tactics-full": (
        "hip",
        {*COMMON, *MOVES, *PHASES, *SCOPES, *KERNELS, *REQUESTS},
        "",
        "numerics",
        "",
    ),
}


@pytest.mark.parametrize("packet", sorted(ARMS))
def test_packet_tools_and_phases(tactics_plugin: tuple[Plugin, ...], packet: str) -> None:
    language, tools, phases, disabled, requests_at = ARMS[packet]

    resolved = packets.resolve(packet, language)

    env = dict(resolved.env)
    assert set(resolved.tools) == tools
    assert env["TACTICS_AGENT_PHASES"] == phases
    assert env["TACTICS_DISABLED_MOVES"] == disabled
    assert env.get("TACTICS_REQUESTS_AT", "") == requests_at


# Reproducer (never remove): the GPU arms run as hip on Beverin MI300A and as cuda on Daint GH200 (0.2.4)
@pytest.mark.parametrize("packet", ["tactics-gpu", "tactics-full"])
def test_a_gpu_packet_resolves_alike_for_hip_and_cuda(tactics_plugin: tuple[Plugin, ...], packet: str) -> None:
    hip, cuda = (packets.resolve(packet, language) for language in ("hip", "cuda"))

    assert set(cuda.tools) == set(hip.tools)
    assert dict(cuda.env) == dict(hip.env)


@pytest.mark.parametrize("packet", ["tactics-cpu-structured", "tactics-gpu", "tactics-cpu-offload", "tactics-full"])
def test_study_packets_offer_request_transformation(tactics_plugin: tuple[Plugin, ...], packet: str) -> None:
    resolved = packets.resolve(packet, "cpp")

    assert "request_transformation" in resolved.tools


@dace.program
def two_time_loops(A: dace.float64[N], B: dace.float64[N]) -> None:
    for _t in range(STEPS):
        for i in dace.map[0:N]:
            A[i] = A[i] * 0.5 + 1.0
    for _t in range(STEPS):
        for i in dace.map[0:N]:
            B[i] = B[i] * 0.5 + A[i]


def cpu_offload_session(tactics_plugin: tuple[Plugin, ...], tmp_path: Path) -> tuple[Session, list[str]]:
    """A CPU session with ``tactics-cpu-offload``'s phases and disabled moves, moved to the scopes phase with each time loop
    its own kernel; the kernels' names in program order."""
    env = dict(packets.resolve("tactics-cpu-offload", "cpp").env)
    sut = Session(
        two_time_loops.to_sdfg(simplify=True),
        Targets(gpu=False),
        work_dir=str(tmp_path),
        sizes={"N": 32},
        settings=RunSettings.model_validate(
            {"phases": env["TACTICS_AGENT_PHASES"].split(","), "disabled": env["TACTICS_DISABLED_MOVES"].split(",")}
        ),
    )
    canonicalize_unfused(sut)  # fusion would run both time loops inside one doall
    assert sut.next_phase().status == "moved"
    sut.describe()
    loops = [label for label in sut.row_index() if label.startswith("for")]
    return sut, [str(sut.set_scope([loop]).reason) for loop in loops if sut.row_index().get(loop)]


def test_cpu_offload_packet_refuses_gpu_moves(tactics_plugin: tuple[Plugin, ...], tmp_path: Path) -> None:
    sut, (first, _) = cpu_offload_session(tactics_plugin, tmp_path)

    done = sut.apply_move("run-on-gpu", [first])

    assert done.status is MoveStatus.ILLEGAL and "no GPU target" in str(done.reason)
    assert not [move for move in sut.list_scope_moves() if "gpu" in move.kind]
    assert sut.next_phase().status == "refused", "scopes is the packet's last phase: no moves inside kernels"


def test_cpu_offload_offers_run_on_cpu_persistent(tactics_plugin: tuple[Plugin, ...], tmp_path: Path) -> None:
    sut, names = cpu_offload_session(tactics_plugin, tmp_path)

    offered = [move.labels for move in sut.list_scope_moves("run-on-cpu-persistent")]

    assert tuple(names) in offered
