# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Contracts for the tactics-phases study packets, prompt overlays, tool text overrides and phase guide overrides."""

import re
from collections.abc import Mapping
from http import HTTPMethod, HTTPStatus
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest
import yaml
from hpcagent_agent import judge_mcp, prompt_blocks
from hpcagent_agent.plugins import Plugin
from hpcagent_bench import packets, prompt_build
from hpcagent_bench.harness.routes import RouteRequest
from hpcagent_bench.packets import PACKET_TOOLS_ENV
from hpcagent_bench.plugin_api import Judge, JudgeAnswer
from hpcagent_bench.vocabulary import PACKETS

from tactics import wire
from tactics.answer_models import Device
from tactics.build.toolchain import Backend
from tactics.paths import REPO_ROOT
from tactics.run_settings import RunSettings
from tactics.server import kind_phases, kinds_offered
from tactics.stages.categories import MOVES
from tactics.stages.moves import SPECS
from tactics.stages.phases import AUTO_PHASE_ORDER, PhaseName

GUIDES_DIR = REPO_ROOT / "plugin" / "tactics" / "guides"


@pytest.fixture(scope="module")
def plugin_answers(tactics_plugin: tuple[Plugin, ...]) -> ModuleType:
    from hpcagent_bench_plugins.tactics import judge_answers

    return judge_answers


def test_the_cpu_structured_packet_runs_structured_moves_only(
    tactics_plugin: tuple[Plugin, ...],
) -> None:
    cpu = packets.resolve("tactics-cpu-structured", "cpp")
    cpu_env = dict(cpu.env)
    assert cpu_env["TACTICS_AGENT_PHASES"] == "structured"
    assert cpu_env["TACTICS_DISABLED_MOVES"] == "numerics"
    assert "advance_phase" not in cpu.tools
    assert "write_kernel" not in cpu.tools

    gpu = packets.resolve("tactics-gpu", "hip")
    gpu_env = dict(gpu.env)
    assert gpu_env["TACTICS_AGENT_PHASES"] == "structured,scopes,scoped"
    assert gpu_env["TACTICS_DISABLED_MOVES"] == "numerics"
    assert {"advance_phase", "set_scope", "apply_scope_move", "finalize_scope"} <= set(gpu.tools)
    assert not ({"list_kernels", "focus_kernel", "write_kernel", "time_kernel", "done_kernel"} & set(gpu.tools))


#: The setups of the tactics-phases study, one folder each.
SETUPS = ["structured", "cpu-offload", "gpu", "full-gpu"]


@pytest.mark.parametrize("setup", SETUPS)
def test_study_prompt_overlays_load_cleanly_through_prompt_build(
    tactics_plugin: tuple[Plugin, ...], setup: str
) -> None:
    overlay = prompt_build.load_overlay(f"tactics:guides/{setup}/prompt.yaml")
    edits = dict(overlay.agent.set)
    assert "tactics_phase" in edits
    assert edits["tactics_phase"].text
    assert "## Phase: structured" in edits["tactics_phase"].text


@pytest.mark.parametrize("setup", SETUPS)
def test_tool_texts_env_overrides_mcp_tool_descriptions(monkeypatch: pytest.MonkeyPatch, setup: str) -> None:
    path = GUIDES_DIR / setup / "tools.yaml"
    monkeypatch.setenv(wire.TOOL_TEXTS_ENV, str(path))

    listed = {
        item["name"]: item
        for item in wire.mcp_tools(["get_performance", "list_moves", "advance_phase", "write_kernel"])
    }
    assert "get_performance" in listed
    assert listed["get_performance"]["description"].startswith("[any] ")
    assert "3% slower" in listed["get_performance"]["description"]


def test_tool_texts_env_fails_loudly_on_missing_file_or_unknown_tool(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(wire.TOOL_TEXTS_ENV, str(tmp_path / "missing.yaml"))
    with pytest.raises(FileNotFoundError):
        wire.mcp_tools(["get_performance"])

    bad = tmp_path / "bad.yaml"
    bad.write_text('not_a_real_tool: "oops"\n', encoding="utf-8")
    monkeypatch.setenv(wire.TOOL_TEXTS_ENV, str(bad))
    with pytest.raises(ValueError, match="unknown tool"):
        wire.mcp_tools(["get_performance"])


def test_tool_texts_env_refuses_an_entry_of_another_shape(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    monkeypatch.setenv(wire.TOOL_TEXTS_ENV, str(bad))
    for entry in (
        "get_performance:\n  summary: x\n",
        "get_performance:\n  args: {kernel: 3}\n",
        "get_performance: 3\n",
    ):
        bad.write_text(entry, encoding="utf-8")
        with pytest.raises(ValueError, match="TACTICS_TOOL_TEXTS"):
            wire.mcp_tools(["get_performance"])


@pytest.mark.parametrize(
    ("setup", "phases"),
    [
        ("structured", ("structured",)),
        ("cpu-offload", ("structured", "scopes")),
        ("gpu", ("structured", "scopes", "scoped")),
        ("full-gpu", ("structured", "scopes", "scoped", "kernels")),
    ],
)
def test_a_study_folder_supplies_every_phase_guide(
    plugin_answers: ModuleType, setup: str, phases: tuple[str, ...]
) -> None:
    folder = GUIDES_DIR / setup / "phases"
    for phase in phases:
        expected = (folder / f"{phase}.md").read_text(encoding="utf-8")
        moved = {"tool": "advance_phase", "result": {"status": "moved", "phase": phase}}
        answered = plugin_answers.phase_answer(moved, guides=str(folder))
        assert answered["text"].endswith(expected)


def test_a_missing_study_folder_raises(
    plugin_answers: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(plugin_answers, "PLUGIN_ROOT", tmp_path)

    with pytest.raises(FileNotFoundError, match="is not a directory"):
        plugin_answers.guide_text("scopes", "no-such-dir")


# Reproducer (never remove): a study folder without a phase's guide showed the shipped guide in its place
# (plugin/tactics/judge_answers.py guide_text).
def test_a_study_without_a_phase_guide_raises(
    plugin_answers: ModuleType, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(plugin_answers, "PLUGIN_ROOT", tmp_path)
    study = tmp_path / "study"
    study.mkdir()
    (study / "structured.md").write_text("## Phase: structured\n", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="no guide of the phase kernels"):
        plugin_answers.guide_text("kernels", "study")


class RouteAnswer(JudgeAnswer):  # type: ignore[misc]  # mypy sees hpcagent_bench as untyped (ignore_missing_imports)
    """What the route answers a tool call with, as the endpoint reads it."""

    tool: str
    result: dict[str, Any]


def packet_call(tactics_plugin: tuple[Plugin, ...], env: Mapping[str, str], name: str) -> RouteRequest:
    """``tools/call`` of ``name`` with the ``_meta`` the bench's agent side builds from a packet's ``env`` through
    the plugin's ``judge_mcp.meta`` map."""
    (block,) = [plugin.manifest.judge_mcp for plugin in tactics_plugin if plugin.root == GUIDES_DIR.parent]
    assert block is not None
    meta = judge_mcp.call_meta(block, {"kernel": "jacobi_1d"}, env)
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": {}, "_meta": meta}}
    return RouteRequest(HTTPMethod.POST, ["tactics", "mcp"], {}, body, "episode-study")


def listing_request(tactics_plugin: tuple[Plugin, ...], env: Mapping[str, str]) -> RouteRequest:
    """The bench's ``tools/list`` for a packet with ``env`` (``hpcagent_agent.judge_mcp.listed``)."""
    (block,) = [plugin.manifest.judge_mcp for plugin in tactics_plugin if plugin.root == GUIDES_DIR.parent]
    assert block is not None
    params = {"_meta": judge_mcp.packet_settings(block, env)}
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": params}
    return RouteRequest(HTTPMethod.POST, ["tactics", "mcp"], {}, body, "episode-study")


def answered_with(result: dict[str, Any], seen: list[Mapping[str, object]]) -> Any:
    """A route tool call answering ``result``, keeping each body it got in ``seen``."""

    def call(judge: Judge, name: str, body: Mapping[str, object], episode_id: str, terminal: bool) -> Any:
        seen.append(body)
        return HTTPStatus.OK, RouteAnswer(tool=name, result=result)

    return call


def test_packets_sharing_one_judge_each_list_and_call_with_their_own_tool_texts(
    tactics_plugin: tuple[Plugin, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reproducer (never remove): the listing ignored the packet's settings, so every call of a packet whose texts the
    judge's own environment did not name was refused."""
    from hpcagent_bench_plugins.tactics.mcp_endpoint import mcp_answer

    monkeypatch.delenv(wire.TOOL_TEXTS_ENV, raising=False)
    described: dict[str, str] = {}
    for setup in ("gpu", "structured"):
        env = {wire.TOOL_TEXTS_ENV: str(GUIDES_DIR / setup / "tools.yaml")}
        seen: list[Mapping[str, object]] = []
        listing = mcp_answer(cast("Judge", None), listing_request(tactics_plugin, env), answered_with({}, seen))
        request = packet_call(tactics_plugin, env, "list_kernels")
        done = mcp_answer(cast("Judge", None), request, answered_with({"status": "ok"}, seen))
        assert listing is not None and done is not None
        tools = {tool["name"]: tool for tool in listing[1].to_json()["result"]["tools"]}
        described[setup] = tools["get_performance"]["description"]
        assert done[1].to_json()["result"]["isError"] is False and len(seen) == 1

    assert described["gpu"].startswith("[any] Check or time the GPU/CPU program")
    assert described["structured"] != described["gpu"]


def test_the_judge_reads_no_tool_texts_from_outside_the_plugin(
    tactics_plugin: tuple[Plugin, ...], tmp_path: Path
) -> None:
    from hpcagent_bench_plugins.tactics.mcp_endpoint import mcp_answer

    secret = tmp_path / "secret_seeds.json"
    secret.write_text('{"seed_of_a_kernel": 4711}', encoding="utf-8")
    climbing = GUIDES_DIR / Path(*[".."] * len(GUIDES_DIR.parts)) / secret.relative_to("/")

    for path in (secret, climbing):
        request = listing_request(tactics_plugin, {wire.TOOL_TEXTS_ENV: str(path)})
        listing = mcp_answer(cast("Judge", None), request, answered_with({}, []))

        assert listing is not None
        error = listing[1].to_json()["error"]
        assert error["code"] == -32602 and "not below the plugin's folder" in error["message"]
        assert "seed_of_a_kernel" not in error["message"] and "4711" not in error["message"]


# Reproducer (never remove): a call could name any folder of the judge, which returned its <phase>.md to the agent.
def test_phase_guides_outside_the_plugin_are_refused(tactics_plugin: tuple[Plugin, ...], tmp_path: Path) -> None:
    from hpcagent_bench_plugins.tactics.judge_answers import guide_text

    (tmp_path / "scopes.md").write_text("held out", encoding="utf-8")

    with pytest.raises(ValueError, match="not below the plugin's folder"):
        guide_text("scopes", str(tmp_path))


# Reproducer (never remove): TACTICS_DISABLED_FAMILIES, renamed, left every numerics move on without a word.
def test_an_unknown_tactics_variable_is_refused_by_name(tactics_plugin: tuple[Plugin, ...]) -> None:
    from hpcagent_bench_plugins.tactics.tools import tactics as agent_tools

    agent_tools.check_environment(dict.fromkeys(agent_tools.KNOWN_ENV, "x") | {"PATH": "x"})
    with pytest.raises(ValueError, match="TACTICS_DISABLED_FAMILIES"):
        agent_tools.check_environment({"TACTICS_DISABLED_FAMILIES": "precision"})
    for name in PACKETS:
        if name.startswith("tactics"):
            agent_tools.check_environment(packet_env(name))


def test_both_transports_carry_the_same_packet_settings(tactics_plugin: tuple[Plugin, ...]) -> None:
    from hpcagent_bench_plugins.tactics.tools import tactics as agent_tools

    manifest = yaml.safe_load((REPO_ROOT / "plugin" / "tactics" / "plugin.yaml").read_text(encoding="utf-8"))
    meta = manifest["judge_mcp"]["meta"]
    assert agent_tools.PACKET_SETTINGS.items() <= meta.items()
    assert meta.keys() <= wire.IDENTITY
    assert {variable for variable in meta.values() if variable.startswith("TACTICS_")} <= agent_tools.KNOWN_ENV


def test_study_guides_reach_advance_phase(tactics_plugin: tuple[Plugin, ...], monkeypatch: pytest.MonkeyPatch) -> None:
    from hpcagent_bench_plugins.tactics.judge_answers import PHASE_GUIDES_ENV
    from hpcagent_bench_plugins.tactics.mcp_endpoint import mcp_answer

    monkeypatch.delenv(wire.TOOL_TEXTS_ENV, raising=False)
    folder = GUIDES_DIR / "gpu" / "phases"
    request = packet_call(tactics_plugin, {PHASE_GUIDES_ENV: str(folder)}, "advance_phase")
    moved = {"status": "moved", "phase": "scopes"}

    done = mcp_answer(cast("Judge", None), request, answered_with(moved, []))

    assert done is not None
    shown = done[1].to_json()["result"]["structuredContent"]
    assert (folder / "scopes.md").read_text(encoding="utf-8") in shown["text"]


def advance_answer(tactics_plugin: tuple[Plugin, ...], env: Mapping[str, str], into: str) -> str:
    """The text an agent of a packet with ``env`` reads when ``advance_phase`` moves it into ``into``."""
    from hpcagent_bench_plugins.tactics.mcp_endpoint import mcp_answer

    request = packet_call(tactics_plugin, env, "advance_phase")
    done = mcp_answer(cast("Judge", None), request, answered_with({"status": "moved", "phase": into}, []))
    assert done is not None
    return str(done[1].to_json()["result"]["structuredContent"]["text"])


def packet_env(name: str) -> dict[str, str]:
    """The packet's ``env`` as its agent sees it, with the tools the bench adds to it."""
    resolved = packets.resolve(name, "cpp")
    return {**dict(resolved.env), PACKET_TOOLS_ENV: ",".join(resolved.tools)}


#: A packet that offers request_transformation, reaches the kernels phase and sets no requests gate.
ASKS = {PACKET_TOOLS_ENV: "advance_phase,request_transformation"}


def test_missed_move_question_only_on_scoped_to_kernels(
    tactics_plugin: tuple[Plugin, ...], plugin_answers: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(wire.TOOL_TEXTS_ENV, raising=False)

    shown = {phase: advance_answer(tactics_plugin, ASKS, phase) for phase in ("scopes", "scoped", "kernels")}

    assert shown["kernels"].endswith("\n" + plugin_answers.MISSED_MOVE)
    assert plugin_answers.MISSED_MOVE not in shown["scopes"] + shown["scoped"]


#: A packet whose agent reaches the kernels phase without request_transformation.
WITHOUT_THE_TOOL = {PACKET_TOOLS_ENV: "advance_phase,write_kernel"}


def test_a_packet_without_the_tool_never_shows_the_missed_move_question(
    tactics_plugin: tuple[Plugin, ...], plugin_answers: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(wire.TOOL_TEXTS_ENV, raising=False)

    shown = advance_answer(tactics_plugin, WITHOUT_THE_TOOL, "kernels")

    assert plugin_answers.MISSED_MOVE not in shown


def test_the_requests_gate_asks_instead_of_the_missed_move_question(
    tactics_plugin: tuple[Plugin, ...], plugin_answers: ModuleType, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(wire.TOOL_TEXTS_ENV, raising=False)

    shown = advance_answer(tactics_plugin, packet_env("tactics-full-manual-sync"), "kernels")

    assert plugin_answers.MISSED_MOVE not in shown


def test_every_setup_reads_one_structured_guide_up_to_its_target_facts() -> None:
    guides = [(GUIDES_DIR / setup / "phases" / "structured.md").read_text(encoding="utf-8") for setup in SETUPS]

    shared = {guide.partition("\nTarget: ")[0] for guide in guides}

    assert all("\nTarget: " in guide for guide in guides)
    assert len(shared) == 1


# Reproducer (never remove): the gpu and full-gpu guides and tool texts named HIP and `.hip` alone, so a CUDA agent on
# GH200 read unit names its kernels never have (0.2.4, the Daint runs)
def test_no_study_text_names_one_gpu_backend_alone() -> None:
    texts = [
        path for setup in SETUPS for path in (GUIDES_DIR / setup).rglob("*") if path.suffix in {".md", ".toml", ".yaml"}
    ]
    lines = [line for path in texts for line in path.read_text(encoding="utf-8").splitlines()]

    assert len(texts) > 0
    assert [
        line for line in lines if re.search(r"\bHIP\b|\.hip\b", line) and not re.search(r"\bCUDA\b|\.cu\b", line)
    ] == []


#: The study's agent packets: packet -> (its setup folder, the phases its agent runs).
STUDY_ARMS = {
    "tactics-phases-structured": ("structured", ("structured",)),
    "tactics-phases-cpu-offload": ("cpu-offload", ("structured", "scopes")),
    "tactics-phases-gpu": ("gpu", ("structured", "scopes", "scoped")),
    "tactics-phases-full-gpu": ("full-gpu", ("structured", "scopes", "scoped", "kernels")),
}
KERNEL_TOOLS = ("list_kernels", "focus_kernel", "write_kernel", "time_kernel", "done_kernel")


def arm_texts(tactics_plugin: tuple[Plugin, ...], packet: str) -> tuple[str, str]:
    """What the agent of study arm ``packet`` reads: its rendered agent prompt, and the texts its overlays give the
    task prompt."""
    prompt = prompt_build.resolve_layers((), packet)
    overlays = prompt_build.overlays_for((), packet)
    task: dict[str, str] = {}  # a later overlay's text of a block replaces an earlier one's
    for overlay in overlays:
        task.update({block: edit.text for block, edit in overlay.task.set if edit.text})
        task.update({insert.block.id: insert.block.text for insert in overlay.task.insert})
    return prompt_blocks.render(prompt), "\n".join(task.values())


def named(kind: str, text: str) -> bool:
    """Whether ``text`` names the move kind or tool ``kind`` as a whole word."""
    return re.search(rf"(?<![\w-]){re.escape(kind)}(?![\w-])", text) is not None


# Reproducer (never remove): arm 4 (tactics-full) alone had the prefer-moves sentence and a requests gate before
# kernels (TACTICS_REQUESTS_AT), so arms 2 to 4 differed in more than their phases and tools.
@pytest.mark.parametrize("packet", sorted(STUDY_ARMS))
def test_every_study_arm_reads_the_prefer_moves_text_and_none_forces_requests(
    tactics_plugin: tuple[Plugin, ...], packet: str
) -> None:
    overlay = "prefer-moves" if "write_kernel" in packets.resolve(packet, "cpp").tools else "prefer-moves-no-kernels"
    (insert,) = prompt_build.load_overlay(f"tactics:prompt/{overlay}.yaml").agent.insert
    agent, _ = arm_texts(tactics_plugin, packet)

    assert insert.block.text in agent
    assert dict(packets.resolve(packet, "cpp").env).get("TACTICS_REQUESTS_AT", "") == ""


# Reproducer (never remove): the agent prompt carried the guide of the first phase only (and about.md named all
# four), so an arm learned of scopes, scoped and kernels only after advance_phase, and an arm without a phase read
# about it.
@pytest.mark.parametrize("packet", sorted(STUDY_ARMS))
def test_a_study_arm_prompt_explains_every_phase_of_the_arm_and_no_other(
    tactics_plugin: tuple[Plugin, ...], packet: str
) -> None:
    phases = STUDY_ARMS[packet][1]
    agent, task = arm_texts(tactics_plugin, packet)
    assert dict(packets.resolve(packet, "cpp").env)["TACTICS_AGENT_PHASES"] in ("", ",".join(phases))
    sections = {part.partition("\n")[0]: part for part in agent.split("## Phase: ")[1:]}

    assert tuple(sections) == phases
    for phase, following in zip(phases, (*phases[1:], ""), strict=True):
        flat = " ".join(sections[phase].split())
        assert not following or f"`advance_phase` goes on to `{following}`" in flat
    for text in (agent, task):
        assert [p for p in AUTO_PHASE_ORDER if p not in phases and f"`{p}`" in text] == []


# Reproducer (never remove): the CPU arm's prompt listed run-on-gpu, set-schedule-gpu, stage-loads-shared,
# copy-to-tma and set-pipeline-depth (static skill page) and sending_code.md named the kernels phase and
# write_kernel, though a CPU session hides the GPU moves and the arm has no kernels phase.
def test_the_cpu_structured_arm_prompt_names_no_gpu_only_kind_and_no_kernels_phase(
    tactics_plugin: tuple[Plugin, ...],
) -> None:
    texts = arm_texts(tactics_plugin, "tactics-phases-structured")

    gpu_moves = sorted(kind for kind, row in MOVES.items() if row.device is Device.GPU)

    assert [kind for kind in gpu_moves for text in texts if named(kind, text)] == []
    assert [tool for tool in KERNEL_TOOLS for text in texts if named(tool, text)] == []
    assert not any("`kernels`" in text for text in texts)


# Reproducer (never remove): sending_code.md told arm 3 that write_kernel replaces a kernel's source in a kernels
# phase its packet never serves.
def test_the_gpu_arm_prompt_names_no_kernel_tool_and_no_kernels_phase(tactics_plugin: tuple[Plugin, ...]) -> None:
    texts = arm_texts(tactics_plugin, "tactics-phases-gpu")

    assert [tool for tool in KERNEL_TOOLS for text in texts if named(tool, text)] == []
    assert not any("`kernels`" in text for text in texts)


# Reproducer (never remove): the bench's experiments.toml set TACTICS_DISABLED_FAMILIES (now TACTICS_DISABLED_MOVES)
# for arm 4 because the
# tactics-full packet did not, and dropped the line once the packet did, so a packet that loses it runs precision moves.
@pytest.mark.parametrize("packet", sorted(STUDY_ARMS))
def test_every_tactics_study_packet_disables_numerics_and_communication_moves(
    tactics_plugin: tuple[Plugin, ...], packet: str
) -> None:
    assert dict(packets.resolve(packet, "cpp").env)["TACTICS_DISABLED_MOVES"] == "numerics,communication"


def kinds_named(text: str) -> set[str]:
    """The move kinds ``text`` names in backticks or at the start of a line, as the skill page does."""
    return {kind for kind in SPECS if f"`{kind}`" in text or f"\n{kind}(" in text}


# Reproducer (never remove): the arm 2 and arm 3 pages and list_move_kinds offered the kinds of phases the arm does
# not run (run-on-cpu, set-schedule-cpu and the others of scopes and scoped for arm 2), as the page was one list per
# family set and the tool filtered by family and GPU target only.
@pytest.mark.parametrize(("packet", "gpu"), [("tactics-phases-structured", False), ("tactics-phases-gpu", True)])
def test_a_study_arm_prompt_names_the_kinds_its_session_lists_and_no_other(
    tactics_plugin: tuple[Plugin, ...], packet: str, gpu: bool
) -> None:
    env = dict(packets.resolve(packet, "cpp").env)
    phases = [PhaseName(name) for name in env["TACTICS_AGENT_PHASES"].split(",")]
    offered = {
        kind.kind
        for kind in kinds_offered(
            RunSettings.model_validate({"disabled": env["TACTICS_DISABLED_MOVES"].split(",")}).disabled,
            gpu,
            phases,
            Backend.HIP,
        )
    }
    agent, task = arm_texts(tactics_plugin, packet)

    assert kinds_named(agent) == offered
    assert kinds_named(task) <= offered
    assert all(set(phases) & kind_phases(kind) for kind in offered)


# Reproducer (never remove): the study's tool texts and guides were set as TACTICS_* variables of the bench's site
# file, which HPCAgent-Bench 1.2.1 refuses, so no arm could have run with them.
@pytest.mark.parametrize("packet", sorted(STUDY_ARMS))
def test_a_study_packet_alone_brings_the_arms_tool_texts_and_guides(
    tactics_plugin: tuple[Plugin, ...], packet: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from hpcagent_bench_plugins.tactics.mcp_endpoint import mcp_answer

    monkeypatch.chdir(tmp_path)
    folder, phases = STUDY_ARMS[packet]
    env = packet_env(packet)
    listing = mcp_answer(cast("Judge", None), listing_request(tactics_plugin, env), answered_with({}, []))
    assert listing is not None
    tools = {tool["name"]: tool for tool in listing[1].to_json()["result"]["tools"]}
    texts = wire.load_tool_texts(GUIDES_DIR / folder / "tools.yaml")

    assert tools["get_performance"]["description"] == f"[any] {texts['get_performance'].description}"
    for phase in phases[1:]:
        guide = (GUIDES_DIR / folder / "phases" / f"{phase}.md").read_text(encoding="utf-8")
        assert guide in advance_answer(tactics_plugin, env, phase)
