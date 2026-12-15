# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Contracts for the tactics-phases study packets, prompt overlays, tool text overrides and phase guide overrides."""

from collections.abc import Mapping
from http import HTTPMethod, HTTPStatus
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest
from hpcagent_agent import judge_mcp
from hpcagent_agent.plugins import Plugin
from hpcagent_bench import packets, prompt_build
from hpcagent_bench.harness.routes import RouteRequest
from hpcagent_bench.packets import PACKET_TOOLS_ENV
from hpcagent_bench.plugin_api import Judge, JudgeAnswer

from tactics import wire
from tactics.paths import REPO_ROOT

STUDIES_DIR = REPO_ROOT / "plugin" / "tactics" / "studies" / "tactics-phases"


@pytest.fixture(scope="module")
def plugin_answers(tactics_plugin: tuple[Plugin, ...]) -> ModuleType:
    from hpcagent_bench_plugins.tactics import answers

    return answers


def test_the_cpu_structured_packet_runs_structured_moves_only(
    tactics_plugin: tuple[Plugin, ...],
) -> None:
    cpu = packets.resolve("tactics-cpu-structured", "cpp")
    cpu_env = dict(cpu.env)
    assert cpu_env["TACTICS_AGENT_PHASES"] == "structured"
    assert cpu_env["TACTICS_DISABLED_FAMILIES"] == "precision"
    assert "advance_phase" not in cpu.tools
    assert "write_kernel" not in cpu.tools

    gpu = packets.resolve("tactics-gpu", "hip")
    gpu_env = dict(gpu.env)
    assert gpu_env["TACTICS_AGENT_PHASES"] == "structured,scopes,scoped"
    assert gpu_env["TACTICS_DISABLED_FAMILIES"] == "precision"
    assert {"advance_phase", "set_scope", "apply_scope_move", "finalize_scope"} <= set(gpu.tools)
    assert not ({"list_kernels", "focus_kernel", "write_kernel", "time_kernel", "done_kernel"} & set(gpu.tools))


#: The setups of the tactics-phases study, one folder each.
SETUPS = ["structured", "cpu-offload", "gpu", "full-gpu"]


@pytest.mark.parametrize("setup", SETUPS)
def test_study_prompt_overlays_load_cleanly_through_prompt_build(
    tactics_plugin: tuple[Plugin, ...], setup: str
) -> None:
    overlay = prompt_build.load_overlay(f"tactics:studies/tactics-phases/{setup}/prompt.yaml")
    edits = dict(overlay.agent.set)
    assert "tactics_phase" in edits
    assert edits["tactics_phase"].text
    assert "## Phase: structured" in edits["tactics_phase"].text


@pytest.mark.parametrize("setup", SETUPS)
def test_tool_texts_env_overrides_mcp_tool_descriptions(monkeypatch: pytest.MonkeyPatch, setup: str) -> None:
    path = STUDIES_DIR / setup / "tools.toml"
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
    monkeypatch.setenv(wire.TOOL_TEXTS_ENV, str(tmp_path / "missing.toml"))
    with pytest.raises(FileNotFoundError):
        wire.mcp_tools(["get_performance"])

    bad = tmp_path / "bad.toml"
    bad.write_text('not_a_real_tool = "oops"\n', encoding="utf-8")
    monkeypatch.setenv(wire.TOOL_TEXTS_ENV, str(bad))
    with pytest.raises(ValueError, match="unknown tool"):
        wire.mcp_tools(["get_performance"])


def test_tool_texts_env_refuses_an_entry_of_another_shape(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    bad = tmp_path / "bad.toml"
    monkeypatch.setenv(wire.TOOL_TEXTS_ENV, str(bad))
    for entry in (
        "[get_performance]\nsummary = 'x'\n",
        "[get_performance]\nargs = {kernel = 3}\n",
        "get_performance = 3\n",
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
    folder = STUDIES_DIR / setup / "phases"
    for phase in phases:
        expected = (folder / f"{phase}.md").read_text(encoding="utf-8")
        answered = plugin_answers.with_guide({"result": {"status": "moved", "phase": phase}}, str(folder))
        assert answered["guide"] == expected


def test_a_missing_study_folder_raises(plugin_answers: ModuleType, tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="is not a directory"):
        plugin_answers.guide_text("scopes", str(tmp_path / "no-such-dir"))


# Reproducer (never remove): a study folder without a phase's guide showed the shipped guide in its place
# (plugin/tactics/answers.py guide_text).
def test_a_study_without_a_phase_guide_raises(plugin_answers: ModuleType, tmp_path: Path) -> None:
    (tmp_path / "structured.md").write_text("## Phase: structured\n", encoding="utf-8")

    with pytest.raises(FileNotFoundError, match="no guide of the phase kernels"):
        plugin_answers.guide_text("kernels", str(tmp_path))


class RouteAnswer(JudgeAnswer):  # type: ignore[misc]  # mypy sees hpcagent_bench as untyped (ignore_missing_imports)
    """What the route answers a tool call with, as the endpoint reads it."""

    tool: str
    result: dict[str, Any]


#: The bench's ``tools/list``: no ``_meta``, so no packet setting (``hpcagent_agent.judge_mcp.listed``).
LIST_TOOLS = RouteRequest(
    HTTPMethod.POST, ["tactics", "mcp"], {}, {"jsonrpc": "2.0", "id": 1, "method": "tools/list"}, "episode-study"
)


def packet_call(tactics_plugin: tuple[Plugin, ...], env: Mapping[str, str], name: str) -> RouteRequest:
    """``tools/call`` of ``name`` with the ``_meta`` the bench's agent side builds from a packet's ``env`` through
    the plugin's ``[judge_mcp] meta`` map."""
    (block,) = [plugin.manifest.judge_mcp for plugin in tactics_plugin if plugin.root == STUDIES_DIR.parents[1]]
    assert block is not None
    meta = judge_mcp.call_meta(block, {"kernel": "jacobi_1d"}, env)
    body = {"jsonrpc": "2.0", "id": 1, "method": "tools/call", "params": {"name": name, "arguments": {}, "_meta": meta}}
    return RouteRequest(HTTPMethod.POST, ["tactics", "mcp"], {}, body, "episode-study")


def answered_with(result: dict[str, Any], seen: list[Mapping[str, object]]) -> Any:
    """A route tool call answering ``result``, keeping each body it got in ``seen``."""

    def call(judge: Judge, name: str, body: Mapping[str, object], episode_id: str, terminal: bool) -> Any:
        seen.append(body)
        return HTTPStatus.OK, RouteAnswer(tool=name, result=result)

    return call


def test_packet_env_reaches_the_judge_tool_texts(
    tactics_plugin: tuple[Plugin, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    from hpcagent_bench_plugins.tactics.mcp_endpoint import mcp_answer

    texts = str(STUDIES_DIR / "gpu" / "tools.toml")
    monkeypatch.setenv(wire.TOOL_TEXTS_ENV, texts)  # the judge's own environment, which tools/list reads
    request = packet_call(tactics_plugin, {wire.TOOL_TEXTS_ENV: texts}, "list_kernels")
    seen: list[Mapping[str, object]] = []

    listing = mcp_answer(cast("Judge", None), LIST_TOOLS, answered_with({}, seen))
    done = mcp_answer(cast("Judge", None), request, answered_with({"status": "ok"}, seen))

    assert listing is not None and done is not None
    tools = {tool["name"]: tool for tool in listing[1].to_json()["result"]["tools"]}
    assert tools["get_performance"]["description"].startswith("[any] Check or time the GPU/CPU program")
    assert done[1].to_json()["result"]["isError"] is False
    assert seen and seen[0]["tool_texts"] == [texts]


def test_a_call_whose_packet_tool_texts_the_judge_did_not_list_is_refused(
    tactics_plugin: tuple[Plugin, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    from hpcagent_bench_plugins.tactics.mcp_endpoint import mcp_answer

    monkeypatch.delenv(wire.TOOL_TEXTS_ENV, raising=False)
    request = packet_call(
        tactics_plugin, {wire.TOOL_TEXTS_ENV: str(STUDIES_DIR / "gpu" / "tools.toml")}, "list_kernels"
    )
    seen: list[Mapping[str, object]] = []

    done = mcp_answer(cast("Judge", None), request, answered_with({"status": "ok"}, seen))

    assert done is not None
    error = done[1].to_json()["error"]
    assert error["code"] == -32602 and "TACTICS_TOOL_TEXTS" in error["message"]
    assert not seen


def test_study_guides_reach_advance_phase(tactics_plugin: tuple[Plugin, ...], monkeypatch: pytest.MonkeyPatch) -> None:
    from hpcagent_bench_plugins.tactics.answers import PHASE_GUIDES_ENV
    from hpcagent_bench_plugins.tactics.mcp_endpoint import mcp_answer

    monkeypatch.delenv(wire.TOOL_TEXTS_ENV, raising=False)
    folder = STUDIES_DIR / "gpu" / "phases"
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

    shown = advance_answer(tactics_plugin, packet_env("tactics-full"), "kernels")

    assert plugin_answers.MISSED_MOVE not in shown


def test_every_setup_reads_one_structured_guide_up_to_its_target_facts() -> None:
    guides = [(STUDIES_DIR / setup / "phases" / "structured.md").read_text(encoding="utf-8") for setup in SETUPS]

    shared = {guide.partition("\nTarget: ")[0] for guide in guides}

    assert all("\nTarget: " in guide for guide in guides)
    assert len(shared) == 1
