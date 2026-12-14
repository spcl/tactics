# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Contracts for the tactics-phases study packets, prompt overlays, tool text overrides and phase guide overrides."""

from pathlib import Path
from types import ModuleType

import pytest
from hpcagent_agent.plugins import Plugin
from hpcagent_bench import packets, prompt_build

from tactics.paths import REPO_ROOT

STUDIES_DIR = REPO_ROOT / "plugin" / "tactics" / "studies" / "tactics-phases"


@pytest.fixture(scope="module")
def plugin_answers(tactics_plugin: tuple[Plugin, ...]) -> ModuleType:
    from hpcagent_bench_plugins.tactics import answers

    return answers


@pytest.fixture(scope="module")
def plugin_wire(tactics_plugin: tuple[Plugin, ...]) -> ModuleType:
    from hpcagent_bench_plugins.tactics import wire

    return wire


def test_tactics_phases_packets_configure_expected_phases_families_and_tools(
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
    assert not ({"list_kernels", "focus_kernel", "read_kernel", "write_kernel", "tune_kernel"} & set(gpu.tools))


@pytest.mark.parametrize("arm", ["structured", "gpu", "full-gpu"])
def test_study_prompt_overlays_load_cleanly_through_prompt_build(tactics_plugin: tuple[Plugin, ...], arm: str) -> None:
    overlay = prompt_build.load_overlay(f"tactics:studies/tactics-phases/{arm}/prompt.yaml")
    edits = dict(overlay.agent.set)
    assert "tactics_phase" in edits
    assert edits["tactics_phase"].text
    assert "## Phase: structured" in edits["tactics_phase"].text


@pytest.mark.parametrize("arm", ["structured", "gpu", "full-gpu"])
def test_tool_texts_env_overrides_mcp_tool_descriptions(
    plugin_wire: ModuleType, monkeypatch: pytest.MonkeyPatch, arm: str
) -> None:
    path = STUDIES_DIR / arm / "tools.toml"
    monkeypatch.setenv(plugin_wire.TOOL_TEXTS_ENV, str(path))

    listed = {
        item["name"]: item
        for item in plugin_wire.mcp_tools(["get_performance", "list_moves", "advance_phase", "write_kernel"])
    }
    assert "get_performance" in listed
    assert listed["get_performance"]["description"].startswith("[any] ")
    assert "3% slower" in listed["get_performance"]["description"]


def test_tool_texts_env_fails_loudly_on_missing_file_or_unknown_tool(
    plugin_wire: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(plugin_wire.TOOL_TEXTS_ENV, str(tmp_path / "missing.toml"))
    with pytest.raises(FileNotFoundError):
        plugin_wire.mcp_tools(["get_performance"])

    bad = tmp_path / "bad.toml"
    bad.write_text('not_a_real_tool = "oops"\n', encoding="utf-8")
    monkeypatch.setenv(plugin_wire.TOOL_TEXTS_ENV, str(bad))
    with pytest.raises(ValueError, match="unknown tool"):
        plugin_wire.mcp_tools(["get_performance"])


def test_tool_texts_env_refuses_an_entry_of_another_shape(
    plugin_wire: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    bad = tmp_path / "bad.toml"
    monkeypatch.setenv(plugin_wire.TOOL_TEXTS_ENV, str(bad))
    for entry in (
        "[get_performance]\nsummary = 'x'\n",
        "[get_performance]\nargs = {kernel = 3}\n",
        "get_performance = 3\n",
    ):
        bad.write_text(entry, encoding="utf-8")
        with pytest.raises(ValueError, match="TACTICS_TOOL_TEXTS"):
            plugin_wire.mcp_tools(["get_performance"])


@pytest.mark.parametrize(
    ("arm", "phases"),
    [
        ("gpu", ("structured", "scopes", "scoped")),
        ("full-gpu", ("structured", "scopes", "scoped", "kernels")),
    ],
)
def test_phase_guides_env_overrides_phase_tool_guides(
    plugin_answers: ModuleType, monkeypatch: pytest.MonkeyPatch, arm: str, phases: tuple[str, ...]
) -> None:
    folder = STUDIES_DIR / arm / "phases"
    monkeypatch.setenv(plugin_answers.PHASE_GUIDES_ENV, str(folder))
    plugin_answers.guide_text.cache_clear()
    try:
        for phase in phases:
            expected = (folder / f"{phase}.md").read_text(encoding="utf-8")
            assert plugin_answers.guide_text(phase) == expected
            answered = plugin_answers.with_guide({"result": {"status": "moved", "phase": phase}})
            assert answered["guide"] == expected
    finally:
        plugin_answers.guide_text.cache_clear()


def test_phase_guides_env_fails_loudly_on_missing_directory(
    plugin_answers: ModuleType, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.setenv(plugin_answers.PHASE_GUIDES_ENV, str(tmp_path / "no-such-dir"))
    plugin_answers.guide_text.cache_clear()
    try:
        with pytest.raises(FileNotFoundError):
            plugin_answers.guide_text("scopes")
    finally:
        plugin_answers.guide_text.cache_clear()
