# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The episodes of Tactics' own bench plugin (the ``[ci]`` block of plugin/tactics/plugin.toml): each optimizer runs one
tuner episode per kernel against a judge, through the same tools and ``/submit`` an agent uses, and the judge grades
what it submits correct. The bench version is the one Tactics' ``bench`` extra resolves to: Tactics tests itself
against it, the bench checks out nothing of Tactics. CI installs the plugin first
(``python -m hpcagent_bench.plugins install``)."""

import os
import pathlib
import re
import subprocess
import sys
import threading
from collections.abc import Iterator

import pytest
from hpcagent_agent import plugins as agent_plugins
from hpcagent_agent import prompt_blocks

# The bench exports none of these through hpcagent_bench.plugin_api; it should export config, plugins (register),
# prompt_build.resolve_layers, prompt_config.task_blocks, Baseline, InputMode, Oracle, ServiceConfig, make_server,
# AGENT_FOLDERS_LOG and AgentFolderLine for plugin tests.
from hpcagent_bench import config, plugins, prompt_build
from hpcagent_bench.categories import Baseline, InputMode, Oracle
from hpcagent_bench.harness import prompt_config
from hpcagent_bench.harness.sandbox import AGENT_FOLDERS_LOG, AgentFolderLine
from hpcagent_bench.harness.service_requests import ServiceConfig
from hpcagent_bench.harness.service_server import make_server

PLUGIN_ROOT = pathlib.Path(__file__).resolve().parents[1] / "plugin" / "tactics"
MANIFEST = agent_plugins.read(PLUGIN_ROOT).manifest
#: How long one episode may take: a stub agent's tool calls build and time kernels.
EPISODE_TIMEOUT_S = 900
#: The CI episode, and the agent folder the run gives it.
EPISODE_ID = "ci-episode"
#: The grade at S, as the bench's own suite runs it.
SMALL_GRADES = {
    "HPCAGENT_BENCH_FUZZ_SIZE_CAP": "4096",
    "HPCAGENT_BENCH_MEASUREMENT_TIMING_BACKEND": "min_of_k",
    "HPCAGENT_BENCH_SERVICE_PRESET": "S",
    "HPCAGENT_BENCH_FUZZ_ANCHOR": "S",
}

pytestmark = pytest.mark.bench_episodes


def cases() -> list[tuple[str, str, str, str]]:
    """``(optimizer, kernel, language, packet)`` of the plugin's ``[ci]`` block."""
    assert MANIFEST.ci is not None, "plugin.toml has no [ci] block"
    ci = MANIFEST.ci
    return [
        (optimizer, kernel, ci.language, ci.packets.get(optimizer, ""))
        for optimizer in ci.optimizers
        for kernel in ci.kernels
    ]


@pytest.fixture
def judge(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[str, pathlib.Path]]:
    """A judge on an OS-assigned port taking any submission, and the shared folder it reads. The run gives the episode
    ``ci-episode`` a folder of its own (RUN_DIR holding the folder log), as a launched run does: Tactics' route refuses
    an episode that writes the shared root itself."""
    shared = tmp_path / "shared"
    shared.mkdir()
    monkeypatch.setenv("HPCAGENT_BENCH_SHARED_DIR", str(shared))
    monkeypatch.setenv("HPCAGENT_BENCH_USER_PLUGIN_DIRS", str(PLUGIN_ROOT))
    run = tmp_path / "run"
    run.mkdir()
    (run / AGENT_FOLDERS_LOG).write_text(
        AgentFolderLine(episode_id=EPISODE_ID, folder=EPISODE_ID).model_dump_json() + "\n", encoding="utf-8"
    )
    monkeypatch.setenv("RUN_DIR", str(run))
    for key, value in SMALL_GRADES.items():
        monkeypatch.setenv(key, value)
    server = make_server(
        "127.0.0.1", 0, ServiceConfig(baseline=Baseline.C, oracle=Oracle.AUTO, input_mode=InputMode.ANY, repeat=3)
    )
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}", shared
    server.shutdown()
    server.server_close()


@pytest.mark.parametrize(("optimizer", "kernel", "language", "packet"), cases())
def test_a_ci_episode_submits_what_the_judge_grades_correct(
    optimizer: str, kernel: str, language: str, packet: str, judge: tuple[str, pathlib.Path], tmp_path: pathlib.Path
) -> None:
    url, shared = judge
    episode, workdir = shared / EPISODE_ID, tmp_path / "work"
    episode.mkdir()
    workdir.mkdir()
    env = {
        **os.environ,
        "TUNER": optimizer,
        "JUDGE_URL": url,
        "JUDGE_RANK": "0",
        "HPCAGENT_BENCH_SERVICE_INPUT_MODE": InputMode.ANY.text,
        "HPCAGENT_BENCH_EPISODE_ID": EPISODE_ID,
    }
    argv = [sys.executable, "-m", "hpcagent_bench.harness.run_tuner", "--workdir", str(workdir), "--cwd", str(episode)]

    with config.overridden("record.packet", packet):
        done = subprocess.run(
            [*argv, "--kernel", kernel, "--language", language],
            env=env,
            capture_output=True,
            text=True,
            timeout=EPISODE_TIMEOUT_S,
            check=False,
        )

    assert done.returncode == 0, done.stdout + done.stderr
    assert "submitted, correct=Correct.YES" in done.stdout, done.stdout + done.stderr


@pytest.mark.parametrize("packet", sorted(MANIFEST.packets))
def test_a_packets_prompts_resolve_and_the_agent_prompt_holds_no_task_values(
    packet: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Both prompts a packet's setups get resolve (its overlays, its phases' workflow), and the agent prompt, which
    renders no Jinja, holds none of the task prompt's ``{{ value }}`` spellings."""
    monkeypatch.setenv("HPCAGENT_BENCH_USER_PLUGIN_DIRS", str(PLUGIN_ROOT))
    plugins.register()

    agent = prompt_blocks.render(prompt_build.resolve_layers([], packet))
    task = prompt_config.task_blocks(packet, ())

    assert not re.search(r"\{\{\s*[a-z_]|\{%", agent), agent
    assert task.on("intro") and task.on("delivery")
