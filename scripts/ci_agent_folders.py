# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A pytest plugin for the bench's ``tests/test_user_plugin_episodes.py``, which tactics' CI loads with ``-p``.

The bench runs each episode in a flat layout: its tuner works in ``<shared>/ci-episode`` while no ``RUN_DIR`` names
that folder, so a judge resolves the episode to the shared root. Tactics refuses a shared root (its journals and call
logs would sit where every other agent reads them), so the plugin gives each episode the layout of a per-agent-folder
run: a ``RUN_DIR`` holding the agent folder log that maps the episode to its folder."""

from __future__ import annotations

import pathlib

import pytest
from hpcagent_agent.driver.promote_unsubmitted import AGENT_FOLDERS_LOG
from hpcagent_bench.harness.sandbox import AgentFolderLine

#: The bench test's episode: its id and the folder under the shared root where its tuner works.
EPISODE = "ci-episode"


@pytest.fixture(autouse=True)
def per_agent_folder(request: pytest.FixtureRequest, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reproducer (never remove): the bench's episode ran in the shared root, which the Tactics route refuses, so every
    stub episode died at its first ``get_cpf``."""
    if "judge" not in request.fixturenames:
        return
    _, shared = request.getfixturevalue("judge")
    run_dir = pathlib.Path(shared).parent / "run"
    run_dir.mkdir()
    (run_dir / AGENT_FOLDERS_LOG).write_text(
        AgentFolderLine(episode_id=EPISODE, folder=EPISODE).model_dump_json() + "\n", encoding="utf-8"
    )
    monkeypatch.setenv("RUN_DIR", str(run_dir))
