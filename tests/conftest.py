# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The Tactics user plugin, registered with the bench once per test process: the bench registers a plugin's
packets once, so two modules that each cleared its caches and loaded it again would register them twice."""

import json
import pathlib
from collections.abc import Callable, Iterator, Mapping

import pytest
from hpcagent_agent import plugins as agent_plugins
from hpcagent_agent.plugins import Plugin
from hpcagent_bench import config, plugins, run_file
from hpcagent_bench import study_tags as tags

from tactics.paths import REPO_ROOT

#: The plugin folder HPCAgent-Bench loads.
PLUGIN = REPO_ROOT / "plugin" / "tactics"


@pytest.fixture(scope="session")
def tactics_plugin() -> Iterator[tuple[Plugin, ...]]:
    """Every plugin the bench found with Tactics' folder as the user plugin dir, packets, routes and tools loaded."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv("HPCAGENT_BENCH_USER_PLUGIN_DIRS", str(PLUGIN))
        plugins.register_once.cache_clear()
        plugins.load.cache_clear()
        tags.registry.cache_clear()
        found = plugins.load()
        agent_plugins.import_tools()
        yield found


#: The grade at S, as the bench's own suite runs it.
SMALL_GRADES = {
    "fuzz.size_cap": 4096,
    "measurement.timing_backend": "min_of_k",
    "service.preset": "S",
    "fuzz.anchor": "S",
}
#: Sets bench config keys (dotted key -> value) for one test; returns the run file.
SetConfig = Callable[[Mapping[str, object]], pathlib.Path]


@pytest.fixture
def run_config(monkeypatch: pytest.MonkeyPatch, tmp_path_factory: pytest.TempPathFactory) -> SetConfig:
    """Set bench config keys for this test, in this process and every child it starts: a run file holding the current
    one's keys with ``values`` over them, named by ``$HPCAGENT_BENCH_RUN``. The bench reads no key from its
    environment name."""

    def put(values: Mapping[str, object]) -> pathlib.Path:
        assignments = [f"{dotted}={json.dumps(config.jsonable(value))}" for dotted, value in values.items()]
        path = run_file.derive(config.run_path(), tmp_path_factory.mktemp("run") / "run.json", assignments)
        monkeypatch.setenv(config.RUN_ENV, str(path))
        return path

    return put
