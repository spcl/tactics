# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""tactics.settings: the environment variables Tactics reads, typed."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from tactics.build.toolchain import ToolchainSettings
from tactics.paths import REPO_ROOT
from tactics.replay import tactics_commit
from tactics.settings import TacticsSettings
from tactics.stages.authored import catalogue_dir


def test_a_variable_set_during_a_session_takes_effect(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("TACTICS_COMMIT", "abc123")
    monkeypatch.setenv("TACTICS_CATALOGUE", str(tmp_path))

    assert tactics_commit() == "abc123"
    assert catalogue_dir() == tmp_path


def test_an_empty_variable_counts_as_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TACTICS_CATALOGUE", "")
    monkeypatch.setenv("TACTICS_SEAL_KEEP", "")

    assert catalogue_dir() == REPO_ROOT / "catalogue"
    assert TacticsSettings().seal_keep is None


def test_the_toolchain_reads_its_overrides_and_the_compile_ceiling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TOOLCHAIN_CXX", "clang++")
    monkeypatch.setenv("NF_COMPILE_TIMEOUT", "60")

    settings = ToolchainSettings()

    assert (settings.cxx, settings.ar, settings.compile_timeout) == ("clang++", "ar", 60.0)


def test_a_compile_ceiling_that_is_not_a_positive_number_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NF_COMPILE_TIMEOUT", "0")

    with pytest.raises(ValidationError):
        ToolchainSettings()
