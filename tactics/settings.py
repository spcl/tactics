# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The environment variables Tactics reads, as typed settings. An empty variable counts as unset.

:class:`TacticsSettings` is read on each call, so a variable set while a session runs takes effect. The build tools
of :class:`tactics.build.toolchain.ToolchainSettings` are read once, when that module is imported. ``wire.py``
reads its variables through ``os.environ``, and the plugin's ``answers.py`` takes them as arguments: the agent image
has pydantic but lacks pydantic-settings.
"""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class TacticsSettings(BaseSettings):
    """``TACTICS_*``: the commit a replay report names, the catalogue of authored moves, the folder a
    judge takes other catalogues from, and the directory a sealed
    session keeps open to agent code."""

    model_config = SettingsConfigDict(env_prefix="TACTICS_", env_ignore_empty=True, extra="ignore", frozen=True)

    commit: str | None = None
    catalogue: Path | None = None
    #: The folder a judge takes the catalogues of packets from. Unset, it refuses every catalogue a request names.
    catalogue_root: Path | None = None
    seal_keep: str | None = None
