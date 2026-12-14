# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The environment variables Tactics reads, as typed settings. An empty variable counts as unset.

:class:`TacticsSettings` is read on each call, so a variable set while a session runs takes effect. The build tools
of :class:`ToolchainSettings` are read once, when :mod:`tactics.build.toolchain` is imported. The plugin's
``wire.py`` and ``answers.py`` read their variables through ``os.environ``: the agent image has pydantic, not
pydantic-settings.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class TacticsSettings(BaseSettings):
    """``TACTICS_*``: the commit a replay report names, the catalogue of authored moves, and the directory a sealed
    session keeps open to agent code."""

    model_config = SettingsConfigDict(env_prefix="TACTICS_", env_ignore_empty=True, extra="ignore", frozen=True)

    commit: str | None = None
    catalogue: Path | None = None
    seal_keep: str | None = None


class ToolchainSettings(BaseSettings):
    """``TOOLCHAIN_*``: the build tools when not the ones on PATH, and ``NF_COMPILE_TIMEOUT``, the wall-clock
    ceiling in seconds of one compile, link or archive command."""

    model_config = SettingsConfigDict(env_prefix="TOOLCHAIN_", env_ignore_empty=True, extra="ignore", frozen=True)

    cxx: str = "g++"
    ar: str = "ar"
    readelf: str = "readelf"
    llvm_config: str = "llvm-config"
    compile_timeout: float = Field(default=900.0, validation_alias="NF_COMPILE_TIMEOUT", gt=0)
