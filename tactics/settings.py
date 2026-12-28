# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The environment variables of Tactics as typed settings. Empty counts as unset.

:class:`TacticsSettings` is read on each call. :class:`tactics.build.toolchain.ToolchainSettings` is read once at
    import."""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class TacticsSettings(BaseSettings):
    """The ``TACTICS_*`` variables: report commit, move catalogue, catalogue root and the folder a seal keeps open."""

    model_config = SettingsConfigDict(env_prefix="TACTICS_", env_ignore_empty=True, extra="ignore", frozen=True)

    commit: str | None = None
    catalogue: Path | None = None
    #: The folder a judge takes the catalogues of packets from. Unset, it refuses every catalogue a request names.
    catalogue_root: Path | None = None
    seal_keep: str | None = None
