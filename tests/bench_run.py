# Copyright 2026-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Bench config the tests set through run files (the ``run_config`` fixture in conftest.py)."""

import pathlib
from collections.abc import Callable, Mapping

#: The grade at S, as the bench's own suite runs it.
SMALL_GRADES = {
    "fuzz.size_cap": 4096,
    "service.preset": "S",
    "fuzz.anchor": "S",
    # A test judge grades on the published development key: it records nothing.
    "record.enabled": False,
}
#: Sets bench config keys (dotted key -> value) for one test; returns the run file.
SetConfig = Callable[[Mapping[str, object]], pathlib.Path]
