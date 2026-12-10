# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# CuPy is not installed on CI; every name stays Any, as mypy treats it.
from typing import Any

def __getattr__(name: str) -> Any: ...
