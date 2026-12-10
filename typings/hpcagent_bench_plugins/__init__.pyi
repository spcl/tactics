# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# The bench loads its user plugins under this name at run time, so the tests' imports of it resolve only after the
# tactics_plugin fixture; every name stays Any, as mypy treats it.
from typing import Any

def __getattr__(name: str) -> Any: ...
