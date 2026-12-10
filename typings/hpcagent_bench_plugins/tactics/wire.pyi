# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# The Tactics plugin module the bench loads at run time; every name stays Any, as mypy treats it.
from typing import Any

def __getattr__(name: str) -> Any: ...
