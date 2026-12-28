# Copyright 2021 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The one hardcoded location, the repository root derived from the package, and modules loaded by path."""

import importlib.util
from pathlib import Path
from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parent.parent


def module_from_file(name: str, path: Path) -> ModuleType:
    """The Python file ``path`` run as the module ``name``, which ``sys.modules`` does not hold.

    :raises ImportError: ``path`` has no Python suffix."""
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"{path} is not importable")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module
