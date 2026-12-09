# Copyright 2021 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The header check's scope: every directory that carries headers is enforced, so a new headerless file under
tactics_bench/, plugin/ or reference_solutions/ fails CI instead of passing silently."""

import importlib.util
import subprocess
import sys
from pathlib import Path
from types import ModuleType

from tactics.paths import REPO_ROOT


def script() -> ModuleType:
    """The script as a module (``scripts/`` is no package)."""
    spec = importlib.util.spec_from_file_location("check_headers", REPO_ROOT / "scripts" / "check_headers.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["check_headers"] = module
    spec.loader.exec_module(module)
    return module


def script_path() -> Path:
    return REPO_ROOT / "scripts" / "check_headers.py"


#: One tracked Python file per enforced directory, proving the scope names it.
SCOPED = (
    "tactics/paths.py",
    "tactics_bench/__init__.py",
    "scripts/check_headers.py",
    "tests/test_hygiene_cleanup.py",
    "examples/quickstart.py",
    "plugin/tactics/wire.py",
    "reference_solutions/__init__.py",
    "conftest.py",
)

#: Tracked files without a Python header to check, proving the scope stops where headers stop.
UNSCOPED = (
    "README.md",
    "docs/stages.md",
    "helpers/release_patch.sh",
)


# Reproducer: headerless files under tactics_bench/, plugin/ and reference_solutions/ passed CI (hygiene review)
def test_every_header_carrying_directory_is_in_scope() -> None:
    sut = script()

    assert all(sut.in_scope(rel) for rel in SCOPED)


# Reproducer: headerless files under tactics_bench/, plugin/ and reference_solutions/ passed CI (hygiene review)
def test_non_python_files_stay_out_of_scope() -> None:
    sut = script()

    assert all(not sut.in_scope(rel) for rel in UNSCOPED)


# Reproducer: headerless files under tactics_bench/, plugin/ and reference_solutions/ passed CI (hygiene review)
def test_every_file_under_the_new_prefixes_already_carries_a_header() -> None:
    sut = script()
    out = subprocess.run(
        ["git", "ls-files", "tactics_bench", "plugin", "reference_solutions"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert out.returncode == 0
    python = [rel for rel in out.stdout.splitlines() if rel.strip().endswith(".py")]
    assert len(python) > 0
    missing = [rel for rel in python if not sut.has_header((REPO_ROOT / rel).read_text(encoding="utf-8").splitlines())]
    assert missing == []
    assert all(sut.in_scope(rel) for rel in python)


# Reproducer: headerless files under tactics_bench/, plugin/ and reference_solutions/ passed CI (hygiene review)
def test_the_check_itself_passes_on_the_working_tree() -> None:
    out = subprocess.run(
        [sys.executable, str(script_path())], cwd=REPO_ROOT, capture_output=True, text=True, check=False
    )

    assert out.returncode == 0
