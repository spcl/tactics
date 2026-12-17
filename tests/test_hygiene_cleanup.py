# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The header check's scope: every directory that carries headers is enforced, so a new headerless file under
tactics_bench/, plugin/ or reference_solutions/ fails CI instead of passing silently."""

import subprocess
from pathlib import Path
from types import ModuleType

import pytest
from helpers import load_script, run_script

from tactics.paths import REPO_ROOT


def script() -> ModuleType:
    """The script as a module (``scripts/`` is no package)."""
    return load_script("check_headers")


#: One tracked Python file per enforced directory, proving the scope names it.
SCOPED = (
    "tactics/paths.py",
    "tactics_bench/__init__.py",
    "scripts/check_headers.py",
    "tests/test_hygiene_cleanup.py",
    "examples/quickstart.py",
    "plugin/tactics/answers.py",
    "reference_solutions/__init__.py",
    "conftest.py",
)

#: Tracked files without a Python header to check, proving the scope stops where headers stop.
UNSCOPED = (
    "README.md",
    "docs/stages.rst",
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
    out = run_script("check_headers", check=False)

    assert out.returncode == 0


def large_files_script() -> ModuleType:
    """The large-files script as a module (``scripts/`` is no package)."""
    return load_script("check_large_files")


# Reproducer: oversized() resolved a staged path against CWD, not the repo root (hygiene review)
def test_oversized_flags_only_files_over_the_limit(tmp_path: Path) -> None:
    sut = large_files_script()
    big = tmp_path / "big.bin"
    big.write_bytes(b"\0" * 2048)
    small = tmp_path / "small.bin"
    small.write_bytes(b"\0" * 512)

    assert dict(sut.oversized([str(big), str(small)], 1024)) == {str(big): 2048}


# Reproducer: oversized() resolved a staged path against CWD, not the repo root (hygiene review)
def test_oversized_resolves_a_repo_relative_path_at_the_root(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sut = large_files_script()
    monkeypatch.chdir(tmp_path)

    assert list(sut.oversized(["pyproject.toml"], 1 << 30)) == []
    assert [rel for rel, _ in sut.oversized(["pyproject.toml"], 0)] == ["pyproject.toml"]


# Reproducer (never remove): the PR #141 merge imported dace.ordered, which dace-extended 1.2.0 deletes (tactics/session.py and ten more, 0.3.0 review)
def test_no_source_file_reads_dace_ordered() -> None:
    sources = [
        path
        for folder in ("tactics", "tactics_bench", "plugin", "scripts")
        for path in (REPO_ROOT / folder).rglob("*.py")
    ]

    assert len(sources) > 0
    assert [str(path) for path in sources if "dace.ordered" in path.read_text(encoding="utf-8")] == []
