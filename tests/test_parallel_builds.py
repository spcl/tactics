# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""Session.default_builds: a session's kernels compiled at once, bound as the serial builds bind them (T49-06). The
feedback's compiler remarks also compile at once."""

import shutil
import threading
import time
from pathlib import Path
from typing import Any

import dace
import numpy as np
import pytest

from tactics import session as session_module
from tactics.build import isolation
from tactics.session import Session
from tactics.stages import feedback
from tactics.stages.kernel import build_kernel_library

N = dace.symbol("N", dtype=dace.int64)

pytestmark = pytest.mark.e2e


@dace.program
def three_steps(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N], d: dace.float64[N]) -> None:
    for i in dace.map[0:N]:
        c[i] = 2.0 * a[i]
    for i in dace.map[0:N]:
        d[i] = c[i] + b[i]
    for i in dace.map[0:N]:
        c[i] = d[i] * d[i]


def scoped(tmp_path: Path, name: str) -> tuple[Session, list[str]]:
    session = Session(three_steps.to_sdfg(simplify=True), work_dir=str(tmp_path / name), sizes={"N": 64})
    names = [kernel.name for kernel in session.default_scopes()]
    assert len(names) >= 2, "the test needs several kernels"
    return session, names


def assert_computes(session: Session) -> None:
    rng = np.random.default_rng(0)
    a, b = rng.random(64), rng.random(64)
    c, d = np.zeros(64), np.zeros(64)
    session.sdfg(a=a, b=b, c=c, d=d, N=64)
    np.testing.assert_allclose(c, (2.0 * a + b) ** 2, rtol=1e-14, atol=0)


def test_parallel_builds_bind_what_the_serial_builds_bind(tmp_path: Path) -> None:
    serial, names = scoped(tmp_path, "serial")
    for name in names:
        serial.default_build(name)
    parallel, same = scoped(tmp_path, "parallel")
    assert same == names

    parallel.default_builds(names)

    for name in names:
        one, other = serial.builds[name], parallel.builds[name]
        assert one.variant == other.variant
        assert one.source.unit.read_text() == other.source.unit.read_text()
        assert parallel.kernel(name).lib_path == str(other.archive)
    assert len(parallel.first_builds) == len(names)
    assert_computes(parallel)


def test_the_compilers_run_at_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    session, names = scoped(tmp_path, "at_once")
    running, most = 0, 0
    lock = threading.Lock()
    build = build_kernel_library

    def slow_build(*args: Any) -> Path:
        nonlocal running, most
        with lock:
            running += 1
            most = max(most, running)
        time.sleep(0.5)
        try:
            return build(*args)
        finally:
            with lock:
                running -= 1

    monkeypatch.setattr(session_module, "build_kernel_library", slow_build)
    monkeypatch.setattr(session_module, "build_workers", lambda: 8)

    session.default_builds(names)

    assert most == len(names), f"{most} of {len(names)} compilers ran at once"
    assert_computes(session)


def test_a_failed_build_raises_once_the_kernels_before_it_are_linked(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    session, names = scoped(tmp_path, "failed")
    broken = names[1]
    build = build_kernel_library

    def failing(src: Any, *args: Any) -> Path:
        if src.name == broken:
            raise RuntimeError(f"compiler failed on {broken}")
        return build(src, *args)

    monkeypatch.setattr(session_module, "build_kernel_library", failing)

    with pytest.raises(RuntimeError, match=broken):
        session.default_builds(names)

    assert names[0] in session.builds, "the kernel before the failed one is linked, as the serial builds leave it"
    assert broken not in session.builds and names[2:] and names[2] not in session.builds


def test_a_second_pass_reuses_the_first_builds_the_serial_pass_reuses(tmp_path: Path) -> None:
    """Linking a kernel can change its first-build key (its ``abi_order``), so a second pass may compile some kernels
    again; the parallel pass reuses exactly what the serial pass reuses."""
    serial, names = scoped(tmp_path, "serial_again")
    parallel, _ = scoped(tmp_path, "parallel_again")
    for _ in range(2):
        for name in names:
            serial.default_build(name)
        parallel.default_builds(names)
        serial.builds.clear()
        parallel.builds.clear()

    assert len(parallel.first_builds) == len(serial.first_builds)
    parallel.default_builds(names)
    assert_computes(parallel)


# Reproducer (never remove): Session.kernel_evidence compiled the remarks one kernel after another (#129, Daint 5623157)
def test_the_remarks_compilers_run_at_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    session, names = scoped(tmp_path, "remarks")
    session.default_builds(names)
    running, most = 0, 0
    lock = threading.Lock()
    remarks = feedback.compiler_remarks

    def slow_remarks(*args: Any) -> str:
        nonlocal running, most
        with lock:
            running += 1
            most = max(most, running)
        time.sleep(0.5)
        try:
            return remarks(*args)
        finally:
            with lock:
                running -= 1

    monkeypatch.setattr(feedback, "compiler_remarks", slow_remarks)
    monkeypatch.setattr(session_module, "build_workers", lambda: 8)

    evidence = session.kernel_evidence(reps=1)

    assert most == len(names), f"{most} of {len(names)} remarks compilers ran at once"
    assert sorted(e.kernel for e in evidence) == sorted(names)
    assert all(e.verdict is not None and e.verdict.ok for e in evidence)


# Reproducer (never remove): kernel_evidence spawned one interpreter per GPU kernel check (#129, Daint 5623357)
def test_the_kernel_checks_share_one_spawned_child(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    session, names = scoped(tmp_path, "one-child")
    children: list[object] = []
    verdict = Session.kernel_verdict

    def recorded(self: Session, *args: Any) -> Any:
        children.append(isolation.SPAWNED_CHILD.get())
        return verdict(self, *args)

    monkeypatch.setattr(Session, "kernel_verdict", recorded)

    session.kernel_evidence(reps=1)

    assert len(children) == len(names)
    assert children[0] is not None and all(child is children[0] for child in children)
    assert isolation.SPAWNED_CHILD.get() is None


# Reproducer (never remove): kept() copied each file's times and extended attributes, two metadata round trips per
# file that cost 210 s of one cold get_performance on capstor (#129, Daint 5623357)
def test_a_kept_build_copies_only_bytes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    session, names = scoped(tmp_path, "kept")
    session.default_builds(names)
    build = session.builds[names[0]]

    def refused(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("kept() copied file metadata")

    monkeypatch.setattr(shutil, "copystat", refused)
    monkeypatch.setattr(shutil, "copymode", refused)

    copy = session_module.kept(build, tmp_path / "kept-copy")

    assert copy.archive.read_bytes() == build.archive.read_bytes()
    assert copy.source.unit.read_text() == build.source.unit.read_text()
    assert copy.archive.parent == tmp_path / "kept-copy"


# Reproducer (never remove): first_build_key left out the persistent blocks, so a kernel made persistent after its first
# build reused the build that runs every block as its own kernel.
def test_a_persistent_run_changes_the_first_build_key(tmp_path: Path) -> None:
    session, names = scoped(tmp_path, "persistent")
    before = session.first_build_key(names[0])
    session.tune(names[0], persistent=frozenset({"a_block"}))
    assert session.first_build_key(names[0]) != before
