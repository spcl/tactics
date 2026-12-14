# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""The kernels phase works on one kernel at a time: ``focus_kernel`` hands over its files and contract,
``write_kernel`` and ``time_kernel`` act on it alone, ``done_kernel`` closes it and names the next one."""

from pathlib import Path

import dace
import pytest

from tactics.records import KernelStatus
from tactics.server import CALLS
from tactics.session import CONTRACT_SUFFIX, Session

N = dace.symbol("N", dtype=dace.int64)

pytestmark = pytest.mark.e2e


@dace.program
def two_sums(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N], d: dace.float64[N]) -> None:
    for i in dace.map[0:N]:
        c[i] = 2.0 * a[i] + b[i]
    for i in dace.map[0:N]:
        d[i] = a[i] - 3.0 * b[i]


def two_kernel_session(tmp_path: Path) -> tuple[Session, str, str]:
    """A session with two kernels, the first in focus; their names in program order."""
    sut = Session(two_sums.to_sdfg(simplify=True), work_dir=str(tmp_path), sizes={"N": 4096})
    first, second = (kernel.name for kernel in sut.default_scopes())
    sut.focus_kernel(first)
    return sut, first, second


def units(sut: Session, name: str) -> dict[str, str]:
    """What the agent writes back: the files focus_kernel answered, the contract left out."""
    scope = sut.focus_kernel(name)
    return {file: text for file, text in scope.files.items() if file not in scope.read_only}


def test_focus_kernel_lists_one_file_per_unit(tmp_path: Path) -> None:
    sut, first, _ = two_kernel_session(tmp_path)

    scope = sut.focus_kernel(first)

    contract = f"{first}{CONTRACT_SUFFIX}"
    assert set(scope.files) == {f"{first}.cpp", contract}
    assert scope.read_only == (contract,)
    assert f"void {first}(" in scope.files[f"{first}.cpp"]


def test_contract_names_the_signature_and_tolerance(tmp_path: Path) -> None:
    sut, first, _ = two_kernel_session(tmp_path)

    contract = sut.focus_kernel(first).files[f"{first}{CONTRACT_SUFFIX}"]

    assert f"void {first}(" in contract
    assert "`c`: output float64[N]" in contract and "`a`: input float64[N]" in contract
    assert "`c`: rtol" in contract and "atol" in contract
    assert "Must keep" in contract


def test_time_kernel_times_only_the_focused_kernel(tmp_path: Path) -> None:
    sut, first, second = two_kernel_session(tmp_path)

    timed = sut.time_kernel(reps=1)

    times = {info.name: info.time_us for info in sut.list_kernels()}
    assert timed.kernel == first and timed.status is KernelStatus.OK
    assert times[first] == timed.time_us and timed.time_us is not None and timed.time_us > 0
    assert times[second] is None
    assert timed.remaining == (second,)


def test_time_kernel_matches_write_kernel_time_for_unchanged_source(tmp_path: Path) -> None:
    sut, first, _ = two_kernel_session(tmp_path)
    timed = sut.time_kernel(reps=1)

    written = sut.write_kernel(units(sut, first), reps=1)

    assert written.status is KernelStatus.OK, written.reason
    assert written.before_us == timed.time_us, "write_kernel's time before is the one time_kernel measured"
    assert written.time_us is not None and written.time_us > 0


def test_write_kernel_answer_names_scope_and_times(tmp_path: Path) -> None:
    sut, first, second = two_kernel_session(tmp_path)

    written = sut.write_kernel(units(sut, first), reps=1)

    assert (written.kernel, written.status, written.remaining) == (first, KernelStatus.OK, (second,))
    assert written.before_us is not None and written.time_us is not None
    assert {info.name: info.status for info in sut.list_kernels()} == {first: "edited", second: "untouched"}


def test_write_kernel_refuses_the_read_only_contract(tmp_path: Path) -> None:
    sut, first, _ = two_kernel_session(tmp_path)

    refused = sut.write_kernel({f"{first}{CONTRACT_SUFFIX}": "anything"}, reps=1)

    assert refused.status is KernelStatus.REFUSED and "read-only" in refused.reason
    assert {info.name: info.status for info in sut.list_kernels()}[first] == "untouched"


def test_done_kernel_clears_the_focus_and_names_the_next_untouched_kernel(tmp_path: Path) -> None:
    sut, first, second = two_kernel_session(tmp_path)

    done = sut.done_kernel()

    assert (done.kernel, done.next, done.remaining) == (first, second, (second,))
    assert sut.focus is None
    assert {info.name: info.status for info in sut.list_kernels()} == {first: "done", second: "untouched"}


@pytest.mark.parametrize(
    ("tool", "arguments"), [("write_kernel", {"files": {"x.cpp": "x"}}), ("time_kernel", {}), ("done_kernel", {})]
)
def test_a_kernel_verb_without_a_focus_is_refused(tmp_path: Path, tool: str, arguments: dict[str, object]) -> None:
    sut, _, _ = two_kernel_session(tmp_path)
    sut.done_kernel()

    with pytest.raises(ValueError, match="no kernel is in focus: call focus_kernel first"):
        CALLS[tool](sut, **arguments)
