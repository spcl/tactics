# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``request_transformation``: an agent names a transformation no move offers, with pairs of small programs before
and after it. The request is checked, kept, and changes nothing in the program."""

import hashlib
import os
from pathlib import Path

import dace
import numpy as np
import pytest
from helpers import canonical_session_of, doubled, scaled, wide
from hpcagent_bench.categories import Language
from hpcagent_bench.harness.agent import starting_source

from tactics.records import Refusal
from tactics.run_settings import RunSettings
from tactics.server import answer, applied, request_named_transformation
from tactics.session import REQUESTS_QUESTION, Session
from tactics.stages import requests as requests_module
from tactics.stages.canonicalize import Targets
from tactics.stages.finalize import BenchTarget
from tactics.stages.requests import (
    FLOAT_LITERAL,
    LEAK_LINES,
    Example,
    RequestStatus,
    canonical_code,
    copied_lines,
    drawn,
    named_code,
    pattern_key,
    same_result,
)
from tactics.wire import MIN_EXAMPLES


def session(tmp_path: Path) -> Session:
    return canonical_session_of(doubled, tmp_path, {"N": 64})


def division_by_reciprocal(divisors: tuple[float, ...] = (2.0, 4.0, 8.0, 0.5, 0.25)) -> list[Example]:
    """Division by a power of two as multiplication by its reciprocal: exact, and canonicalization keeps the division."""
    return [Example(before=scaled(f"a[i] / {d}"), after=scaled(f"a[i] * {1.0 / d}")) for d in divisors]


def a_row(sut: Session) -> str:
    return sut.list_moves("tile-doall")[0].labels[0]


def test_a_request_whose_examples_pass_is_recorded_and_the_program_stays(tmp_path: Path) -> None:
    sut = session(tmp_path)
    tree, row = sut.describe(), a_row(sut)

    result = sut.request_transformation("reciprocal-division", "x / c -> x * (1/c)", [row], division_by_reciprocal())

    assert (result.status, result.reason) == (RequestStatus.RECORDED, "")
    assert [request.name for request in sut.requests] == ["reciprocal-division"]
    assert sut.describe() == tree


def test_too_few_examples_or_an_unknown_row_are_refused_with_their_class(tmp_path: Path) -> None:
    sut = session(tmp_path)
    row = a_row(sut)

    few = sut.request_transformation("r", "d", [row], division_by_reciprocal()[: MIN_EXAMPLES - 1])
    unknown = sut.request_transformation("r", "d", ["doall99"], division_by_reciprocal())

    assert (few.status, few.refusal) == (RequestStatus.REFUSED, Refusal.ARGUMENT)
    assert (unknown.status, unknown.refusal) == (RequestStatus.REFUSED, Refusal.UNKNOWN_LABEL)
    assert sut.requests == []


def test_a_pair_that_computes_something_else_is_refused(tmp_path: Path) -> None:
    sut = session(tmp_path)
    wrong = [*division_by_reciprocal()[:4], Example(before=scaled("a[i] / 3.0"), after=scaled("a[i] * 0.5"))]

    result = sut.request_transformation("r", "d", [a_row(sut)], wrong)

    assert result.status == RequestStatus.REFUSED and "different values in b" in result.reason


def test_a_pair_that_is_one_program_after_canonicalization_asks_for_nothing(tmp_path: Path) -> None:
    sut = session(tmp_path)
    same = [*division_by_reciprocal()[:4], Example(before=scaled("a[i] / 2.0"), after=scaled("a[i] / 2.0"))]

    result = sut.request_transformation("r", "d", [a_row(sut)], same)

    assert result.status == RequestStatus.REFUSED and "asks for nothing" in result.reason


def test_an_example_that_copies_the_reference_source_is_refused(tmp_path: Path) -> None:
    sut = session(tmp_path)
    examples = division_by_reciprocal()
    reference = "\n".join(examples[2].before.splitlines()[2:5])

    result = sut.request_transformation("r", "d", [a_row(sut)], examples, reference=reference)

    assert result.status == RequestStatus.REFUSED and "copies the task's reference" in result.reason


# Reproducer (never remove): an example copied from the tree's printed bodies or from the staged C reference passed
# the leak check, which compared only the NumPy reference (tactics/server.py request_named_transformation).
def test_an_example_copied_from_the_printed_tree_is_refused(tmp_path: Path) -> None:
    sut = session(tmp_path)
    examples = [*c_division_by_reciprocal()[:4], Example(before=sut.printed_bodies(), after=c_loop("0"), language="c")]

    result = request_named_transformation(sut, "r", "d", [a_row(sut)], examples)

    assert result.status == RequestStatus.REFUSED and "copies the task's reference" in result.reason
    assert sut.requests == []


def test_an_example_copied_from_the_staged_c_reference_is_refused(tmp_path: Path) -> None:
    sut = session(tmp_path)
    sut.bench = BenchTarget(kernel="jacobi_1d", datatype="float64", gpu=False, names={})
    staged = starting_source("jacobi_1d", Language.C)
    examples = [*c_division_by_reciprocal()[:4], Example(before=staged, after=c_loop("0"), language="c")]

    result = request_named_transformation(sut, "r", "d", [a_row(sut)], examples)

    assert result.status == RequestStatus.REFUSED and "copies the task's reference" in result.reason


def c_loop(body: str) -> str:
    return f"void scaled(int n, const double *a, double *b) {{\n    for (int i = 0; i < n; ++i)\n        b[i] = {body};\n}}\n"


def c_division_by_reciprocal(divisors: tuple[float, ...] = (2.0, 4.0, 8.0, 0.5, 0.25)) -> list[Example]:
    return [Example(before=c_loop(f"a[i] / {d}"), after=c_loop(f"a[i] * {1.0 / d}"), language="c") for d in divisors]


def test_a_request_may_give_its_pairs_in_c(tmp_path: Path) -> None:
    sut = session(tmp_path)

    result = sut.request_transformation(
        "reciprocal-division", "x / c -> x * (1/c)", [a_row(sut)], c_division_by_reciprocal()
    )

    assert (result.status, result.reason) == (RequestStatus.RECORDED, "")
    assert all(example.language == "c" for example in sut.requests[0].examples)


def test_a_c_pair_that_does_not_compile_or_does_not_change_is_refused(tmp_path: Path) -> None:
    sut = session(tmp_path)
    broken = [*c_division_by_reciprocal()[:4], Example(before=c_loop("a[i] /"), after=c_loop("a[i]"), language="c")]
    same = [
        *c_division_by_reciprocal()[:4],
        Example(before=c_loop("a[i] / 2.0"), after=c_loop("a[i]  /  2.0"), language="c"),
    ]

    not_c = sut.request_transformation("r", "d", [a_row(sut)], broken)
    unchanged = sut.request_transformation("r", "d", [a_row(sut)], same)

    assert not_c.status == RequestStatus.REFUSED and "does not compile as C" in not_c.reason
    assert unchanged.status == RequestStatus.REFUSED and "asks for nothing" in unchanged.reason
    assert sut.requests == []


# Reproducer (never remove): a request's examples ran by exec in the session process itself, unsealed, so an example
# could read the session's memory (the reference outputs) or the judge's files and return them in its error
def test_a_request_example_runs_outside_the_session_process() -> None:
    from tactics.stages.canonicalize import Targets
    from tactics.stages.requests import example_refusal

    probe = Example(before="import os\nraise RuntimeError(f'pid={os.getpid()}')\n", after="x = 1\n")
    reason = example_refusal([probe] * MIN_EXAMPLES, Targets(), "")
    assert "pid=" in reason, reason
    assert f"pid={os.getpid()}" not in reason


def before_kernels(tmp_path: Path, requests_at: str = "kernels") -> Session:
    """A session in the phase scoped, the kernels phase next; ``requests_at`` as the packet sets it."""
    sut = Session(
        doubled.to_sdfg(simplify=True),
        work_dir=str(tmp_path),
        sizes={"N": 64},
        settings=RunSettings.model_validate({"phases": ("scoped", "kernels"), "requests_at": requests_at}),
    )
    sut.canonicalize()
    sut.enter_first_phase()
    sut.describe()
    return sut


def test_advance_to_kernels_asks_for_requests_when_enabled(tmp_path: Path) -> None:
    sut = before_kernels(tmp_path)

    refused = answer(sut, "advance_phase", {}, None)

    assert refused.error == REQUESTS_QUESTION and sut.phase == "scoped"


def test_advance_to_kernels_with_no_requests_reason_passes(tmp_path: Path) -> None:
    sut = before_kernels(tmp_path)

    moved = answer(sut, "advance_phase", {"no_requests": "every transformation needed was a move"}, None)

    assert (moved.error, sut.phase) == ("", "kernels")


def test_advance_to_kernels_after_a_request_passes(tmp_path: Path) -> None:
    sut = before_kernels(tmp_path)
    row = next(iter(sut.row_index()))
    asked = sut.request_transformation("reciprocal-division", "x / c -> x * (1/c)", [row], division_by_reciprocal())

    moved = answer(sut, "advance_phase", {}, None)

    assert asked.status == RequestStatus.RECORDED, asked.reason
    assert (moved.error, sut.phase) == ("", "kernels")


def test_requests_off_never_asks(tmp_path: Path) -> None:
    sut = before_kernels(tmp_path, requests_at="")

    moved = answer(sut, "advance_phase", {}, None)

    assert (moved.error, sut.phase) == ("", "kernels")


def test_request_needs_three_example_pairs(tmp_path: Path) -> None:
    sut = session(tmp_path)
    row = a_row(sut)

    two = sut.request_transformation("r", "d", [row], division_by_reciprocal()[:2])
    three = sut.request_transformation("r", "d", [row], division_by_reciprocal()[:3])

    assert (two.status, two.refusal) == (RequestStatus.REFUSED, Refusal.ARGUMENT)
    assert (three.status, three.reason) == (RequestStatus.RECORDED, "")


def test_a_session_rebuilt_from_a_journaled_request_holds_it_and_passes_the_gate(tmp_path: Path) -> None:
    # Reproducer (never remove): a recorded request was neither journaled nor counted as a change, so a session
    # rebuilt from the journal in scoped had no requests and the requests gate asked again.
    sut = before_kernels(tmp_path / "first")
    examples = [example.model_dump() for example in division_by_reciprocal()[:3]]
    arguments = {"name": "reciprocal-division", "description": "x / c -> x * (1/c)", "examples": examples}
    arguments["rows"] = [next(iter(sut.row_index()))]
    asked = answer(sut, "request_transformation", arguments, None)
    rebuilt = before_kernels(tmp_path / "rebuilt")

    repeated = answer(rebuilt, "request_transformation", arguments, None, timed=False)
    moved = answer(rebuilt, "advance_phase", {}, None)

    kept = [applied("request_transformation", reply) for reply in (asked, repeated)]
    assert kept == [True, True], "a recorded request is a change the journal repeats"
    assert rebuilt.requests == sut.requests
    assert (moved.error, rebuilt.phase) == ("", "kernels")


# Reproducer (never remove): comments between copied lines hid the reference in a request's example.
@pytest.mark.parametrize("mark", ["#", "//"])
def test_comments_between_lines_do_not_hide_a_copied_reference(mark: str) -> None:
    lines = [f"x{i} = y{i} + {i}" for i in range(LEAK_LINES)]

    assert copied_lines(f"\n{mark} note\n".join(lines), "\n".join(lines))
    assert not copied_lines("\n".join(lines[:-1]), "\n".join(lines))


# Reproducer: scalar draws excluded 0 and negatives (stages review, requests.py).
def test_scalar_draws_cover_zero_and_negatives() -> None:
    float_rng = np.random.default_rng(1)
    floats = [drawn(dace.float64, {}, float_rng) for _ in range(200)]
    int_rng = np.random.default_rng(2)
    ints = [drawn(dace.int32, {}, int_rng) for _ in range(200)]

    assert any(f < 0 for f in floats) and any(i == 0 for i in ints)


# Reproducer: a degenerate regex on scalar-only programs (stages review, requests.py).
def test_pattern_key_without_names_hashes_the_code_like_a_c_pair(monkeypatch: pytest.MonkeyPatch) -> None:
    code = "float x = 2.0;"
    monkeypatch.setattr(requests_module, "named_code", lambda program, targets: (code, []))
    before = "import dace\n\n@dace.program\ndef f(a: dace.float64):\n    pass\n"
    after = "import dace\n\n@dace.program\ndef g(a: dace.float64):\n    pass\n"

    key = pattern_key(Example(before=before, after=after), Targets())

    text = f"{code}\n\x00\n{code}"
    assert key == hashlib.sha256(FLOAT_LITERAL.sub("<c>", text).encode()).hexdigest()


# Reproducer: an asymmetric None return crashed the comparison (stages review, requests.py).
def test_same_result_matches_none_only_with_none() -> None:
    assert same_result(None, None)
    assert not same_result(None, np.zeros(2))
    assert not same_result(np.zeros(2), None)
    assert same_result(np.zeros(2), np.zeros(2))


def test_same_result_compares_shapes_and_several_returns() -> None:
    """Reproducer (never remove): allclose broadcasts, so a scalar matched an array of its value."""
    assert not same_result(0.0, np.zeros(7))
    assert same_result(0.0, np.zeros(1)), "DaCe returns a scalar as an array of one element"
    assert same_result((np.zeros(2), 1.0), (np.zeros(2), np.ones(1)))
    assert not same_result((np.zeros(2),), (np.zeros(2), 1.0))


# Reproducer: named_code duplicated canonical_code (stages review, requests.py).
def test_named_code_shares_the_render_of_canonical_code() -> None:
    assert named_code(wide, Targets())[0] == canonical_code(wide, Targets())
