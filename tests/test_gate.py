# Copyright 2021 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""The gate of an authored move (``tactics/stages/gate.py``): on its cluster's examples, a move that does what the
requests asked passes, a move that computes something else is caught on the numbers, and a move that never matches
the examples is caught as not offered. Without the gate an authored move enters the catalogue on its author's word."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest
import yaml
from helpers import load_script

from tactics.answer_models import ProgramReport
from tactics.paths import REPO_ROOT
from tactics.records import MoveStatus
from tactics.session import Session
from tactics.stages import gate
from tactics.stages.authored import load_move
from tactics.stages.gate import GATE_REPS, GATE_SEED, example_failures
from tactics.stages.performance import Reference
from tactics.stages.requests import Example

EXPAND = """
from dace.transformation.dataflow import MapExpansion

TRANSFORMATION = MapExpansion
ROWS = ("map_entry",)
TEXT = "a doall over several dimensions becomes one doall per dimension, nested"
"""

#: A move that claims to expand a doall but also changes what it computes.
WRONG = """
from dace.properties import CodeBlock
from dace.sdfg import nodes
from dace.transformation.dataflow import MapExpansion


class ExpandAndScale(MapExpansion):
    def apply(self, graph, sdfg):
        for node in graph.scope_subgraph(self.map_entry).nodes():
            inner = [n for n, _ in node.sdfg.all_nodes_recursive()] if isinstance(node, nodes.NestedSDFG) else [node]
            for tasklet in inner:
                if isinstance(tasklet, nodes.Tasklet):
                    tasklet.code = CodeBlock(tasklet.code.as_string.replace("2.0", "3.0"))
        return super().apply(graph, sdfg)


TRANSFORMATION = ExpandAndScale
ROWS = ("map_entry",)
TEXT = "a doall over several dimensions becomes one doall per dimension, nested"
"""

BEFORE = """
N = dace.symbol("N")


@dace.program
def scaled(a: dace.float64[N, N], b: dace.float64[N, N]):
    for i, j in dace.map[0:N, 0:N]:
        b[i, j] = a[i, j] * 2.0
"""

AFTER = """
N = dace.symbol("N")


@dace.program
def scaled(a: dace.float64[N, N], b: dace.float64[N, N]):
    for i in dace.map[0:N]:
        for j in dace.map[0:N]:
            b[i, j] = a[i, j] * 2.0
"""

ONE_DIMENSION = """
N = dace.symbol("N")


@dace.program
def shifted(a: dace.float64[N], b: dace.float64[N]):
    for i in dace.map[0:N]:
        b[i] = a[i] + 1.0
"""


def entry(tmp_path: Path, kind: str, source: str) -> Path:
    folder = tmp_path / kind
    folder.mkdir()
    (folder / "move.py").write_text(source)
    return folder


def test_a_move_that_does_what_the_examples_ask_passes(tmp_path: Path) -> None:
    move = load_move(entry(tmp_path, "expand-doall", EXPAND))

    assert example_failures(move, [Example(before=BEFORE, after=AFTER)], tmp_path) == []


def test_a_move_that_computes_something_else_is_caught(tmp_path: Path) -> None:
    move = load_move(entry(tmp_path, "expand-and-scale", WRONG))

    failures = example_failures(move, [Example(before=BEFORE, after=AFTER)], tmp_path)

    (failure,) = failures
    assert "example 0" in failure and "values in b" in failure


def test_a_move_the_examples_never_offer_is_caught(tmp_path: Path) -> None:
    move = load_move(entry(tmp_path, "expand-doall", EXPAND))

    failures = example_failures(move, [Example(before=ONE_DIMENSION, after=ONE_DIMENSION)], tmp_path)

    (failure,) = failures
    assert "example 0" in failure and "expand-doall is not offered" in failure


# Reproducer (never remove): the suite step left out CI's e2e and mpi tests and ran the bench episodes, which need an
# installed plugin.
def test_the_suite_step_selects_the_tests_of_cis_unit_job() -> None:
    unit = yaml.safe_load((REPO_ROOT / ".github" / "workflows" / "ci.yml").read_text())["jobs"]["unit"]
    commands = "\n".join(step.get("run", "") for step in unit["steps"])

    assert f'pytest -m "{load_script("gate_authored_move").SUITE_MARKERS}"' in commands


def test_a_kernel_without_a_reference_is_a_finding_of_the_gate_not_its_end(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Reproducer (never remove): the first corpus kernel without a reference raised, and no report was written."""
    from hpcagent_bench.plugin_api import ReferenceUnavailable

    sut = load_script("gate_authored_move")
    entry, examples, out = tmp_path / "entry", tmp_path / "examples.json", tmp_path / "gate.json"
    entry.mkdir()
    examples.write_text("[]")

    def start(setup: Any) -> None:
        raise ReferenceUnavailable(f"{setup.kernel}: the bench has no reference outputs")

    monkeypatch.setattr(sut, "load_move", lambda path: SimpleNamespace(kind="new-move"))
    monkeypatch.setattr(sut, "example_failures", lambda move, pairs, work: [])
    monkeypatch.setattr(sut, "start", start)
    run = [str(entry), "--examples", str(examples), "--kernels", "k0", "k1", "--out", str(out)]
    monkeypatch.setattr(sys, "argv", ["gate_authored_move", *run])

    with pytest.raises(SystemExit) as ended:
        sut.main()

    failures = json.loads(out.read_text())["site_failures"]
    assert ended.value.code == 1 and [line.split(":")[0] for line in failures] == ["k0", "k1"]


# Reproducer: the gate timed with time_program(..., 1, False), ignoring the session GPU (stages review, gate.py).
def test_gate_names_its_reps_and_seed() -> None:
    assert (GATE_REPS, GATE_SEED) == (1, 0)


RETURNING_AFTER = """
N = dace.symbol("N")


@dace.program
def scaled(a: dace.float64[N, N], b: dace.float64[N, N]):
    for i in dace.map[0:N]:
        for j in dace.map[0:N]:
            b[i, j] = a[i, j] * 2.0
    return b
"""


RETURNING_BEFORE = """
N = dace.symbol("N")


@dace.program
def scaled(a: dace.float64[N, N], b: dace.float64[N, N]):
    for i, j in dace.map[0:N, 0:N]:
        b[i, j] = a[i, j] * 2.0
    return b
"""


EXPAND_MOVE = """
from dace.transformation.dataflow import MapExpansion

TRANSFORMATION = MapExpansion
ROWS = ("map_entry",)
TEXT = "a doall over several dimensions becomes one doall per dimension, nested"
"""


def catalogue_entry(tmp_path: Path) -> Path:
    folder = tmp_path / "expand-doall"
    folder.mkdir()
    (folder / "move.py").write_text(EXPAND_MOVE)
    return folder


# Reproducer: computes_like ignored what the programs return (stages review, gate.py).
@pytest.mark.parametrize("returned, differs", [("b", False), ("b + 1.0", True), ("b[0]", True), ("(b, a)", True)])
def test_gate_compares_what_the_move_and_after_return(tmp_path: Path, returned: str, differs: bool) -> None:
    """Reproducer (never remove): the trial dropped its return value, so every returning example failed the gate."""
    move = load_move(catalogue_entry(tmp_path))
    after = RETURNING_AFTER.replace("return b", f"return {returned}")

    failures = example_failures(move, [Example(before=RETURNING_BEFORE, after=after)], tmp_path)

    assert len(failures) == differs
    assert all("example 0" in failure and "return" in failure for failure in failures)


# Reproducer (never remove): a failure after a refused site named the wrong site number.
def test_a_failure_names_its_own_site_after_a_refused_one(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    answers = iter([MoveStatus.ILLEGAL, MoveStatus.APPLIED])

    def trial() -> SimpleNamespace:
        done = SimpleNamespace(status=next(answers), reason="no")
        return SimpleNamespace(
            apply_move=lambda kind, labels: done,
            sdfg=None,
            work_dir=str(tmp_path),
            sizes={},
            targets=SimpleNamespace(gpu=False),
        )

    moves = [SimpleNamespace(labels=("doall0",)), SimpleNamespace(labels=("doall1",))]
    session = SimpleNamespace(bench=None, list_moves=lambda kind: moves, trial=trial)
    monkeypatch.setattr(gate, "fixed_point_failure", lambda session, where: "")
    monkeypatch.setattr(gate, "time_program", lambda *args, **kwargs: ProgramReport(error="boom"))

    sites, failures = gate.site_failures(cast(Session, session), "new-move", {}, cast(Reference, None))

    assert sites == 2
    assert failures[1] == "program site 1: boom"
