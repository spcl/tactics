# Copyright 2021 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Every refusal carries its class, so the plugin record counts refusals by class (docs/plugin-record.rst):
each candidate a move kind lists on corpus programs is planned, and every refusal it answers is classed."""

import dace
import pytest
from helpers import corpus_kernel

from tactics.answer_models import Move
from tactics.ir.names import tree_label
from tactics.records import CRASHES, MoveStatus, Refusal, refusal_of
from tactics.session import Session
from tactics.stages.moves import PROPAGATE_CONFIG, SPECS, plan_move, probe_implementation, probe_sizes
from tactics.stages.rewrite import Rewrite
from tactics.stages.vectorize import VECTORIZE_DOALL

#: Corpus programs whose canonical forms offer loops, doalls, guards, and library calls to every kind.
KERNELS = ("jacobi_1d", "tsvc_2_s231", "loop_level_reasoning/fuse_diamond/fuse_diamond", "gramschmidt")
#: Kinds listed without a probe: no values to plan with, or too costly to plan per candidate.
UNPROBED = frozenset({PROPAGATE_CONFIG, VECTORIZE_DOALL})


def canonical_program(name: str) -> dace.SDFG:
    sut = Session(corpus_kernel(name).to_sdfg())
    sut.canonicalize()
    assert sut.sdfg is not None, "a canonicalized session holds its program"
    return sut.sdfg


@pytest.mark.parametrize("name", KERNELS)
def test_every_refusal_a_listed_candidate_meets_carries_a_class(name: str) -> None:
    sdfg = canonical_program(name)
    unclassed: list[tuple[str, tuple[str, ...], str]] = []
    refused = 0

    for kind, spec in SPECS.items():
        if spec.candidates is None or kind in UNPROBED:
            continue
        for rows in spec.candidates(sdfg):
            try:
                sizes, implementation = probe_sizes(kind, rows), probe_implementation(kind, rows)
                plan = plan_move(Move(kind=kind, labels=(), tile_sizes=sizes, implementation=implementation), rows)
            except CRASHES:  # a check that raises is not a refusal; listing skips it the same way
                continue
            if isinstance(plan, Rewrite):
                continue
            refused += 1
            if refusal_of(plan) is Refusal.OTHER:
                unclassed.append((kind, tuple(tree_label(obj) for obj, _ in rows), plan))

    assert refused > 0, f"{name} offered no refused candidate; the test checks nothing"
    assert unclassed == []


def test_a_move_on_rows_of_the_wrong_kind_is_refused_as_such() -> None:
    sdfg = canonical_program("jacobi_1d")
    offered = SPECS["tile-for"].candidates
    assert offered is not None, "tile-for is listed on loops"
    loops = next(offered(sdfg))

    plan = plan_move(Move(kind="doall-fission", labels=()), loops)

    assert isinstance(plan, str) and refusal_of(plan) is Refusal.WRONG_ROW_KIND


def test_a_label_no_row_holds_is_refused_as_unknown() -> None:
    sut = Session(corpus_kernel("jacobi_1d").to_sdfg())
    sut.canonicalize()

    result = sut.apply_move("doall-fission", ["doall999"])

    assert (result.status, result.refusal) == (MoveStatus.NOT_FOUND, Refusal.UNKNOWN_LABEL)
