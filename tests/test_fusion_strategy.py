# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""Stage 2 deterministic default (:mod:`tactics.stages.canonicalize`): ``fuse_and_finish`` on a ``canonicalize``d SDFG
reaches the same fixed point as draining the listed fusion moves -- so the deterministic default and the
agent's move-by-move policy agree.
"""

import dace
import numpy as np
from dace import SDFG
from dace.sdfg import nodes
from helpers import fission_to_fixpoint, fusion_moves

from tactics.stages.canonicalize import Targets, canonicalize, fuse_and_finish

N = dace.symbol("N")


@dace.program
def producer_consumer_maps(a: dace.float64[N], b: dace.float64[N]) -> None:
    tmp = np.empty_like(a)
    for i in dace.map[0:N]:
        tmp[i] = a[i] * 2.0
    for i in dace.map[0:N]:
        b[i] = tmp[i] + 1.0


@dace.program
def sibling_maps(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]) -> None:
    for i in dace.map[0:N]:
        b[i] = a[i] * 2.0
    for i in dace.map[0:N]:
        c[i] = a[i] + 1.0


def map_count(sdfg: SDFG) -> int:
    return sum(
        isinstance(n, nodes.MapEntry) for sd in sdfg.all_sdfgs_recursive() for st in sd.states() for n in st.nodes()
    )


def test_canonicalize_folds_the_vertical_pair_and_finishes_nothing() -> None:
    """The program an agent starts from is canonicalized and fused: a vertical producer/consumer pair is one map with
    no legal fuse move left. The stages after fusion have not run: the map's body is still one nested SDFG."""
    sdfg = producer_consumer_maps.to_sdfg(simplify=False)
    assert map_count(sdfg) == 2, "fixture must start with two separate maps"

    canonicalize(sdfg, Targets())

    assert map_count(sdfg) == 1
    assert fusion_moves(sdfg) == []
    assert sum(isinstance(n, dace.nodes.NestedSDFG) for n, _ in sdfg.all_nodes_recursive()) == 1


def test_fuse_and_finish_redrains_legal_fusions_after_fission() -> None:
    """Fissioning a fused horizontal pair back apart reopens a legal move that fuse_and_finish re-drains."""
    sdfg = sibling_maps.to_sdfg(simplify=False)
    targets = Targets()
    canonicalize(sdfg, targets)
    fuse_and_finish(sdfg, targets)
    assert map_count(sdfg) == 1, "canonicalize+fuse_and_finish must reach one map before fission reopens anything"

    assert fission_to_fixpoint(sdfg) >= 1
    assert map_count(sdfg) == 2
    reopened = fusion_moves(sdfg)
    assert [kind for kind, _ in reopened] == ["doall-fusion"]

    fuse_and_finish(sdfg, targets)
    assert map_count(sdfg) == 1
    assert fusion_moves(sdfg) == []


def test_fuse_and_finish_is_value_preserving() -> None:
    """Fusing must not change the vertical pair's numeric result."""
    rng = np.random.default_rng(0)
    inputs = {k: rng.random(48) for k in ("a", "b")}
    ref = {k: v.copy() for k, v in inputs.items()}
    producer_consumer_maps.to_sdfg(simplify=True)(**ref, N=48)

    sdfg = producer_consumer_maps.to_sdfg(simplify=False)
    targets = Targets()
    canonicalize(sdfg, targets)
    fuse_and_finish(sdfg, targets)
    got = {k: v.copy() for k, v in inputs.items()}
    sdfg(**got, N=48)
    for k in inputs:
        np.testing.assert_array_equal(got[k], ref[k], err_msg=k)
