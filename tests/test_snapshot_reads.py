# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The copy ``snapshot-reads`` makes (``tactics/stages/snapshot.py``): it stays in bounds, holds the values read, and the
probe refuses one that does not validate."""

import dace
import numpy as np
import pytest
from dace.memlet import Memlet
from dace.sdfg import nodes
from dace.sdfg.state import SDFGState

from tactics.stages import snapshot

N = dace.symbol("N", dtype=dace.int64)
SIZE = 21


def offset_reader() -> tuple[dace.SDFG, dace.SDFGState, nodes.MapEntry]:
    """A doall writing column 0 of ``A`` beside a doall over ``1:N-1`` reading column 2 of ``A``."""
    sdfg = dace.SDFG("offset_reader")
    sdfg.add_array("A", [N, 4], dace.float64)
    sdfg.add_array("B", [N], dace.float64)
    state = sdfg.add_state()
    a = state.add_access("A")
    state.add_mapped_tasklet(
        "w",
        {"j": "0:N"},
        {"x": Memlet("A[j, 1]")},
        "y = x + 1",
        {"y": Memlet("A[j, 0]")},
        input_nodes={"A": a},
        external_edges=True,
    )
    _, entry, _ = state.add_mapped_tasklet(
        "r",
        {"i": "1:N-1"},
        {"x": Memlet("A[i, 2]")},
        "y = x",
        {"y": Memlet("B[i]")},
        input_nodes={"A": a},
        external_edges=True,
    )
    sdfg.validate()
    return sdfg, state, entry


def test_a_snapshot_of_a_slice_starting_past_zero_stays_in_bounds_and_copies_the_read_values() -> None:
    sdfg, state, entry = offset_reader()
    rng = np.random.default_rng(0)
    a = rng.random((SIZE, 4))
    expected = np.zeros(SIZE)
    expected[1:-1] = a[1:-1, 2]

    assert snapshot.snapshot_applies(state, entry)
    assert snapshot.snapshot(state, entry)

    sdfg.validate()
    (copy,) = [n for n in state.nodes() if isinstance(n, nodes.MapEntry) and n.map.label.startswith("snapshot_A")]
    assert copy.map.range.ranges == [(0, N - 3, 1)], "the copy walks the transient from zero"
    got = np.zeros(SIZE)
    sdfg(A=a, B=got, N=SIZE)
    np.testing.assert_array_equal(got, expected)


def test_the_snapshot_probe_refuses_a_result_that_does_not_validate(monkeypatch: pytest.MonkeyPatch) -> None:
    _, state, entry = offset_reader()
    made = snapshot.snapshot

    def invalid(twin_state: SDFGState, twin_entry: nodes.MapEntry, written: set[str] | None = None) -> bool:
        applied = made(twin_state, twin_entry, written)
        twin_state.add_node(nodes.AccessNode("undeclared"))
        return applied

    monkeypatch.setattr(snapshot, "snapshot", invalid)

    assert not snapshot.snapshot_applies(state, entry)
