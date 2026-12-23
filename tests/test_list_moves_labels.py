# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""``list_moves labels=[...]`` lists only the legal moves whose rows hold every given label, so the agent asks about
the rows it cares about; a label no row has is refused by name, never answered with an empty list."""

import dace
import numpy as np
import pytest
from helpers import canonicalize_unfused

from tactics.session import Session

N = dace.symbol("N", dtype=dace.int64)


@dace.program
def vertical_pair(A: dace.float64[N], B: dace.float64[N], C: dace.float64[N]) -> None:
    tmp = np.empty_like(A)
    for i in dace.map[0:N]:
        tmp[i] = A[i] + B[i]
    for i in dace.map[0:N]:
        C[i] = tmp[i] * 2.0


def canonical() -> tuple[Session, tuple[str, str]]:
    """The canonical session of two adjacent doalls, and their labels in program order."""
    sut = Session(vertical_pair.to_sdfg(simplify=True))
    canonicalize_unfused(sut)
    pair = sut.list_moves("doall-fusion")
    assert len(pair) == 1, "the fixture offers one fusion of its two doalls"
    first, second = pair[0].labels
    return sut, (first, second)


def test_list_moves_by_one_label_lists_every_move_taking_it() -> None:
    sut, (first, second) = canonical()
    every = sut.list_moves()

    listed = sut.list_moves(labels=[first])

    assert listed == [move for move in every if first in move.labels]
    assert {"tile-doall", "doall-fusion"} <= {move.kind for move in listed}


def test_list_moves_by_two_labels_lists_only_pair_moves() -> None:
    sut, (first, second) = canonical()

    listed = sut.list_moves(labels=[first, second])

    assert "doall-fusion" in {move.kind for move in listed}
    assert all(set(move.labels) >= {first, second} for move in listed)
    assert "tile-doall" not in {move.kind for move in listed}


def test_list_moves_unknown_label_is_refused() -> None:
    sut, _ = canonical()

    with pytest.raises(ValueError, match="no_such_row"):
        sut.list_moves(labels=["no_such_row"])
