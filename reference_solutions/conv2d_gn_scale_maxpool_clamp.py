# Copyright 2021 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Conv2D + GroupNorm + scale + max-pool + clamp: run default moves, then ``inline-library`` on the per-tap
``TensorDot`` nodes to replace TTGT calls with in-place parallel loop nests."""

from collections.abc import Sequence

from dace.libraries.linalg.nodes.tensordot import TensorDot

from tactics.ir.introspect import Row
from tactics.replay import Context, Script
from tactics.wire import Stage

KERNEL = "conv2d_gn_scale_maxpool_clamp"
CONFIGS = (Context("cpu", 72, "M"),)


def is_tensordot(rows: Sequence[Row]) -> bool:
    return isinstance(rows[0][0], TensorDot)


def solve(s: Script, ctx: Context) -> None:
    s.session.run_defaults(Stage.MOVES)
    s.apply(s.pick("inline-library", where=is_tensordot))
    s.finish()
