# Copyright 2021 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Breadth-first search (GPU): run default moves, then ``interchange-doall-for`` on ``reach`` to restore the
source-vertex loop outside the target-vertex map (CPU keeps the default)."""

from tactics.replay import Context, Script
from tactics.wire import Stage

KERNEL = "bfs"
CONFIGS = (Context("gpu", 1, "M"),)


def solve(s: Script, ctx: Context) -> None:
    s.session.run_defaults(Stage.MOVES)
    if ctx.device == "gpu":
        s.apply(s.pick("interchange-doall-for", writes=["reach"]))
    s.finish()
