# Copyright 2021 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""PageRank power iteration (CPU): inline ``trans @ rank`` and ``sum(rank)`` inside the iteration loop to eliminate
per-step vendor library overhead, then run defaults."""

from tactics.replay import Context, Script

KERNEL = "pagerank"
CONFIGS = (Context("cpu", 72, "M"),)


def solve(s: Script, ctx: Context) -> None:
    if ctx.device == "cpu":
        s.apply(s.pick("inline-library", writes=["trans_matmul_rank"]))
        s.apply(s.pick("inline-library", writes=["sum_rank"]))
    s.defaults()
