# Copyright 2021 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""HMM forward algorithm (CPU): inline ``alpha @ trans`` and ``sum(alpha)`` inside the time loop to eliminate per-step
vendor library overhead, then run defaults."""

from tactics.replay import Context, Script

KERNEL = "hmm_forward"
CONFIGS = (Context("cpu", 72, "M"),)


def solve(s: Script, ctx: Context) -> None:
    if ctx.device == "cpu":
        s.apply(s.pick("inline-library", writes=["alpha_matmul_trans"]))
        s.apply(s.pick("inline-library", reads=["alpha_1"], writes=["tmp1"]))  # sum(alpha) in the loop
    s.defaults()
