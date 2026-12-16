# Copyright 2021 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""ICON AES graupel: canonicalization already unrolls the species loop into per-species column maps, so defaults suffice."""

from tactics.replay import Context, Script

KERNEL = "icon_aes_graupel"
CI_SKIP = "a full application: its replay takes 7 to 17 minutes on a CI runner; the replay job covers the moves on smaller kernels"
CONFIGS = (Context("cpu", 72, "M"),)


def solve(s: Script, ctx: Context) -> None:
    s.defaults()
