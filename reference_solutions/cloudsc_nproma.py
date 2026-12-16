# Copyright 2021 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""CloudSC blocked layout, written in GPU order: split the column map, then take the level loop out of its body map,
so each level is one contiguous ``NPROMA`` map (the CPU order)."""

from tactics.replay import Context, Script

KERNEL = "cloudsc_nproma"
CONFIGS = (Context("cpu", 1, "M"), Context("cpu", 72, "L"))
CI_SKIP = "cloudsc_nproma is not present in HPCAgent-Bench main"


def solve(s: Script, ctx: Context) -> None:
    s.apply(s.pick("doall-fission", writes=["pfplsx", "pcov"]))
    s.apply(s.pick("interchange-doall-for", writes=["pfplsx"]))
    s.finish()
