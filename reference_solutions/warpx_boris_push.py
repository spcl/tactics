# Copyright 2021 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""WarpX Boris momentum pusher: fuse elementwise maps inside the step loop, interchange the step loop inside the
particle map so particle and field arrays stream once, then run defaults."""

from tactics.replay import Context, Script

KERNEL = "warpx_boris_push"
CI_SKIP = "a full application: its replay takes 7 to 17 minutes on a CI runner; the replay job covers the moves on smaller kernels"
CONFIGS = (Context("cpu", 72, "L"),)


def solve(s: Script, ctx: Context) -> None:
    for _ in range(200):  # the maps behind one branch fuse; the ifs between the branches stop it
        if not (fusions := s.session.list_moves("doall-fusion")):
            break
        s.apply(fusions[0])
    s.apply(s.pick("interchange-for-doall", writes=["ux", "uy", "uz"]))
    s.defaults()
