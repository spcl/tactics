# Copyright 2021 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Conv3D + GroupNorm + mean: run default moves, then ``interchange-doall-for`` to hoist the kernel-position loop
outside the output-point maps so the contiguous width dimension stays innermost."""

from tactics.replay import Context, Script
from tactics.wire import Stage

KERNEL = "conv3d_gn_mean"
CONFIGS = (Context("cpu", 72, "M"),)
CI_SKIP = "requires KernelBench's PyTorch reference, which is not bundled in the pip install of HPCAgent-Bench"


def solve(s: Script, ctx: Context) -> None:
    s.session.run_defaults(Stage.MOVES)
    s.apply(s.pick("interchange-doall-for"))
    s.finish()
