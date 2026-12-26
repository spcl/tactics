# Copyright 2021 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Quantum ESPRESSO exact exchange (``vexx_k``): the default stage 2, no move on top.

No route beats the default yet. The kernel stresses the whole pipeline: a bool ``gamma_only`` symbol, and a nesting
that once mapped an unused symbol into a nested graph."""

from tactics.replay import Context, Script

KERNEL = "qe_vexx_k"
CI_SKIP = "a full application: its replay takes 7 to 17 minutes on a CI runner; the replay job covers the moves on smaller kernels"
CONFIGS = (Context("cpu", 72, "M"),)


def solve(s: Script, ctx: Context) -> None:
    s.defaults()
