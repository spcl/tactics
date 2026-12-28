# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The Heat3D kernel and its request that the blocked-FP tests share."""

from __future__ import annotations

import json

import dace
from fp_arena.corpus.heat3d import heat3d_kernel

from tactics.stages.blocked_fp import BlockedArraySpec

TILE = (4, 2, 2)


def specifications(policy: str = "linear") -> dict[str, BlockedArraySpec]:
    """Both Heat3D interfaces as one request of the policy the case runs."""
    return {
        name: BlockedArraySpec(name, tile=TILE, scale_policy=policy, compute_dtype="float64") for name in ("A", "B")
    }


def native(name: str) -> dace.SDFG:
    """The Heat3D kernel in its simplified native form, as the program ``name``."""
    sdfg = heat3d_kernel.to_sdfg(simplify=True)
    sdfg.name = name
    return sdfg


def snapshot(sdfg: dace.SDFG) -> str:
    """The serialized SDFG, sorted so equal graphs compare equal however they were built."""
    return json.dumps(sdfg.to_json(), sort_keys=True)
