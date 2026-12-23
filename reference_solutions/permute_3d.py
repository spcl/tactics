# Copyright 2021 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""3D tensor permutation: inline the library transpose into one 3D map, tile it for cache locality, then run defaults."""

from tactics.replay import Context, Script

KERNEL = "permute_3d"
CONFIGS = (Context("cpu", 72, "M"),)
#: Tile edge of the reference: a 16^3 block of float64 is 32 KiB, one block of ``A`` and one of ``B`` per core.
TILE = 16


def expand_and_tile(s: Script, edge: int) -> None:
    """The transpose as loops, its map tiled ``edge`` per dimension, then the default."""
    s.apply(s.pick("inline-library", reads=["A"], writes=["B"]))
    # one doall over the three dimensions, so the tile blocks all of them
    tile = s.pick("tile-doall", reads=["A"], writes=["B"])
    s.apply(tile.model_copy(update={"tile_sizes": (edge,) * len(tile.tile_sizes)}))
    s.defaults()


def solve(s: Script, ctx: Context) -> None:
    expand_and_tile(s, TILE)
