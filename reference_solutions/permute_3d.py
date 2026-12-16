# Copyright 2021 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""3D tensor permutation: inline the library transpose, flatten into one 3D map, tile for cache locality, then run defaults."""

from collections.abc import Sequence

from tactics.ir.introspect import Row
from tactics.replay import Context, Script

KERNEL = "permute_3d"
CONFIGS = (Context("cpu", 72, "M"),)
#: Tile edge of the reference: a 16^3 block of float64 is 32 KiB, one block of ``A`` and one of ``B`` per core.
TILE = 16


def outermost(rows: Sequence[Row]) -> bool:
    """Whether the move's first row is a doall outside every other doall."""
    node, state = rows[0]
    return state is not None and state.entry_node(node) is None


def expand_and_tile(s: Script, edge: int) -> None:
    """The transpose as loops, its map tiled ``edge`` per dimension, then the default."""
    s.apply(s.pick("inline-library", reads=["A"], writes=["B"]))
    # Canonicalization lays the loops out as one doall per dimension, ordered by stride. Flattened back into one doall,
    # the tile blocks all three dimensions.
    for _ in range(2):
        s.apply(s.pick("flatten-doalls", reads=["A"], writes=["B"], where=outermost))
    tile = s.pick("tile-doall", reads=["A"], writes=["B"])
    s.apply(tile.model_copy(update={"tile_sizes": (edge,) * len(tile.tile_sizes)}))
    s.defaults()


def solve(s: Script, ctx: Context) -> None:
    expand_and_tile(s, TILE)
