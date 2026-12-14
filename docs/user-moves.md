<!-- Copyright 2021-2026 ETH Zurich and the Tactics authors. -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->

# User moves

A user move is a DaCe pattern transformation in a folder of its own. Tactics offers it like any move, in the family
`authored`: `list_moves` lists it where DaCe's matcher finds it, `apply_move` runs its `can_be_applied` and then
applies it, and the oracle checks the result. User moves are tested, not proven.

## An entry

A catalogue folder holds one folder per kind, each with a `move.py`:

```python
# moves/expand-doall/move.py
from dace.transformation.dataflow import MapExpansion

#: The DaCe PatternTransformation the move runs.
TRANSFORMATION = MapExpansion
#: The pattern nodes the move's rows bind to, in the order apply_move takes the labels.
ROWS = ("map_entry",)
#: What list_move_kinds shows.
TEXT = "a doall over several dimensions becomes one doall per dimension, nested"
```

`list_move_kinds` shows the kind `expand-doall` with its row keyword (`doall`, from the pattern node's type) and the
transformation it runs. `list_moves(kind="expand-doall")` lists one move for each match. Its labels are the rows in
`ROWS` order.

## Loading

`TACTICS_CATALOGUE=<folder>` names the catalogue. In a packet's `env`, every call carries it to the judge
(plugin.toml `[judge_mcp] meta`), and the episode keeps the folder of its first call. If an entry does not load, the
first call fails with a `CatalogueError` that names the entry and the fault.

## Trying a move locally

```python
from pathlib import Path

from tactics.session import Session
from tactics.stages.authored import load_catalogue

sut = Session(program.to_sdfg(simplify=True), sizes={"N": 16}, catalogue=load_catalogue(Path("moves")))
sut.canonicalize()
print(sut.list_moves("expand-doall"))
```

Before a move enters a shared catalogue, `scripts/gate_authored_move.py` checks it. The check covers the examples of
its cluster, every match in the corpus kernels against the bench's reference, and the unit suite with the move loaded.

## From requests to a move

1. A round records each `request_transformation` call in `requests-<episode>@<kernel>.jsonl`.
2. `scripts/cluster_requests.py <run folder> --out clusters.json` groups the requests whose example pairs match after
   canonicalization. The most-asked clusters come first.
3. One `move.py` is written per cluster, in the folder of the next round.
4. `scripts/gate_authored_move.py <folder>/<kind> --examples <the cluster's pairs>` gates it, and the owner reviews it.
5. The next round runs with `TACTICS_CATALOGUE` set to that folder.
