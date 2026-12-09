<!-- Copyright 2021-2026 ETH Zurich and the Tactics authors. -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
## Phase: structured
Moves on the whole program: `list_moves` and `apply_move` with labels from the tree (fusion, fission, interchange,
tiling, hoisting, unrolling, library moves, `relayout` of arrays, `change-precision`). A move answers at once, without
a time: nothing runs unless you ask. Call `get_performance` after a move or a few that belong together (3% guard,
see `get_performance` help). Prefer `apply_move rollback []` over an inverse move: the exact inverse on rows the
last move made is answered as `rollback`. `tune_move` times up to four sizes and keeps the fastest only if it beats the program.
`apply_moves` applies several moves at once, all or nothing, and checks the final program's numbers once at a small
size (no time); `verify=each` checks after every move. The answer names the first move that failed and why.
`run_defaults stage=moves` applies the default
moves. `advance_phase` goes on to the scopes.
