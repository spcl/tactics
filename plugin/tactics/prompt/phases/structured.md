<!-- Copyright 2021-2026 ETH Zurich and the Tactics authors. -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
## Phase: structured
Moves on the whole program ([calls](../../skills/tactics/SKILL.md#calls), `tactics/wire.py` `TOOLS`): work from the
tree's labels, one phase at a time. A move answers at once, without a time: nothing runs unless you ask. Call
`get_performance` after a move or a few that belong together (3% guard, see `get_performance` help). Prefer `rollback`
over an inverse move. `run_defaults stage=moves` applies the default moves. `advance_phase` goes on to the scopes.
