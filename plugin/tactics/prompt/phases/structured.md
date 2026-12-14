## Phase: structured
Moves on the whole program: work from the tree's labels, one phase at a time. A move answers at once, without a time: nothing runs unless you ask. Call
`get_performance` after a move or a few that belong together (a program more than 3% slower than the fastest one measured is rolled back to it). Prefer `rollback`
over an inverse move. `run_defaults stage=moves` applies the default moves. `advance_phase` goes on to the scopes.
