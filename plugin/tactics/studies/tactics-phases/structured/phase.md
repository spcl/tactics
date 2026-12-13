## Phase: structured (CPU)
You drive whole-program structured moves on the CPU; Tactics runs default scopes, placement, and builds automatically,
and precision moves are disabled. Start with `get_performance timing=fast` to see the hot kernels, inspect their rows
with `view_tree` and `get_work_depth`, then apply legal moves (`doall-fusion`, `for-fusion`, `interchange-*`,
`tile-doall`, `skew-wavefront`, `hoist-*`, `relayout`, `vectorize-doall`, `set-schedule-cpu`). A move answers at once
without timing; call `get_performance` after a move or a cohesive group (3% rollback guard). Use `tune_move` to compare
tile sizes or vector lanes, and prefer `rollback` over an inverse move. Verify at full size with
`get_performance timing=full` before calling `score` and `submit`.
