## Phase: scoped
Moves inside each placed kernel: `list_moves` and `apply_move` with `scope=<kernel>`. Shared-memory staging
(`stage-loads-shared`), software pipelining (`set-pipeline-depth`), library implementations
(`set-library-implementation`) and the structured moves on the kernel's body. Measure with `get_performance` after
a move or a few that belong together.
`advance_phase` goes on to `kernels`, where you edit the GPU and CPU kernel code. `undo_phase` returns to
`scopes`.
