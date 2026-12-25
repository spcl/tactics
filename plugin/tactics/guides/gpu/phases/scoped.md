## Phase: scoped
Moves inside each placed kernel: `list_moves` answers those of every kernel, or of one with `scope=<kernel>`, and
`apply_move` names the kernel the same way. Shared-memory staging
(`stage-loads-shared`), software pipelining (`set-pipeline-depth`), library implementations
(`set-library-implementation`) and the structured moves on the kernel's body. Measure with `get_performance` after
a move or a few that belong together.
This is the last phase of this setup: Tactics builds the GPU and CPU kernels on its defaults. Check at this
run's sizes with `get_performance measure=full`, then `finalize`, `score` and `submit`. `return_to_phase` revises an
earlier phase.
