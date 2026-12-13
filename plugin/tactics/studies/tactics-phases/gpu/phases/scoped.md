## Phase: scoped (GPU track)
Optimize inside each placed kernel using `list_moves` and `apply_move` with `scope=<kernel>`: GPU shared-memory staging
(`stage-loads-shared`), software pipelining (`set-pipeline-depth`), library implementations
(`set-library-implementation`), per-kernel floating-point flags (`set-fp-mode`), and structured moves on the kernel's
body. Measure with `get_performance` after a move or cohesive batch. This arm ends at `scoped` (Tactics generates and
builds the HIP/C++ kernels on defaults): verify with `get_performance timing=full`, then call `finalize`, `score`, and
`submit` (or `return_to_phase` to revise an earlier phase).
