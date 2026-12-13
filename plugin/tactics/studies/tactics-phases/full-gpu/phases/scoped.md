## Phase: scoped (full GPU track)
Apply moves inside each placed kernel (`list_moves` / `apply_move` with `scope=<kernel>`): shared-memory staging
(`stage-loads-shared`), software pipelining (`set-pipeline-depth`), library implementations
(`set-library-implementation`), per-kernel floating-point flags (`set-fp-mode`), and structured moves on the kernel
body. Measure with `get_performance`, then call `advance_phase` to enter `kernels` for direct HIP/C++ kernel editing
and toolchain tuning (or `undo_phase` to revise `scopes`).
