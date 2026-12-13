## Phase: scopes (full GPU track)
Group loops into kernels and place them on GPU (HIP) or CPU. Use `set_scope` / `unset_scope` to shape kernel
boundaries, `list_scope_moves` and `apply_scope_move` to place kernels (`run-on-gpu`, `run-on-cpu`,
`run-on-gpu-persistent`, `run-on-cpu-persistent`) and tune block geometry (`set-schedule-gpu` / `set-schedule-cpu`),
then call `finalize_scope` so host/device transfers are lifted out of loops before calling `get_performance`. Call
`advance_phase` to move into `scoped` (or `undo_phase` to return to `structured`).
