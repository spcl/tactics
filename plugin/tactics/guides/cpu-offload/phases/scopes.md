## Phase: scopes
Choose which loops form each kernel and how it runs on the CPU. `set_scope` groups top-level doalls of one state, or
a straight run of blocks, into one kernel. `unset_scope` inlines a kernel back. `list_scope_moves` and
`apply_scope_move` place kernels (`run-on-cpu`, `run-on-cpu-persistent`) and set a kernel's schedule
(`set-schedule-cpu`). `finalize_scope` places the kernels left. Call `get_performance` only after `finalize_scope`.
This is the last phase of this setup: Tactics builds the kernels on its defaults. Check at this run's sizes with
`get_performance measure=full`, then `finalize`, `score` and `submit`. `undo_phase` returns to `structured`.
