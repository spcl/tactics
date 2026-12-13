## Phase: scopes (GPU track)
Choose which loops form each kernel and where they run (GPU HIP vs CPU). `set_scope` groups doalls or a straight run
of blocks into one kernel; `unset_scope` inlines a kernel back. Use `list_scope_moves` and `apply_scope_move` to place
kernels (`run-on-gpu`, `run-on-cpu`, `run-on-gpu-persistent`, `run-on-cpu-persistent`) and tune block geometry
(`set-schedule-gpu` / `set-schedule-cpu`). Call `finalize_scope` to place any remaining kernels and lift host/device
transfers out of loops so adjacent GPU kernels share device buffers; call `get_performance` only after
`finalize_scope`. When placement and transfer overhead look good, call `advance_phase` to enter `scoped` (or
`undo_phase` to return to `structured`).
