## Phase: scopes
Choose which loops form each kernel and where it runs, on the GPU (CUDA or HIP) or the CPU. `set_scope` groups top-level
doalls of one state, or a straight run of blocks, into one kernel. `unset_scope` inlines a kernel back.
`list_scope_moves` and `apply_scope_move` place kernels (`run-on-gpu`, `run-on-cpu`, `run-on-gpu-persistent`,
`run-on-cpu-persistent`) and set a kernel's schedule (`set-schedule-gpu`, `set-schedule-cpu`). `finalize_scope`
places the kernels left and moves the host/device copies out of loops, so adjacent GPU kernels share device buffers.
Call `get_performance` only after `finalize_scope`. `advance_phase` goes on to `scoped`. `undo_phase` returns to
`structured`.
