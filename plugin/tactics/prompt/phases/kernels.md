## Phase: kernels
Each kernel's code and build. Work one kernel at a time, largest share in `get_performance timing=fast` first.
Hand-edit a kernel only after `list_moves` on its rows offered nothing fitting.
`focus_kernel` on it answers its files (one per translation unit) and its read-only contract. `write_kernel` with the
units you change: they are linked only when they match the kernel's oracle, and the answer gives the time before and
after and the kernels left. `unchecked` means it has no oracle, so only the whole program's check tells. `time_kernel`
times the kernel in focus as it stands. `tune_kernel` sweeps compilers and flags for the kernel in focus and links the
fastest correct build. `done_kernel` closes the kernel and names the next one. `list_kernels` names each kernel's
arguments, status and last time. When done, `finalize` and `score`. `return_to_phase` returns to an earlier phase.
