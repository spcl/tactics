## Phase: kernels
Each kernel's code and build, one kernel at a time. `list_kernels` shows each kernel's device, arguments, status and
last time. `focus_kernel` makes one kernel the one you work on and answers its units (`.cu` or `.hip` for a GPU
kernel, `.cpp` for a CPU kernel) and its read-only contract. `write_kernel` replaces units by file name with the same
`extern "C"` entry and links them only when they match the kernel's oracle (`unchecked` means it has no oracle, so
check the whole program with `get_performance`). `time_kernel` times the kernel in focus as it stands, and
`done_kernel` closes it.
When done, check at this run's sizes with `get_performance measure=full`, then `finalize`, `score` and `submit`.
`return_to_phase` revises an earlier phase.
