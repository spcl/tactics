## Kernel subagents
In the kernels phase, hand each kernel to a `kernel-optimizer` subagent, one at a time, largest share in
`get_performance timing=fast` first: `focus_kernel` on it, then start the subagent. Only the kernel in focus takes changes. Its prompt starts empty, so give it the kernel's name, its share, the files `focus_kernel` answered and what you know of the
kernel; `done_kernel` after it returns. Compare `get_performance timing=fast` after each one, and call `advance_phase` yourself: a subagent stays in its phase.
