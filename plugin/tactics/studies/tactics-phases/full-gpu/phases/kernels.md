## Phase: kernels (full GPU track)
Inspect, rewrite, and tune individual kernels. Focus on the largest share in `get_performance timing=fast` first:
`list_kernels` shows each kernel's device and arguments; `focus_kernel` selects one; `read_kernel` prints its
generated unit (`hip` for GPU kernels, `cpp` for CPU kernels). `write_kernel` replaces the whole unit with the same
`extern "C"` entry (pass `language="hip"` for GPU kernels, `"cpp"` for CPU kernels) and links it only when it passes
the kernel oracle (`unchecked` means no per-kernel oracle, so check the whole program with `get_performance`). Run
`tune_kernel` last to sweep `hipcc` or CPU compiler flags. When finished, verify at full size with
`get_performance timing=full`, then call `finalize`, `score`, and `submit` (or `return_to_phase` to revisit an earlier
phase).
