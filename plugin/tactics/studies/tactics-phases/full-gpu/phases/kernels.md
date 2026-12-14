## Phase: kernels (full GPU track)
Inspect, rewrite, and tune individual kernels. Focus on the largest share in `get_performance timing=fast` first:
`list_kernels` shows each kernel's device, arguments, status and last time; `focus_kernel` selects one and answers its
generated units (`.hip` for GPU kernels, `.cpp` for CPU kernels) and its read-only contract. `write_kernel` replaces
units by file name with the same `extern "C"` entry and links them only when they pass the kernel oracle
(`unchecked` means no per-kernel oracle, so check the whole program with `get_performance`); `time_kernel` times the
kernel as it stands. Run `tune_kernel` last to sweep `hipcc` or CPU compiler flags, then `done_kernel`. When finished, verify at full size with
`get_performance timing=full`, then call `finalize`, `score`, and `submit` (or `return_to_phase` to revisit an earlier
phase).
