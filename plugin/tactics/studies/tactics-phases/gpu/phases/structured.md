## Phase: structured (GPU track)
You drive three phases in order on this GPU (HIP) track: `structured`, `scopes`, and `scoped`; Tactics builds the
kernels on defaults afterwards, and precision moves are disabled. In `structured`, apply whole-program moves that
expose parallelism and data locality before offloading (`for-fusion`, `doall-fusion`, `interchange-*`, `skew-wavefront`,
`hoist-*`, `drop-implied-guard`, `relayout`). Use `get_performance timing=fast` (or `check`) to verify progress; a
cold GPU `timing=full` builds all kernels and takes longer. Call `advance_phase` when the whole-program structure is
ready for kernel scoping and GPU/CPU placement.
