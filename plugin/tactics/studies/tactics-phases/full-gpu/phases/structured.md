## Phase: structured (full GPU track)
You drive all four phases on this GPU (HIP) track: `structured`, `scopes`, `scoped`, and `kernels` (precision moves are
disabled). Start in `structured` with whole-program moves that expose GPU parallelism and locality (`for-fusion`,
`doall-fusion`, `interchange-*`, `skew-wavefront`, `hoist-*`, `drop-implied-guard`, `relayout`). Use
`get_performance timing=fast` to measure hot kernels without waiting on a full build; call `advance_phase` when ready
to group and place kernels in `scopes`.
