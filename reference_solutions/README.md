<!-- Copyright 2021-2026 ETH Zurich and the Tactics authors. -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->

# Reference solutions

One script per benchmark (`<kernel>.py`). Each defines `KERNEL`, `CONFIGS`, and `solve(s, ctx)`, which applies a
reference sequence of moves; `tactics.replay` times it against `default_moves()` and checks it against the benchmark
oracle:

```bash
python -m tactics.replay reference_solutions/<kernel>.py
```

## Conventions

- Keep scripts concise: select moves by kind and read/write containers rather than fragile labels.
- Add a solution only when its moves beat the default beyond measurement noise.
- CI replays every script at preset `S` on one CPU thread (`tests/test_replay.py`). Scripts that are full applications
  or cannot run on the CI runner set `CI_SKIP` with the reason.
- Negative-control ("decoy") schedules live on the `decoys` branch, not on `main`.
- `qe_vexx_k` keeps a defaults-only script to exercise its end-to-end pipeline.

## CPU benchmarks

| Kernel | Strategy | CI |
|---|---|---|
| `hmm_forward` | `inline-library` on the matrix-vector product and sum inside the time loop, then defaults | replayed |
| `pagerank` | `inline-library` on `trans @ rank` and `sum(rank)` inside the iteration loop, then defaults | replayed |
| `tsvc_2_s231` | `interchange-for-doall` to push the sequential loop inside the parallel map | replayed |
| `tsvc_2_s233` | `doall-fission`, `for-fission` into independent halves, then `interchange-for-doall` on each | replayed |
| `permute_3d` | `inline-library` on the transpose, then 3D `tile-doall` for cache locality | replayed |
| `fuse_stencil_through_transient` | defaults, then `doall-fusion` of the stencil into the transient producer | replayed |
| `floyd_warshall` | `snapshot-reads` on row/column `k` slices so default `doall-fusion` eliminates the 2D temporary | replayed |
| `conv2d_gn_scale_maxpool_clamp` | defaults, then `inline-library` on per-tap `TensorDot` nodes to avoid TTGT transposes | replayed (needs HPTT) |
| `conv3d_gn_mean` | defaults, then `interchange-doall-for` to move the kernel-position loop outside output maps | skipped (`CI_SKIP`) |
| `cloudsc_nproma` | `doall-fission` of the column map, then `interchange-doall-for` to make each level contiguous | skipped (`CI_SKIP`) |
| `icon_aes_graupel` | defaults (canonicalization unrolls the species loop into per-species column maps) | skipped (`CI_SKIP`) |
| `warpx_boris_push` | `doall-fusion` within the step loop, then `interchange-for-doall` to stream particle arrays once | skipped (`CI_SKIP`) |
| `icon_velocity_tendencies` | defaults, then edge-phase kernel rewritten into a single tiled OpenMP loop over columns | skipped (`CI_SKIP`) |

## GPU benchmarks

| Kernel | Strategy | CI |
|---|---|---|
| `bfs` | defaults, then `interchange-doall-for` on `reach` to move the source-vertex loop back outside | replayed |
| `bellman_ford` | defaults, then `doall-fission` on the remaining fused map | replayed |
| `fuse_physics_into_scan` | defaults, then `doall-fission` to separate the physics pass from the level scan | replayed |
| `icon_velocity_tendencies` | the ICON VT recipe (`tactics/recipes/icon_vt.py`): one configuration fixed, defaults, perfect nests over all points, temporaries kept across calls | skipped (`CI_SKIP`) |
| `harris_corner` | `doall-fusion` of gradient/product producers into the box-sum map (recomputing per tap), then defaults | replayed |

Notes:
- `bfs` and `harris_corner` are device-specific: their reference routes target the GPU, while the default remains the
  CPU reference.
- `harris_corner`'s fused Python oracle is slow at large presets; full-size timing skips the per-kernel Python oracle
  and verifies the whole program against the benchmark reference.
