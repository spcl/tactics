<!--
Copyright 2026 ETH Zurich and the Tactics authors.
SPDX-License-Identifier: GPL-3.0-or-later
-->

# Packages

[Overview](../README.md)

Tactics sits on top of five packages from the same group. Each one has one job and imports only the packages above
it in this tree.

```text
dace-extended            DaCe's extensions branch, released on PyPI
 ├── dace-fortran        (2.x)
 └── dace-relayout
      ├── fp-arena       (a precision format that needs a layout: blocked FP)
      ├── hpcagent-bench
      └── dace-tactics   also imports fp-arena and hpcagent-bench
```

| Package (import name) | Job | Imports |
| --- | --- | --- |
| `dace-extended` (`dace`) | DaCe with the extensions this group builds on, released from the extensions branch. | nothing of ours |
| `dace-fortran` (`dace_fortran`) | The Fortran frontend. 2.x builds for `dace-extended`, 1.x stays on upstream DaCe. | `dace-extended` (2.x, extra `extended`) |
| `dace-relayout` (`relayout`) | Layout transformations for DaCe and NumPy: zip and unzip, blocking, MPI layouts. | `dace-extended` |
| `fp-arena` (`fp_arena`) | Precision transformations for DaCe: casts such as fp64 to fp16, sensitivity analysis, and the precision formats that need a layout change (blocked FP). | `dace-extended`, `dace-relayout` |
| `hpcagent-bench` (`hpcagent_bench`) | The kernel corpus and the experiment infrastructure: data, references, scoring, timing. | `dace-extended`, `dace-relayout` |
| `dace-tactics` (`tactics`) | DaCe transformations as moves an agent applies, instead of editing code. An HPCAgent-Bench plugin. | all of the above but `dace-fortran` |

## Rules

- **Imports go up the tree only.** A package may require any package above it, never one below it or beside it.
  `hpcagent-bench` never imports Tactics: the bench loads Tactics as a user plugin (`HPCAGENT_BENCH_USER_PLUGIN_DIRS`),
  so it needs no dependency on it.
- **Layout below precision.** A precision transformation that needs a layout change (blocked FP storage) lives in
  `fp-arena`, which imports `dace-relayout`. A caller imports `fp_arena` alone. `dace-relayout` knows nothing of
  precision and never imports `fp-arena`.
- **Pins.** Each package pins the others it imports with a `>=` floor on their newest release.
  `helpers/release_patch.sh` raises the floors in the release commit. Release order, dependencies first:
  `dace-extended`, `dace-fortran`, `dace-relayout`, `fp-arena`, `hpcagent-bench`, `dace-tactics`.
