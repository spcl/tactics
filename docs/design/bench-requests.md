<!-- Copyright 2021-2026 ETH Zurich and the Tactics authors. -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->

# What Tactics needs from HPCAgent-Bench

[Designs](README.md)

Requests to the bench maintainers. Tactics patches none of them on its side.

## Open

| # | Request | Why Tactics needs it |
|---|---|---|
| B1 | The canonical form renders the distributed entry (`<base>_mpi`) | finalize a communicating program ([comm-nodes.md](comm-nodes.md)) |
| B4 | Tuner episodes receive the distributed residency | every distributed column |
| B5 | State whether `distribute.dim` names dimensions before or after a `permute` | `relayout` on distributed arguments |
| B6 | The entry declares each cast argument at its requested type | `relayout` casts |
| B8 | A tuner can decline a kernel as unsupported instead of crashing | flavors that cannot take a kernel |
| B11 | The judge refuses a Tactics submission that adds communication | the claim that the agent never writes MPI |
| B12 | The ICON dynamical core and OMEN as bench tasks | the application experiment |
| B14 | A GEAK harness plugin | a GPU baseline from the literature (decide first) |
| B15 | Code agents name their build or get the same compiler sweep | equal builds between agents that write code and agents that choose moves |
| B16 | The NVIDIA image's MLIR built with its CUDA runtime | GPU kernels of the MLIR and LLVM agent ([mlir-llvm-agent.md](mlir-llvm-agent.md)) |

## Done or not needed

B2 (`/profile` at rank counts) and B3 (DaCe forms of the distributed references) are done. B7 and B9 are not needed:
the bench already sends tokens and packet settings with each call. B10 is a bench PR. B13 (the LLVM-pass packet) is
served by Tactics' `tactics-llvm`, `tactics-mlir` and `tactics-passes` packets.
