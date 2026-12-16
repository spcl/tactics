<!-- Copyright 2021-2026 ETH Zurich and the Tactics authors. -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->

# Designs

[Overview](../../README.md) · [Code map](../README.md) · [Contributor guidelines](../../AGENTS.md)

Design specifications for features that are partially implemented or awaiting upstream support. Once a feature is
complete, its documentation moves into `docs/` and leaves this folder.

| Page | Feature | Current state |
|---|---|---|
| [comm-nodes.md](comm-nodes.md) | MPI communication nodes and compute/communication overlap | Core IR, invariants, motion rules, subset checks, `split-blocking`, `split-doall`, and `profile` rank support built; distributed finalize/session timing await bench B1/B4 |
| [bench-requests.md](bench-requests.md) | Upstream requests to HPCAgent-Bench (B1–B16) | B2 and B3 landed; remaining items open |
| [transformation-requests.md](transformation-requests.md) | `request_transformation`, clustering, and authored-move gating | Tool, clustering, catalogue loading, and gating built; automated move authoring open |
| [mlir-llvm-agent.md](mlir-llvm-agent.md) | Step-by-step MLIR/LLVM pass-move baseline (`tactics-passes`) | CPU path built (`tactics/build/pass_moves.py`); GPU lowering awaits bench B16 |

## Conventions

- Keep design docs concise and focused on architecture, invariants, and open decisions.
- Track upstream HPCAgent-Bench needs in [bench-requests.md](bench-requests.md) rather than patching around them locally.
