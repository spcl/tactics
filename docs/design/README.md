<!-- Copyright 2021-2026 ETH Zurich and the Tactics authors. -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->

# Designs

[Overview](../../README.md) · [Code map](../README.md) · [Rules for changing Tactics](../../AGENTS.md)

One page per feature that is designed and not fully built. A page states the goal, the design, its tests and what
"done" means. When the feature is built, its page moves into the stage documentation.

| Page | Feature | State |
|---|---|---|
| [comm-nodes.md](comm-nodes.md) | programs that communicate between MPI ranks, and overlapping communication with compute | partly built, the rest waits for the bench |
| [bench-requests.md](bench-requests.md) | what Tactics needs from HPCAgent-Bench | open requests |
| [transformation-requests.md](transformation-requests.md) | the agent asks for a move no family offers | built, except the authoring agent |
| [mlir-llvm-agent.md](mlir-llvm-agent.md) | an agent that applies MLIR then LLVM passes one move at a time | CPU part built, GPU part waits for the bench |

## Owner decisions

- No move rewrites a communication operation, and communication starts keep their order.
- Overlap is done by moving rows and statements, never by the default pipeline.
- The application targets are the ICON dynamical core and OMEN.
- The study runs the all-or-none move ablation. Both the Tactics agent and the LLVM-pass agent start from the
  canonical form without wavefronts.

Open questions are listed at the end of each page.

## Rules for a design page

- A claim about today's code names the file and the function.
- A decision that belongs to the owner is listed at the end with a recommendation, never taken in the text.
- A need from another project is a request in `bench-requests.md`, never a patch on this side.
