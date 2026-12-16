<!-- Copyright 2021-2026 ETH Zurich and the Tactics authors. -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# The seven stages

[Overview](../README.md). One section per stage: what it decides, its default, the agent's call. Every stage has a
default, so a run needs no agent.

## Stage 1: Canonicalize

DaCe canonicalization rewrites the program into the canonical parallel form (CPF): parallel loops become maps,
reductions and scans are lifted, statements are distributed. It stops before DaCe's `fuse` stage, so every fusion
decision belongs to stage 2. Wavefronts are left to the `skew-wavefront` move. Each library call gets the
implementation finalization would pick for this host.

Default `Session.canonicalize()`, no agent call. Code: `tactics/stages/canonicalize.py`.

## Stage 2: Moves

The agent reads the structure tree ([ir.md](ir.md)), lists legal moves and applies them. It never edits the graph.
Every move is an existing DaCe transformation, checked for legality before it applies. After each move the program
is cleaned up into canonical form again. A move retires the labels of the rows it rewrote. The move kinds are in
[moves.md](moves.md), generated from the registry.

Default `default_moves()`: wavefront skew, then DaCe's `fuse` stage and the stages after it. After hand-picked moves,
`finish_moves()` runs only the stages after `fuse`. Code: `tactics/stages/moves.py`.

## Stage 3: Scopes

A scope is a kernel: it is outlined into its own SDFG and replaced by an `ExternalCall` (`extcall_<row>`) that carries
the kernel's Python oracle and boundary. `unset_scope` inlines it back. `rewind` returns to the program before its
first kernel.

The default (`default_units`) makes every top-level parallel map its own kernel, wherever it sits. Conditions and
loops around a map stay in the program, on the host. A loop holding no parallel map is one sequential kernel. A
map with a very large body is split first. `set_scope(labels)` makes one kernel of several adjacent rows, the way to
fuse what no stage 2 move can.

Moves can also run inside one kernel's body (`scope=name`). The schedule moves (`set-schedule-cpu`,
`set-schedule-gpu`) and `persistent-kernel` belong to this phase.

Default `default_scopes()`. Code: `tactics/stages/scopes.py`, `tactics/ir/extract.py`.

## Stage 4: Placement

Each kernel gets a device. Without a GPU every kernel runs on the CPU. With one, parallel kernels go to the GPU and
sequential ones stay on the CPU. A pinned library implementation decides its kernel's device. `place()` assigns
devices, `insert_copies()` moves the GPU kernels' operands to device memory and puts the copies at kernel
boundaries, so a value passed between two GPU kernels stays on the device.

Default `place()`, then `insert_copies()`. The agent uses the `run-on-*` moves, then `finalize_scope`. Code:
`tactics/stages/placement.py`.

## Stage 5: Kernels

Each kernel becomes a static library with one `extern "C"` entry. The default renders it with DaCe's CPF code
generator: C++ with OpenMP on the CPU, CUDA or HIP on the GPU, with no DaCe runtime. The moves are the kernel's only
rewrites.

The agent can read a kernel's source and replace it (`set_kernel_source`). Tactics builds the new source, checks it
against the kernel's [Python oracle](oracle.md) and links it only when it matches.

Default `optimize_kernel(name)`. Code: `tactics/stages/kernel.py`, `tactics/build/`.

## Stage 6: Variants

Each kernel is compiled under several compilers and floating-point modes ([FP modes](fp-and-vectorization.md)),
every variant is checked against the oracle with the bench's grade, and the fastest correct one is kept. A crash or
hang is a recorded result. Deterministic, no agent call.

Default `sweep(name)`. Code: `tactics/stages/variants.py`, `tactics/build/`.

## Stage 7: Feedback

`performance()` measures a copy of the program completed with the default scopes and placement and returns:

- the whole program's time and whether it matches the bench's reference, graded as the judge grades it;
- each kernel's device and the transfers between memories;
- each kernel's correctness, time and share, with a few ranked hints (failures first, then the biggest kernels,
  then compiler remarks mapped to moves).

`get_performance` measures at the check sizes (`correctness`), half sizes (`half`) or full sizes (`full`), and keeps
the fastest version it has seen.

Code: `tactics/stages/feedback.py`, `tactics/stages/performance.py`.

## Pass moves (baseline)

The `tactics-passes` packet offers MLIR and LLVM compiler passes as moves instead of Tactics moves, on CPU kernels
only. See [design/mlir-llvm-agent.md](design/mlir-llvm-agent.md). Code: `tactics/build/pass_moves.py`.
