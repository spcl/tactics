<!-- Copyright 2026 ETH Zurich and the Tactics authors. -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# MLIR and LLVM agent

[Designs](README.md) · [Stages](../stages.md) · [Bench requests](bench-requests.md)

Status: CPU part built (`tactics/build/pass_moves.py`, packet `tactics-passes`). The GPU part waits for bench request
B16.

## Goal

A baseline for the study: what an agent reaches with a compiler's own passes instead of Tactics' moves. The agent
applies compiler passes one at a time as named moves, sees the loops after each, can roll back, and the reference
checks the result. It works in two phases on each kernel: MLIR passes on affine and scf loops, then LLVM passes on
the lowered IR.

## Design

The agent's program is the kernel's CPF C++ unit plus a list of MLIR moves and a list of LLVM moves. The build runs
`cgeist`, the MLIR moves (each followed by `canonicalize,cse`), a fixed lowering, then `opt` once per LLVM move, then
the back end.

Tools: `view_ir` prints one row per loop, `list_pass_moves` lists the current phase's moves, `apply_pass_move`
appends one (`applied`, `no change` or `failed`), `rollback` takes the last back, `advance_pass_phase` goes from
MLIR to LLVM.

Moves:

- MLIR: fuse, tile, unroll, unroll-jam, scalar replacement, hoisting, copy to buffer, vectorize, coalesce, peel,
  parallelize.
- LLVM: cleanup, licm, interchange, fuse, distribute, flatten, unroll-jam, vectorize, slp, unroll, alias versioning,
  prefetch, Polly.
- GPU (planned): `tile-parallel`, `map-to-gpu` and `gpu-barriers` in the MLIR phase. The device code is compiled in
  the fixed lowering, so LLVM moves see host code only. Needs MLIR's CUDA runtime in the image (B16).

Passes act on the whole kernel function: one CPF unit holds one scope's nest. Raw pipeline strings stay with the two
older baselines (`tactics-llvm`, `tactics-mlir`), so this column measures the named-move interface.

## Tests

`tests/test_mlir_llvm_moves.py`: the outline lists loops, a tile keeps the oracle, a no-op records nothing, rollback
restores, a failing pass changes nothing, LLVM knobs stay per move, and on a GPU the mapped kernels launch and match.
The tests skip where the machine lacks the MLIR tools.

## Done

The packet runs beside the two baselines with its tests green, and one episode on `jacobi_2d` reaches `submit` on the
CPU and on an NVIDIA GPU.

## Decisions

Owner: the first version covers CPU and GPU kernels. The agent is a study column on `scicomp40` only.
