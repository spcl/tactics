.. Copyright 2021-2026 ETH Zurich and the Tactics authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

MLIR and LLVM pass-move agent
=============================

Goal
----

Provide a compiler-pass baseline (``tactics-passes``) where an agent optimizes a kernel by applying named MLIR passes
(on affine/SCF loops raised by Polygeist) and then LLVM passes one move at a time, inspecting the loop outline after
each move with rollback and oracle verification.

**Status:** CPU path is implemented (``tactics/build/pass_moves.py``, ``tactics-passes`` packet,
``tests/test_mlir_llvm_moves.py``). GPU lowering awaits ``libmlir_cuda_runtime.so`` in the judge image
(:doc:`B16 <bench-requests>`).

Architecture
------------

- **State**: stored in ``Session.pipeline`` (``Pipeline(PipelineIr.MOVES, PassProgram)``) so existing rollback,
  checkpointing, and ``pipeline_build`` work unchanged (``PIPELINES[PipelineIr.MOVES] = build_pass_moves``).
- **Pipeline**: raises the kernel's CPF C++ unit via ``cgeist``, runs MLIR moves sequentially (appending
  ``canonicalize,cse`` after each move), lowers via ``MLIR_LOWERING`` (``lower-affine``, ``convert-scf-to-openmp``,
  ``convert-polygeist-to-llvm``, ``mlir-translate``), and runs each LLVM move in its own ``opt`` invocation (so per-move
  ``cl::opt`` knobs like vector width or unroll count do not collide) before final backend compilation.
- **Tools** (``tactics/pass_phase.py``):

  - ``view_ir``: prints loop hierarchy (``for``, ``sfor``, ``par`` in MLIR; header blocks and vector width ``vec=W`` in
    LLVM) with optional IR slices.
  - ``list_pass_moves``: lists available moves and arguments for the active phase.
  - ``apply_pass_move``: appends one validated pass move (refusing no-ops and multi-token argument injection) or rolls
    back.
  - ``advance_pass_phase``: transitions from MLIR to LLVM.

Move sets
---------

- **MLIR (``polygeist-opt``)**: ``fuse``, ``tile``, ``unroll``, ``unroll-jam``, ``scalar-replace``, ``hoist-invariant``,
  ``copy-to-buffer``, ``vectorize``, ``coalesce``, ``peel``, ``parallelize``.
- **LLVM (``opt``)**: ``cleanup``, ``hoist-invariant``, ``interchange``, ``fuse``, ``distribute``, ``flatten``,
  ``unroll-jam``, ``vectorize``, ``slp``, ``unroll``, ``version-aliasing``, ``prefetch``, ``polly``.

Planned GPU extension (awaits B16)
----------------------------------

GPU kernels receive device pointers from Tactics placement and start from the same CPF unit, adding MLIR moves
``tile-parallel`` (``scf-parallel-loop-tiling``), ``map-to-gpu`` (``gpu-map-parallel-loops``,
``convert-parallel-loops-to-gpu``, ``gpu-kernel-outlining``), and ``gpu-barriers`` (``gpu-eliminate-barriers``). Fixed
lowering targets NVVM fatbins and links ``libmlir_cuda_runtime.so``; LLVM moves are restricted to host ``cleanup`` and
``inline``.

**Open enhancement:** re-attach ``llvm.noalias`` attributes for ``__restrict__`` parameters lost during ``cgeist``
raising.
