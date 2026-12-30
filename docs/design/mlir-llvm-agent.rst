.. Copyright 2021-2026 ETH Zurich and the Tactics authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

MLIR and LLVM pass-move agent
=============================

Goal
----

``tactics-passes`` is a compiler-pass baseline. An agent applies named MLIR passes, then LLVM passes, one move at a
time. It sees the loop outline after each move. It can roll back, and an oracle checks the result.

**Status:** The CPU path exists (``tactics/build/pass_moves.py``, the ``tactics-passes`` packet,
``tests/test_mlir_llvm_moves.py``). GPU lowering waits for ``libmlir_cuda_runtime.so`` in the judge image
(:doc:`B16 <bench-requests>`).

Architecture
------------

- **State**: ``Session.pipeline`` holds ``Pipeline(PipelineIr.MOVES, PassProgram)``. Rollback, checkpoints and
  ``pipeline_build`` then work unchanged.
- **Pipeline**: ``cgeist`` raises the CPF C++ unit of the kernel. Each MLIR move runs with ``canonicalize,cse``.
  ``MLIR_LOWERING`` and ``mlir-translate`` lower to LLVM IR. Each LLVM move runs its own ``opt``, so its ``cl::opt``
  knobs cannot clash. Then the back end compiles.
- **Tools** (``tactics/pass_phase.py``):

  - ``view_ir`` prints the loops (``for``, ``sfor``, ``par`` in MLIR, header blocks and ``vec=W`` in LLVM) and IR
    slices.
  - ``list_pass_moves`` lists the moves of the current phase and their arguments.
  - ``apply_pass_move`` adds one checked move. It refuses moves that change nothing and arguments of several words.
  - ``advance_pass_phase`` goes from MLIR to LLVM.

Move sets
---------

- **MLIR (``polygeist-opt``)**: ``fuse``, ``tile``, ``unroll``, ``unroll-jam``, ``scalar-replace``, ``hoist-invariant``,
  ``copy-to-buffer``, ``vectorize``, ``coalesce``, ``peel``, ``parallelize``.
- **LLVM (``opt``)**: ``cleanup``, ``hoist-invariant``, ``interchange``, ``fuse``, ``distribute``, ``flatten``,
  ``unroll-jam``, ``vectorize``, ``slp``, ``unroll``, ``version-aliasing``, ``prefetch``, ``polly``.

Planned GPU extension (waits for B16)
-------------------------------------

GPU kernels start from the same CPF unit with device pointers. New MLIR moves: ``tile-parallel``
(``scf-parallel-loop-tiling``), ``map-to-gpu`` (``gpu-map-parallel-loops``, ``convert-parallel-loops-to-gpu``,
``gpu-kernel-outlining``) and ``gpu-barriers`` (``gpu-eliminate-barriers``). A fixed lowering builds NVVM fatbins and
links ``libmlir_cuda_runtime.so``. The LLVM phase then offers only host ``cleanup`` and ``inline``.

**Open:** ``cgeist`` drops ``llvm.noalias`` for ``__restrict__`` parameters. Attach it again.
