.. Copyright 2021-2026 ETH Zurich and the Tactics authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

The seven stages
================

Each stage makes one class of optimization decision and provides a deterministic default.

Stage 1: Canonicalize
---------------------

DaCe canonicalization rewrites the input program into the **canonical parallel form (CPF)**: parallel loops become maps,
reductions and scans are lifted, statements are distributed, and maximal fusion joins what it may. Every agent starts
from this program: no stage after ``fuse`` has run, so nothing is finalized or specialized for the target. It then runs
``structural_cleanup`` (fusing states, dropping dead states/symbols,
wrapping innermost map bodies into nested SDFGs, and hoisting write-conflict reductions). Wavefront skewing is left off
by default (``canonicalize(wavefront=False)``) so Stage 2 (``skew-wavefront`` or ``default_moves``) controls it.

After canonicalization (and after moves that create new calls), ``set_default_implementations`` assigns each automatic
library node the fastest implementation available on the host/target, never picking ``pure`` while a vendor backend
exists.

- **Default**: ``Session.canonicalize()`` · **Agent**: none · **Code**: ``tactics/stages/canonicalize.py``

Stage 2: Moves
--------------

Stage 2 reshapes loop nests and dataflow through legal DaCe transformations. Agents inspect the structure tree
(:doc:`ir`) and invoke moves by row label; every move is checked before committing and followed by
``structural_cleanup``. A move retires the labels of consumed rows and assigns fresh labels to newly created rows.

- **Discovery**: ``list_move_kinds()`` lists every move kind, its row signature, arguments, family, legality
  (``checked`` or ``assumed``), and inverse; see the auto-generated reference in :doc:`moves`.
  ``list_moves()`` lists legal candidates for the current program (filtering map-fusion pairs to data-linked and
  adjacent pairs to avoid quadratic blowup; ``apply_move`` still accepts any valid pair).

- **Legality**: ``checked`` moves pass DaCe's ``can_be_applied``, dependence analysis, or Tactics refusal rules;
  ``assumed`` moves (``specialize-symbol``, ``compress-indices-assumed``, ``set-fp-mode``, ``change-precision``, manual
  sync moves) require a ``because`` rationale from the agent and are validated numerically at runtime.

- **Move families**: moves are grouped into families (``fusion``, ``fission``, ``interchange``, ``shape``, ``tiling``,
  ``hoisting``, ``specialize``, ``library``, ``layout``, ``precision``, ``vectorize``, ``schedule``, ``wavefront``,
  ``authored``) that can be disabled per run (:doc:`move-families`).

- **Default**: ``default_moves()`` (skews wavefronts, fuses again what that opened, then runs canonicalization's
  post-fusion stages, skipping any disabled family). After agent moves, ``finish_moves()`` runs only the post-fusion stages.

- **Agent**: ``apply_move``, ``apply_moves``, ``tune_move``, ``list_moves``, ``list_move_kinds``

- **Code**: ``tactics/stages/moves.py`` and move helpers in ``tactics/stages/``

Stage 3: Scopes
---------------

A **scope** is the atomic unit outlined into a standalone SDFG and replaced by an ``ExternalCall`` node carrying its
Python oracle, ABI boundary, and ``parallel`` flag. Later stages place, compile, and sweep each scope independently.

Default scoping (``default_units``) descends control flow so top-level parallel maps and library calls become individual
kernels, while enclosing loops and conditionals stay on the host:

.. list-table::
   :header-rows: 1

   * - Block
     - Default scope
   * - State
     - Each parallel map and library call; sequential work stays on host
   * - Loop without parallel maps
     - Whole loop as one sequential kernel
   * - Loop with only parallel maps / nested loops
     - Descends into body; takes loop whole if it cannot open
   * - Loop mixing parallel and other work
     - Whole loop
   * - Conditional
     - Descends into branches; takes conditional whole if a branch cannot open

Oversized parallel maps (exceeding ``Targets.max_statements``) are split via ``subgraph-fission`` along minimum-cut
state boundaries before outlining.

- **Manual scoping**: ``set_scope(labels)`` groups sibling doalls or a contiguous control-flow run into one kernel (to
  enable manual fusion in Stage 5); ``unset_scope(name)`` inlines a kernel back.

- **Scoped moves & schedules**: ``list_moves(..., scope=name)`` and ``apply_move(..., scope=name)`` transform inside a
  kernel body (re-placing after edits on placed kernels; GPU shared-memory staging and TMA/pipelining run on the lowered
  GPU body). ``apply_scope_move`` configures CPU OpenMP schedules (``set-schedule-cpu``), GPU block/threadblock
  schedules (``set-schedule-gpu``), and persistent kernels (``persistent-kernel``).

- **Persistent temporaries**: ``persist_temporaries(min_bytes)`` allocates large statically-sized heap temporaries once
  at program init and skip the per-call allocation.

- **ABI conventions**: scalar inputs pass by value; arrays (including length-1 arrays) pass by pointer; loop iterators
  captured by an inner scope are promoted to kernel arguments.

- **Default**: ``default_scopes()`` · **Agent**: ``set_scope``, ``unset_scope``, ``apply_scope_move``

- **Code**: ``tactics/stages/scopes.py``, ``tactics/ir/extract.py``, ``tactics/ir/loops.py``

Stage 4: Placement
------------------

Stage 4 assigns each kernel to CPU or GPU. Without a GPU target, all kernels stay on CPU. With a GPU target, parallel
kernels (including library calls) default to GPU and sequential kernels stay on CPU; kernels containing pinned library
implementations follow their backend (e.g., OpenBLAS/FFTW3 on CPU, cuBLAS/hipBLAS on GPU).

Placement runs in two steps starting from the pre-placement program:

1. ``place(devices)`` lowers each GPU kernel body via DaCe's ``OffloadToAccelerator`` and reports implied cross-device
   transfers from the :doc:`kernel DAG <depends>`.
2. ``insert_copies()`` lifts host/device memory management into the host program so data passed between GPU kernels
   stays resident on the device.

- **Default**: ``place()``, then ``insert_copies()``
- **Agent**: ``run-on-cpu``, ``run-on-gpu``, ``run-on-cpu-persistent``, ``run-on-gpu-persistent`` via
  ``apply_scope_move``, then ``finalize_scope``
- **Code**: ``tactics/stages/placement.py``

Stage 5: Kernels
----------------

Each kernel compiles into a static library ``lib<kernel>.a`` with one ``extern "C"`` entry point linked into the host
program.

- **Default rendering**: DaCe's CPF code generator renders standalone C++ (OpenMP) for CPU or CUDA/HIP (host launcher +
  device unit) for GPU, finalized without target-specific specialization (``specialize=False``) so Tactics moves remain
  the only structural rewrites.

- **ABI order**: ``ExternalCall.abi_order`` is fixed by the kernel's boundary, never by a manifest dict or connector
  insertion order: input data first (in-place data included), then output-only data, then symbols, each sorted and
  spelled as a bare data or symbol name (no ``_in_``/``_out_`` prefix). The oracle, the emitted entry and the C call
  use this one order. A kernel nested into another keeps it: stage 3 restores the order after DaCe's ``reference_sdfg``
  renames the copied nest's boundary data to connectors.

- **Agent editing**: agents inspect units with ``focus_kernel`` and replace them via ``write_kernel``
  (``set_kernel_source``). Tactics compiles the replacement, checks it against the kernel's :doc:`Python
  oracle <oracle>`, and links it only if it matches (``ok``, ``refused``, ``build-failed``, or ``wrong``).
  Kernels without a runnable oracle link as ``unchecked`` and are verified at whole-program level.

- **Default**: ``optimize_kernel(name)`` · **Agent**: ``focus_kernel``, ``write_kernel``, ``time_kernel``,
  ``done_kernel``

- **Code**: ``tactics/stages/kernel.py``, ``tactics/build/``

Stage 6: Variants
-----------------

Stage 6 is a deterministic sweep over compiler toolchains, floating-point modes, and vectorizer cost models
(:doc:`fp-and-vectorization`), keeping the fastest variant that passes the kernel oracle:

- **CPU**: compilers on ``PATH`` (GNU, LLVM, oneAPI) x FP mode (``strict-ieee``, ``contract-fma``, ``fast-math``) x
  vectorizer cost model.
- **GPU**: ``nvcc`` / ``hipcc`` on ``PATH`` x FP mode (``strict-ieee``, ``contract-fma``).

Each variant runs in an isolated child process (forked for CPU, spawned for GPU) so crashes and timeouts become recorded
outcomes. Grading uses HPCAgent-Bench's precision tolerances with the SDFG-derived accumulation floor.

- **Default**: ``sweep(name)`` · **Code**: ``tactics/stages/variants.py``, ``tactics/build/arena.py``,
  ``tactics/build/flags.py``

Stage 7: Feedback
-----------------

``feedback()`` converts timing, oracle verdicts, and compiler optimization remarks (vectorization misses, register
spills) into a short, priority-ranked list of actionable hints (failures first, then largest runtime shares):

.. list-table::
   :header-rows: 1

   * - Evidence
     - Hint
   * - Build or run failure
     - Fix the failing kernel
   * - Wrong result
     - Check bounds, races, or reduction order
   * - Dominant kernel share
     - Prioritize that hot kernel and list offered moves on its tree row
   * - Register spills
     - Loop body is too large; consider fission
   * - Missed vectorization
     - Compiler reason mapped to a suggested move

``performance()`` evaluates the program on a copy completed with default scopes/placement and returns whole-program
timing and grading (``structured``), device assignments and transfers (``offloading``), and per-kernel timings and hints
(``kernels``). Served sessions use a single baseline configuration (``codegen="first"``) so measurements compare
cleanly; ``finalize`` runs the full variant sweep.

``get_performance`` supports three measurement modes:

- ``correctness``: builds and checks against the reference at small check sizes (no timings/hints).
- ``half``: times at scaled-down sizes (``numerical_oracle.scaled_sizes``, preserving manifest trip counts); refused
  when the kernel is not scalable.
- ``full``: times at the session's full problem sizes.

Results are cached until the program or a kernel library changes. Both ``half`` and ``full`` maintain a regression guard
that rolls back the program if a change slows it down past the guard threshold.

- **Default**: ``feedback()``, ``performance()``, ``correctness()`` · **Code**: ``tactics/stages/feedback.py``,
  ``tactics/stages/performance.py``

Pass-move baseline
------------------

The ``tactics-passes`` packet replaces Tactics moves with step-by-step MLIR and LLVM compiler passes on CPU kernels
(``view_ir``, ``list_pass_moves``, ``apply_pass_move``, ``advance_pass_phase``); see
:doc:`/design/mlir-llvm-agent`.
