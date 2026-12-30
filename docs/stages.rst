.. Copyright 2021-2026 ETH Zurich and the Tactics authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

The seven stages
================

Each stage makes one kind of decision and has a deterministic default.

Stage 1: Canonicalize
---------------------

DaCe rewrites the input into the **canonical parallel form (CPF)**. Parallel loops become maps. Reductions and scans
become library nodes. Statements split, then fuse as far as possible. No stage after ``fuse`` runs, so nothing is
specialized for the target. A cleanup then merges states, drops dead ones and nests map bodies. Wavefront skewing is
off here (``Targets(wavefront=False)``). Stage 2 decides it.

Tactics then picks the fastest available implementation of every automatic library node. It never picks ``pure`` when
a vendor library exists. It does the same after moves that create library calls.

- **Default**: ``Session.canonicalize()`` · **Agent**: none · **Code**: ``tactics/stages/canonicalize.py``

Stage 2: Moves
--------------

Moves reshape loop nests and dataflow with DaCe transformations. The agent reads the structure tree (:doc:`ir`) and
names rows by label. Tactics checks every move before it changes the program. A move retires the labels of consumed
rows and labels new rows.

- **Discovery.** ``list_move_kinds()`` lists every kind with its rows, arguments, category, device, reach, legality
  and inverse (:doc:`moves`). ``list_moves()`` lists the legal moves of the current program. It offers only
  data-linked, adjacent pairs for map fusion. ``apply_move`` accepts any valid pair.
- **Legality.** A ``checked`` move passes DaCe's checks and the refusal rules of Tactics. An ``assumed`` move needs a
  ``because`` from the agent, and only runs check it. A ``checked|assumed`` move is checked where Tactics can prove it.
- **Categories.** Every move has a category. A run can switch off categories or single kinds
  (:doc:`move-categories`).
- **Default**: ``default_moves()`` skews wavefronts, fuses again and runs the later canonicalization stages. After
  agent moves, ``finish_moves()`` runs only the later stages.
- **Agent**: ``apply_move``, ``apply_moves``, ``tune_move``, ``list_moves``, ``list_move_kinds``
- **Code**: ``tactics/stages/moves.py`` and the other modules of ``tactics/stages/``

Stage 3: Scopes
---------------

A **scope** becomes one kernel. Tactics outlines it into its own SDFG and replaces it with an ``ExternalCall`` node.
The node carries a Python oracle, the argument boundary and a ``parallel`` flag. Later stages treat each scope alone.

The default scopes follow the control flow. Parallel maps and library calls become kernels. Loops and branches around
them stay on the host.

.. list-table::
   :header-rows: 1

   * - Block
     - Default scope
   * - State
     - Each parallel map and library call, sequential work stays on the host
   * - Loop without parallel maps
     - One sequential kernel
   * - Loop with only parallel maps and nested loops
     - Its body, or the whole loop if the body cannot open
   * - Loop with parallel and other work
     - The whole loop
   * - Conditional
     - Its branches, or the whole conditional if a branch cannot open

A parallel map with more than ``Targets.max_statements`` statements splits first (``subgraph-fission``).

- **Manual scopes.** ``set_scope(labels)`` puts sibling doalls or adjacent blocks into one kernel. ``unset_scope(name)``
  inlines a kernel again.
- **Moves inside kernels.** ``list_moves(..., scope=name)`` and ``apply_move(..., scope=name)`` change a kernel body.
  ``apply_scope_move`` sets CPU schedules (``set-schedule-cpu``), GPU thread blocks (``set-schedule-gpu``) and
  persistent kernels (``persistent-kernel``).
- **Arguments.** Scalar inputs pass by value and arrays pass by pointer. A loop variable used inside a scope becomes a
  kernel argument.
- **Default**: ``default_scopes()`` · **Agent**: ``set_scope``, ``unset_scope``, ``apply_scope_move``
- **Code**: ``tactics/stages/scopes.py``, ``tactics/ir/extract.py``, ``tactics/ir/loops.py``

Stage 4: Placement
------------------

Stage 4 puts each kernel on the CPU or the GPU. Without a GPU target, all kernels stay on the CPU. With one, parallel
kernels go to the GPU and sequential kernels stay on the CPU. A pinned library implementation decides its own device.

1. ``place(devices)`` lowers each GPU kernel with DaCe's ``OffloadToAccelerator``. It reports the implied copies from
   the :doc:`kernel DAG <depends>`.
2. ``insert_copies()`` moves those copies into the host program. Data between GPU kernels then stays on the device.

- **Default**: ``place()``, then ``insert_copies()``
- **Agent**: ``run-on-cpu``, ``run-on-gpu``, ``run-on-cpu-persistent`` and ``run-on-gpu-persistent`` through
  ``apply_scope_move``, then ``finalize_scope``
- **Code**: ``tactics/stages/placement.py``

Stage 5: Kernels
----------------

Each kernel becomes a static library with one ``extern "C"`` entry, which the host program links.

- **Default source.** DaCe's CPF generator writes C++ with OpenMP for the CPU. For the GPU it writes CUDA or HIP, a
  host launcher and a device unit. It applies no target specialization, so the moves stay the only rewrites.
- **Argument order.** The kernel boundary fixes ``ExternalCall.abi_order``: inputs (in-place data included), then
  outputs, then symbols, each sorted. The oracle, the entry and the call use this order.
- **Agent editing.** ``focus_kernel`` shows the sources and ``write_kernel`` replaces them
  (``Session.set_kernel_source``). Tactics links a new source only if it matches the :doc:`Python oracle <oracle>`.
  The answer is ``ok``, ``refused``, ``build-failed`` or ``wrong``. A kernel without a runnable oracle links as
  ``unchecked``. The whole program then checks it.
- **Default**: ``optimize_kernel(name)`` · **Agent**: ``focus_kernel``, ``write_kernel``, ``time_kernel``,
  ``done_kernel``
- **Code**: ``tactics/stages/kernel.py``, ``tactics/build/``

Stage 6: Variants
-----------------

Stage 6 builds each kernel with several compilers, FP modes and vectorizer cost models
(:doc:`fp-and-vectorization`). It keeps the fastest variant that passes the oracle.

- **CPU**: every GNU, LLVM and oneAPI compiler on ``PATH``, times three FP modes, times the cost models.
- **GPU**: ``nvcc`` or ``hipcc`` on ``PATH``, times ``strict-ieee`` and ``contract-fma``.

Each variant runs in its own child process, so a crash or timeout is a result. The grade uses the tolerances of
HPCAgent-Bench and an error floor from the accumulation length.

- **Default**: ``sweep(name)`` · **Code**: ``tactics/stages/variants.py``, ``tactics/build/arena.py``,
  ``tactics/build/flags.py``

Stage 7: Feedback
-----------------

``feedback()`` turns times, oracle results and compiler remarks into a short ranked list of hints. Failures come
first, then the largest shares of the run time.

.. list-table::
   :header-rows: 1

   * - Evidence
     - Hint
   * - Build or run failure
     - Fix the failing kernel
   * - Wrong result
     - Check bounds, races and reduction order
   * - Large share of run time
     - Optimize that kernel first, with the moves of its tree row
   * - Register spills
     - Split the loop body with fission
   * - Missed vectorization
     - A move that fits the compiler's reason

``performance()`` completes a copy of the program with default scopes and devices and times it. It reports the whole
program, the devices and copies, and each kernel. A served session builds one baseline configuration
(``codegen="first"``), so times compare. ``finalize`` runs the full sweep.

``get_performance`` has three modes:

- ``correctness``: checks against the reference at small sizes. No times.
- ``half``: times at smaller sizes. It refuses a kernel that cannot scale.
- ``full``: times at the full sizes of the session.

Tactics caches results until the program or a kernel library changes. In ``half`` and ``full``, it rolls back a change
that slows the program too much.

- **Default**: ``feedback()``, ``performance()``, ``correctness()`` · **Code**: ``tactics/stages/feedback.py``,
  ``tactics/stages/performance.py``

Pass-move baseline
------------------

The ``tactics-passes`` packet replaces the moves with single MLIR and LLVM passes on CPU kernels (``view_ir``,
``list_pass_moves``, ``apply_pass_move``, ``advance_pass_phase``). See :doc:`/design/mlir-llvm-agent`.
