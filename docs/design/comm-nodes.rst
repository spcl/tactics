.. Copyright 2021-2026 ETH Zurich and the Tactics authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

Communication nodes in Tactics
==============================

Goal
----

Optimize MPI-distributed programs by reshaping and moving compute around communication without ever rewriting or
generating communication code. Every rank executes the same program, and every move must preserve correctness across
rank counts.

**Out of scope:** rewriting communication primitives (no automatic blocking-to-nonblocking optimization, RMA, or
neighborhood collectives), GPU communication targets (NCCL/RCCL/GPU-aware MPI), and changing array distributions (owned
by the benchmark manifest).

**Status:** Core IR classification (``tactics/ir/comm.py``), tree printing, canonical isolation, post-move invariants,
motion rules, subset-level conflict checks, ``split-blocking``, ``split-doall``, kernel/layout guards, and ``profile``
rank reporting are implemented. Distributed communicator checks, multi-rank session timing, and distributed ``finalize``
await HPCAgent-Bench requests B1 and B4.

.. _1-communication-classes-tacticsircommpy:

1. Communication classes (``tactics/ir/comm.py``)
-------------------------------------------------

Every ``dace.libraries.comm.CommNode`` maps to one ``CommClass``:

.. list-table::
   :header-rows: 1

   * - Class
     - Nodes
     - Role
   * - ``QUERY``
     - ``CommRank``, ``CommSize``, ``CommF2c``
     - Reads communicator metadata; sends nothing
   * - ``START``
     - ``Isend``, ``Irecv``, nonblocking collectives
     - Initiates transfer and writes a request
   * - ``WAIT``
     - ``Wait``, ``Waitall``
     - Completes requests written by matching ``START`` rows
   * - ``BLOCKING``
     - ``Send``, ``Recv``, blocking collectives
     - Starts and completes in one call
   * - ``FIXED``
     - ``Barrier``, ``Abort``, ``CommSplit``, ``CommFree``, ``Dummy``
     - Synchronizes ranks or mutates communicator/runtime state

``starts_of(sdfg, wait)`` traces request containers (by element index when statically known, falling back conservatively
to the full array) along control-flow paths to identify the ``START`` rows completed by each ``WAIT``.

During canonicalization, ``isolate_communication`` places every non-``QUERY`` communication node in its own dedicated
state (preserving dataflow order and refusing ambiguous unordered pairs) and removes slice views feeding communication
buffers when contiguous.

.. _2-structure-tree-representation:

2. Structure tree representation
--------------------------------

Communication rows keep ``lib_comm<n>`` labels and print ``COMM <Kind> [<impl>]`` with metadata: ``request=<container>``
on ``START``, ``completes=[labels]`` on ``WAIT``, ``to=``/``from=``/``tag=`` on point-to-point rows, and ``op=`` on
reductions. Collapsed states count communication rows separately as ``comm=<k>``.

.. _3-motion-legality-stageslib_motionpy:

3. Motion legality (``stages/lib_motion.py``)
---------------------------------------------

``QUERY`` rows move like ordinary library calls. Non-``QUERY`` rows allow ``lib-before`` and ``lib-after`` (never
``lib-into``) under five rules:

.. list-table::
   :header-rows: 1

   * - Rule
     - Constraint
   * - R1 order
     - A ``START`` or ``BLOCKING`` row never overtakes another ``START`` or ``BLOCKING`` row
   * - R2 region
     - Never enters or leaves a ``for``, ``if``, or ``doall``
   * - R3 in flight
     - A ``WAIT`` carries the combined buffer effects of its ``START`` rows (checked by subset via ``disjoint`` when
       possible)
   * - R4 fixed
     - ``FIXED`` rows never move
   * - R5 view
     - Rows wired to non-contiguous views or aliasing arrays stay fixed

``WAIT`` rows may cross ``START`` and ``BLOCKING`` rows as long as R3 holds.

.. _4-post-move-invariants:

4. Post-move invariants
-----------------------

For any distributed program, ``Session.atomic`` checks four invariants after every candidate move and rolls back
violations as ``illegal``:

1. **I1 skeleton**: control-flow structure, iteration domains/conditions, and relative order of non-``WAIT``
   communication operations remain identical (compared by operation/buffers/peers, independent of labels;
   ``split-blocking`` preserves equivalence).
2. **I2 in flight**: no block reachable between a ``START`` and its ``WAIT`` writes a sent buffer or touches a received
   buffer (checked by subset within a region, conservatively by container across loop iterations).
3. **I3 isolation**: every non-``QUERY`` row stays alone in its state and outside all doalls.
4. **I4 kernels**: no kernel contains any communication row.

``inline-library`` is refused on communication rows; ``set-library-implementation`` offers ``MPI`` only.

.. _5-scopes-kernels-and-layouts:

5. Scopes, kernels, and layouts
-------------------------------

- **Kernels & placement**: default scopes cut at communication rows, ``set_scope`` refuses selections containing them,
  ``write_kernel`` rejects MPI/NCCL/RCCL symbols, and distributed programs stay on CPU.
- **Layouts**: ``relayout`` refuses arguments distributed by the benchmark manifest (``Session.distributed``) and
  refuses making nonblocking buffers non-contiguous. ``relayout.passes.sdfg.pack_mpi_buffers`` handles packing/unpacking
  around blocking exchanges when layouts change.

.. _6-computecommunication-overlap:

6. Compute/communication overlap
--------------------------------

Overlap is achieved through existing motion moves and needs no monolithic overlap pass (the default pipeline never
splits or moves communication rows):

1. ``split-blocking`` splits a ``BLOCKING`` row into its nonblocking ``START`` + ``WAIT`` pair in place.
2. ``split-doall`` partitions a map's iteration range (e.g., boundary vs. interior of a stencil) into independent
   sibling doalls.
3. ``lib-before`` / ``lib-after`` (using subset-level conflict checks) move ``START`` earlier and ``WAIT`` past interior
   compute.

.. _7-remaining-work-awaits-hpcagent-bench-b1-b4:

7. Remaining work (awaits HPCAgent-Bench B1, B4)
------------------------------------------------

- **Communicator validation**: require every communication row to use the entry's ``comm`` handle via ``CommF2c``
  (reject ``MPI_COMM_WORLD``).
- **Distributed timing & finalize**: route ``get_performance`` through the distributed driver with rank counts and emit
  the ``<base>_mpi`` ABI entry in ``finalize``.
- **Open**: GPU communication targets (NCCL/RCCL) and unstructured-grid application tasks (ICON dynamical core, OMEN;
  see B12).
