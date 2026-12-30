.. Copyright 2021-2026 ETH Zurich and the Tactics authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

Communication nodes in Tactics
==============================

Goal
----

Optimize MPI programs by moving compute around communication. No move rewrites or generates communication code. Every
rank runs the same program. Every move must stay correct at any rank count.

**Out of scope:** new communication primitives (automatic nonblocking, RMA, neighborhood collectives), GPU
communication and changes to the array distribution. The benchmark manifest owns the distribution.

**Status:** These parts exist: classification (``tactics/ir/comm.py``), tree printing, isolation, invariants, motion
rules, subset conflict checks, ``split-blocking``, ``split-doall``, the kernel and layout guards and ``profile`` over
ranks. Communicator checks, multi-rank timing and distributed ``finalize`` wait for HPCAgent-Bench requests B1 and B4.

.. _1-communication-classes-tacticsircommpy:

1. Communication classes (``tactics/ir/comm.py``)
-------------------------------------------------

Every ``dace.libraries.comm.CommNode`` has one ``CommClass``:

.. list-table::
   :header-rows: 1

   * - Class
     - Nodes
     - Role
   * - ``QUERY``
     - ``CommRank``, ``CommSize``, ``CommF2c``
     - Reads communicator metadata. Sends nothing.
   * - ``START``
     - ``Isend``, ``Irecv``, nonblocking collectives
     - Starts a transfer and writes a request
   * - ``WAIT``
     - ``Wait``, ``Waitall``
     - Completes the requests of ``START`` rows
   * - ``BLOCKING``
     - ``Send``, ``Recv``, blocking collectives
     - Starts and completes in one call
   * - ``FIXED``
     - ``Barrier``, ``Abort``, ``CommSplit``, ``CommFree``, ``Dummy``
     - Synchronizes ranks or changes runtime state

``starts_of(sdfg, state, wait)`` finds the ``START`` rows that a ``WAIT`` completes. It follows the request containers
along the control flow. It tracks single elements when it knows the index, else the whole array.

Canonicalization runs ``isolate_communication``. Every row except a ``QUERY`` gets its own state, in dataflow order. It
refuses two rows that nothing orders. It also removes contiguous slice views on communication buffers.

.. _2-structure-tree-representation:

2. Structure tree representation
--------------------------------

A communication row keeps its ``lib_comm<n>`` label and prints ``COMM <Kind> [<impl>]``. It shows ``request=`` on a
start, ``completes=`` on a wait, ``to=``, ``from=`` and ``tag=`` on point-to-point rows and ``op=`` on reductions. A
collapsed state counts them as ``comm=<k>``.

.. _3-motion-legality-stageslib_motionpy:

3. Motion legality (``stages/lib_motion.py``)
---------------------------------------------

A ``QUERY`` row moves like any library call. Other rows allow ``lib-before`` and ``lib-after``, never ``lib-into``.
Five rules apply:

.. list-table::
   :header-rows: 1

   * - Rule
     - Constraint
   * - R1 order
     - A ``START`` or ``BLOCKING`` row never passes another one.
   * - R2 region
     - A row never enters or leaves a ``for``, ``if`` or ``doall``.
   * - R3 in flight
     - A ``WAIT`` carries the buffer effects of its ``START`` rows. ``disjoint`` compares subsets when it can.
   * - R4 fixed
     - ``FIXED`` rows never move.
   * - R5 view
     - A row on a non-contiguous view or an aliasing array stays fixed.

A ``WAIT`` may pass ``START`` and ``BLOCKING`` rows while R3 holds.

.. _4-post-move-invariants:

4. Post-move invariants
-----------------------

``Session.atomic`` checks four invariants after every move of a distributed program. It undoes a violating move as
``illegal``.

1. **I1 skeleton**: control flow, ranges, conditions and the order of all rows except waits stay equal. Labels do not
   count. ``split-blocking`` keeps this.
2. **I2 in flight**: between a ``START`` and its ``WAIT``, nothing writes a sent buffer or touches a received one.
3. **I3 isolation**: every row except a ``QUERY`` stays alone in its state and outside all doalls.
4. **I4 kernels**: no kernel holds a communication row.

``inline-library`` refuses communication rows. ``set-library-implementation`` offers only ``MPI`` for them.

.. _5-scopes-kernels-and-layouts:

5. Scopes, kernels, and layouts
-------------------------------

- **Kernels and placement**: default scopes cut at communication rows. ``set_scope`` refuses a selection with one.
  ``write_kernel`` rejects MPI, NCCL and RCCL symbols. Distributed programs stay on the CPU.
- **Layouts**: ``relayout`` refuses arguments that the manifest distributes (``Session.distributed``). It also refuses
  to make a nonblocking buffer non-contiguous. ``relayout.passes.sdfg.pack_mpi_buffers`` packs blocking exchanges.

.. _6-computecommunication-overlap:

6. Compute and communication overlap
------------------------------------

The motion moves give overlap. The default pipeline never splits or moves communication rows.

1. ``split-blocking`` turns a ``BLOCKING`` row into a ``START`` and a ``WAIT``.
2. ``split-doall`` splits a map range, such as the boundary and the interior of a stencil.
3. ``lib-before`` moves a ``START`` earlier. ``lib-after`` moves a ``WAIT`` past interior compute.

.. _7-remaining-work-awaits-hpcagent-bench-b1-b4:

7. Remaining work (waits for HPCAgent-Bench B1, B4)
---------------------------------------------------

- **Communicator check**: every row must use the ``comm`` handle of the entry through ``CommF2c``. Reject
  ``MPI_COMM_WORLD``.
- **Timing and finalize**: run ``get_performance`` through the distributed driver at rank counts. Emit the
  ``<base>_mpi`` entry in ``finalize``.
- **Open**: GPU communication (NCCL, RCCL) and unstructured-grid tasks (ICON dynamical core, OMEN, see B12).
