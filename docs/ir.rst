.. Copyright 2021-2026 ETH Zurich and the Tactics authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

The structure tree: Tactics' summary IR
=======================================

Tactics owns one DaCe SDFG per session and presents it as a **structure tree**: a deterministic text summary with one
labeled row per control-flow block, parallel map (``doall``), and library call. Agents reason on this tree and target
moves by row label.

Code: ``tactics/ir/introspect.py`` (``describe_graph``), ``tactics/ir/names.py`` (``Namer``),
``tactics/ir/lower.py``, ``tactics/ir/emit_python.py``, ``tactics/ir/emit_c.py``, ``Session.describe`` / ``Session.view``.

Example
-------

Closed, a program prints one line per top-level block:

.. code-block:: text

   SDFG 'axpy_then_reverse'
   `- state2  doalls=4  reads=['x', 'y', 'z'] writes=['s', 'y', 'z']

``view_tree expand=[state2, doall2, doall3, doall4]`` opens states and maps (Python bodies by default; ``c=[state2]``
switches to C):

.. code-block:: text

   `- state2  reads=['x', 'y', 'z'] writes=['s', 'y', 'z']
      |- doall2  [_loop_it_0=0:T]  accum=(y += over _loop_it_0)  reads=['x'] writes=['y']
      |  `- doall3  [_loop_it_1=0:N]  accum=(y +=)  reads=['x'] writes=['y']  num_states=1
      |     : tmp5 = 2.0 * x[_loop_it_1]
      |     : y[_loop_it_1] = y[_loop_it_1] + tmp5
      |     `- state3  reads=['x'] writes=['tmp5']
      |- doall4  [_loop_it_2=0:N]  reads=['y'] writes=['z']  num_states=1
      |  : z[_loop_it_2] = y[N - _loop_it_2 - 1] * 3.0
      |  `- state4  reads=['y'] writes=['z']
      |- lib_reduce0  LIBNODE Reduce [CPU]  reads=['z'] writes=['tmp3']
      `- lib_copy0  LIBNODE Copy [tasklet]  reads=['tmp3'] writes=['s']

``get_work_depth labels=[...]`` computes symbolic or evaluated work and depth separately so tree rendering stays fast.

Rows and fields
---------------

Children print in deterministic topological order (``names.in_order``).

.. list-table::
   :header-rows: 1

   * - Row
     - SDFG object
     - Meaning
   * - ``SDFG '<name>'``
     - Root ``SDFG``
     - Program header
   * - ``for<n>  <var>=<lo>:<hi>``
     - ``LoopRegion`` (known range)
     - Sequential counted loop (``num_states=`` on innermost loops)
   * - ``while<n>  <cond>``
     - ``LoopRegion`` (general)
     - Sequential condition loop (not tileable/unrollable)
   * - ``if<n>``, ``when <cond>`` / ``else``
     - ``ConditionalBlock`` & branches
     - Ordered conditional branches
   * - ``state<n>``
     - ``SDFGState``
     - Dataflow step (``doalls=<k>`` and ``comm=<k>`` when collapsed)
   * - ``doall<n>  [<p>=<lo>:<hi>[:<step>]]``
     - ``MapEntry``
     - Parallel map with independent iterations
   * - ``lib_<family><n>  LIBNODE <Kind> [<impl>]``
     - ``LibraryNode`` (or scalar copy tasklet)
     - Library call / black-box doall and its implementation
   * - ``lib_comm<n>  COMM <Kind> [<impl>]``
     - ``CommNode``
     - MPI communication row (``request=``, ``completes=``, ``to=``, ``from=``, ``tag=``, ``op=``)
   * - ``: <statement>``
     - Leaf doall body
     - Per-iteration computation in Python or C

Opened doalls whose body is a nested SDFG also show their nested states underneath so ``subgraph-fission`` can target
cut points.

.. list-table::
   :header-rows: 1

   * - Field
     - Appears on
     - Meaning
   * - ``reads=[..] writes=[..]``
     - state, doall, library
     - Sorted touched containers (states omit state-local transients)
   * - ``doalls=<k>`` / ``comm=<k>``
     - collapsed state
     - Count of top-level doalls/libraries and communication rows
   * - ``num_states=<k>``
     - innermost loop, nested doall
     - Total states underneath
   * - ``accum=(<dst> <op>= [over <axes>])``
     - doall
     - Write-conflict reduction leaving the map (``over`` names reduced axes)
   * - ``[<impl>]``
     - library call
     - Selected backend implementation

Symbolic expressions use DaCe/SymPy syntax (``int_floor``, ``Max``, ``Min``, ``_loop_it_<k>``).

Programs that communicate
-------------------------

Distributed programs enforce four post-move invariants (``Session.comm_refusal``,
:doc:`/design/comm-nodes`); any violating move is undone as ``illegal``:

1. **Skeleton**: control-flow structure and order around communication rows stay intact.
2. **In-flight buffers**: no block between a nonblocking start and its wait writes a sent buffer or touches a received
   buffer.
3. **Isolation**: every non-query communication row stays alone in its own state outside all doalls.
4. **Kernels**: communication rows never enter kernels (``set_scope`` refuses them; ``write_kernel`` refuses
   MPI/NCCL/RCCL calls; distributed programs stay on CPU).


.. _ir-labels-and-names:

Labels and names
----------------

Labels (``<kind><n>``) are unique across the whole SDFG, stored on the SDFG object itself (surviving deep copies), and
allocated monotonically by ``Namer``: a retired label is never reused. A surviving row keeps its label across moves.

Container names are normalized once in the SDFG: program arguments keep their names, DaCe-generated temporaries are
shortened monotonically to ``tmp<n>`` (scalars) or ``Tmp<n>`` (arrays), and shadowing nested connectors are renamed to
match their bound outer container (``unshadow_connectors``). Tree printing also folds trivial symbol renames and
shortens statement-local temporaries to ``v<n>``.

.. _body-languages-python-vs-c:

Body languages: Python vs. C
----------------------------

Each leaf doall prints its body in its configured language (inherited from enclosing rows, defaulting to Python):

- **Python** (``emit_python.body_lines``): NumPy-style statements emitted from a lowered copy; C++ tasklets (e.g., SIMD
  intrinsics) print as ``<not emitted: ...>``.
- **C** (``emit_c.body_c``): printed directly from the live SDFG with memlet-indexed array accesses, compound
  accumulations, and verbatim C++ tasklets.

.. _read-calls-vs-mutating-calls:

Read calls vs. mutating calls
-----------------------------

Read calls (``view_tree``, ``get_work_depth``, ``list_move_kinds``, ``list_moves``) never mutate the SDFG. View state
(``expanded``, ``languages``) persists across moves for surviving rows and restores on ``rollback``.

``view_tree`` accepts ``expand``, ``collapse``, ``c``, ``python``, and ``root`` (to print one subtree).

``get_performance`` and ``tune_move`` are mutating calls because their regression guards may roll back or commit a
winning configuration.

What the tree omits
-------------------

The tree intentionally omits non-body memlet subsets, access nodes, ordering edges, general interstate edge conditions,
and container storage/schedule details. Move legality always runs on the full SDFG. For exact generated code of a
kernel, use ``focus_kernel``.
