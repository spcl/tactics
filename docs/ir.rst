.. Copyright 2021-2026 ETH Zurich and the Tactics authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

The structure tree: Tactics' summary IR
=======================================

Tactics shows the SDFG of a session as a **structure tree**. It is a deterministic text with one labeled row per block,
parallel map (``doall``) and library call. Agents reason on this tree and name rows by label.

Code: ``tactics/ir/introspect.py`` (``describe_graph``), ``tactics/ir/names.py`` (``Namer``),
``tactics/ir/lower.py``, ``tactics/ir/emit_python.py``, ``tactics/ir/emit_c.py``, ``Session.describe`` / ``Session.view``.

Example
-------

Closed, a program prints one line per top-level block:

.. code-block:: text

   SDFG 'axpy_then_reverse'
   `- state2  doalls=4  reads=['x', 'y', 'z'] writes=['s', 'y', 'z']

``view_tree expand=[state2, doall2, doall3, doall4]`` opens states and maps. Bodies are Python by default, and
``c=[state2]`` switches to C:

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

``get_work_depth labels=[...]`` computes work and depth on request, so the tree stays fast.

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

An open doall with a nested SDFG body also shows its states. ``subgraph-fission`` cuts between them.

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

A distributed program keeps four rules (``Session.comm_refusal``, :doc:`/design/comm-nodes`). Tactics undoes a move
that breaks one and reports ``illegal``.

1. **Skeleton**: the control flow around communication rows stays the same.
2. **In-flight buffers**: between a nonblocking start and its wait, nothing writes a send buffer or touches a receive
   buffer.
3. **Isolation**: each communication row that is no query stays alone in its state, outside every doall.
4. **Kernels**: communication never enters a kernel. ``set_scope`` and ``write_kernel`` refuse it. Distributed
   programs stay on the CPU.


.. _ir-labels-and-names:

Labels and names
----------------

A label (``<kind><n>``) is unique in the whole SDFG. The SDFG stores it, so it survives copies. ``Namer`` never reuses
a retired label. A row that survives a move keeps its label.

Arguments keep their names. Tactics shortens DaCe temporaries to ``tmp<n>`` for scalars and ``Tmp<n>`` for arrays. A
nested connector takes the name of the container bound to it. The tree also hides trivial symbol renames and shortens
statement-local temporaries to ``v<n>``.

.. _body-languages-python-vs-c:

Body languages: Python vs. C
----------------------------

Each leaf doall prints its body in the language of its row. A row takes the language of its parent, Python by default.

- **Python** (``emit_python.body_lines``): NumPy style. A C++ tasklet prints as ``<not emitted: ...>``.
- **C** (``emit_c.body_c``): printed from the SDFG, with array indices and the original C++ tasklets.

.. _read-calls-vs-mutating-calls:

Read calls vs. mutating calls
-----------------------------

Read calls (``view_tree``, ``get_work_depth``, ``list_move_kinds``, ``list_moves``) never change the SDFG. Open rows
and languages survive moves, and ``rollback`` restores them.

``view_tree`` takes ``expand``, ``collapse``, ``c``, ``python`` and ``root``, which prints one subtree.

``get_performance`` and ``tune_move`` count as changing calls, because they can roll back or apply a change.

What the tree omits
-------------------

The tree omits memlets outside bodies, access nodes, ordering edges, most edge conditions, storage and schedules. Move
checks always use the full SDFG. ``focus_kernel`` shows the generated code of a kernel.
