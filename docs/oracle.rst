.. Copyright 2021-2026 ETH Zurich and the Tactics authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

Python oracle
=============

Each kernel carries a Python function with the meaning of its SDFG and the argument order of its ``extern "C"``
entry. Stages 5 and 6 check every compiled kernel against it (``tactics/corpus/translate.py``,
``tactics/ir/lower.py``, ``tactics/ir/emit_python.py``).

Emission
--------

Tactics writes the Python from a copy of the kernel SDFG.

1. **Library calls.** A node with a NumPy equivalent becomes a NumPy call. ``Scan``, ``FindFirst`` and ``ArgReduce``
   become loops.
2. **Inlining.** Nested SDFGs are inlined and tasklets access arrays directly.
3. **Code.** Maps become ``for`` loops, loops become ``while``, conditionals become ``if``.

Cost and timeout
----------------

The oracle runs in a forked child under ``ORACLE_TIMEOUT_S``. It runs at preset ``S``, then at the graded sizes if it
is fast enough. A slow oracle checks at ``S`` only. A kernel without a usable oracle is ``unchecked``. The whole
program is still graded at the graded sizes.

Contract
--------

- **The caller allocates** all arrays. Only scalars are local. A kernel with scratch of runtime size has no oracle and
  stays on the CPU.
- **Python tasklets only.** The oracle refuses C++ tasklets.
- **Failures are loud.** An unsupported construct raises ``UnsupportedNest``.
