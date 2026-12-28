.. Copyright 2021-2026 ETH Zurich and the Tactics authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

Kernel DAG
==========

``kernel_dependencies(sdfg)`` (``tactics/ir/depends.py``) finds who produces each argument of every
``ExternalCall``. It does not change the SDFG. Stage 4 uses it to report copies between devices. ``list_kernels`` and
``describe(deps=True)`` show it to agents.

.. code-block:: text

   extcall_doall6: A <- extcall_doall10.A | program [carried: for0], N <- program
   extcall_doall10: B <- extcall_doall6.B, N <- program
   exit: A <- extcall_doall10.A | program, B <- extcall_doall6.B | program

- **Producers**: ``program`` (input or symbol), ``<kernel>.arg`` (kernel output) or ``host:<state>`` (host write).
- **Granularity**: whole containers. A write replaces all of one. A view counts as its root array.
- **Control flow**: branches merge producers. Loops repeat until stable and mark carried edges ``[carried: <loop>]``.
- **Refusals**: ``UnsupportedProgram`` for ``Reference`` containers, unbound views, nested kernels, a missing
  ``abi_order`` or unknown control flow.
