.. Copyright 2021-2026 ETH Zurich and the Tactics authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

Designs
=======

These pages design features that are not complete. A finished feature moves its text to ``docs/``.

.. list-table::
   :header-rows: 1

   * - Page
     - Feature
     - Current state
   * - :doc:`comm-nodes`
     - MPI communication nodes and compute/communication overlap
     - Core IR, invariants, motion rules, subset checks, ``split-blocking``, ``split-doall``, and ``profile`` rank
       support built; distributed finalize/session timing await bench B1/B4
   * - :doc:`bench-requests`
     - Upstream requests to HPCAgent-Bench (B1–B16)
     - B2 and B3 landed; remaining items open
   * - :doc:`transformation-requests`
     - ``request_transformation``, clustering, and authored-move gating
     - Tool, clustering, catalogue loading, and gating built; automated move authoring open
   * - :doc:`mlir-llvm-agent`
     - Step-by-step MLIR/LLVM pass-move baseline (``tactics-passes``)
     - CPU path built (``tactics/build/pass_moves.py``); GPU lowering awaits bench B16

Conventions
-----------

- Keep a design short. State the architecture, the invariants and the open decisions.
- Record what HPCAgent-Bench must change in :doc:`bench-requests`. Do not patch it here.

.. toctree::
   :hidden:

   comm-nodes
   bench-requests
   transformation-requests
   mlir-llvm-agent
