.. Copyright 2021-2026 ETH Zurich and the Tactics authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

Transformation requests
=======================

Overview
--------

Sometimes no move expresses a rewrite. An agent with ``request_transformation`` can then log a request. The request
does not change the program. Requests are later clustered, written as ``authored`` user moves, gated and loaded through
``TACTICS_CATALOGUE``.

**Status:** Validation and logging (``tactics/stages/requests.py``), clustering (``scripts/cluster_requests.py``),
catalogue loading (``tactics/stages/authored.py``) and gating (``scripts/gate_authored_move.py``,
``tactics/stages/gate.py``) exist. A person still writes each move.

Request validation
------------------

A request names tree rows, describes the rewrite and gives at least ``MIN_EXAMPLES`` before/after pairs. A pair is a
small ``@dace.program`` module or a C snippet. A failed check refuses the request:

.. list-table::
   :header-rows: 1

   * - Check
     - Refusal class
   * - The named rows exist in the current tree
     - ``unknown-label``
   * - There are at least ``MIN_EXAMPLES`` pairs
     - ``argument``
   * - No example copies consecutive lines of a reference or a printed body
     - ``argument``
   * - A Python pair parses, differs after canonicalization and matches on random inputs
     - ``argument``
   * - A C pair compiles (``-fsyntax-only``) and differs beyond whitespace
     - ``argument``

Accepted requests go to ``requests-<episode>@<kernel>.jsonl`` and to the session journal, so a rebuilt session keeps
them.

Clustering and gating
---------------------

- **Clustering** (``scripts/cluster_requests.py``) groups requests with the same before/after structure. Names and
  floating-point constants may differ. Integer literals must match. It ranks groups by kernels and episodes.
- **Gating** (``scripts/gate_authored_move.py``) checks each ``move.py``. It must transform the examples, reach a fixed
  point, match the references on all corpus matches and pass the unit tests.
