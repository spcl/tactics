.. Copyright 2021-2026 ETH Zurich and the Tactics authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

Transformation requests
=======================

Overview
--------

When no existing move expresses a desired rewrite, an agent (on packets offering ``request_transformation``) can log a
structured transformation request without mutating the program. Requests are then clustered offline, authored into
``authored``-family user moves, gated for soundness, and loaded into future runs via ``TACTICS_CATALOGUE``.

**Status:** Request validation and logging (``tactics/stages/requests.py``), structural clustering
(``scripts/cluster_requests.py``), catalogue loading (``tactics/stages/authored.py``), and move gating
(``scripts/gate_authored_move.py``, ``tactics/stages/gate.py``) are built. Automated authoring of candidate moves from
clusters remains manual.

Request validation
------------------

A request names target tree rows, describes the transformation, and supplies at least ``MIN_EXAMPLES`` before/after
pairs (small ``@dace.program`` Python modules or C snippets). Automated checks refuse invalid requests with a refusal
class:

.. list-table::
   :header-rows: 1

   * - Check
     - Refusal class
   * - Named rows exist in the current tree
     - ``unknown-label``
   * - At least ``MIN_EXAMPLES`` before/after pairs
     - ``argument``
   * - No example leaks consecutive lines from references or printed tree bodies
     - ``argument``
   * - Python pairs parse/define a ``@dace.program``, differ after canonicalization, and match numerically on random
       inputs
     - ``argument``
   * - C pairs compile (``-fsyntax-only``) and differ beyond whitespace
     - ``argument``

Accepted requests are stored in ``requests-<episode>@<kernel>.jsonl`` and replicated in the session journal so rebuilt
sessions preserve them.

Clustering and gating
---------------------

- **Clustering** (``scripts/cluster_requests.py``): groups requests sharing a canonicalized before/after structure (up
  to identifier renaming and floating-point constants, preserving integer literals), ranked by frequency across kernels
  and episodes.
- **Gating** (``scripts/gate_authored_move.py``): verifies each candidate ``move.py`` transforms its cluster's examples,
  reaches a cleanup fixed point, matches benchmark references across all corpus matches, and passes the unit test suite.
