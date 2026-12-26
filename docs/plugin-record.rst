.. Copyright 2021-2026 ETH Zurich and the Tactics authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

Episode plugin record
=====================

Every finished episode emits ``plugin_records/tactics.json`` (archived by HPCAgent-Bench alongside each grade) recording
the calls made, their outcomes and refusal classes, and the replayable journal.

Generation and schema
---------------------

The judge route (``plugin/tactics/routes/tactics.py``) logs every call in ``calls-<episode>@<kernel>.jsonl`` beside the
journal and writes ``plugin_records/tactics.json`` via ``plugin_api.keep_record`` at every ``finalize`` (non-LLM columns
write the same schema via ``FlavorOptimizer.keep_record``). Records exceeding the bench size cap drop ``ok`` calls and
set ``"truncated": true``; the journal is never truncated.

Schema v2 preserves monotonic labels across ``rewind``; ``scripts/attribute_moves.py`` still replays legacy v1 journals
via ``Session.reissue_dropped_labels`` (``--schema 1``). Schema v3 renames ``disabled_families`` to ``disabled_moves``,
a call's ``family`` to ``category`` and the class ``family-off`` to ``category-off``. ``scripts/run_statistics.py`` reads
v3 records only.

.. code-block:: json

   {
     "kernel": "jacobi_2d",
     "disabled_moves": [],
     "reference": null,
     "calls": [
       {"index": 0, "tool": "apply_move", "kind": "doall-fusion", "category": "locality", "status": "illegal",
        "refusal": "dependence", "forced": false, "phase": "structured|scoped", "tokens": 41210}
     ],
     "journal": [["apply_move", {"kind": "doall-fusion", "labels": ["doall2", "doall4"]}]],
     "first_write_kernel": null,
     "final": {"kernels": 3}
   }

.. list-table::
   :header-rows: 1

   * - Field
     - Meaning
   * - ``calls``
     - Ordered call log (tool, kind, category, status, refusal class, forced flag, phase, cumulative tokens)
   * - ``disabled_moves``
     - What the episode switched off (:doc:`move-categories`)
   * - ``reference``
     - For ``tactics_reference``: whether a reference script ran (``false`` = default fallback); ``null`` otherwise
   * - ``journal``
     - Replayable mutating calls with arguments; written kernel sources stored as ``sha256:<digest>``
   * - ``first_write_kernel``
     - Index of the first ``write_kernel`` call, or ``null``
   * - ``final``
     - Final kernel count

Refusal classes
---------------

Every refused labeled call carries a ``Refusal`` enum class (``tactics/records.py``); unclassed refusals emit
``UnclassedRefusal`` (treated as errors in tests):

.. list-table::
   :header-rows: 1

   * - Class
     - Meaning
   * - ``unknown-label``
     - Missing or retired row label
   * - ``wrong-row-kind``
     - Wrong row types or invalid structural location
   * - ``category-off``
     - The move or its category is switched off
   * - ``dependence``
     - Rejected by DaCe legality or dependence analysis
   * - ``effects``
     - Crossed block conflicts with read/write effects
   * - ``communication``
     - Violates distributed communication rules
   * - ``argument``
     - Invalid parameter value (tile size, cap, implementation, layout, scope)
   * - ``other``
     - Unclassified fallback

Statistics
----------

``scripts/run_statistics.py <results.db> --setup <prefix> --out stats.csv`` extracts per-episode metrics from the newest
record: call/applied/refused counts and refusal rate by class, build failures, wrong results, forced moves, token splits
before/after first ``write_kernel``, and input/cached/output token columns.
