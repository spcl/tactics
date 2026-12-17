.. Copyright 2021-2026 ETH Zurich and the Tactics authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

Move families and attribution
=============================

Every move kind (except ``FAMILY_FREE`` undo/placement controls: ``rollback``, ``run-on-*``) belongs to exactly one
family in ``tactics/stages/families.py``, alongside its ``LEGALITY`` (``checked`` or ``assumed``) and ``INVERSE`` tables
used to generate :doc:`moves`.

.. list-table::
   :header-rows: 1

   * - Family
     - Move kinds
   * - ``fusion``
     - ``for-fusion``, ``doall-fusion``, ``snapshot-reads``
   * - ``fission``
     - ``for-fission``, ``doall-fission``, ``subgraph-fission``, ``split-doall``
   * - ``interchange``
     - ``interchange-doall-doall``, ``interchange-doall-for``, ``interchange-for-doall``
   * - ``shape``
     - ``flatten-doalls``, ``unflatten-doall``, ``doall-to-for``, ``for-to-doall``
   * - ``tiling``
     - ``tile-doall``, ``tile-for``, ``untile-doall``, ``untile-for``
   * - ``hoisting``
     - ``hoist-invariant-code``, ``sink-invariant-code``, ``hoist-invariant-guard``, ``sink-invariant-guard``,
       ``drop-implied-guard``
   * - ``specialize``
     - ``propagate-config``, ``specialize-symbol``, ``compress-indices``, ``compress-indices-assumed``, ``unroll-for``,
       ``unroll-doall``
   * - ``library``
     - ``lib-before``, ``lib-after``, ``lib-into``, ``split-blocking``, ``inline-library``,
       ``set-library-implementation``
   * - ``layout``
     - ``relayout``, ``lift-transient``, ``privatize-transient``, ``set-lifetime``
   * - ``precision``
     - ``set-fp-mode``, ``change-precision``
   * - ``vectorize``
     - ``vectorize-doall``
   * - ``schedule``
     - ``set-schedule-cpu``, ``set-schedule-gpu``, ``stage-loads-shared``, ``copy-to-tma``, ``set-pipeline-depth``,
       ``persistent-kernel``
   * - ``wavefront``
     - ``skew-wavefront``
   * - ``authored``
     - User-supplied moves loaded from ``TACTICS_CATALOGUE``

Disabling families
------------------

Pass ``disabled_families`` to ``Session`` / ``Setup``, or set ``TACTICS_DISABLED_FAMILIES`` (comma-separated names or
``all``) in a packet's ``env`` (forwarded to the judge via MCP ``_meta`` and locked at the first call):

- Disabled kinds are omitted from ``list_move_kinds`` and ``list_moves``.
- ``apply_move`` rejects disabled kinds with refusal class ``family-off``.
- ``run_defaults("moves")`` skips wavefront skewing (``wavefront``) and fusion (``fusion``) when disabled, while always
  running required post-fusion cleanup stages.

Attribution by replay
---------------------

``scripts/attribute_moves.py`` replays a recorded journal (from a ``.jsonl`` file or results database) step by step,
measuring after each move to compute order-dependent log-speedup shares per family:

.. code-block:: bash

   python scripts/attribute_moves.py --journal journal.jsonl --kernel K --preset S --out attribution.json
   python scripts/attribute_moves.py --db results.db --setup S --episode E --kernel K --preset S --out attribution.json

Legacy move/argument names are mapped automatically via ``moves.RENAMED_KINDS`` and ``moves.journaled_arguments``.
Replay stops at the first ``write_kernel`` call (remaining changes are grouped as ``kernel code``).
