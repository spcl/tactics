.. Copyright 2021-2026 ETH Zurich and the Tactics authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

Move categories and attribution
===============================

``MOVES`` in ``tactics/stages/categories.py`` holds one row per move kind. A row names the category, the device, the
reach and the legality. It names a GPU backend when only that backend has the hardware. :doc:`moves` lists every row.

.. list-table::
   :header-rows: 1

   * - Category
     - What its moves change
   * - ``algorithmic``
     - The amount of work
   * - ``numerics``
     - Bytes per value and rounding
   * - ``layout``
     - How data is stored
   * - ``locality``
     - Reuse and data movement
   * - ``schedule``
     - The order of execution
   * - ``mapping``
     - How work lands on hardware units
   * - ``isa``
     - Lowering to special instructions and units
   * - ``communication``
     - Bytes over the network

``rollback`` has no category. The moves of a user catalogue (:doc:`user-moves`) count as ``authored``.

Switching moves off
-------------------

Pass ``RunSettings(disabled=...)`` to ``Session`` or ``Setup``. A packet sets ``TACTICS_DISABLED_MOVES`` in its
``env`` instead, as a comma-separated list. The first call of the episode fixes it. It takes category names,
``authored``, move kinds and ``all``. An unknown name is an error. ``rollback`` and ``run-on-*`` always stay on.

- ``list_move_kinds`` and ``list_moves`` omit what is off.
- ``apply_move`` refuses it with the class ``category-off``.
- ``run_defaults("moves")`` skips the wavefront skew when ``skew-wavefront`` is off. It skips the fusion when
  ``doall-fusion`` is off. The cleanup stages after fusion always run.

A bench session switches ``communication`` off unless the bench grades distributed runs. A plain ``Session`` keeps
every category on.

Attribution by replay
---------------------

``scripts/attribute_moves.py`` replays a journal step by step. It reads a ``.jsonl`` file or a results database. It
measures after each move and gives each category its share of the log speedup. The shares depend on the order.

.. code-block:: bash

   python scripts/attribute_moves.py --journal journal.jsonl --kernel K --preset S --out attribution.json
   python scripts/attribute_moves.py --db results.db --setup S --episode E --kernel K --preset S --out attribution.json

A record holds the settings of its run. For a journal file, pass them with ``--disabled-moves``, ``--agent-phases``
and ``--sync-mode``. A step that leaves a wrong program gets no share. Replay stops at the first ``write_kernel`` and
counts the rest as ``kernel code``.
