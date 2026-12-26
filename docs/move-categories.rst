.. Copyright 2021-2026 ETH Zurich and the Tactics authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

Move categories and attribution
===============================

``MOVES`` in ``tactics/stages/categories.py`` holds one row per move kind: its category, device (``cpu``, ``gpu``,
``both``), reach (``program``, ``kernel``, ``both``), legality (``checked`` or ``assumed``) and, where one GPU backend
alone has the hardware, that backend. :doc:`moves` lists every row.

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

``rollback`` has no category. The moves of a user catalogue (:doc:`user-moves`) go by ``authored``.

Switching moves off
-------------------

Pass ``RunSettings(disabled=...)`` to ``Session`` / ``Setup``, or set ``TACTICS_DISABLED_MOVES`` in a packet's ``env``
(comma-separated, fixed at the episode's first call). It takes category names, ``authored``, single move kinds and
``all``. An unknown name is an error. ``rollback`` and ``run-on-*`` cannot be switched off.

- ``list_move_kinds`` and ``list_moves`` omit what is off.
- ``apply_move`` refuses it with the class ``category-off``.
- ``run_defaults("moves")`` skips the wavefront skew when ``skew-wavefront`` is off and the fusion stage when
  ``doall-fusion`` is off. The cleanup stages after fusion always run.

A bench session switches ``communication`` off unless the bench grades distributed. A plain ``Session`` keeps every
category on.

Attribution by replay
---------------------

``scripts/attribute_moves.py`` replays a recorded journal (from a ``.jsonl`` file or results database) step by step.
It measures after each move and sums order-dependent log-speedup shares per category:

.. code-block:: bash

   python scripts/attribute_moves.py --journal journal.jsonl --kernel K --preset S --out attribution.json
   python scripts/attribute_moves.py --db results.db --setup S --episode E --kernel K --preset S --out attribution.json

A record holds the run's settings. For a journal file, pass what the run fixed with ``--disabled-moves``,
``--agent-phases`` and ``--sync-mode``. A step that leaves a wrong program gets no share: the next program that is not
wrong is compared with the last one. Replay stops at the first ``write_kernel`` call (remaining changes are grouped as
``kernel code``).
