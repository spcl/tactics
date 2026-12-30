.. Copyright 2021-2026 ETH Zurich and the Tactics authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

User moves
==========

A user move is a DaCe ``PatternTransformation`` in a catalogue folder. ``list_moves`` finds its sites with DaCe's
pattern matcher. ``apply_move`` runs ``can_be_applied`` and applies it. The oracle checks the result.

Catalogue entry
---------------

Create ``<catalogue>/<kind>/move.py``:

.. code-block:: python

   from dace.transformation.dataflow import MapExpansion

   TRANSFORMATION = MapExpansion
   ROWS = ("map_entry",)  # pattern nodes in apply_move label order
   TEXT = "a doall over several dimensions becomes one doall per dimension, nested"

Loading and testing locally
---------------------------

Set ``TACTICS_CATALOGUE=<folder>`` in the ``env`` of a packet. The first call fixes it. A broken entry, a missing folder
or an entry with the name of a built-in move raises ``CatalogueError``. The files run inside the judge. The judge
therefore accepts only folders under its own ``TACTICS_CATALOGUE_ROOT``.

Or load the folder in Python:

.. code-block:: python

   from pathlib import Path
   from tactics.session import Session
   from tactics.stages.authored import load_catalogue

   session = Session(program.to_sdfg(simplify=True), sizes={"N": 16}, catalogue=load_catalogue(Path("moves")))
   session.canonicalize()
   print(session.list_moves("expand-doall"))

Workflow from transformation requests
-------------------------------------

1. An episode records each ``request_transformation`` in ``requests-<episode>@<kernel>.jsonl``.
2. ``scripts/cluster_requests.py <run-folder> --out clusters.json`` groups requests with the same structure.
3. Write ``<folder>/<kind>/move.py`` for a cluster.
4. Check it with ``scripts/gate_authored_move.py <folder>/<kind> --examples <pairs>``. The gate tests the examples, the
   matches in the corpus and the unit suite.
5. Point ``TACTICS_CATALOGUE`` at ``<folder>`` for the next runs.
