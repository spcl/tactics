.. Copyright 2021-2026 ETH Zurich and the Tactics authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

User moves
==========

A user move packages a DaCe ``PatternTransformation`` in a catalogue directory. Tactics exposes it as
``authored``: ``list_moves`` matches it via DaCe's pattern matcher, ``apply_move`` runs ``can_be_applied`` and
applies it, and the oracle verifies the result.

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

Set ``TACTICS_CATALOGUE=<folder>`` in a packet's ``env`` (forwarded via MCP ``_meta`` and locked on the first call;
broken entries, a missing folder and an entry named like a built-in move raise ``CatalogueError``). The files run in the judge, so the judge's own environment must name a parent
folder in ``TACTICS_CATALOGUE_ROOT``: it refuses every other folder. Or load directly in Python:

.. code-block:: python

   from pathlib import Path
   from tactics.session import Session
   from tactics.stages.authored import load_catalogue

   session = Session(program.to_sdfg(simplify=True), sizes={"N": 16}, catalogue=load_catalogue(Path("moves")))
   session.canonicalize()
   print(session.list_moves("expand-doall"))

Workflow from transformation requests
-------------------------------------

1. Episodes record ``request_transformation`` calls in ``requests-<episode>@<kernel>.jsonl``.
2. ``scripts/cluster_requests.py <run-folder> --out clusters.json`` groups structurally equivalent requests.
3. Author ``<folder>/<kind>/move.py`` for a cluster.
4. Validate with ``scripts/gate_authored_move.py <folder>/<kind> --examples <pairs>`` (tests cluster examples, corpus
   matches against references, and the unit suite).
5. Point ``TACTICS_CATALOGUE`` at ``<folder>`` for subsequent runs.
