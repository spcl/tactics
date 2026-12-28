.. Copyright 2026-2026 ETH Zurich and the Tactics authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

Tactics
=======

Tactics lets an agent optimize whole DaCe programs on CPU and GPU. Every change is a checked move.

A *tactic* is a transformation rule, such as ``tile-for`` or ``doall-fusion``. A *move* applies a tactic to labeled
rows of the program. The moves of an episode form a recipe that replays.

.. toctree::
   :maxdepth: 1
   :caption: Start

   samples

.. toctree::
   :maxdepth: 1
   :caption: Concepts

   stages
   phases
   moves
   move-categories
   user-moves
   ir
   subtree-answers
   oracle
   depends

.. toctree::
   :maxdepth: 1
   :caption: Building and running

   build
   fp-and-vectorization
   plugin-record
   packages
   code-map

.. toctree::
   :maxdepth: 1
   :caption: Designs

   design/index

.. toctree::
   :maxdepth: 2
   :caption: Reference

   api
