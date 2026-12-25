.. Copyright 2026-2026 ETH Zurich and the Tactics authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

Tactics
=======

Tactics lets an agent optimize whole DaCe programs on CPU and GPU through legal, checked moves. A *tactic* is a
transformation rule (``tile-for``, ``doall-fusion``, ...), a *move* applies a tactic to labeled rows of the
program, and the ordered moves of an episode form a replayable recipe.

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
