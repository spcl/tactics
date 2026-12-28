.. Copyright 2021-2026 ETH Zurich and the Tactics authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

Subtree answers
===============

Code: ``tactics/ir/subtree.py``, ``Session.changed_tree``, ``Session.view(root=...)``, ``server.with_tree``,
``judge_answers.move_answer``.

Behavior
--------

Instead of re-printing the entire structure tree after every move, ``apply_move``, ``apply_moves``, and winning
``tune_move`` calls return only the smallest enclosing subtree whose printed text changed:

- **Scoped update**: returns the rewritten subtree and its ancestor lines, headed with
  ``Rows outside <root> are unchanged; <root> now reads, under the rows around it:``.
- **Whole tree**: returned (headed ``The whole tree:``) when changes reach the top level or no full tree was shown yet.
- **No printed diff**: returns ``The tree is unchanged.``
- **On-demand slice**: ``view_tree(root=<label>)`` prints a single row's subtree without modifying the tracked full
  tree.

Root selection
--------------

The session caches the last full tree shown (``Session.shown``). After a move, it compares the old and new printed trees
line by line and picks the deepest common row (with identical ancestor chain) whose subtree encloses every changed line
(excluding ancestor metadata changes like ``num_states`` or ``reads=``). Because comparison runs purely on rendered
text, it is move-agnostic and never leaves the agent's copy stale.

Stable monotonic labels and persistent per-row view settings (:ref:`labels and names <ir-labels-and-names>`) keep untouched
parts of the agent's tree valid across moves and rollbacks.
