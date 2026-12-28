.. Copyright 2021-2026 ETH Zurich and the Tactics authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

Subtree answers
===============

Code: ``tactics/ir/subtree.py``, ``Session.changed_tree``, ``Session.view(root=...)``, ``server.with_tree``,
``judge_answers.move_answer``.

Behavior
--------

A move answer does not repeat the whole tree. ``apply_move``, ``apply_moves`` and a winning ``tune_move`` return only
the smallest subtree whose text changed.

- **Changed subtree**: the subtree and its ancestor lines. The head says that all other rows are unchanged.
- **Whole tree**: when the top level changed, or the agent has not seen a full tree yet.
- **No change**: ``The tree is unchanged.``
- **One row**: ``view_tree(root=<label>)`` prints one subtree. It keeps the remembered full tree.

Root selection
--------------

The session keeps the last full tree it showed (``Session.shown``). After a move, it compares the old and new text line
by line. It picks the deepest common row whose subtree holds every changed line. It ignores ``num_states`` and
``reads=`` changes of ancestors. The comparison reads only text, so it works for every move.

Labels and view settings stay stable (:ref:`labels and names <ir-labels-and-names>`), so the rest of the agent's tree
stays valid.
