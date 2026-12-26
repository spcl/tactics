.. Copyright 2021-2026 ETH Zurich and the Tactics authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

Phases
======

Tactics manages its own ordered optimization phases. Canonicalization runs once at session start; the agent then
progresses through the phases enabled by its packet:

.. list-table::
   :header-rows: 1

   * - Phase
     - Agent decides
     - Default when skipped
   * - ``structured``
     - Whole-program loop/dataflow moves, layouts, array precision
     - ``default_moves()``
   * - ``scopes``
     - Kernel boundaries, device placement, CPU/GPU schedules, persistent kernels
     - ``default_scopes()``
   * - ``schedule``
     - *(Only with ``TACTICS_SYNC_MODE=manual``)* GPU streams, host waits, persistent barriers
     - Automatic DaCe streams/syncs
   * - ``scoped``
     - In-kernel moves: vectorization, shared-memory staging, TMA, pipelining, library impls, FP mode
     - None
   * - ``kernels``
     - Direct editing and timing of individual kernel sources
     - None (``finalize`` sweeps all)

Leaving ``scopes`` automatically assigns default scopes and placement to any uncovered regions.

Phase transitions
-----------------

- ``advance_phase``: moves to the agent's next enabled phase, running defaults for any skipped intermediate phases, and
  returns a compact summary of applied moves/kernels plus the next phase's guide.
- ``undo_phase``: reverts the current phase (and any defaults run upon entering it), returning to the previous phase's
  exit checkpoint. Refused in the first phase.
- ``return_to_phase(phase=...)``: unwinds back to an earlier phase.

``rollback`` undoes individual changes within the current phase only; changing phases clears the rollback stack and
saves a phase exit checkpoint.

Batching, tuning, and scoping tools
-----------------------------------

- ``apply_moves``: applies a small sequence of moves atomically (all or nothing) and verifies the final result (or each
  prefix with ``verify=each``, or skips checking with ``verify=none``) against a cached check-size reference. Applied
  moves remain individually undoable via ``rollback``.
- ``tune_move``: trials candidate parameter values (e.g., tile sizes, vector lanes) at full sizes and
  keeps the fastest valid choice that beats the baseline beyond the regression guard margin, leaving rollback history
  and labels clean as if only the winning move ran.
- ``apply_scope_move`` / ``finalize_scope``: in ``scopes``, places kernels (``run-on-cpu``, ``run-on-gpu``, persistent
  variants) and configures schedules; ``finalize_scope`` gives uncovered work its default scope, completes
  default placement and lifts host/device copies into the program.

See :doc:`moves` for the exact phase of every move kind.

Manual streams and synchronization (``schedule``)
-------------------------------------------------

Controlled by ``TACTICS_SYNC_MODE`` (``auto`` by default; ``manual`` in ``tactics-full-manual-sync``). In ``manual``
mode, the ``schedule`` phase sits between ``scopes`` and ``scoped`` and offers ``list_schedule_moves`` /
``apply_schedule_move`` for GPU kernels and persistent CPU kernels:

- **Moves**: ``assign-stream``, ``insert-sync`` (``stream``, ``device``, or ``grid``), and ``remove-sync``. All three
  are assumed moves requiring a ``because`` rationale. Edits are replayed whenever the kernel rebuilds; later structural
  moves that invalidate an edit are refused.
- **Static happens-before check**: ``check_happens_before`` runs after every move and before every build, refusing
  unsynchronized cross-stream/host conflicts, missing persistent-stage grid barriers, and unsafe ``nowait`` overlaps
  (DaCe drops the implicit barrier of every worksharing loop in a persistent team that has a team barrier).
- **Stress verification**: by default (``verify=stress``), runs the scheduled program repeatedly at check sizes and
  compares against a serial baseline (bitwise if serial runs are deterministic, else within oracle tolerance).

Kernels phase: single-kernel focus
----------------------------------

Agents edit one kernel at a time:

.. list-table::
   :header-rows: 1

   * - Tool
     - Purpose
   * - ``list_kernels``
     - Lists kernels with device, arguments, status (``untouched``, ``edited``, ``done``), and last timing
   * - ``focus_kernel``
     - Focuses one kernel and returns its source units plus a read-only ``<kernel>.contract.md``
   * - ``write_kernel``
     - Replaces source units of the focused kernel, checks against its oracle, and links if valid
   * - ``time_kernel``
     - Times the focused kernel as-is
   * - ``done_kernel``
     - Marks the focused kernel done, clears focus, and names the next untouched kernel

Leaving ``kernels`` clears focus, done marks, and kernel timings.

.. _transformation-requests--study-overlays:

Transformation requests & study overlays
----------------------------------------

- **Missed-move requests**: when moving from ``scoped`` to ``kernels``, packets offering ``request_transformation``
  prompt for any transformations no move covered. With ``TACTICS_REQUESTS_AT=kernels``, ``advance_phase`` gates entry
  until a request or ``no_requests`` reason is recorded.
- **Configuration via packet env**: ``TACTICS_AGENT_PHASES``, ``TACTICS_SYNC_MODE``, ``TACTICS_PHASE_GUIDES``, and
  ``TACTICS_TOOL_TEXTS`` travel from packet definitions to the judge via MCP ``_meta`` (``judge_mcp.meta`` in
  ``plugin.yaml``). Paths are relative to the plugin's folder. The ``tactics-phases-*`` packets explain the phases up
  front, with their own texts under ``plugin/tactics/guides``. The server gates every tool against ``TOOL_PHASES`` (``tactics/server.py``) except during journal
  replay.
