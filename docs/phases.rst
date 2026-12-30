.. Copyright 2021-2026 ETH Zurich and the Tactics authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

Phases
======

An agent works through ordered phases. The session canonicalizes the program once at the start. The packet selects
the phases of the agent.

.. list-table::
   :header-rows: 1

   * - Phase
     - Agent decides
     - Default when skipped
   * - ``structured``
     - Loop and dataflow moves on the whole program, layouts, array precision
     - ``default_moves()``
   * - ``scopes``
     - Kernel boundaries, devices, CPU and GPU schedules, persistent kernels
     - ``default_scopes()``
   * - ``schedule``
     - GPU streams, host waits, barriers (only with ``TACTICS_SYNC_MODE=manual``)
     - DaCe places streams and syncs
   * - ``scoped``
     - Moves inside kernels: vectorization, staging, TMA, pipelining, library implementations, FP mode
     - None
   * - ``kernels``
     - The source of single kernels
     - None (``finalize`` sweeps all)

Leaving ``scopes`` gives every uncovered region its default scope and device.

Phase transitions
-----------------

- ``advance_phase`` moves to the next phase of the agent. It runs the defaults of skipped phases. It returns the
  applied moves, the kernels and the guide of the next phase.
- ``undo_phase`` reverts the current phase and returns to the end of the previous one. The first phase refuses it.
- ``return_to_phase(phase=...)`` goes back to an earlier phase.

``rollback`` undoes single changes of the current phase only. A phase change clears its history.

Batching, tuning, and scoping tools
-----------------------------------

- ``apply_moves`` applies a short sequence of moves, all or nothing. It checks the result against a reference at
  small sizes. ``verify=each`` checks every prefix, and ``verify=none`` skips the check. ``rollback`` still undoes
  the moves one by one.
- ``tune_move`` tries parameter values, such as tile sizes or vector lanes, at full size. It keeps the fastest
  correct value that clearly beats the current program. The history shows only that move.
- ``apply_scope_move`` places a kernel (``run-on-cpu``, ``run-on-gpu`` and the persistent forms) or sets its schedule.
- ``finalize_scope`` scopes and places what is left, and moves the host and device copies into the program.

:doc:`moves` names the phase of every move kind.

Manual streams and synchronization (``schedule``)
-------------------------------------------------

``TACTICS_SYNC_MODE`` is ``auto`` by default. The packet ``tactics-full-manual-sync`` sets ``manual``. The phase
``schedule`` then runs between ``scopes`` and ``scoped``. It offers ``list_schedule_moves`` and
``apply_schedule_move`` for GPU kernels and persistent CPU kernels.

- **Moves.** ``assign-stream``, ``insert-sync`` (``stream``, ``device`` or ``grid``) and ``remove-sync``. Each needs a
  ``because``. Tactics replays them at every rebuild. It refuses a later move that would break one.
- **Static check.** ``check_happens_before`` runs after every move and before every build. It refuses unordered
  accesses between streams or with the host. It refuses missing barriers and unsafe ``nowait`` loops in persistent
  kernels.
- **Stress check.** By default (``verify=stress``), Tactics runs the program many times at check sizes. It compares
  each run with a serial run, bit for bit if the serial runs agree. Otherwise it uses the oracle tolerance.

Kernels phase: single-kernel focus
----------------------------------

The agent edits one kernel at a time.

.. list-table::
   :header-rows: 1

   * - Tool
     - Purpose
   * - ``list_kernels``
     - Lists kernels with device, arguments, status (``untouched``, ``edited``, ``done``) and last time
   * - ``focus_kernel``
     - Focuses one kernel and returns its sources and a read-only ``<kernel>.contract.md``
   * - ``write_kernel``
     - Replaces the sources of the focused kernel, checks them against its oracle and links them if they pass
   * - ``time_kernel``
     - Times the focused kernel
   * - ``done_kernel``
     - Marks the kernel done and names the next untouched one

Leaving ``kernels`` clears the focus, the done marks and the kernel times.

.. _transformation-requests--study-overlays:

Transformation requests & study overlays
----------------------------------------

- **Missed-move requests.** A packet with ``request_transformation`` asks for missing moves when the agent leaves
  ``scoped``. With ``TACTICS_REQUESTS_AT=kernels``, ``advance_phase`` waits for a request or a ``no_requests`` reason.
- **Packet settings.** ``TACTICS_AGENT_PHASES``, ``TACTICS_SYNC_MODE``, ``TACTICS_PHASE_GUIDES`` and
  ``TACTICS_TOOL_TEXTS`` come from the packet (``judge_mcp.meta`` in ``plugin.yaml``). Their paths are relative to the
  plugin folder. The ``tactics-phases-*`` packets explain all phases at the start, with texts under
  ``plugin/tactics/guides``.
- **Phase gates.** The server checks every call against ``TOOL_PHASES`` (``tactics/server.py``), except during
  journal replay.
