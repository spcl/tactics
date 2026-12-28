.. Copyright 2021-2026 ETH Zurich and the Tactics authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

Code map and extending Tactics
==============================

Architecture layers
-------------------

Calls go down this stack. The package ``tactics`` never imports HPCAgent-Bench at module level. Only
``tactics_bench`` and the judge route do.

.. list-table::
   :header-rows: 1

   * - Layer
     - Location
     - Responsibility
   * - Agent tools
     - ``plugin/tactics/`` (``plugin.yaml``, ``mcp_endpoint.py``, ``tools/tactics.py``)
     - The bench MCP server lists ``POST /tactics/mcp``. Thin agent tools handle ``submit``, ``score`` and ``profile``.
   * - Tool schema
     - ``tactics/wire.py``
     - Pure-pydantic tool definitions, phases, arguments, descriptions, and effects.
   * - Judge route
     - ``plugin/tactics/routes/tactics.py``
     - Runs one session process per episode and kernel, one call at a time.
   * - Session process
     - ``tactics/server.py``, ``tactics/bench_data.py``
     - Runs ``Session`` in a worker process, maps tools to calls and checks phase gates. ``bench_data`` takes inputs and
       references from the bench.
   * - Session API
     - ``tactics/session.py``
     - One API over all stages. It owns the SDFG, the checkpoints and the ``trial()`` copies.
   * - Tools on a session
     - ``tactics/tune.py``, ``tactics/pass_phase.py``, ``tactics/schedule_phase.py``
     - Functions taking a ``Session``: ``tune_move``, the MLIR and LLVM passes, the ``schedule`` phase.
   * - Stages
     - ``tactics/stages/``
     - Stage modules (``canonicalize``, ``moves``, ``scopes``, ``placement``, ``kernel``, ``variants``, ``feedback``,
       ``finalize``, ``performance``) plus move helpers (``rewrite``, ``fusion``, ``interchange``, ``gpu_schedule``,
       ``persistent``, ``expand``, ``layout``, ``lib_motion``, ``precision``, ``sinking``, ``snapshot``, ``storage``,
       ``vectorize``, ``authored``, ``categories``, ``phases``).
   * - IR helpers
     - ``tactics/ir/``
     - Tree rendering (``introspect``, ``names``), Python/C body emitters, kernel extraction, dependency DAG, subtree
       diffs.
   * - Build & isolation
     - ``tactics/build/``
     - Compiler discovery, flags, timing arena, SDFG builds, fork/spawn isolation.
   * - Corpus bridge
     - ``tactics/corpus/``
     - Loads benchmark SDFGs and binds Python oracles.
   * - Bench columns
     - ``tactics_bench/``
     - Non-LLM baselines (``tactics_reference``, ``tactics_default``, ``tactics_cpf_nowave``) and CI agent stubs
       (``tactics_stub``, ``tactics_two_stage``).

``Session.trial()`` copies a session. ``performance`` and ``finalize`` run on the copy, so they never change the
program.

Phases and packets
------------------

Tactics owns its agent phases (:doc:`phases`). A packet in ``plugin/tactics/plugin.yaml`` selects the tools and phases
of an agent. It limits the built-in tools of the harness to ``Read``. In ``tactics-subagents``, the parent focuses a
kernel and then starts a subagent. The subagent can edit only that kernel.

Extending Tactics
-----------------

- **Add a move.** Add one ``MoveSpec`` to ``SPECS`` in ``tactics/stages/moves.py``. It names the rows, the arguments,
  the texts, the planner and the offered rows. A planner only plans, and ``Rewrite.commit`` changes the program. Add the
  category row and the inverse in ``tactics/stages/categories.py``. Then run ``python scripts/gen_moves_doc.py``.
- **Add a tool.** Declare a ``ToolDef`` in ``TOOLS`` (``tactics/wire.py``). Map it in ``CALLS``
  (``tactics/server.py``). Add it to ``TOOL_DATA`` if it builds, runs or times code, or takes agent code. List it in
  ``plugin/tactics/plugin.yaml``. ``tests/test_bench_plugin.py`` checks the three.
- **Add a closing rule.** Wrap the handler with ``until(closed, why, call)`` in ``tactics/server.py``. Direct callers
  of ``Session`` keep full access. Keep lasting state on ``Session`` and copy it in ``trial()``.
- **Add a phase.** Add it to ``PhaseName`` (``tactics/stages/phases.py``), to the ``ToolDef`` of its tools and to
  ``GotoPhase`` (``tactics/wire.py``). Write its guide in ``plugin/tactics/prompt/phases/<id>.md``.
- **Add a default stage.** Add it to ``Stage``, ``RunDefaults`` (``wire.py``) and ``Session.run_defaults``. A default
  that changes the program ends with ``self.bump()``.
- **Add a packet.** Add ``packets.<key>`` in ``plugin.yaml``, usually with ``extends``. Show its prompt with
  ``python -m hpcagent_bench.prompt_build --packet <key> --show``.
- **Add a user move.** See :doc:`user-moves`.
- **Add a subagent.** Add ``plugin/tactics/agents/<name>.md`` and list it under ``agents`` in the packet.
- **Add a hint or a compiler variant.** Edit ``hints`` in ``tactics/stages/feedback.py`` or ``VARIANTS_BY_DEVICE`` in
  ``tactics/stages/variants.py``.
- **Add a reference solution.** Add ``reference_solutions/<kernel>.py``
  (`guide <https://github.com/spcl/tactics/blob/main/reference_solutions/README.md>`__).

Dependencies
------------

Tactics depends on the PyPI releases of ``dace-extended``, ``dace-relayout``, ``fp-arena`` and ``hpcagent-bench``
(:doc:`packages`). The CI job ``bench-plugin`` checks the plugin against the pinned bench release.
