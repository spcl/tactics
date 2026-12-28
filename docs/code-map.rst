.. Copyright 2021-2026 ETH Zurich and the Tactics authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

Code map and extending Tactics
==============================

Architecture layers
-------------------

Calls flow down this stack. Core ``tactics`` never imports HPCAgent-Bench at module level; only ``tactics_bench`` and
the judge route do.

.. list-table::
   :header-rows: 1

   * - Layer
     - Location
     - Responsibility
   * - Agent tools
     - ``plugin/tactics/`` (``plugin.yaml``, ``mcp_endpoint.py``, ``tools/tactics.py``)
     - Bench MCP server lists ``POST /tactics/mcp``; thin agent wrappers handle ``submit``, ``score``, ``profile``.
   * - Tool schema
     - ``tactics/wire.py``
     - Pure-pydantic tool definitions, phases, arguments, descriptions, and effects.
   * - Judge route
     - ``plugin/tactics/routes/tactics.py``
     - Manages one isolated session process per episode and kernel, serialized per session.
   * - Session process
     - ``tactics/server.py``, ``tactics/bench_data.py``
     - Runs ``Session`` in a worker process; maps tools to calls and enforces phase/state gates. ``bench_data`` draws its
       inputs and references from the bench.
   * - Session API
     - ``tactics/session.py``
     - Unified stateful API over all stages; owns the SDFG, checkpoints, and ``trial()`` copies.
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

``Session.trial()`` copies a session for non-mutating operations (``performance``, ``finalize``), so measuring or
scoring never alters the active program.

Phases and packets
------------------

Tactics owns its agent phases (:doc:`phases`). Packets in ``plugin/tactics/plugin.yaml`` restrict the
tools and phases exposed to each agent configuration and limit built-in harness tools to ``Read``. For
``tactics-subagents``, the parent focuses a kernel before delegating to a subagent; only the focused kernel may be
edited.

Extending Tactics
-----------------

- **Add a move**: in ``tactics/stages/moves.py``, register the kind in ``SPECS``, as one ``MoveSpec``: its rows,
  arguments and texts, its planner (pure planning; only ``Rewrite.commit`` mutates), and the rows it is offered on. Add
  its row (category, device, reach, legality) and inverse in ``tactics/stages/categories.py``. Regenerate docs and prompt pages with ``python scripts/gen_moves_doc.py``.
- **Add a tool**: declare a ``ToolDef`` in ``tactics/wire.py`` (``TOOLS``), map it in ``tactics/server.py`` (``CALLS``,
  plus ``TOOL_DATA`` if it builds, runs or times code or takes the agent's code), and expose it in
  ``plugin/tactics/plugin.yaml``.
  ``tests/test_bench_plugin.py`` checks consistency across all three.
- **Add a closing rule**: wrap the handler with ``until(closed, why, call)`` in ``tactics/server.py`` so ``Session``
  stays unrestricted for direct callers. Keep persistent state on ``Session`` and copy it in ``trial()``.
- **Add a phase**: register it in ``PhaseName`` (``tactics/stages/phases.py``), name it in its tools' ``ToolDef`` and in
  ``GotoPhase`` (``tactics/wire.py``), and add its guide at ``plugin/tactics/prompt/phases/<id>.md``.
- **Add a default stage**: add it to ``Stage`` and ``RunDefaults`` (``wire.py``) and to
  ``Session.run_defaults``. End mutating defaults with ``self.bump()``.
- **Add a packet**: add ``packets.<key>`` in ``plugin/tactics/plugin.yaml`` (typically via ``extends``) and any prompt
  overlays; inspect rendered prompts with ``python -m hpcagent_bench.prompt_build --packet <key> --show``.
- **Add a user move**: drop ``<kind>/move.py`` into a ``TACTICS_CATALOGUE`` directory
  (:doc:`user-moves`).
- **Add a subagent**: add ``plugin/tactics/agents/<name>.md`` and list it under the packet's ``agents``.
- **Add a kernel hint / compiler variant**: edit ``tactics/stages/feedback.py`` (``hints``) or
  ``tactics/stages/variants.py`` (``VARIANTS_BY_DEVICE``).
- **Add a reference solution**: add ``reference_solutions/<kernel>.py``
  (`guide <https://github.com/spcl/tactics/blob/main/reference_solutions/README.md>`__).

Dependencies
------------

Tactics depends on PyPI releases of ``dace-extended``, ``dace-relayout``, ``fp-arena``, and ``hpcagent-bench``
(:doc:`packages`). CI's ``bench-plugin`` job verifies the plugin against the pinned bench release tag.
