<!-- Copyright 2021-2026 ETH Zurich and the Tactics authors. -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->

# How Tactics is built and how to extend it

[Overview](../README.md). What each stage decides is in [stages.md](stages.md); the tree the agent reads is in
[ir.md](ir.md), and what an episode's record holds in [plugin-record.md](plugin-record.md). Tactics' own phases
are in [phases.md](phases.md), every move kind in [moves.md](moves.md), and how a move answers with the subtree it rewrote in
[subtree-answers.md](subtree-answers.md). This page is the map of the code: the layers, the phases an agent walks through, and where to add a
move, a tool, a phase or a packet. Features that are designed and not yet built have one page each in
[design/](design/README.md).

## The layers

Calls go down this list. `tactics` never imports the bench at module level; only `tactics_bench` and the plugin's
judge route do.

| Layer | Where | Holds |
|---|---|---|
| Agent tools | `plugin/tactics/plugin.toml` `[judge_mcp]`, `plugin/tactics/mcp_endpoint.py`, `plugin/tactics/tools/tactics.py` | The bench's MCP server lists `POST /tactics/mcp` and serves its tools; only `submit`, `score` and `profile` have agent-side wrappers. The agent image has no DaCe. |
| Tool table | `tactics/wire.py` | Each tool's phase, arguments, description and effect. Pure pydantic, read by the judge's plugin route and the standalone MCP server. |
| Judge route | `plugin/tactics/routes/tactics.py` | One session process per episode and kernel, one call at a time. |
| Session process | `tactics/server.py` | A `Session` in its own process; `CALLS` maps each tool to a session call and closes tools by state. |
| Session | `tactics/session.py` | The one API over the stages, used by agents, humans and the reference driver. Owns the SDFG. |
| Stages | `tactics/stages/` | The seven stages, one module each (`canonicalize`, `moves`, `scopes`, `placement`, `kernel`, `variants`, `feedback`); `finalize` assembles the submission library and `performance` measures a copy. The move helpers live beside them: `expand`, `layout`, `lib_motion`, `precision`, `sinking`, `snapshot`, `vectorize` (one move kind each), `authored` (with `gate` and `requests`) for the requested-move catalogue, `families` for the on/off switch, and `phases` for the agent phases. |
| IR helpers | `tactics/ir/` | The structure tree ([ir.md](ir.md)): rows and labels (`names`, `introspect`), bodies as Python (`emit_python`) or C (`emit_c`); outlining (`extract`), kernel dependencies (`depends`). |
| Build | `tactics/build/` | Toolchains, flags, the timing arena, SDFG build settings. |
| Corpus | `tactics/corpus/` | Bench kernels as DaCe programs, and the Python oracle a kernel is checked against. |
| Bench columns | `tactics_bench/` | `tactics_reference`, `tactics_default` and `tactics_cpf_nowave` (no LLM: reference moves, the default moves on every kernel, or no moves on the canonical form without wavefronts), and `tactics_stub` and `tactics_two_stage` (CI stand-ins for an agent; the second walks every phase). `[ci]` in `plugin.toml` runs all five in the bench's CI, the second on `tactics-two-stage`. |

A session starts from `server.start()`, which canonicalizes the program. Every stage has a default, so a run needs no
agent. `Session.trial()` copies a session for work that must not stick: `performance` and `finalize` both run on one,
so reading a time or taking a score never changes the program.

## The phases

Tactics owns its phases ([phases.md](phases.md)): the canonical parallel form runs once when the session starts,
then the agent works through four phases in order (table there).

The packets (`tactics`, `tactics-full` also `tactics-two-stage`, `tactics-subagents`, `tactics-requests`,
`tactics-llvm`, `tactics-mlir`, `tactics-passes`) narrow the tools to the phases their agent runs; see `[packets.*]`
in `plugin/tactics/plugin.toml` and the phases in [phases.md](phases.md).

The subagent file lists no `tools` on purpose: the harnesses name tools differently, and the closing rules hold for
every caller of the route. The agent focuses each kernel before it starts that kernel's subagent; a
session has one focus, so of two subagents at once only the one on the kernel in focus can change it.
Every packet narrows the built-in tools to `Read`, so the agent reads its prompt files and has no shell or editor on any
harness that takes the packet: `claude`, `anthropic` and `openai`.

## How to extend it

**A move.** In `tactics/stages/moves.py`: add the kind to `MOVE_SHAPES` with the row types it takes, a planner to
`PLANNERS` that returns a `Rewrite` or the reason it is illegal, candidate rows to `CANDIDATES`, and the transformation
and its effect to the table `move_kinds` reads, its arguments to `MOVE_ARGS`, and its family, legality and any inverse
to `tactics/stages/families.py`. A planner mutates nothing; only `Rewrite.commit` does. Use an existing DaCe
transformation for the rewrite. Then run `python scripts/gen_moves_doc.py`, which regenerates `docs/moves.md` and
the skill pages the prompts carry (`plugin/tactics/prompt/skill/`), each with the move kinds of its families.

**A tool.** Add a `ToolDef` to `TOOLS` in `wire.py` with its phase, arguments and `Effect`, then the session call to
`CALLS` in `server.py`. Add it to `TIMED` if its answer should carry performance. List it under its phase in
`plugin.toml`, or under a packet's `tools` for `Phase.ANY`. `tests/test_bench_plugin.py` checks that the three agree and
that the call takes the tool's arguments.

**A closing rule.** Wrap the call in `until(closed, why, call)` in `server.py`, so the session API stays free for humans
and reference solutions. Put state that outlives a call on `Session`, and add it to `trial()` if a copy needs it.

**A phase.** Name it in `PhaseName` (`tactics/stages/phases.py`), its tools' phases in `TOOL_PHASES`
(`tactics/server.py`) and `Phase` (`tactics/wire.py`). The prompt of an agent phase lives in
`plugin/tactics/prompt/phases/<id>.md`, carried by the phase tools' answers.

**A default stage.** Add the literal to `Stage` in `session.py` and to `RunDefaults` in `wire.py`, and the case to
`Session.run_defaults`. A default that changes the program ends in `self.bump()`, which retires labels and drops
what depends on the old program.

**A packet.** Add `[packets.<key>]` to `plugin.toml`, usually with `extends`: tables merge key by key, lists replace.
Prompt changes go in an overlay YAML listed under `overlays`; check the result with
`python -m hpcagent_bench.prompt_build --packet <key> --show`, run from a bench checkout.

**A user move.** A folder `<kind>/move.py` in a catalogue that `TACTICS_CATALOGUE` names, loaded without code changes:
[user-moves.md](user-moves.md).

**A subagent.** Add `plugin/tactics/agents/<name>.md` with `name` and `description` frontmatter and name it in a
packet's `agents`. Its body is its whole system prompt, so it says what the tools do and where it stops.

**A kernel hint.** `tactics/stages/feedback.py`: `hints` turns one kernel's evidence into ranked lines, failures
first. `report` keeps the top lines, which `performance` returns.

**A compiler configuration.** `tactics/stages/variants.py`: `VARIANTS_BY_DEVICE` lists the sweep per device. The
sweep verifies every variant against the oracle, so a wrong one loses by itself.

**A reference solution.** Add `reference_solutions/<kernel>.py` with `solve(s, ctx)`; see that folder's
[README](../reference_solutions/README.md).

## Pins

Tactics installs the bench, DaCe extended, dace-relayout and FP-Arena from PyPI; a new release of one of them reaches
tactics as a pin-bump PR that merges on green CI. CI's bench-plugin job runs the plugin's `[ci]` episodes in a
checkout of the bench release tag.
