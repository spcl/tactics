<!-- Copyright 2021-2026 ETH Zurich and the Tactics authors. -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->

# How Tactics is built and how to extend it

[Overview](../README.md) · [stages](stages.md) · [IR](ir.md) · [phases](phases.md) · [moves](moves.md) ·
[episode record](plugin-record.md) · [designs not yet built](design/README.md)

## The layers

Calls go down this list. `tactics` never imports the bench at module level.

| Layer | Where | Holds |
|---|---|---|
| Agent tools | `plugin/tactics/` | the bench plugin: tools, judge route, prompts, packets |
| Tool table | `tactics/wire.py` | each tool's phase, arguments, description and effect |
| Session process | `tactics/server.py` | one `Session` per episode and kernel, one call at a time |
| Session | `tactics/session.py` | the one API over the stages, used by agents, humans and reference solutions |
| Stages | `tactics/stages/` | one module per stage, plus one per move family |
| IR helpers | `tactics/ir/` | the structure tree, emitters, outlining, kernel dependencies |
| Build | `tactics/build/` | toolchains, flags, timing, SDFG build settings |
| Corpus | `tactics/corpus/` | bench kernels as DaCe programs and their Python oracles |
| Bench columns | `tactics_bench/` | no-LLM baselines and CI stand-ins for an agent |

`Session.trial()` copies a session for work that must not stick, so measuring never changes the program.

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
