<!-- Copyright 2021-2026 ETH Zurich and the Tactics authors. -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# Phases

[Docs](README.md) · [Stages](stages.md)

The agent works on a program in phases, owned by Tactics. The canonical parallel form runs once when the session
starts, then:

| Phase | What the agent does | Default when the agent skips it |
|---|---|---|
| `structured` | moves on the whole program: fusion, tiling, layouts, precision | the default moves |
| `scopes` | which parts become kernels, where they run, their schedules | the default scopes and placement |
| `schedule` | GPU streams and syncs, only with `TACTICS_SYNC_MODE=manual` | DaCe's streams and syncs |
| `scoped` | moves inside kernels: vectorization, staging, library implementations, FP flags | nothing |
| `kernels` | each kernel's code, one kernel at a time | finalize builds every kernel |

`TACTICS_AGENT_PHASES` in a packet's `env` names the phases its agent runs. The server refuses a tool outside its
phase. [moves.md](moves.md) names the phase of every move kind.

## Moving between phases

- `advance_phase` goes to the agent's next phase, running the defaults of the phases between. Its answer carries a
  summary of the phase left and the next phase's guide.
- `undo_phase` takes the current phase back. `return_to_phase` undoes until a named phase.
- `rollback` takes back changes of the current phase only.

## Batched and tuned moves

- `apply_moves` applies a short list of moves all or nothing, and by default checks the result once against the
  reference. If it is wrong, it finds the first wrong move.
- `tune_move` tries a tiling, vectorization or GPU block move at a few sizes, times each and keeps the fastest
  correct one when it beats the program.

## Scopes

`apply_scope_move` places kernels (`run-on-cpu`, `run-on-gpu`, and the persistent forms that merge consecutive
kernels into one). `finalize_scope` ends the phase: unplaced kernels get their default device and the GPU copies move
into the program.

## Schedule (manual sync only)

Moves assign GPU streams, insert or remove syncs, and mark doalls `nowait`. Each is an assumed move and needs a
`because`. A happens-before checker refuses what it proves racy, and each applied move is stress-run against the
serial schedule.

## Kernels: one kernel in focus

`list_kernels` lists them. `focus_kernel` opens one, with its source files and a read-only contract. `write_kernel`
replaces its source, checks it against the oracle and links it when it matches. `time_kernel` times it. `done_kernel`
closes it and names the next one.

## Missed moves

Packets with `request_transformation` ask, when the agent leaves the moves behind, which transformations no move
offered ([design](design/transformation-requests.md)).

## Study overlays

A study setup under `plugin/tactics/studies/` replaces the phase guides (`TACTICS_PHASE_GUIDES`) and tool texts
(`TACTICS_TOOL_TEXTS`) through its packet's `env`.
