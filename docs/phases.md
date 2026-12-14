<!-- Copyright 2021-2026 ETH Zurich and the Tactics authors. -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# Phases owned by Tactics

[Docs](README.md) · [Stages](stages.md)

Status: built (2026-11-18).

## Goal

The agent works on a program in phases. Tactics owns them: nothing of Tactics lives in HPCAgent-Bench, whose
generic `[phases]` feature Tactics no longer uses. The canonical parallel form runs once when the session starts;
then:

| Phase | What the agent does | Default when the agent does not run it |
|---|---|---|
| `structured` | moves on the whole program: fusion, tiling, layouts, array precision | the default moves |
| `scopes` | which parts become kernels, where they run, their schedules | the default scopes |
| `scoped` | moves inside the kernels: vectorization, staging, library implementations, floating-point flags | nothing |
| `kernels` | each kernel's code and its compiler configuration | nothing (finalize builds every kernel) |

Leaving `scopes`, whoever runs it, places every kernel: what no scope covers gets its default scope first.

## Tools

- `advance_phase`: leave the phase for the agent's next one; the phases between run their defaults. The answer names
  the new phase, what ran on the way, and carries the new phase's guide.
- `undo_phase`: take the current phase back completely, with the defaults run on the way into it; the agent is in the
  previous phase with the program as it left it. Refused in the agent's first phase (the canonical form runs once).
- `return_to_phase phase=<p>`: `undo_phase` until phase `p`, for instance after a score.

The names differ from the bench's own `next_phase` tool, which the agent's tool registry already holds.

## Moves of the phases (P5, P6)

- `apply_moves moves=[...]`: several moves in order, all or nothing; by default the final program is built and run
  once at the smallest preset against the reference (`verify=batch`). If it is wrong, earlier prefixes find the first
  wrong move. `verify=each` checks every prefix; `verify=none` checks nothing. The answer names the first move refused
  or wrong, its substep (`apply` or `check`) and why; each applied move stays its own change for `rollback`.
- In `scopes`, `apply_scope_move` places kernels: `run-on-cpu`, `run-on-gpu` (labels: the kernels), and
  `run-on-cpu-persistent`, `run-on-gpu-persistent`, which merge consecutive kernels into one (their scopes unset and
  set again as one) and run its longest run of blocks with doalls as one persistent kernel (MegakernelLoops). Each is
  one change for `rollback`. The `place` tool is gone; leaving `scopes` still places what the agent did not.

- Layouts and precision (P9): `relayout` and `change-precision` change the whole program and refuse a `scope`, so
  they are moves of `structured`; `set-fp-mode` names its kernel (`scope`), so it is a move of `scoped`. The gate
  below places them; no list says it twice.
- `finalize_scope` (P7) ends the work of `scopes`: what no run-on move placed gets its default device and the GPU
  kernels' copies move into the program; the scopes guide asks for `get_performance` only after it. Inside a doall,
  `set-library-implementation` offers no device library (P7b). `copy-to-tma` moves a staged kernel's tiles with the TMA unit
  (DaCe's `MemoryEngineBulk`); `set-pipeline-depth` sets a kernel loop's
  `pipeline_depth`, which code generation lowers (`LowerMultipleBuffering`), as it inserts the block syncs.

## The kernels phase: one kernel in focus

The agent edits one kernel at a time; five verbs work around the kernel in focus:

| Tool | Does | Answer |
|---|---|---|
| `list_kernels` | every kernel with its device, arguments, status (`untouched`, `edited`, `done`) and last time | the kernels |
| `focus_kernel name=<k>` | makes `k` the only kernel the agent works on (reopens a done one) | its files: one per translation unit (`<k>.cpp`, or the host unit and `<k>_device.<cu|hip>`), and the read-only `<k>.contract.md` with the entry, the arguments, the oracle tolerance and what may change |
| `write_kernel files={...}` | replaces units of the kernel in focus by file name, checks them against its oracle, links them when they match | the outcome, the time before (measured first when nothing measured it) and after, the kernels not done |
| `time_kernel` | times the kernel in focus as it stands, as `write_kernel` times a source | the time |
| `done_kernel` | marks the kernel in focus done and clears the focus | the next untouched kernel and the kernels not done |

`write_kernel`, `time_kernel` and `done_kernel` refuse without a focus. Leaving the phase, in either direction, clears
the focus, the done marks and the times.

## Missed moves before the kernels phase

The step from `scoped` into `kernels` leaves the moves behind, so it asks which transformations no move offered. With
`TACTICS_REQUESTS_AT=kernels` (arm 4, `tactics-full`), `advance_phase` is refused with that question until the agent,
since entering `scoped`, called `request_transformation` or passes `no_requests="<one line why>"`. The journal keeps
the reason and each recorded request, so a session rebuilt from it does not ask again. Any other packet that offers `request_transformation` ends the answer of that step with one line asking
for the missed moves. No other phase change asks.

## Study overlays

A study (`plugin/tactics/studies/tactics-phases/<arm>/`) sets `TACTICS_PHASE_GUIDES` (a folder of `<phase>.md`) and
`TACTICS_TOOL_TEXTS` (a TOML of tool descriptions) in its packet's `env`. A packet's `env` reaches the judge only in
each call's `params._meta` (`[judge_mcp] meta` in plugin.toml): a phase tool's answer carries the guide from the
call's folder, and a folder without a guide of the phase reached is an error. The bench sends no `_meta` with
`tools/list`, so the judge lists the tool texts of its own environment's `TACTICS_TOOL_TEXTS` and refuses a call whose
packet names another file (a fused job, whose judge serves several setups, cannot use per-packet tool texts).

## Mechanism

- The session keeps the phase and, for every phase the agent left, the program as it left it (`Session.saved()`,
  the checkpoint `rollback` uses), taken before the defaults of the way out run. `undo_phase` restores it. Rollback
  takes back changes of the current phase only: leaving or undoing a phase clears its history.
- `TACTICS_AGENT_PHASES` in a packet's `env` names the phases the agent runs (unset: all); every call carries it,
  and the route fixes it at the episode's first call, as it does for the switched-off move families.
- The server refuses a tool outside its phases (`server.TOOL_PHASES`, the same table `wire.py` labels each tool with):
  moves on the program in `structured`, moves with a `scope` in `scoped`, placement and schedule kinds in `scopes`.
  A journal's repeat is not gated: it passed the gate when the agent made it.
- Each packet's prompt carries the guide of its agent's first phase (`plugin/tactics/prompt/phase-<phase>.yaml`);
  the phase tools' answers carry the guide of the phase they reach (`plugin/tactics/prompt/phases/<phase>.md`).

## Context management (P3)

Leaving a phase (`advance_phase`) answers a `summary` of it: the moves the agent applied there (kind, labels, kernel)
and the kernels with their devices as leaving made them, so the agent can keep the summary instead of the answers it
read in that phase. The exit checkpoints stay the seam for anything more (which answers a harness drops).
