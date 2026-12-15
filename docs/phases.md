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
| `schedule` | only with `TACTICS_SYNC_MODE=manual`: GPU streams, host waits, the barriers of persistent kernels | DaCe's streams and syncs |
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

[moves.md](moves.md) names the phase of every move kind.

- `apply_moves moves=[...]`: 1 to 8 moves in order, all or nothing; by default the final program is built and run
  once at the smallest preset against the reference (`verify=batch`). If it is wrong, earlier prefixes find the first
  wrong move. `verify=each` checks every prefix; `verify=none` checks nothing. The answer names the first move refused
  or wrong, its substep (`apply` or `check`), why, and the refused move's class; each applied move stays its own
  change for `rollback`, which reaches all 8. In `scoped` every move names its kernel (`scope`), as `apply_move`
  takes it. Only a contract refusal (`ValueError`, `InvalidSDFGError`) or a wrong result refuses the batch: any other
  error, and a check that cannot build or run the program, takes the batch back and answers as the call's error.
  The reference the check compares with is computed once per session.
- `tune_move kind=... labels=[...] values=[[...], ...]`: a tiling, `vectorize-doall` or `set-schedule-gpu` at up to
  4 sizes, each applied, timed at the full sizes (as `get_performance measure=full`) and taken back. The fastest
  correct size more than 3% faster than the program is kept, and the answer carries the rewritten subtree. A size
  that fails validation is reported `illegal` and the others still run. The agent's rollbacks and the labels are as
  if only the kept size had been applied, so a resumed session replays to the same labels.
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

## Streams and synchronization (`schedule`)

`TACTICS_SYNC_MODE` in a packet's `env` chooses how streams and syncs are made; like `TACTICS_AGENT_PHASES`, every
call carries it and the route fixes it at the episode's first call. `auto` (unset) is DaCe's scheduler: every GPU
kernel on stream 0, a host wait before every host read, a grid barrier between every two stages of a persistent
kernel, and no `schedule` phase, tool or move. `manual` adds the phase `schedule` between `scopes` and `scoped`
(`tactics/stages/schedule.py`); a packet that does not name it among its agent's phases passes it with the `auto`
defaults. Only the packet `tactics-full-manual-sync` sets `manual` and serves the two schedule tools. Its moves work on GPU kernels and on CPU kernels with a persistent run only.

- `list_schedule_moves` and `apply_schedule_move`: `assign-stream` (a GPU doall's component of its state on stream 0
  to 3, DaCe's `gpu_stream_id`), `insert-sync` (`stream` or `device`: a `Sync` library node after an edge leaving GPU
  work, its stream connector left to `GPUStreamWiring`; `grid`: a barrier state between two stages of a persistent
  kernel), `remove-sync`, `mark-nowait` (a `CPU_Multicore` doall in a `CPU_Persistent` team). The labels are those of
  the kernel's scheduled body, the SDFG its unit is rendered from: the session keeps each move as an edit and applies
  the edits again, in order, every time the kernel is built. An edit records what its label stood for; a later move
  that changes the kernel so that an edit no longer applies, or its body races, is refused on that call and names
  the edit (`Session.check_schedule`, run by `Session.recorded`).
- The four moves are assumed moves (`ASSUMED_KINDS`): each needs a non-empty `because` saying why the ordering stays
  correct, refused when empty. The journal keeps it and the answer shows it as `assumes: <because>`. The checker
  below still refuses what it proves wrong.
- `check_happens_before(sdfg)` runs after every move and before every build of the manual mode. Two accesses of one
  array (one a write) by GPU work on two streams, or by stream-`s` work (`s` > 0) and the host, need a sync of the
  first's stream (or the device) on a path between them, and GPU work no sync drains in its state must not touch
  what another stream or the host touches in a state that can run after it (DaCe's `StateReachability`), the same
  state again in a loop included. In a persistent body, two stages touching one array need a grid barrier (or an
  `omp for` without `nowait`) between them, the wrap into the next loop iteration included. A `nowait` doall may share
  an array with work after it in its stage (it reads what the doall writes, or writes what the doall reads or
  writes) only at distance zero: a doall of the same range, both static, each touching the array at one element, the
  same one at the same iteration. Anything else is refused. A refusal names the edge and the arrays.
- `verify stress` (the default): the program with the schedule runs `STRESS_RUNS` (5, `tactics/wire.py`) times at
  the small check sizes, and each run's outputs must match the serial schedule's (no schedule move). The serial
  schedule runs twice. When its two runs agree bit for bit, each scheduled run must match bit for bit (`bitwise`).
  When they differ, as a non-associative reduction or an atomic makes them, each scheduled run must match the first
  serial run within the task's oracle tolerance (`tolerance`), and a task without one refuses the move. The answer of
  an applied move names the comparison. Both trials build every kernel afresh. The serial runs are kept on the
  session per program version, persistent kernels, check sizes, check inputs and agent-written kernel sources. A
  journal's repeat checks nothing.
- The GPU and persistent barrier rules are DaCe's own (`GridSyncPlacer`'s conflict rule, the per-component stream
  scheduler); MegakernelLoops already drops the implicit barrier of every doall no node of its stage reads, so
  `mark-nowait` meets only doalls read in their own stage.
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
`TACTICS_REQUESTS_AT=kernels` (only `tactics-full-manual-sync`; no tactics-phases arm sets it), `advance_phase` is refused with that question until the agent,
since entering `scoped`, called `request_transformation` or passes `no_requests="<one line why>"`. The journal keeps
the reason and each recorded request, so a session rebuilt from it does not ask again. Any other packet that offers `request_transformation` ends the answer of that step with one line asking
for the missed moves. No other phase change asks.

## Study overlays

A study setup (`plugin/tactics/studies/tactics-phases/<setup>/`) sets `TACTICS_PHASE_GUIDES` (a folder of `<phase>.md`) and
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
