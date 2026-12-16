<!-- Copyright 2021-2026 ETH Zurich and the Tactics authors. -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->

# Changelog

## Unreleased

### Added

- **`specialize-symbol`**: an assumed move (family `specialize`, arguments `symbol`, `value`, required `because`) that fixes one scalar argument or free symbol to one value and keeps no body for any other. It reuses DaCe's `specialize_variant`, the path `propagate-config` bakes its variants with, and is refused before any change without `because`, for a name that is no argument or symbol, for a container the program writes, and once the program has kernels.

### Fixed

- **A compiler that fails its probe is probed once**: toolchain discovery (`discover_cuda_toolchains`,
  `discover_hip_toolchains`) is cached per `PATH`. A failed probe raised past the probe's cache, so a judge image whose
  pip `nvcc` cannot link `cudart` ran the probe link again for every kernel build (56 times for ICON VT on GH200).
- **`compress-indices` no longer narrows a nested SDFG's own array that shares the name**: the body was renamed with a word-boundary text patch over code strings, connectors and every nested SDFG, so a local array of a nested SDFG named like a narrowed one was renamed and narrowed as well and its values wrapped. The clone is renamed with DaCe's `replace_dict` (memlets, access nodes, interstate edges, loop headers, conditional guards) and only the nested descriptors a narrowed array feeds change their type.
- **`compress-indices` and `compress-indices-assumed` are refused once the program has kernels**: on a GPU target the move applied after the scopes and the offload rewrote host arrays the device kernels do not read, and the program faulted on the device. The refusal names the way back (`rewind`). A device array is no candidate, since the narrowed body and its range check run on the host.
- **No `copy-to-tma` on HIP**: the TMA unit is NVIDIA's, so `copy-to-tma` is a CUDA-only kind (`CUDA_ONLY`). A session on the HIP backend lists neither the kind nor its moves, and the generated skill pages, which describe HIP, no longer name it.
- **Accumulation fallback matches the bench**: a writer `accumulation_lengths` cannot count takes the element count of the largest input array, as the bench's `largest_input_extent` does. It also counted the outputs and scratch, which gave a looser floor than the bench's grade.

### Changed

- **Default scopes: every top-level parallel map is a kernel, wherever it sits**: the default scopes descend every
  conditional and loop, and each top-level parallel map becomes its own kernel; the conditions and the loops around it
  stay in the program on the host. Only a loop holding no parallel map is taken whole, as one sequential kernel. A
  conditional whose branch nested another conditional was taken whole before, so `propagate-config`, which wraps the
  program in one conditional, made all of ICON velocity_tendencies one sequential kernel on the CPU and nothing ran on
  the GPU. It now places 56 kernels, all on the GPU, with no device-to-host copy between them. The open-depth rule
  (`OPEN_DEPTH`, `opened`, `open_block`, `block_units`, `parallel_maps`) is gone.
- **Loops are lifted by DaCe's `ParallelizeLoops`**: the ICON VT recipe and the blocked-FP preparation no longer call `LoopToMap` directly. The recipe states its `permissive` mode through the pass and names every loop it keeps with DaCe's refusal in its step detail, and both log the refusals. The inlined nested-SDFG emitter emits `break` for a return itself instead of rewriting the emitted `return` lines.
- **dace-relayout 0.5.0**: Tactics needs `dace-relayout>=0.5.0`. Tactics uses no `keep_layout`, so the new kept-node cast refusal does not reach its cast callback.
- **`get_performance` takes `measure=correctness|half|full`** (breaking, was `timing=check|fast|full`): one `MeasureData` type is the field's spelling in the wire, server, session, plugin prompts, skill pages, tool texts and docs, and the old spelling is refused. The `fast` names became `half` (`MEASURE_*`, `HalfBundle`, `half_data`, `half_availability`, `Session.fastest_half`). The half bundle's draw and reference are made once per session (`Session.half_draw`), as the check bundle's already were, so a program change redraws only the closure arrays.
- **The half measure scales sizes with the bench's `scaled_sizes`**: Tactics' own halving (`half_preset_sizes`, `halving_refusal`) and the `params_override` plumbing of `bench_data` are gone. `half_sizes` calls `numerical_oracle.scaled_sizes(spec, rung, 0.5)` and the bench draws the data through `Benchmark.get_data(sizes=)`. When the bench refuses a kernel, the half measure is refused with the bench's reason and never falls back to full. The bench keeps config knobs and declared trip counts at the rung's value, so Tactics' trip-count guard on the bundle was dropped with the halving.
- **Direct imports declared, floors at the newest releases**: every third-party package imported by `tactics/`, `tactics_bench/` and `plugin/` is a declared dependency (tests and scripts in the dev group), with floors at the newest PyPI releases. Sets are `OrderedSet`, reachability uses networkx, and the `bench-plugin` CI job tests the bench plugin episodes against the bench version the `bench` extra resolves to.
- **Guard-hoist trial on a state copy**: `plan_map_if` tries `MoveMapInvariantIfUp` on a copy of the doall's state when that state belongs to the program itself, and on a copy of the whole program only for a nested state, since an enclosing scope can decide it.
- **`compress-indices` takes a list and checks once**: it takes `containers` (integer index arrays only, one `dtype`) and keeps two bodies, the program as it was and a clone reading the arrays narrowed. A range check on the first call, the bench's untimed warmup, picks the body and the choice persists across calls in persistent scalars. The check runs again only when an array's extent changes, so an array of the same extent that holds new values later is not checked (the bench keeps structural arrays fixed). A float array is refused with its reason. The conversion still runs on every call in the narrowed body until the bench has `constant_inputs`. The `guard` argument is gone from the move, the wire and the replay.
- **`compress-indices-assumed`**: a second kind, in the `specialize` family and labelled assumed, narrows the same arrays with no check and one body. It needs a non-empty `because` and is refused before anything changes without one.
- **`propagate-config` takes a list of values per name**: `config_values` is `{name: [values]}` (was `{name: value}`). The program runs the body specialized for each combination of the listed values and the original body for any other. The single-value form is gone: pass `[value]`.

### Removed

- **Dead abort path**: `fold_index_accesses`, `append_abort_check`, `ensure_check_state`, `IndexConstraint`, the `_compression_precondition_check` state and skip prefix, and the symbolic-guard path are deleted. `fold_index_accesses` had no caller outside its own test.

## 0.2.4 (2026-12-16)

### Fixed

- **The GPU study arms read right on CUDA**: the `gpu` and `full-gpu` tactics-phases guides and tool texts named HIP and `.hip` alone, so a CUDA agent (GH200) read unit names its kernels never have. They now say "CUDA or HIP" and `.cu` or `.hip`, and a test checks that no study text names one GPU backend alone. A second test checks that `tactics-gpu` and `tactics-full` resolve the same tools and environment for `hip` and `cuda`.
- **Unit CI runs its tests again**: mypy rejected two `OrderedSet.update` calls given a generator in `tests/test_bench_plugin.py`, so the v0.2.3 unit job stopped before pytest.
- **The ICON layout example runs with relayout 0.5.0**: relayout's wheel ships no corpus since 0.5.0, so `examples/icon_vt_layout_precision.py` failed to import `relayout.corpus.icon_one_loop`. The kernel now sits beside the example (`examples/icon_one_loop.py`). `OrderedSet([])` replaces a bare `OrderedSet()` pyright refused in `tests/test_bench_plugin.py`.

## 0.2.3 (2026-12-15)

### Fixed

- **`apply_scope_move` names the agent's phases**: an agent that never runs the scoped phase (arm 3, structured and scopes) and calls `apply_scope_move` with a kernel kind is told the phases it runs, instead of being sent to the phase scoped.
- **One spawned child per GPU setting**: inside `one_spawned_child`, a call whose `gpu` differs from the call that started the shared child raises instead of running without (or with) the offload environment.
- **Agent bind allowlist test reads imports with `ast`**: it sees lazy imports, `from hpcagent_bench_plugins.tactics import <module>` and `import` forms, in the tools and in every `agent_paths` module.

### Changed

- **Bench 1.1.7, dace-extended 1.1.13**: the `bench` extra needs `hpcagent-bench` and `hpcagent-agent` `>=1.1.7`, Tactics needs `dace-extended>=1.1.13`, and CI checks out bench `v1.1.7`.
- **No unused skill page**: the `all-moves` page, which no packet carried, is no longer generated; the move-catalog test reads the source page.
- **Docstrings**: `offload_env` says it mirrors the bench's graded child (no vendor, as the bench's graders call it) and needs the `bench` extra; `hip_base_flags` says a build without a visible GPU needs `HPCAGENT_BENCH_GFX`.

## 0.2.2 (2026-12-15)

### Fixed

- **Every agent reads only the skill page built for its phases**: the packets no longer offer the source skill page as a skill file (it moved from `plugin/tactics/skills/tactics/SKILL.md` to `plugin/tactics/prompt/skill-source.md`, the generator's source). The source page was the same for every packet, so a structured-only CPU agent (`tactics-cpu-structured`) could read GPU text and scopes-phase kinds its session never offers. Each packet's prompt still carries its generated page, and no setup, `*` included, is offered the source page.

### Changed

- **Bench 1.1.6**: the `bench` extra needs `hpcagent-bench` and `hpcagent-agent` `>=1.1.6`, and CI checks out bench `v1.1.6`. Bench 1.1.6 renders a setup's prompt facts with the setup's packet, so the tactics-phases study overlays (`task: set: tactics`) apply at submit instead of failing with "the prompt has no blocks ['tactics']".

## 0.2.1 (2026-12-15)

### Fixed

- **Phase filter gates the move tools**: `apply_move`, `apply_moves` (each move) and `tune_move` refuse a kind of a phase the agent does not run (`run-on-cpu` and `persistent-kernel` in arm 2), naming the kind and the agent's phases. The `hip_base_flags` GFX probe (`rocminfo`) runs once per process. A spawned child gets the offload environment only on a GPU target and reads it before the seal. The `bench` extra needs `hpcagent-bench` and `hpcagent-agent` `>=1.1.5` (experiment `TACTICS_*` settings reach the agent), and Tactics needs `dace-extended>=1.1.12`.
- **Agent containers bind the plugin module the tools import**: `plugin.toml` names `answers.py` in `agent_paths`, which the bench's fail-closed agent bind allowlist (1.1.5) requires; a test checks that `agent_paths` names every plugin module the agent-side tools import.
- **Finalize in the ROCm judge**: `pause_openmp_pools` tells LLVM libomp from GNU libgomp by the `__kmpc_fork_call` symbol under any soname, so the ROCm image's libomp mapped as `libgomp.so.1` no longer fails every finalize with "omp_pause_resource_all(soft) failed".
- **First builds keyed on persistent blocks**: `FirstBuildKey` carries the kernel's sorted persistent blocks, so two kernels that differ only there no longer share a first build.
- **GPU kernels measured and built as the bench grades them**: device timings, the spawned build and the HIP flags follow the bench's scoring on MI300A.
- **hipcc register and spill hints**: HIP kernels get AMD resource remarks, and a spill names its unit per vendor ("80 bytes", "7 registers").
- **`list_moves` filters**: `kind`, `scope` and `labels` reach `Session.list_moves` by name, so a filtered call no longer fails.

### Changed

- **tactics-phases arms 2 to 4 differ only by phases and tools**: every study packet (`tactics-cpu-structured`, `tactics-gpu`, `tactics-cpu-offload`) carries the prefer-moves sentence, and `tactics-full` no longer sets `TACTICS_REQUESTS_AT=kernels` (the step into kernels ends with the missed-move question instead). The CPU packets take a skill page without the `GPU_ONLY` kinds, and `list_move_kinds`, `list_moves` and the skill pages list only the kinds of the phases the agent runs (`tactics.server.kind_phases`, `kinds_offered`): arm 2 is offered no kind of scopes or scoped, and `docs/moves.md` names `set-schedule-*` and `persistent-kernel` as scopes-phase kinds, as the server applies them. The study overlays of arms 2 to 4 name only the arm's phases in the `Tactics` block, explain each of them up front (`structured`, `scopes`, `scoped`, `kernels` as the arm runs them) and, for arms 2 and 3, send code without the `write_kernel` exception.

- **Every packet's skill page and prefer-moves text follow its own settings**: `tactics` and `tactics-requests` (structured phase only) take a `structured` page and `tactics-cpu-offload` a page without the scoped kinds, so each packet's page names the kinds `kinds_offered` gives its phases, families and target (tested for every packet of `plugin.toml`). The packets without kernel tools take `prefer-moves-no-kernels.yaml`, without the sentence on editing kernel code. The page generator drops only the unoffered kinds of a table row (the row only when it names no offered kind), and the CPU pages carry no GPU or device library text (`<!-- gpu-only -->` spans of the skill page).

- **Kernels render from the unspecialized canonical parallel form**: stage 5 finalizes each kernel with DaCe's
  `finalize_for_target(..., specialize=False)` (and `offload_to_gpu(..., specialize=False)` on the GPU): top-level maps
  parallel, nested maps sequential, a scatter an atomic update, DaCe's default thread block. No CPU or GPU
  specialization pass runs, so the moves (wavefront skew included) are a kernel's only rewrites.

## 0.2.0 (2026-12-14)

### Added

- **Packet `tactics-cpu-offload`** (tactics-phases Arm 2): structured moves, then the CPU scopes (kernels, `run-on-cpu` and its persistent form, schedules), precision moves off; no moves inside kernels and no kernel tools. A test pins the tools, phases and switched-off families of every experiment packet.
- **Kernel phase around one focused kernel**: `focus_kernel` answers the kernel's files (one per translation unit) and a read-only `<kernel>.contract.md` (entry, arguments, oracle tolerance, what may change); `write_kernel files={...}` answers the time before and after and the kernels left; new `time_kernel` (times the kernel in focus as it stands) and `done_kernel` (closes it, names the next untouched kernel); `list_kernels` adds each kernel's status and last time. `write_kernel`, `time_kernel` and `done_kernel` refuse without a focus.
- **Transformation requests before the kernels phase** (tactics-phases Arm 4): `tactics-full` sets `TACTICS_REQUESTS_AT=kernels` and offers `request_transformation`; `advance_phase` from `scoped` into `kernels` asks which transformations no move offered until the agent sends a request or `no_requests="<why>"`, which the journal keeps. `tactics-cpu-structured`, `tactics-gpu` and `tactics-cpu-offload` offer `request_transformation` too, its text in every study overlay. `tactics-subagents` (tactics-full with kernel subagents) asks the same, and `tactics-full-no-moves` keeps its tools and asks nothing. Other packets with `request_transformation` end the step into `kernels` with one missed-move line.
- **User moves from the packet**: `TACTICS_CATALOGUE` in a packet's `env` reaches the judge in `params._meta`, the episode keeps its first call's folder, and a broken entry refuses that first call naming the entry. `docs/user-moves.md` shows an entry, how to try it, and the path from a request cluster to a move.
- **Prefer moves**: the skill and every packet with kernel tools tell the agent to prefer a move whenever one does what it wants; the kernels guide asks for a hand edit only after `list_moves` on the kernel's rows offered nothing fitting.
- **Manual streams and synchronization** (`TACTICS_SYNC_MODE=manual`, `tactics/stages/schedule.py`): an opt-in `schedule` phase between `scopes` and `scoped` with `list_schedule_moves` and `apply_schedule_move` (`assign-stream`, `insert-sync` stream/device/grid, `remove-sync`, `mark-nowait`) on GPU kernels and persistent CPU kernels. A static happens-before check (`check_happens_before`) refuses a move that leaves a cross-stream access, an unwaited host read or two persistent stages without a barrier between them, naming the edge, and runs before every build of the mode; `verify stress` also runs the program 5 times against the serial schedule, which runs twice: bit for bit when its two runs agree, within the task's oracle tolerance when they differ (a non-associative reduction or an atomic), the answer naming the comparison. The moves are assumed moves: each needs a non-empty `because`, shown in the answer as `assumes: <because>`. Only the packet `tactics-full-manual-sync` serves the schedule tools. `auto` (the default) is unchanged: no new phase, tool or move.
- **`tactics-phases` study support** (`plugin/tactics/studies/tactics-phases/`): packets `tactics-cpu-structured` and `tactics-gpu`, per-arm prompt/tool/phase overlays, and `TACTICS_TOOL_TEXTS` / `TACTICS_PHASE_GUIDES` environment override hooks.
- **ICON `velocity_tendencies` optimization move and recipe**: new `compress-indices` legal move (`tactics/stages/compress_indices.py`) with symbolic-guard and runtime-fallback paths for CPU and GPU, plus the composed recipe (`tactics.recipes.icon_vt`: `optimize_icon_vt_sdfg`, `apply_icon_vt_recipe`, `IconVtConfig`).
- **Storage moves** (family `layout`, `tactics/stages/storage.py`), each a checked move wrapping a dace-extended pass: `lift-transient` (`[doall]` + `container`, `lift_transients`' `lift_one`) moves a doall body's temporary out to the program, one slab per iteration; `privatize-transient` (`[]` + `container`, `privatize_transients`) is its inverse, refused where a value crosses iterations or calls; `set-lifetime` (`[]` + `container`, `lifetime`: `scope`, `program`, `persistent`, `set_lifetime`) sets when a temporary is allocated, refusing program-wide lifetimes for shapes sized by a non-constant symbol. `apply_move` and `Move` take `lifetime`.
- **Blocked-FP composition and relayout cast adapter**: the relayout SDFG cast adapter moves to Tactics (`tactics/stages/fp_arena.py`) so `apply_requests` takes it as the injected cast callback; blocked-FP composition joins relayout's record-aware zip/unzip with FP-Arena's blocked storage lowering (`tactics/stages/blocked_fp.py`, `lower_blocked_fp`), with the Heat3D vertical slice and `icon_vt_layout_precision` example.
- **Check-by-default and fast/full timing modes** in `get_performance`, with sound rung-table trip-count gating, shared deterministic trial caches, and isolated oracle timeouts.
- **Strict typing gate**: `pyright` added alongside `mypy --strict` across the codebase and tests.
- The wheel ships `reference_solutions/README.md` as package data.
- **Move API reference**: `list_moves labels=[...]` lists only the legal moves whose rows hold every label (an unknown label is refused by name). `list_move_kinds` answers one compact line per kind with its arguments (`MOVE_ARGS`), family, legality and inverse. `LEGALITY` labels every kind `checked` or `assumed` and `INVERSE` names exact inverse pairs (`tactics/stages/families.py`; `INVERSE` replaces the session's `UNDONE_BY`). `scripts/gen_moves_doc.py` generates `docs/moves.md` and the skill page's table, and a test keeps both in step.
- **`because` for assumed moves**: `apply_move` (and `apply_scope_move`, `apply_moves`) takes `because`. A kind `LEGALITY` marks assumed (today `set-fp-mode` and `change-precision`, which nothing checks numerically when they apply) is refused without one before anything changes, and its answer repeats it as `assumes: <because>`.
- **Skill page in the prompt**: every packet that names the tactics skill inserts `SKILL.md` into both prompts (`prompt/skill.yaml`), with a "Checked and assumed moves" section.

### Changed

- **Agent-facing texts** (leakage review of 2026-12-14): the prompt carries the skill page without its frontmatter and with the move kinds of the packet's families only (`plugin/tactics/prompt/skill/<page>.md`, generated by `scripts/gen_moves_doc.py`, inserted by `skill.yaml` or `skill-no-precision.yaml`). The skill page keeps the tree, the answers, how to work and the you-see/try table, and drops the rows and orders shaped like one recipe, the argument list, the scope and kernel section and every rule a tool description states. Each rule (the 3% rollback, the largest share first, rollback over an inverse) is stated once, in its tool description. `apply_moves` and `apply_scope_move` point to `apply_move` for what its arguments mean, and their schemas carry no argument texts. `tactics-full-no-moves` carries no moves page and no prefer-moves sentence. The overlay replaces the bench's folder and non-interactive blocks and switches its python3 fallback off. The study folders share one structured guide that differs only in its target line, and `studies/tactics-phases/cpu-offload/` gives `tactics-cpu-offload` its guides and tool texts. No agent-facing text names the experiment or holds a semicolon or an "X, not Y" (`tests/test_agent_text.py`).
- **A transformation request takes 3 before/after pairs** (was 5).
- **Precision moves off in `tactics-full`** (and `tactics-subagents`), as in every tactics-phases arm.
- **`read_kernel` is removed**: `focus_kernel` hands over the kernel's files. `write_kernel` takes `files` (file name -> unit) instead of `name`, `source` and `language`; the plugin record hashes each written file.
- **Study overlays reach the judge**: `TACTICS_PHASE_GUIDES` and `TACTICS_TOOL_TEXTS` ride in every call's `params._meta` (`[judge_mcp] meta`). A phase tool's answer carries the call's study guide; a call whose packet tool texts differ from the ones the judge listed (its own environment's) is refused.
- **One wire table**: `plugin/tactics/wire.py` (a byte copy of `tactics/wire.py`) is deleted; the judge-side plugin imports `tactics.wire`, and the agent-side tools name their two constants themselves.
- **`apply_moves` contract**: a batch takes 1 to 8 moves, so `rollback` reaches every one. Only a contract refusal (`ValueError`, `InvalidSDFGError`) or a wrong result refuses a batch: any other exception fails as the call's error, and a check that cannot build or run the program raises instead of blaming move 0. The answer carries the refused move's class (`refusal`) and `forced`, which the plugin record keeps. The check's inputs and reference are drawn once per session (`Session.check_draw`) instead of once per batch.
- **No fallback references or serial builds**: a kernel without the bench's reference raises `ReferenceUnavailable` (the NumPy-function stand-in and the unchecked run are gone), a compiler that cannot link libomp refuses an OpenMP build, and an OpenMP pool that cannot be paused refuses the fork. `Reference.source` and the `reference` field of program and replay reports are removed.
- **`tune_move`** keeps a size only when it beats the program by more than the 3% guard margin, answers a kept size with the rewritten subtree (`TuneResult.tree`), and its tool text says each size is timed at the full sizes, as `timing=full`.
- **ICON VT recipe casts no array**: index-set compression (`compress-indices`, the uint16/uint8 index arrays and their guards) leaves the recipe, and `IconVtConfig` drops its compression fields and the `ICON_VT_IDX_ARRAYS` / `ICON_VT_BLK_*` constants. The hand-written persistent-lifetime promotion is replaced by `set_lifetime` (direct SDFG path) and the `set-lifetime` move (session path), which refuse shapes not known at program entry; the session path lifts every listed `lift-transient` first.
- **Requires `dace-extended>=1.1.8` and `hpcagent-bench>=1.1.0`** (CI against `v1.1.0`; 1.1.7 restores `lift_transients` and adds `privatize_transients` and `set_lifetime` for the storage moves, 1.1.8 sizes a lifted dimension whose loop bounds the program assigns): migrated symbol premises (`declare_symbols`), grading/preset imports (`hpcagent_bench.plugin_api`), server helpers (`config_codes`, `service_server`), and shared-library build helpers (`hpcagent_bench.languages_build`).
- **Requires `dace-relayout>=0.3.0` and `fp-arena>=0.3.0`** from PyPI (dropped git sources).
- **Parallel compiler remarks compiles (#129)**: `Session.kernel_evidence` now compiles remarks in parallel via `Session.remarks_at_once` before kernel timing, cutting cold GPU `get_performance` time substantially (e.g., `poisson_cg_3d` 593 s -> 252 s on GH200).
- `apply_moves` checks the batch once; `default_builds` builds a session's kernels at once; `list_moves` origins for `get_performance` are cached per program; `vectorize-doall auto` targets the widest ISA with tile functions; GPU-only move kinds are omitted when no GPU target is active.
- **JSON and settings through pydantic**: tool texts, journals, call logs, plugin records and the request-cluster and gate reports are validated pydantic models. `TACTICS_*` and `TOOLCHAIN_*` are read by pydantic-settings (`tactics.settings`, `tactics.build.toolchain.ToolchainSettings`). pyyaml moves to the dev group.
- **GPU kernel checks in one spawned child**: a session's GPU kernels are measured in one shared spawned process, their outputs travel as `.npy` files in a temporary folder (no shared memory, which the seal hides), and kept builds are copied by bytes.
- `timing=fast` keeps a kernel's manifest trip counts at their rung values and halves only the problem sizes. The first `get_cpf` answer says whether `timing=fast` is available for the kernel.
- An oracle that failed at the check sizes is not run again in the same session.
- Agent-facing prompt and skill text: no benchmark names, no repository links, the 3% rollback guard stated once, no semicolons.

### Removed

- **`tune_kernel`** (the per-kernel compiler and flag sweep tool), with its journal repeat and `Session.sweep(variant=)`; `finalize` still sweeps every kernel without a written source.

### Fixed

- **A move after the default moves keeps their map bodies**: the cleanup after a move re-nested every innermost map body that the stages after fusion had flattened, so on the ICON VT kernel the first `lift-transient` moved the other 11 listed temporaries out of their doalls and the recipe lifted 1 of 12. The session now marks a program the stages after fusion finished (`Session.finished`, set by the default moves and `finish_moves`, kept with checkpoints and rewinds), and the cleanup after a move normalizes map bodies only on a program not yet finished.
- **Request leak check**: a request example is also checked against the C and C++ references staged in the agent's folder and against every body the tree can print (as Python and as C), so an example copied from them is refused.
- A study folder without a phase's guide raises instead of showing the shipped guide in its place.
- A recorded `request_transformation` is journaled and repeated on a rebuild, so a session rebuilt in `scoped` keeps the agent's requests and the requests gate does not ask again.
- `apply_move` and `apply_moves` take `scope` through the wire (`ApplyMove` is `InScope`), so both work in the `scoped` phase.
- **Answer isolation**: a spawned child answers in JSON only, never a pickle, and a request's examples run in a spawned, sealed child rather than in the session's process.
- **Shared root refused**: the judge route refuses an episode without a per-agent folder, so its journal and call log never sit where other agents read them.
- **Process cleanup**: a timed-out probe, remarks compile or C example check kills the tool's children too, a failed fork closes its pipe, and an answered child that hangs on exit is killed after a grace period.
- **MLIR and LLVM pass moves**: a no-op LLVM move is refused instead of recorded (opt's `ModuleID` line no longer counts as a change), a string argument must be one word so it cannot append a pass, and the `apply_pass_move` example names `tile_sizes`.
- `tactics.build.toolchain` is importable again without loading DaCe.
- Attach cloned `ControlFlowRegion` to root SDFG before `prepend_convert_state` in `compress_indices` on GPU-offloaded SDFGs.
- Kernel correctness checks keep index arrays in bounds, preserve infinite/NaN float values from child processes, pass bench arguments to kernel probes, report untimed/SIGKILLed kernels as unchecked, and compare outputs in place (#136, #137).
- Nested atomic blocks keep independent undo checkpoints; `rewind` bumps `program_version`; `write_kernel` persists the seal; `Session` of a fuzzed judge runs at the fuzz anchor.
- `plan_map_if` refuses before copying the program; map fission keeps shared element loads per statement; `set_scope` / copy-map lifting and inverse matching / guarded C edges restored across canonical form updates.
- **`tune_move` trials leave no trace**: a kept size replays to the same labels in a resumed session, the agent's rollback history is kept whole, a size whose program fails validation is reported `illegal` while the other sizes still run, and a kept size that does not apply again raises `RuntimeError` instead of an `assert`.

## 0.1.4 (2026-11-27)

- hpcagent-bench 1.0.5; the MCP families test stubs the call's post_judge_waiting (f58cc92)
- doall-fission: refuse a map body that copies out of its own constant (b757625)
- Flag kernels whose temporaries are sized while they run, instead of refusing the program (#121) (#122) (a6a6bc5)
- Bench plugin test: without its workspace_bytes the program aborts at the entry's workspace check (dace-extended 1.0.5), no longer a SIGSEGV past the scratch (7b340ae)
- Require dace-extended 1.0.5 from PyPI; copyright headers on pyproject.toml and ci.yml (70695dd)
- Require hpcagent-bench 1.0.4 from PyPI: drop the git sources of its main, CI checks out v1.0.4 (53b5722)
- emit-vs-SDFG across compilers: the scratch folder of a loaded library is removed without failing on NFS's .nfs files (afc49d9)
- schedule-moves test 6: a triangular nest computes the reference under static, dynamic and guided on four threads (99d4cc6)
- drop-implied-guard move; set-schedule-cpu refuses threads in a persistent run; persistent kernel tested on a GPU (394d9d8)
- Shorten the integration job; README and MANIFEST say how the tools are served now (71e6383)
- species_sedimentation's tests check the canonical form, which splits the column map itself (97e51fc)
- Pin dace-extended>=1.0.4 (34f0568)
- cloudsc's scoped is a fixture again; the profile tests register the judge's tools over MCP themselves (d5ca3f1)
- Serve the tactics tools over [judge_mcp]; prune the slowest CI tests (b299b5f)
- CI green on dace-extended 1.0.3; drop the bench-tip job (0fecbf3)

## 0.1.3 (2026-11-26)

- CI: run tactics as a bench user plugin (4a16e6b)
- Ship plugin/tactics in the sdist (36dd47a)

## 0.1.2 (2026-11-26)

- Publish on PyPI as dace-tactics: PyPI refuses the name tactics (a868199)

## 0.1.1 (2026-11-26)

The first release on PyPI.

### Added

- **Pass-move agent** (`tactics-passes`, [design](docs/design/mlir-llvm-agent.md)): MLIR moves on the affine loops
  Polygeist raises from each CPU kernel, then LLVM moves on the IR the fixed lowering writes, one named pass at a
  time (cgeist at -O2, so the unit's index helpers are inlined and its accesses affine); `view_ir` shows the loops
  after each move, a move that changes nothing or fails is refused, and rollback takes
  a move back. GPU kernels wait on the bench image's MLIR CUDA runtime (bench request B16). On a kernel whose sizes
  are runtime arguments, cgeist multiplies each index by the row length, which MLIR's analyses cannot see through:
  tiling and unrolling apply there, `parallelize` and most other MLIR moves change nothing.
- **MCP server** (`tactics-mcp KERNEL`, `tactics.mcp_server`): every tool as an MCP tool over stdio, for any MCP
  client. Each tool's input schema comes from its pydantic model (`tactics.wire`), its hints (read-only, destructive)
  from its effect; calls run in the isolated session process the bench judge uses. Needs `mcp>=2.3`.

### Fixed

- A later placement (another `run-on-*`, a move inside the kernel) no longer drops `stage-loads-shared`,
  `copy-to-tma` or `set-pipeline-depth`: each kernel's device moves are made again on its placed body.
  `set-schedule-gpu` and staging refuse each other on the same kernel only (both set the thread block); before, any
  staged kernel blocked GPU schedules on every kernel.
- Replay picks and applies moves inside a kernel (`Script.pick(kind, scope=...)`, `Script.apply(move, scope=...)`),
  also after `finish()`, so a solution can replay `set-schedule-*`.
- `scripts/run_statistics.py` no longer counts a forced move that a later `rollback` took back.
- `set_scope` on a solver's step state left a scalar the kernel takes read by an interstate edge (#111).
- `set-schedule-gpu` with a block shorter than the doall's rank pads it with ones, as CUDA reads `dim3` (#112).
- `run-on-gpu-persistent` sets the megakernel's block size on the loops it keeps, so the render no longer conflicts
  with their thread-block maps (#113).
- `list_moves` and `list_scope_moves` inside a kernel whose body holds an `if` no longer raise `KeyError: None`:
  the walk over regions skips a conditional, whose branches are regions of their own (#110, thanks to Nicolas
  Pereira Ribeiro, #115).
- The MLIR baseline builds again in the judge image: cgeist gets the compiler's builtin headers (`stddef.h`), and
  the example pipelines nest function passes under `func.func`.
- `srad`'s default program failed to build with DaCe extended 1.0.0 (CPF declared no `tmp61` in its loop kernel);
  DaCe extended 1.0.2 fixes it, and tactics requires it (#114).

### Changed

- Requires DaCe extended 1.0.2 (`dace-extended>=1.0.2`): it fixes `srad`'s build (#114), and 1.0.1 broke the CloudSC
  canonicalization.
- `pip install dace-tactics` no longer pulls HPCAgent-Bench: the bench hosts tactics as a plugin and loads it. The
  functions that grade, finalize or emit the bench corpus import it; install it with `pip install "dace-tactics[bench]"`
  (a checkout: `uv sync --extra bench --group dev`).
- The bench plugin is named `tactics` everywhere, as HPCAgent-Bench 1.0.2 expects: plugin name, judge route
  `/tactics/<tool>`, packets `tactics` and `tactics-*`, optimizers `*_tactics_*`, settings `TACTICS_*` (were
  `NESTFORGE_*`) and the record file `tactics.json`. Runs made before keep their `nestforge` names.
- `list_moves` copies only the containers a candidate's scope touches when it probes snapshot reads: the CloudSC
  listing takes about a fifth of its former time.
- The cleanup after a move leaves out DaCe extended's `ForwardCopyMaps`, which would undo the snapshot copies
  a move makes; canonicalization keeps it.
- CI runs in about half the time: duplicate and low-value tests merged or removed, end-to-end emitter checks cut to
  the kernels that cover every emitter branch.

## 0.1.0 (2026-11-23)

The first version, as `tactics` (formerly NestForge); it was not uploaded to PyPI, where 0.1.1 is the first. Tactics lets an agent optimize a whole DaCe
program only through legal, checked moves: a tactic is a transformation rule, a move applies one tactic to labeled
rows of the program, and the ordered moves of an episode are its recipe, which replays the result.

### What it contains

- **Session API** (`tactics.Session`): one object over every stage, with typed, frozen answers.
- **Stages**, each with a deterministic default: canonicalization into the Canonical Parallel Form, moves on loop
  nests (tiling, interchange, fusion and fission, vectorization, library expansion, layout), kernel scopes,
  placement on CPU or GPU, kernel builds and compiler-variant sweeps, performance measurement, and feedback that names
  the tree label behind each hot kernel and failed build.
- **Program tree**: stable row labels that only grow, expansions that persist across moves, and move answers that
  return only the rewritten block of the tree.
- **Correctness**: every kernel is checked against its Python oracle, with a tolerance for reordered accumulations
  matching the benchmark's grading, and the whole program against the benchmark's reference.
- **GPU**: CUDA and HIP kernels, and mixed CPU and GPU programs, built into one library the judge grades.
- **Communication**: MPI library nodes whose start and wait move independently, so a program can overlap an exchange
  with compute.
- **HPCAgent-Bench plugin** (`plugin/tactics`, registered as `nestforge`): agent tools, the judge route, prompts,
  and the packets `nestforge`, `nestforge-full`, `nestforge-subagents`, `nestforge-requests`, and the LLVM and MLIR
  pass baselines (`nestforge-llvm`, `nestforge-mlir`).
- **Replay**: `python -m tactics.replay` replays a benchmark's reference-solution script next to the default.
- **Scripts**: token accounting of a run's answers (`scripts/answer_tokens.py`) and per-run statistics
  (`scripts/run_statistics.py`).

### Install

```bash
pip install dace-tactics          # DaCe extended comes as dace-extended (import dace)
```

From a checkout of https://github.com/spcl/tactics, every dependency comes at its pinned commit:

```bash
uv sync --group dev
```

The agent plugin (`plugin/tactics`) ships with the checkout, not the wheel: point `HPCAGENT_BENCH_USER_PLUGIN_DIRS` at
it. The relayout move's SDFG cast needs FP-Arena: `pip install "dace-tactics[fparena]"`.
Tactics requires Python 3.12 or newer and Linux.
