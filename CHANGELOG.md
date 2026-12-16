<!-- Copyright 2021-2026 ETH Zurich and the Tactics authors. -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->

# Changelog

## Unreleased

### Added

- **`specialize-symbol`**: an assumed move that fixes one argument or symbol to one value. Needs `because`.
- **`compress-indices-assumed`**: narrows index arrays with no runtime check. Needs `because`.

### Changed

- **Default scopes**: every top-level parallel map is its own kernel, wherever it sits. Conditions and loops around it stay on the host. A loop with no parallel map inside is one sequential kernel.
- **`get_performance(measure=correctness|half|full)`** replaces `timing=check|fast|full` (breaking).
- **`propagate-config` takes a list of values per name** (breaking): pass `[value]` for one value.
- **`compress-indices` takes a list of arrays** and checks their ranges once, on the first call. The `guard` argument is gone.
- **The half measure uses the bench's own size scaling.**
- **Loops are lifted by DaCe's `ParallelizeLoops`.**
- **Dependencies**: every direct import is declared, floors at the newest releases, `dace-relayout>=0.5.0`.

### Fixed

- A compiler that fails its probe is probed once per process, not once per kernel build.
- `compress-indices` no longer renames a nested array that only shares the name.
- `compress-indices` is refused once the program has kernels.
- `copy-to-tma` is CUDA-only and no longer offered on HIP.
- The accumulation fallback matches the bench's grade.

### Removed

- The dead abort path of index compression.

## 0.2.4 (2026-12-16)

### Fixed

- **The GPU study arms read right on CUDA**: the `gpu` and `full-gpu` tactics-phases guides and tool texts named HIP and `.hip` alone, so a CUDA agent (GH200) read unit names its kernels never have.
- **Unit CI runs its tests again**: mypy rejected two `OrderedSet.update` calls given a generator in `tests/test_bench_plugin.py`, so the v0.2.3 unit job stopped before pytest.
- **The ICON layout example runs with relayout 0.5.0**: relayout's wheel ships no corpus since 0.5.0, so `examples/icon_vt_layout_precision.py` failed to import `relayout.corpus.icon_one_loop`.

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

- **Every agent reads only the skill page built for its phases**: the packets no longer offer the source skill page as a skill file (it moved from `plugin/tactics/skills/tactics/SKILL.md` to `plugin/tactics/prompt/skill-source.md`, the generator's source).

### Changed

- **Bench 1.1.6**: the `bench` extra needs `hpcagent-bench` and `hpcagent-agent` `>=1.1.6`, and CI checks out bench `v1.1.6`.

## 0.2.1 (2026-12-15)

### Fixed

- **Phase filter gates the move tools**: `apply_move`, `apply_moves` (each move) and `tune_move` refuse a kind of a phase the agent does not run (`run-on-cpu` and `persistent-kernel` in arm 2), naming the kind and the agent's phases.
- **Agent containers bind the plugin module the tools import**: `plugin.toml` names `answers.py` in `agent_paths`, which the bench's fail-closed agent bind allowlist (1.1.5) requires; a test checks that `agent_paths` names every plugin module the agent-side tools import.
- **Finalize in the ROCm judge**: `pause_openmp_pools` tells LLVM libomp from GNU libgomp by the `__kmpc_fork_call` symbol under any soname, so the ROCm image's libomp mapped as `libgomp.so.1` no longer fails every finalize with "omp_pause_resource_all(soft) failed".
- **First builds keyed on persistent blocks**: `FirstBuildKey` carries the kernel's sorted persistent blocks, so two kernels that differ only there no longer share a first build.
- **GPU kernels measured and built as the bench grades them**: device timings, the spawned build and the HIP flags follow the bench's scoring on MI300A.
- **hipcc register and spill hints**: HIP kernels get AMD resource remarks, and a spill names its unit per vendor ("80 bytes", "7 registers").
- **`list_moves` filters**: `kind`, `scope` and `labels` reach `Session.list_moves` by name, so a filtered call no longer fails.

### Changed

- **tactics-phases arms 2 to 4 differ only by phases and tools**: every study packet (`tactics-cpu-structured`, `tactics-gpu`, `tactics-cpu-offload`) carries the prefer-moves sentence, and `tactics-full` no longer sets `TACTICS_REQUESTS_AT=kernels` (the step into kernels ends with the missed-move question instead).

- **Every packet's skill page and prefer-moves text follow its own settings**: `tactics` and `tactics-requests` (structured phase only) take a `structured` page and `tactics-cpu-offload` a page without the scoped kinds, so each packet's page names the kinds `kinds_offered` gives its phases, families and target (tested for every packet of `plugin.toml`).

- **Kernels render from the unspecialized canonical parallel form**: stage 5 finalizes each kernel with DaCe's `finalize_for_target(..., specialize=False)` (and `offload_to_gpu(..., specialize=False)` on the GPU): top-level maps parallel, nested maps sequential, a scatter an atomic update, DaCe's default thread block.

## 0.2.0 (2026-12-14)

### Added

- **Packet `tactics-cpu-offload`** (tactics-phases Arm 2): structured moves, then the CPU scopes (kernels, `run-on-cpu` and its persistent form, schedules), precision moves off; no moves inside kernels and no kernel tools.
- **Kernel phase around one focused kernel**: `focus_kernel` answers the kernel's files (one per translation unit) and a read-only `<kernel>.contract.md` (entry, arguments, oracle tolerance, what may change); `write_kernel files={...}` answers the time before and after and the kernels left; new `time_kernel` (times the kernel in focus as it stands) and `done_kernel` (closes it, names the next untouched kernel); `list_kernels` adds each kernel's status and last time.
- **Transformation requests before the kernels phase** (tactics-phases Arm 4): `tactics-full` sets `TACTICS_REQUESTS_AT=kernels` and offers `request_transformation`; `advance_phase` from `scoped` into `kernels` asks which transformations no move offered until the agent sends a request or `no_requests="<why>"`, which the journal keeps.
- **User moves from the packet**: `TACTICS_CATALOGUE` in a packet's `env` reaches the judge in `params._meta`, the episode keeps its first call's folder, and a broken entry refuses that first call naming the entry.
- **Prefer moves**: the skill and every packet with kernel tools tell the agent to prefer a move whenever one does what it wants; the kernels guide asks for a hand edit only after `list_moves` on the kernel's rows offered nothing fitting.
- **Manual streams and synchronization** (`TACTICS_SYNC_MODE=manual`, `tactics/stages/schedule.py`): an opt-in `schedule` phase between `scopes` and `scoped` with `list_schedule_moves` and `apply_schedule_move` (`assign-stream`, `insert-sync` stream/device/grid, `remove-sync`, `mark-nowait`) on GPU kernels and persistent CPU kernels.
- **`tactics-phases` study support** (`plugin/tactics/studies/tactics-phases/`): packets `tactics-cpu-structured` and `tactics-gpu`, per-arm prompt/tool/phase overlays, and `TACTICS_TOOL_TEXTS` / `TACTICS_PHASE_GUIDES` environment override hooks.
- **ICON `velocity_tendencies` optimization move and recipe**: new `compress-indices` legal move (`tactics/stages/compress_indices.py`) with symbolic-guard and runtime-fallback paths for CPU and GPU, plus the composed recipe (`tactics.recipes.icon_vt`: `optimize_icon_vt_sdfg`, `apply_icon_vt_recipe`, `IconVtConfig`).
- **Storage moves** (family `layout`, `tactics/stages/storage.py`), each a checked move wrapping a dace-extended pass: `lift-transient` (`[doall]` + `container`, `lift_transients`' `lift_one`) moves a doall body's temporary out to the program, one slab per iteration; `privatize-transient` (`[]` + `container`, `privatize_transients`) is its inverse, refused where a value crosses iterations or calls; `set-lifetime` (`[]` + `container`, `lifetime`: `scope`, `program`, `persistent`, `set_lifetime`) sets when a temporary is allocated, refusing program-wide lifetimes for shapes sized by a non-constant symbol.
- **Blocked-FP composition and relayout cast adapter**: the relayout SDFG cast adapter moves to Tactics (`tactics/stages/fp_arena.py`) so `apply_requests` takes it as the injected cast callback; blocked-FP composition joins relayout's record-aware zip/unzip with FP-Arena's blocked storage lowering (`tactics/stages/blocked_fp.py`, `lower_blocked_fp`), with the Heat3D vertical slice and `icon_vt_layout_precision` example.
- **Check-by-default and fast/full timing modes** in `get_performance`, with sound rung-table trip-count gating, shared deterministic trial caches, and isolated oracle timeouts.
- **Strict typing gate**: `pyright` added alongside `mypy --strict` across the codebase and tests.
- The wheel ships `reference_solutions/README.md` as package data.
- **Move API reference**: `list_moves labels=[...]` lists only the legal moves whose rows hold every label (an unknown label is refused by name).
- **`because` for assumed moves**: `apply_move` (and `apply_scope_move`, `apply_moves`) takes `because`.
- **Skill page in the prompt**: every packet that names the tactics skill inserts `SKILL.md` into both prompts (`prompt/skill.yaml`), with a "Checked and assumed moves" section.

### Changed

- **Agent-facing texts** (leakage review of 2026-12-14): the prompt carries the skill page without its frontmatter and with the move kinds of the packet's families only (`plugin/tactics/prompt/skill/<page>.md`, generated by `scripts/gen_moves_doc.py`, inserted by `skill.yaml` or `skill-no-precision.yaml`).
- **A transformation request takes 3 before/after pairs** (was 5).
- **Precision moves off in `tactics-full`** (and `tactics-subagents`), as in every tactics-phases arm.
- **`read_kernel` is removed**: `focus_kernel` hands over the kernel's files.
- **Study overlays reach the judge**: `TACTICS_PHASE_GUIDES` and `TACTICS_TOOL_TEXTS` ride in every call's `params._meta` (`[judge_mcp] meta`).
- **One wire table**: `plugin/tactics/wire.py` (a byte copy of `tactics/wire.py`) is deleted; the judge-side plugin imports `tactics.wire`, and the agent-side tools name their two constants themselves.
- **`apply_moves` contract**: a batch takes 1 to 8 moves, so `rollback` reaches every one.
- **No fallback references or serial builds**: a kernel without the bench's reference raises `ReferenceUnavailable` (the NumPy-function stand-in and the unchecked run are gone), a compiler that cannot link libomp refuses an OpenMP build, and an OpenMP pool that cannot be paused refuses the fork.
- **`tune_move`** keeps a size only when it beats the program by more than the 3% guard margin, answers a kept size with the rewritten subtree (`TuneResult.tree`), and its tool text says each size is timed at the full sizes, as `timing=full`.
- **ICON VT recipe casts no array**: index-set compression (`compress-indices`, the uint16/uint8 index arrays and their guards) leaves the recipe, and `IconVtConfig` drops its compression fields and the `ICON_VT_IDX_ARRAYS` / `ICON_VT_BLK_*` constants.
- **Requires `dace-extended>=1.1.8` and `hpcagent-bench>=1.1.0`** (CI against `v1.1.0`; 1.1.7 restores `lift_transients` and adds `privatize_transients` and `set_lifetime` for the storage moves, 1.1.8 sizes a lifted dimension whose loop bounds the program assigns): migrated symbol premises (`declare_symbols`), grading/preset imports (`hpcagent_bench.plugin_api`), server helpers (`config_codes`, `service_server`), and shared-library build helpers (`hpcagent_bench.languages_build`).
- **Requires `dace-relayout>=0.3.0` and `fp-arena>=0.3.0`** from PyPI (dropped git sources).
- **Parallel compiler remarks compiles (#129)**: `Session.kernel_evidence` now compiles remarks in parallel via `Session.remarks_at_once` before kernel timing, cutting cold GPU `get_performance` time substantially (e.g., `poisson_cg_3d` 593 s -> 252 s on GH200).
- `apply_moves` checks the batch once; `default_builds` builds a session's kernels at once; `list_moves` origins for `get_performance` are cached per program; `vectorize-doall auto` targets the widest ISA with tile functions; GPU-only move kinds are omitted when no GPU target is active.
- **JSON and settings through pydantic**: tool texts, journals, call logs, plugin records and the request-cluster and gate reports are validated pydantic models.
- **GPU kernel checks in one spawned child**: a session's GPU kernels are measured in one shared spawned process, their outputs travel as `.npy` files in a temporary folder (no shared memory, which the seal hides), and kept builds are copied by bytes.
- `timing=fast` keeps a kernel's manifest trip counts at their rung values and halves only the problem sizes.
- An oracle that failed at the check sizes is not run again in the same session.
- Agent-facing prompt and skill text: no benchmark names, no repository links, the 3% rollback guard stated once, no semicolons.

### Removed

- **`tune_kernel`** (the per-kernel compiler and flag sweep tool), with its journal repeat and `Session.sweep(variant=)`; `finalize` still sweeps every kernel without a written source.

### Fixed

- **A move after the default moves keeps their map bodies**: the cleanup after a move re-nested every innermost map body that the stages after fusion had flattened, so on the ICON VT kernel the first `lift-transient` moved the other 11 listed temporaries out of their doalls and the recipe lifted 1 of 12.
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

- **Pass-move agent** (`tactics-passes`, [design](docs/design/mlir-llvm-agent.md)): MLIR moves on the affine loops Polygeist raises from each CPU kernel, then LLVM moves on the IR the fixed lowering writes, one named pass at a time (cgeist at -O2, so the unit's index helpers are inlined and its accesses affine); `view_ir` shows the loops after each move, a move that changes nothing or fails is refused, and rollback takes a move back.
- **MCP server** (`tactics-mcp KERNEL`, `tactics.mcp_server`): every tool as an MCP tool over stdio, for any MCP client.

### Fixed

- A later placement (another `run-on-*`, a move inside the kernel) no longer drops `stage-loads-shared`, `copy-to-tma` or `set-pipeline-depth`: each kernel's device moves are made again on its placed body.
- Replay picks and applies moves inside a kernel (`Script.pick(kind, scope=...)`, `Script.apply(move, scope=...)`), also after `finish()`, so a solution can replay `set-schedule-*`.
- `scripts/run_statistics.py` no longer counts a forced move that a later `rollback` took back.
- `set_scope` on a solver's step state left a scalar the kernel takes read by an interstate edge (#111).
- `set-schedule-gpu` with a block shorter than the doall's rank pads it with ones, as CUDA reads `dim3` (#112).
- `run-on-gpu-persistent` sets the megakernel's block size on the loops it keeps, so the render no longer conflicts with their thread-block maps (#113).
- `list_moves` and `list_scope_moves` inside a kernel whose body holds an `if` no longer raise `KeyError: None`: the walk over regions skips a conditional, whose branches are regions of their own (#110, thanks to Nicolas Pereira Ribeiro, #115).
- The MLIR baseline builds again in the judge image: cgeist gets the compiler's builtin headers (`stddef.h`), and the example pipelines nest function passes under `func.func`.
- `srad`'s default program failed to build with DaCe extended 1.0.0 (CPF declared no `tmp61` in its loop kernel); DaCe extended 1.0.2 fixes it, and tactics requires it (#114).

### Changed

- Requires DaCe extended 1.0.2 (`dace-extended>=1.0.2`): it fixes `srad`'s build (#114), and 1.0.1 broke the CloudSC canonicalization.
- `pip install dace-tactics` no longer pulls HPCAgent-Bench: the bench hosts tactics as a plugin and loads it.
- The bench plugin is named `tactics` everywhere, as HPCAgent-Bench 1.0.2 expects: plugin name, judge route `/tactics/<tool>`, packets `tactics` and `tactics-*`, optimizers `*_tactics_*`, settings `TACTICS_*` (were `NESTFORGE_*`) and the record file `tactics.json`.
- `list_moves` copies only the containers a candidate's scope touches when it probes snapshot reads: the CloudSC listing takes about a fifth of its former time.
- The cleanup after a move leaves out DaCe extended's `ForwardCopyMaps`, which would undo the snapshot copies a move makes; canonicalization keeps it.
- CI runs in about half the time: duplicate and low-value tests merged or removed, end-to-end emitter checks cut to the kernels that cover every emitter branch.

## 0.1.0 (2026-11-23)

The first version, as `tactics` (formerly NestForge); it was not uploaded to PyPI, where 0.1.1 is the first. Tactics lets an agent optimize a whole DaCe
program only through legal, checked moves: a tactic is a transformation rule, a move applies one tactic to labeled
rows of the program, and the ordered moves of an episode are its recipe, which replays the result.

### What it contains

- **Session API** (`tactics.Session`): one object over every stage, with typed, frozen answers.
- **Stages** , each with a deterministic default: canonicalization into the Canonical Parallel Form, moves on loop nests (tiling, interchange, fusion and fission, vectorization, library expansion, layout), kernel scopes, placement on CPU or GPU, kernel builds and compiler-variant sweeps, performance measurement, and feedback that names the tree label behind each hot kernel and failed build.
- **Program tree**: stable row labels that only grow, expansions that persist across moves, and move answers that return only the rewritten block of the tree.
- **Correctness**: every kernel is checked against its Python oracle, with a tolerance for reordered accumulations matching the benchmark's grading, and the whole program against the benchmark's reference.
- **GPU**: CUDA and HIP kernels, and mixed CPU and GPU programs, built into one library the judge grades.
- **Communication**: MPI library nodes whose start and wait move independently, so a program can overlap an exchange with compute.
- **HPCAgent-Bench plugin** (`plugin/tactics`, registered as `nestforge`): agent tools, the judge route, prompts, and the packets `nestforge`, `nestforge-full`, `nestforge-subagents`, `nestforge-requests`, and the LLVM and MLIR pass baselines (`nestforge-llvm`, `nestforge-mlir`).
- **Replay**: `python -m tactics.replay` replays a benchmark's reference-solution script next to the default.
- **Scripts**: token accounting of a run's answers (`scripts/answer_tokens.py`) and per-run statistics (`scripts/run_statistics.py`).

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
