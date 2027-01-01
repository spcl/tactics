<!-- Copyright 2021-2026 ETH Zurich and the Tactics authors. -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->

# Changelog

## Unreleased

- The bench extra needs hpcagent-bench and hpcagent-agent 1.2.2 or newer.
- The judge's MCP endpoint refuses a malformed packet setting by name on every method.

## 0.3.1 (2026-12-31)

### Fixed

- **Install without the bench**: `sweep`, `feedback`, the kernel contract and `tactics-mcp` stop with an error that names
  `dace-tactics[bench]`. A sweep reported every kernel as wrong before. The README and the samples name the install.

## 0.3.0 (2026-12-30)

### Added

- **`exit-on-convergence`**: move (`algorithmic`) and DaCe transformation `ExitOnConvergence` that leaves a sequential
  loop once an iteration changes nothing it watches. Checked for an exact comparison of everything the loop carries,
  else assumed (`containers`, `tolerance`, `every`). `MoveResult` says per application whether it was `checked` or
  `assumed`.
- **`interchange-for-for`**: swaps two sequential loops, one alone in the other, when no dependence runs backward along
  the inner one. A nest whose inner loop starts at a rising function of the outer iterator gets new bounds.
- **`early-exit`**: assumed move (`algorithmic`) that leaves a sequential loop once the agent's `condition` holds at
  the end of an iteration. `lib-after` and `lib-before` no longer move a call across a break, `persistent-kernel` refuses
  a loop with a jump, and work and depth count a loop with a break at all its iterations.
- **`tactics-phases-*` packets**: one packet per setup, with its prompt, tool texts and phase guides, since
  HPCAgent-Bench 1.2.1 takes no `TACTICS_*` settings in a site file. The files moved from
  `plugin/tactics/studies/tactics-phases` to `plugin/tactics/guides`.
- **`compress-indices-assumed`**: move that narrows index arrays without the range check, on the agent's word.
- **`specialize-symbol`**: assumed move (`algorithmic`) fixing one scalar argument or free symbol to a constant
  value via DaCe's `specialize_variant` (requires `because`; refused for written containers or once kernels exist).
- **Argument casts** *(breaking)*: `change-precision` also casts a program argument (float64, float32, float16 on a CPU
  target) as a request of the bench, and `finalize` declares the entry at the cast types. `relayout` takes no `cast`.
- **`complex-to-real`**: layout move that stores every complex array as a real and an imaginary array and runs every
  complex product as real BLAS products. An argument the judge takes an `unzip` of is passed as its two arrays.

### Changed

- **Blocked floating point** *(breaking)*: moved to FP-Arena 0.8.0. Call `fp_arena.apply_blocked_storage` instead of
  `tactics.stages.blocked_fp.lower_blocked_fp`.
- **Move catalogue in the prompt**: the page an agent reads once lists every move of its setup with what it does.
- **Typed answers**: the answers an agent reads are rendered from typed models. `MoveResult`, `Performance`,
  `MoveKind` and the other answer classes are defined in `tactics.answer_models`, no longer in the session and stages.
  A judge answer that does not fit its model raises with the tool's name.
- **Outcomes are string enums** *(breaking)*: `MoveStatus`, `KernelStatus` and `Refusal` members are their JSON text, so
  `print(result.status)` reads `applied`. A device, an FP mode and the status of a batch, phase step, request and kernel
  are enums too, and `Session.fastest` holds the fastest version by measure (`fastest_half` is gone).
- **Move categories** *(breaking)*: eight categories with a device and reach per move replace the move families. Rename
  `TACTICS_DISABLED_FAMILIES` to `TACTICS_DISABLED_MOVES`, and name categories or move kinds in it
  (`docs/move-categories.rst`). `tactics.stages.families` is now `tactics.stages.categories`. One-node bench sessions
  offer no communication move, and plugin records use schema 3.
- **Typed settings** *(breaking)*: `Session` and `Setup` take `settings=RunSettings(...)` (`tactics.run_settings`) in
  place of `disabled_families` (now `disabled`), `agent_phases` (now `phases`), `requests_at` and `sync_mode`, and
  `Setup`'s `catalogue` folder. `Setup` takes keywords only. Stages, codegen, verify modes and the ICON VT target are
  string enums. A `requests_at` of `schedule` now works in the manual mode.
- **Install** *(breaking)*: `pip install "dace-tactics[dace-extended]"` is the one supported way. Without the extra, or
  with spcl's `dace`, `import tactics` raises an error that names it.
- **Plugin API 2**: `plugin.yaml` declares `api: 2`, which HPCAgent-Bench 1.2.1 requires.
- **ICON VT recipe**: on the GPU each doall over the levels around doalls over blocks or cells becomes one doall over all
  of them, through `flatten-doalls`, `interchange-doall-for` and `doall-fission`.
- **GPU libraries work on the caller's device arrays**: `finalize` drops the buffer placement made for an argument, and
  the copies into and out of it on every call, where the kernels can use the argument itself.
- **Every agent starts from the fused program**: stage 1 runs DaCe's canonicalization with its fusion stage and nothing
  after it, so nothing is finalized or specialized. It stopped before fusion.
- **dace-extended v1.2.1**: Tactics builds on the v1.2 passes (guard hoisting, vectorization, megakernel, staging)
  and its non-mutating legality checks (untile, config propagation, specialization). It needs `dace-extended>=1.2.1`,
  `hpcagent-bench>=1.2.1` and `hpcagent-agent>=1.2.1`. It reads DaCe's new default array lifetime,
  `Automatic`, where it read `Scope`.
- **YAML manifests**: `plugin/tactics/plugin.toml` and the setups' `tools.toml` files are now `plugin.yaml` and
  `tools.yaml`, matching HPCAgent-Bench v1.2.0. `TACTICS_TOOL_TEXTS` names a YAML file.
- **User moves in a judge** *(breaking)*: set `TACTICS_CATALOGUE_ROOT` in the judge's environment. A judge
  loads a packet's `TACTICS_CATALOGUE` only from below that folder, since the files run in the judge.
- **Default scopes**: descend all conditionals and loops so every top-level parallel map becomes its own kernel; only
  loops with no parallel maps stay whole. Removed `OPEN_DEPTH` / `open_block` heuristics.
- **Dependencies**: require `dace-relayout>=0.8.0`; declare all direct imports with current minimum floors; use
  `OrderedSet` and `networkx` for reachability.
- **`get_performance`** *(breaking)*: the argument `timing` is now `measure`, with `correctness` (was `check`), `half`
  (was `fast`, sizes scaled by the bench) and `full`.
- **`compress-indices`** *(breaking)*: pass a list of read-only integer `containers` and one `dtype` in place of
  `container`, and drop `guard`. The range check runs once per array extent on the first call.
  The move is `assumed`: pass `because` to say why the arrays hold the same values on every call. Only the first call
  checks the range.
- **`propagate-config`** *(breaking)*: `config_values` takes a list of values per symbol (`{name: [values]}`).
- **`flatten-doalls`** also takes two doalls with an array handed on between their ends, and a doall whose body is one
  nested program with one doall. **`doall-fission`** splits a doall over several nests, and **`sink-invariant-guard`**
  takes a condition the doall's body computes first.
- **GPU reductions** into few results (a size stated small) run one reduction on all threads per result.

### Removed

- **`mark-nowait`**: DaCe v1.2.0 derives `nowait` from the team's barriers, so a persistent CPU kernel with a team
  barrier runs its worksharing loops without implicit barriers.
- The abort-on-overflow path of index compression (`fold_index_accesses`, `append_abort_check`, `ensure_check_state`,
  `IndexConstraint`).

- `optimize_icon_vt_sdfg` and `offset_fortran_loops` (the ICON VT recipe is the one way), `gpu_block`, the solution
  `cloudsc_nproma`, `IconTarget` (`tactics.answer_models.Device` replaces it), `IconVtConfig.layout_permutations`, `Script.apply(scope=)`,
  `attribute_moves --schema`, `maxdiff` and `preserve_interface`.

### Fixed

- **`set_scope`, `place`, `default_scopes`**: a refused or empty call leaves the program as it was.
- **Python view and oracle**: a nested program that accumulates only through its outgoing edge accumulates here too, as
  in dace-extended 1.2.1. What DaCe refuses to compile is refused.
- **Extraction**: an assignment whose type is unknown is refused by name. It was declared `int64`, which truncates a float.
- **ICON recipe**: a refused configuration or placement raises an error. The report called both "skipped".
- **`change-precision` to `float16`**: statements read a half as a `float32`. Their literals were rounded to a half, and a
  kernel's arithmetic was done in halves on CPUs that have the instructions, so results depended on the CPU.
- **Schedule moves**: a `rollback` no longer needs the bench's reference data, and an applied move keeps the serial
  schedule's runs instead of building and running them again.
- **`skew-wavefront`**: the listings and skill pages show `tile_sizes` as optional, which it always was.
- **Plugin record of the columns without a model**: the journal holds every move's arguments and the scope and kernel
  tools under their own names, so it replays. It had a move's kind and labels alone.
- **`view_tree` in C**: a body C cannot show is named in its place. The call failed, and so did every later view.
- **Pass pipelines**: a kernel built through the agent's own passes has no compiler remarks. They held the error of a
  compile that got the passes as flags.
- **Missing tools and programs**: the pass tools say when the machine has no `clang++`, and a bench kernel without its
  named program is an error. Both went on without a word.
- **ICON recipe**: values read once per level move into the loop over the cells, so the deep-atmosphere nest of
  HPCAgent-Bench 1.2.1 is one doall over levels and cells (122.7 ms before, 6.3 ms now at preset L on an A100).
- **`lift-transient`**: a view in the body of a doall no longer stops the listing of every move.
- **Grading**: every output of a kernel is graded and a wrong one is always reported. A float format the grader does not
  know raises. Random complex inputs have imaginary parts.
- **Moves that changed results are refused**: `compress-indices` on C++ tasklets, library nodes, views, copies and doall
  ranges, `sink-invariant-code` where the loop sets a symbol the code reads or the state writes beside the doall, and
  `unroll-for`, `untile-for` and `interchange-for-doall` where the loop variable is read after the loop.
- **Reductions**: a kernel that reduces into a scalar or array keeps the value the target had. A map that
  reduces by an operator without a known identity stays outside kernels.
- **Python view**: integer division, `%`, write conflicts and library calls compute what the compiled program computes,
  or are refused by name. A literal beside a `float32` or `float16` value is a double as in C, so right kernels
  that read a lowered temporary are no longer reported wrong. The C view prints intrinsics as written. Waits after a `break` list their requests.
- **Persistent kernels**: a later move in the kernel keeps its persistent run, or is refused where it would take the run
  apart. The run was silently lost. `set-schedule-cpu` and `persistent-kernel` refuse each other on the same doall, since
  the team shares that work out statically.
- **Kernel settings** (FP mode, pipeline, GPU choices, persistent run) belong to their kernel. Removing or merging a
  kernel names what is dropped, and rollback restores it.
- **`tactics-mcp`** measures, finalizes outside the shared folder and prints only its protocol on stdout.
- **Plugin records** hold `forced_moves`, `agent_phases` and `sync_mode`. Schema 3 records without them do not load. A
  `TACTICS_REQUESTS_AT` phase that the agent never enters is refused.
- **`set-schedule-gpu` and persistent kernels**: a doall in a persistent GPU kernel takes no thread block of its own. The
  block was accepted and had no effect.
- **`python -m tactics.replay`**: runs a solution's own `CONFIGS`. It refused every solution script.
- **GPU reductions**: a kernel that reduces into a scalar runs on the GPU by default. It ran on the CPU, with its
  arrays copied to the host.
- **`lib-before`, `lib-after`**: a call that shares its state with the target doall moves. It raised a `KeyError`.
- **`list_moves` in the phase `scoped`** takes the `scope` its guide names, and without one lists the moves of every
  kernel. It refused both, so an agent could list no move inside a kernel.
- **Prompt examples** name no argument of a graded kernel, and a test keeps it so.
- **Explicit errors**: an unknown `TACTICS_*` variable, a packet setting that is no list, phase guides outside the plugin's
  folder and a library without a file raise an error that names them. They fell back to a default before.
- **`flatten-doalls`**: refused where the inner doall hands one array on through two nodes, which left an invalid program.
- **Argument layouts**: `relayout` asks the judge's own check first, so a layout the setup does not allow, a cast or an
  index array is refused at the move. It applied before and failed at `score`. Requests name renamed arguments as the bench
  does, one-node tasks take layouts on arguments that only a distributed grade splits, the reference column submits its
  requests, and `profile` says why a laid-out program has none.
- **ICON VT recipe**: `lextra_diffu` is no longer fixed to 1, which the bench never passes, so the tuned version runs there.
- **Study prompts and answers**: `score`'s cell table keeps every field that differs between cells, packets sharing one
  judge each list their own tool texts (read only from the plugin's folder), and a packet's prompt names only the tools
  it serves.
- GCC builds a kernel with `-fno-predictive-commoning`. With that optimization GCC 12 to 16 loses writes of correct
  OpenMP loops in rare runs, so a correct kernel could give a wrong value.
- A GPU program that returns early copies what it wrote back to the caller's arrays.
- **Toolchain probe caching**: cache failed compiler probes per `PATH` so broken compilers are not re-probed on every
  kernel build.
- **`compress-indices` nested-SDFG scoping**: rename cloned containers with DaCe's `replace_dict` instead of text
  replacement so unrelated nested arrays sharing a name are not narrowed.
- **`compress-indices` / `compress-indices-assumed` kernel guard**: refuse narrowing once kernels exist or on device
  arrays, directing callers to `rewind`.
- **No `copy-to-tma` on HIP**: mark `copy-to-tma` as CUDA-only (`CUDA_ONLY`) so HIP sessions and generated skill pages
  omit it.
- **Accumulation fallback**: match HPCAgent-Bench's `largest_input_extent` by excluding outputs and scratch arrays.
- A kernel setting (`set-fp-mode`, `persistent-kernel`, a pass pipeline) keeps the placement. It was forgotten, so
  `finalize` placed every kernel by default and a kernel set on the CPU ran on the GPU.
- Measuring and finalizing build the GPU schedules and staging moves the agent set before the copies were inserted.
- A session rebuilt after a crash repeats `run_defaults` for moves and scopes.
- A measurement at half the sizes times every kernel at those sizes.
- An authored move inside a placed kernel changes that kernel.
- `lib-into` an earlier state runs the call after the loops that still read what it overwrites.
- Communication motion counts an array a transition or condition reads as read whole.
- `split-blocking` keeps the communicator of a `Send` or `Recv`.
- `compress-indices` leaves an array already named like its narrow copy alone.
- A GPU program keeps an argument that only a branch or loop condition reads in host memory.
- A library rebuilt at the same path runs its new code.
- A sweep builds in folders no stopped sweep still writes, and an output the kernel leaves undefined does not
  count as a difference.
- `tune_move` no longer offers `set-schedule-gpu`, which it always refused.

## 0.2.4 (2026-12-16)

### Fixed

- **CUDA & HIP study texts**: generalize GPU study guides and tool texts from HIP-only to CUDA/HIP and add backend
  parity tests.
- **Typing & example fixes**: fix `OrderedSet` typing in `tests/test_bench_plugin.py` and vendor `examples/icon_one_loop.py`
  for `dace-relayout>=0.5.0`.

## 0.2.3 (2026-12-15)

### Fixed

- Report the agent's active phases on `apply_scope_move` refusals.
- Reject mismatched `gpu` settings inside `one_spawned_child`.
- Parse agent bind allowlist imports via `ast` (handling lazy and `from ... import` forms).

### Changed

- Require `hpcagent-bench>=1.1.7`, `hpcagent-agent>=1.1.7`, and `dace-extended>=1.1.13`.
- Drop the unused `all-moves` generated skill page; clarify `offload_env` and `hip_base_flags` docstrings.

## 0.2.2 (2026-12-15)

### Fixed

- Move skill page source to `plugin/tactics/prompt/skill-source.md` so packets only expose phase- and target-filtered
  generated skill pages.

### Changed

- Require `hpcagent-bench>=1.1.6` and `hpcagent-agent>=1.1.6`.

## 0.2.1 (2026-12-15)

### Fixed

- Gate `apply_move`, `apply_moves`, and `tune_move` by active agent phases; cache `hip_base_flags` GFX probe; pass
  offload env to spawned GPU children before sealing.
- Add `answers.py` to `plugin.toml` `agent_paths` for the bench bind allowlist.
- Detect LLVM `libomp` by `__kmpc_fork_call` symbol in `pause_openmp_pools` (fixes ROCm finalize).
- Key `FirstBuildKey` on sorted persistent blocks; pass `list_moves` filters by name; align HIP device timing and
  resource remarks with bench grading.

### Changed

- Align `tactics-phases` study packets so setups differ only in phases and tools; filter `list_move_kinds`, `list_moves`,
  and generated skill pages by active phases, families, and target.
- Render kernels from unspecialized canonical parallel form (`specialize=False`) so Tactics moves are the sole
  structural rewrites.

## 0.2.0 (2026-12-14)

### Added

- **`tactics-cpu-offload` packet** and `tactics-phases` study overlays (`TACTICS_TOOL_TEXTS`, `TACTICS_PHASE_GUIDES`).
- **Single-kernel focus workflow**: `focus_kernel` (with `<kernel>.contract.md`), `write_kernel(files=...)`,
  `time_kernel`, and `done_kernel`.
- **Transformation requests & user moves**: `request_transformation` gate (`TACTICS_REQUESTS_AT`), clustering/gating
  scripts, and `TACTICS_CATALOGUE` loading ([docs/user-moves.md](docs/user-moves.md)).
- **Manual streams & sync (`TACTICS_SYNC_MODE=manual`)**: `schedule` phase (`assign-stream`, `insert-sync`,
  `remove-sync`, `mark-nowait`), static happens-before checking, and repeated stress verification.
- **Storage & specialization moves**: `lift-transient`, `privatize-transient`, `set-lifetime`, `compress-indices`, and
  `tactics.recipes.icon_vt`.
- **Blocked-FP & relayout cast adapter**: `tactics/stages/fp_arena.py` and `tactics/stages/blocked_fp.py`.
- **Move metadata & `because`**: `LEGALITY` (`checked`/`assumed`), `INVERSE`, `MOVE_ARGS`, required `because` on
  assumed moves, and generated `docs/moves.md`.
- **Typing & packaging**: `pyright` alongside strict `mypy`; ship `reference_solutions/README.md` in the wheel.

### Changed

- **Agent-facing prompt hygiene**: enforce style and leakage rules via `tests/test_agent_text.py`; share one `tactics/wire.py`
  definition; move JSON/settings to Pydantic / `pydantic-settings`.
- **Performance & isolation**: parallel compiler-remark builds, single spawned GPU child process, cached check draws,
  batched `apply_moves` verification, and fast/full measurement modes.
- **Dependencies**: require `dace-extended>=1.1.8`, `hpcagent-bench>=1.1.0`, `dace-relayout>=0.3.0`, and
  `fp-arena>=0.3.0` from PyPI.
- **No silent fallbacks**: raise `ReferenceUnavailable` when a benchmark reference is missing; refuse missing `libomp`
  or unpausable OpenMP pools.
- Removed `read_kernel` and `tune_kernel` (replaced by `focus_kernel` and `finalize` sweep).

### Fixed

- Preserve flattened map bodies after `finish_moves` (`Session.finished`); check request leaks against staged C/C++
  references and tree bodies; journal `request_transformation`; pass `scope` through wire for `apply_move`/`apply_moves`.
- Isolate child answers to JSON only; enforce per-agent folders; kill timed-out child process trees cleanly.
- Reject no-op and multi-token LLVM pass moves; keep `tactics.build.toolchain` importable without DaCe; fix
  `compress_indices` GPU region attachment, kernel bounds/NaN handling, nested atomic checkpoints, `tune_move` cleanup,
  and `plan_map_if` pre-copy refusals.

## 0.1.4 (2026-11-27)

- Require `hpcagent-bench>=1.0.5` and `dace-extended>=1.0.5` from PyPI.
- Serve Tactics tools via `[judge_mcp]`; add `drop-implied-guard`; flag runtime-sized temporaries; harden `doall-fission`,
  `set-schedule-cpu`, persistent GPU kernels, and NFS scratch cleanup.

## 0.1.3 (2026-11-26)

- Run Tactics as a bench user plugin in CI and include `plugin/tactics` in the sdist.

## 0.1.2 (2026-11-26)

- Publish on PyPI as `dace-tactics`.

## 0.1.1 (2026-11-26)

First PyPI release.

### Added

- **Pass-move agent** (`tactics-passes`): step-by-step MLIR/LLVM compiler pass moves with loop outlines and rollback.
- **Standalone MCP server** (`tactics-mcp`): stdio MCP interface backed by `tactics.wire`.

### Fixed & Changed

- Preserve GPU staging/TMA/pipelining across re-placement; support scoped replay; fix `set_scope` interstate scalars,
  short GPU `dim3` padding, persistent GPU block sizing, conditional region walks, and MLIR builtin headers.
- Drop hard dependency on `hpcagent-bench` (optional `[bench]` extra); rename plugin, route, packets, settings, and
  record file from `nestforge` to `tactics`; speed up `list_moves` snapshot probing and CI.

## 0.1.0 (2026-11-23)

Initial release (formerly NestForge): `Session` API, 7-stage pipeline with deterministic defaults, stable structure
tree, Python kernel oracles, CPU/GPU builds, MPI communication nodes, HPCAgent-Bench plugin, reference replay, and
run-statistics scripts.
