<!-- Copyright 2021-2026 ETH Zurich and the Tactics authors. -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->

# Tactics

Tactics lets an agent optimize whole DaCe programs on CPU and GPU through legal, checked moves. A **tactic** is a
transformation rule (`tile-for`, `doall-fusion`, `interchange-for-doall`, ...); a **move** applies a tactic to labeled
rows of the program; the ordered moves of an episode form a replayable recipe. Install with `pip install dace-tactics`
and import as `tactics`.

Every stage has a deterministic default, so the same `Session` API works unattended, with an agent, or interactively.
Every kernel is verified against its Python oracle and the whole program against the benchmark reference.

| Stage | Decides | Default | Call |
|---|---|---|---|
| [1 Canonicalize](docs/stages.md#stage-1-canonicalize) | canonical parallel form (CPF) | DaCe canonicalization up to fusion | |
| [2 Moves](docs/stages.md#stage-2-moves) | loop and dataflow rewrites | canonicalization's fusion stage | `apply_move` |
| [3 Scopes](docs/stages.md#stage-3-scopes) | which regions become kernels | parallel maps; sequential/mixed loops whole | `set_scope`, `unset_scope` |
| [4 Placement](docs/stages.md#stage-4-placement) | CPU vs. GPU per kernel | parallel on GPU, sequential on CPU | `apply_scope_move`, `finalize_scope` |
| [5 Kernels](docs/stages.md#stage-5-kernels) | kernel source code | unspecialized CPF C++ / CUDA / HIP | `write_kernel` |
| [6 Variants](docs/stages.md#stage-6-variants) | compiler, FP mode, cost model | fastest oracle-verified variant | `finalize` |
| [7 Feedback](docs/stages.md#stage-7-feedback) | what to optimize next | ranked hints, program/kernel timings, transfers | `get_performance` |

## Agent plugin & MCP server

- **HPCAgent-Bench plugin** ([plugin/tactics](plugin/tactics)): point `HPCAGENT_BENCH_USER_PLUGIN_DIRS` at it. Packets
  select which phases and tools an agent receives (`tactics` for structured moves, `tactics-full` for moves through
  kernel editing, `tactics-subagents` for per-kernel subagents, `tactics-requests` for logging missing moves, and
  `tactics-llvm` / `tactics-mlir` / `tactics-passes` for compiler-pass baselines).
- **Standalone MCP server**: `tactics-mcp KERNEL [--preset S] [--datatype float64] [--gpu]` exposes the same tools
  (defined once in `tactics/wire.py`) over stdio. Inside HPCAgent-Bench, the judge serves them at `POST /tactics/mcp`.
- **Execution model**: measuring tools (`get_performance`, `write_kernel`, `time_kernel`, `finalize`, `tune_move`,
  `apply_moves`, `apply_schedule_move`) hold a device slot and evaluate unreached stages using defaults on a copy.
  Read calls never mutate the program. All state-changing calls are journaled so a crashed session rebuilds cleanly.

## Quick start

```bash
python examples/quickstart.py --device cpu --out quickstart_out
python examples/quickstart.py --device gpu --kernel jacobi_1d --out quickstart_jacobi
```

Replay a benchmark's reference solution against the default pipeline:

```bash
python -m tactics.replay reference_solutions/<kernel>.py
```

## The program as a tree

Agents inspect the program as a tree of labeled rows (`for`, `while`, `if`, `state`, `doall`, `lib_*`) rather than raw
SDFGs. Labels never change for surviving rows and are never reused after a move retires them.

```text
SDFG 'blur_steps'
|- for0  _loop_it_0=0:T  num_states=4
|  `- state3  reads=['A', 'B'] writes=['A', 'B']
|     |- doall3  [_loop_it_1=0:N - 2]  reads=['A'] writes=['Tmp0']  num_states=1
|     |  : Tmp0[_loop_it_1] = A[_loop_it_1] + A[_loop_it_1 + 1]
|     |  `- state4  reads=['A'] writes=['Tmp0']
|     `- lib_copy0  LIBNODE Copy [Auto]  reads=['B'] writes=['A']
`- state2  doalls=1  reads=['A', 'W'] writes=['y']
```

See [docs/ir.md](docs/ir.md) for the tree contract and [docs/moves.md](docs/moves.md) for every move kind.

## Install and test

```bash
pip install dace-tactics
```

From a checkout (Linux):

```bash
sudo bash scripts/setup_apt.sh                                         # compilers, libomp, BLAS, binutils
export "$(bash scripts/setup_hptt.sh "$HOME/hptt" | tail -1)"         # HPTT for CPU tensor transposes
uv sync --extra bench --group dev
pre-commit install
pytest -m "not integration and not cloudsc and not gpu and not vendor" # unit suite
pytest -m integration                                                  # compile & run tests
pytest -m cloudsc                                                      # end-to-end CloudSC check
```

Keep `HPTT_ROOT` set when building CPU programs with top-level tensor transposes. For ML kernels needing KernelBench's
PyTorch reference, set the bench config key `ml.kernelbench_dir` in the run file.

## Layout

```text
tactics/              Session API, typed records, stages, IR tree/oracle, build/isolation, corpus bridge
plugin/tactics/       HPCAgent-Bench plugin: MCP endpoint, judge route, agent prompts and packets
tactics_bench/        Non-LLM and CI-stub optimizer columns for HPCAgent-Bench
reference_solutions/  Per-benchmark reference move scripts replayed by tactics/replay.py
```

## Documentation

- [Code map and extending Tactics](docs/README.md) · [Packages](docs/packages.md)
- [Stages](docs/stages.md) · [Phases](docs/phases.md) · [Move kinds](docs/moves.md) · [Move families](docs/move-families.md) · [User moves](docs/user-moves.md)
- [Structure tree (IR)](docs/ir.md) · [Subtree answers](docs/subtree-answers.md) · [Python oracle](docs/oracle.md) · [Kernel DAG](docs/depends.md)
- [Build and runtime linking](docs/build.md) · [FP modes and vectorization](docs/fp-and-vectorization.md) · [Plugin record](docs/plugin-record.md)
- [Reference solutions](reference_solutions/README.md) · [Contributor guidelines](AGENTS.md)

## References

- Stage 1 builds on *The Canonical Parallel Form as a Substrate for Parallelizing Compilers and Agentic Optimizers*.
- Benchmark kernels and references come from *HPCAgent-Bench*.
