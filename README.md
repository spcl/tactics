<!-- Copyright 2021-2026 ETH Zurich and the Tactics authors. -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->

# Tactics

Tactics lets an agent optimize whole DaCe programs on CPU and GPU through legal, checked moves. A **tactic** is a
transformation rule (`tile-for`, `doall-fusion`, `interchange-for-doall`, ...), a **move** applies a tactic to labeled
rows of the program, and the ordered moves of an episode form a replayable recipe. Install with
`pip install "dace-tactics[dace-extended]"` and import as `tactics`.

Every stage has a deterministic default, so the same `Session` API works unattended, with an agent, or interactively.
Every kernel is verified against its Python oracle and the whole program against the benchmark reference.

## Core samples

Optimize a DaCe program in Python:

```python
from tactics.session import Session

session = Session(program.to_sdfg(), sizes={"N": 1024})  # program: any @dace.program
session.canonicalize()  # 1: canonical parallel form, loops fused
session.expand(["state1"])  # open a row of the structure tree
session.apply_move("tile-doall", ["doall2"], tile_sizes=[64])  # 2: a checked move on a labeled row
session.default_scopes()  # 3: kernels
session.place()  # 4: a device per kernel
for kernel in session.list_kernels():
    session.sweep(kernel.name)  # 5-6: build, keep the fastest correct variant
print(session.feedback())  # 7: what to optimize next
```

Hand the same calls to an agent, through the HPCAgent-Bench plugin or any MCP client:

```bash
export HPCAGENT_BENCH_USER_PLUGIN_DIRS="$PWD/plugin/tactics"   # bench plugin
tactics-mcp jacobi_1d --preset S                              # standalone MCP server over stdio
```

The [samples page](docs/samples.md) runs these end to end with their output, plus a bench kernel to submission and a
reference solution replay.

## The seven stages

| Stage | Decides | Default | Agent tool |
|---|---|---|---|
| [1 Canonicalize](docs/stages.rst#stage-1-canonicalize) | canonical parallel form (CPF) | DaCe canonicalization with its fusion stage | |
| [2 Moves](docs/stages.rst#stage-2-moves) | loop and dataflow rewrites | canonicalization's stages after fusion | `apply_move` |
| [3 Scopes](docs/stages.rst#stage-3-scopes) | which regions become kernels | parallel maps; sequential/mixed loops whole | `set_scope`, `unset_scope` |
| [4 Placement](docs/stages.rst#stage-4-placement) | CPU vs. GPU per kernel | parallel on GPU, sequential on CPU | `apply_scope_move`, `finalize_scope` |
| [5 Kernels](docs/stages.rst#stage-5-kernels) | kernel source code | unspecialized CPF C++ / CUDA / HIP | `write_kernel` |
| [6 Variants](docs/stages.rst#stage-6-variants) | compiler, FP mode, cost model | fastest oracle-verified variant | `finalize` |
| [7 Feedback](docs/stages.rst#stage-7-feedback) | what to optimize next | ranked hints, program/kernel timings, transfers | `get_performance` |

## The program as a tree

Agents inspect the program as a tree of labeled rows (`for`, `while`, `if`, `state`, `doall`, `lib_*`) instead of raw
SDFGs. A row keeps its label while it lives, and a move retires the labels it consumed.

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

## Agent plugin and MCP server

- **HPCAgent-Bench plugin** ([plugin/tactics](plugin/tactics)): packets select the phases and tools an agent
  receives: `tactics` for structured moves, `tactics-full` for moves through kernel editing, `tactics-subagents` for
  per-kernel subagents, `tactics-requests` for logging missing moves, and `tactics-llvm`, `tactics-mlir`, and
  `tactics-passes` for compiler-pass baselines.
- **Standalone MCP server**: `tactics-mcp KERNEL [--preset S] [--datatype float64] [--gpu]` serves the same tools
  (defined once in `tactics/wire.py`) over stdio. Inside HPCAgent-Bench, the judge serves them at `POST /tactics/mcp`.
- **Execution model**: measuring tools (`get_performance`, `write_kernel`, `time_kernel`, `finalize`, `tune_move`,
  `apply_moves`, `apply_schedule_move`) hold a device slot and run unreached stages with their defaults on a copy.
  Read calls never change the program. Every state-changing call is journaled, so a crashed session rebuilds cleanly.

## Install and test

```bash
pip install "dace-tactics[dace-extended]"
```

From a checkout (Linux):

```bash
sudo bash scripts/setup_apt.sh                                         # compilers, libomp, BLAS, binutils
export "$(bash scripts/setup_hptt.sh "$HOME/hptt" | tail -1)"         # HPTT for CPU tensor transposes
uv sync --extra dace-extended --extra bench --group dev
pre-commit install
pytest -m "not integration and not cloudsc and not gpu and not vendor" # unit suite
pytest -m integration                                                  # compile and run tests
pytest -m cloudsc                                                      # end-to-end CloudSC check
```

Keep `HPTT_ROOT` set when building CPU programs with top-level tensor transposes. For ML kernels that need
KernelBench's PyTorch reference, set the bench config key `ml.kernelbench_dir` in the run file.

Build the documentation with `uv sync --group docs` and `sphinx-build -W -b html docs docs/_build`.

## Layout

```text
tactics/              Session API, typed records, stages, IR tree and oracle, build and isolation, corpus bridge
plugin/tactics/       HPCAgent-Bench plugin: MCP endpoint, judge route, agent prompts and packets
tactics_bench/        Non-LLM and CI-stub optimizer columns for HPCAgent-Bench
reference_solutions/  Per-benchmark reference move scripts replayed by tactics/replay.py
docs/                 Sphinx site: concept pages, samples, and the API reference
```

## Documentation

- [Samples](docs/samples.md) · [Code map](docs/code-map.rst) · [Packages](docs/packages.rst)
- [Stages](docs/stages.rst) · [Phases](docs/phases.rst) · [Move kinds](docs/moves.rst) · [Move categories](docs/move-categories.rst) · [User moves](docs/user-moves.rst)
- [Structure tree (IR)](docs/ir.rst) · [Subtree answers](docs/subtree-answers.rst) · [Python oracle](docs/oracle.rst) · [Kernel DAG](docs/depends.rst)
- [Build and runtime linking](docs/build.rst) · [FP modes and vectorization](docs/fp-and-vectorization.rst) · [Plugin record](docs/plugin-record.rst)
- [Reference solutions](reference_solutions/README.md) · [Contributor guidelines](AGENTS.md)

## References

- Stage 1 builds on *The Canonical Parallel Form as a Substrate for Parallelizing Compilers and Agentic Optimizers*.
- Benchmark kernels and references come from *HPCAgent-Bench*.
