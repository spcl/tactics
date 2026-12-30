<!-- Copyright 2021-2026 ETH Zurich and the Tactics authors. -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->

# Tactics

Tactics lets an agent optimize whole DaCe programs on CPU and GPU. Every change is a checked move.

- A **tactic** is a transformation rule, such as `tile-for` or `doall-fusion`.
- A **move** applies a tactic to labeled rows of the program.
- The moves of an episode form a recipe that replays.

Install it with `pip install "dace-tactics[bench]"`. Import it as `tactics`.

Every stage has a deterministic default. One `Session` API therefore serves scripts, agents and interactive use.
Tactics checks each kernel against its Python oracle. It checks the whole program against the benchmark reference.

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

An agent makes the same calls as tools. Use the HPCAgent-Bench plugin or any MCP client:

```bash
export HPCAGENT_BENCH_USER_PLUGIN_DIRS="$PWD/plugin/tactics"   # bench plugin
tactics-mcp jacobi_1d --preset S                              # standalone MCP server over stdio
```

The [samples page](docs/samples.md) shows these with their output. It also builds a bench submission and replays a
reference solution.

## The seven stages

| Stage | Decides | Default | Agent tool |
|---|---|---|---|
| [1 Canonicalize](docs/stages.rst#stage-1-canonicalize) | canonical parallel form (CPF) | DaCe canonicalization with its fusion stage | |
| [2 Moves](docs/stages.rst#stage-2-moves) | loop and dataflow rewrites | canonicalization's stages after fusion | `apply_move` |
| [3 Scopes](docs/stages.rst#stage-3-scopes) | which regions become kernels | parallel maps, other loops whole | `set_scope`, `unset_scope` |
| [4 Placement](docs/stages.rst#stage-4-placement) | CPU vs. GPU per kernel | parallel on GPU, sequential on CPU | `apply_scope_move`, `finalize_scope` |
| [5 Kernels](docs/stages.rst#stage-5-kernels) | kernel source code | unspecialized CPF C++ / CUDA / HIP | `write_kernel` |
| [6 Variants](docs/stages.rst#stage-6-variants) | compiler, FP mode, cost model | fastest oracle-verified variant | `finalize` |
| [7 Feedback](docs/stages.rst#stage-7-feedback) | what to optimize next | ranked hints, program/kernel timings, transfers | `get_performance` |

## The program as a tree

Agents read the program as a tree of labeled rows, such as `for`, `if`, `state`, `doall` and `lib_*`. They do not
read raw SDFGs. A row keeps its label while it lives. A move retires the labels it consumes.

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

- **HPCAgent-Bench plugin** ([plugin/tactics](plugin/tactics)). A packet selects the phases and tools of an agent.
  - `tactics`: structured moves.
  - `tactics-full`: moves and kernel editing.
  - `tactics-subagents`: one subagent per kernel.
  - `tactics-requests`: also records missing moves.
  - `tactics-llvm`, `tactics-mlir`, `tactics-passes`: compiler-pass baselines.
- **Standalone MCP server.** `tactics-mcp KERNEL [--preset S] [--datatype float64] [--gpu]` serves the same tools
  over stdio. `tactics/wire.py` defines them once. Inside HPCAgent-Bench, the judge serves them at
  `POST /tactics/mcp`.
- **Execution model.**
  - Measuring and building tools hold a device slot.
  - A measuring tool runs the missing stages with their defaults on a copy.
  - Read calls never change the program.
  - The server journals every change, so it can rebuild a crashed session.

## Install and test

```bash
pip install "dace-tactics[bench]"          # all seven stages and tactics-mcp
pip install "dace-tactics[dace-extended]"  # without checks and timings
```

HPCAgent-Bench checks and times the kernels. Without it, `sweep`, `feedback` and `tactics-mcp` stop with an error that
names the missing install.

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

Building CPU programs with top-level tensor transposes needs `HPTT_ROOT`. Some ML kernels need the PyTorch reference
of KernelBench. Set the bench config key `ml.kernelbench_dir` in the run file for them.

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
