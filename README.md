<!-- Copyright 2021-2026 ETH Zurich and the Tactics authors. -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->

# Tactics

Tactics lets an agent optimize a DaCe program only through legal, checked moves. A move applies one transformation
(`tile-for`, `doall-fusion`, ...) to labeled rows of the program. The ordered moves of an episode are its recipe,
which replays the result. Install with `pip install dace-tactics`, import as `tactics`.

Tactics canonicalizes a program, reshapes its loop nests with moves, cuts it into kernels, places each kernel on the
CPU or GPU, builds and sweeps each kernel, and reports what to change next. Every kernel is checked against its
Python oracle, the whole program against the benchmark's reference. Every stage has a default, so the same `Session`
API runs with no agent, an agent or a human.

| Stage | Decides | Default | Call |
|---|---|---|---|
| [1 Canonicalize](docs/stages.md#stage-1-canonicalize) | canonical parallel form (CPF) | DaCe canonicalization up to fusion | |
| [2 Moves](docs/stages.md#stage-2-moves) | fusion, fission, interchange, tiling, layout, ... | DaCe's fusion stage | `apply_move` |
| [3 Scopes](docs/stages.md#stage-3-scopes) | which regions become kernels | every top-level parallel map | `set_scope`, `unset_scope` |
| [4 Placement](docs/stages.md#stage-4-placement) | device per kernel | parallel on GPU, sequential on CPU | `apply_scope_move`, `finalize_scope` |
| [5 Kernels](docs/stages.md#stage-5-kernels) | each kernel's code | CPF C++ (CPU) or CUDA/HIP (GPU) | `write_kernel` |
| [6 Variants](docs/stages.md#stage-6-variants) | compiler and FP mode | fastest variant matching the oracle | `finalize` |
| [7 Feedback](docs/stages.md#stage-7-feedback) | what to try next | times, hints, transfers | `get_performance` |

## Agents

[plugin/tactics](plugin/tactics) is an HPCAgent-Bench plugin: point `HPCAGENT_BENCH_USER_PLUGIN_DIRS` at it and pick a
packet. `tactics` offers the moves. `tactics-full` adds scopes, placement and hand-written kernels. `tactics-subagents`
hands each kernel to a subagent. `tactics-llvm`, `tactics-mlir` and `tactics-passes` are baselines that choose compiler
passes instead of moves. Tools and their phases are declared once in `tactics/wire.py`, the packets in
`plugin/tactics/plugin.toml`.

`tactics-mcp KERNEL [--preset S] [--gpu]` serves the same tools over MCP for any client.

## The program as a tree

The agent reads the program as a tree of labeled rows and acts on it by label. For

```python
@dace.program
def blur_steps(A: dace.float64[N], B: dace.float64[N], W: dace.float64[N, N], y: dace.float64[N]):
    for t in range(T):
        B[1:-1] = (A[:-2] + A[1:-1] + A[2:]) / 3.0
        A[1:-1] = B[1:-1]
    y[:] = W @ A
```

`get_cpf` prints:

```text
SDFG 'blur_steps'
|- for0  _loop_it_0=0:T  num_states=4
|  `- state3  doalls=4  reads=['A', 'B'] writes=['A', 'B']
`- state2  doalls=1  reads=['A', 'W'] writes=['y']
```

and `view_tree expand=[state3, doall3, doall4]` opens rows:

```text
SDFG 'blur_steps'
|- for0  _loop_it_0=0:T  num_states=4
|  `- state3  reads=['A', 'B'] writes=['A', 'B']
|     |- doall3  [_loop_it_1=0:N - 2]  reads=['A'] writes=['A_slice_plus_A_slice']  num_states=1
|     |  : A_slice_plus_A_slice[_loop_it_1] = A[_loop_it_1] + A[_loop_it_1 + 1]
|     |  `- state4  reads=['A'] writes=['A_slice_plus_A_slice']
|     |- doall4  [_loop_it_2=0:N - 2]  reads=['A', 'A_slice_plus_A_slice'] writes=['A_slice_A_slice_plus_A_slice']  num_states=1
|     |  : A_slice_A_slice_plus_A_slice[_loop_it_2] = A_slice_plus_A_slice[_loop_it_2] + A[_loop_it_2 + 2]
|     |  `- state5  reads=['A', 'A_slice_plus_A_slice'] writes=['A_slice_A_slice_plus_A_slice']
|     |- doall5  [_loop_it_3=0:N - 2]  reads=['A_slice_A_slice_plus_A_slice'] writes=['B']  num_states=1
|     `- lib_copy0  LIBNODE Copy [Auto]  reads=['B'] writes=['A']
`- state2  doalls=1  reads=['A', 'W'] writes=['y']
```

Rows are `for`, `state`, `doall` and `lib_*`, with reads, writes and labels ([the IR](docs/ir.md)). A move retires
the labels it rewrote. [docs/moves.md](docs/moves.md) lists every move kind.

## Install and test

```bash
pip install dace-tactics
```

From a checkout:

```bash
sudo bash scripts/setup_apt.sh                                          # compilers, libomp, BLAS (Ubuntu)
export "$(bash scripts/setup_hptt.sh "$HOME/hptt" | tail -1)"          # HPTT, needed for CPU tensor transposes
uv sync --extra bench --group dev
pre-commit install
pytest -m "not integration and not cloudsc and not gpu and not vendor"  # unit set
```

`python examples/quickstart.py --device cpu --out quickstart_out` runs every default on one bench kernel and saves each
stage's output. `python -m tactics.replay reference_solutions/<kernel>.py` replays a reference solution.

ML kernels (`conv2d_*`) need `HPCAGENT_BENCH_ML_KERNELBENCH_DIR` pointing at a KernelBench checkout for their
reference. Linux only.

## More

[How the code is organized and how to extend it](docs/README.md) · [the IR](docs/ir.md) · [oracle](docs/oracle.md) ·
[kernel DAG](docs/depends.md) · [build](docs/build.md) · [FP modes](docs/fp-and-vectorization.md) ·
[packages](docs/packages.md) · contributors read [AGENTS.md](AGENTS.md).

Stage 1 builds on *The Canonical Parallel Form as a Substrate for Parallelizing Compilers and Agentic Optimizers*.
The benchmark kernels come from *HPCAgent-Bench*.
