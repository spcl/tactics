<!-- Copyright 2026-2026 ETH Zurich and the Tactics authors. -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->

# Samples

Each sample runs as shown on a Linux checkout set up as in the
[README](https://github.com/spcl/tactics#install-and-test). Outputs are from a CPU run.

## 1. A session over a DaCe program

A `Session` owns one SDFG and walks it through the seven [stages](stages.rst). Every stage has a default, so the
calls below are all a program needs.

```python
import dace
import numpy as np

from tactics.session import Session

N = dace.symbol("N")


@dace.program
def scale_shift(A: dace.float64[N], B: dace.float64[N]) -> None:
    tmp = np.empty(N, dace.float64)
    for i in dace.map[0:N]:
        tmp[i] = A[i] * 2.0
    for i in dace.map[0:N]:
        B[i] = tmp[i] + 1.0


session = Session(scale_shift.to_sdfg(), sizes={"N": 1024}, work_dir="work")
print(session.canonicalize())  # stage 1: the canonical parallel form
```

```text
SDFG 'scale_shift'
`- state1  doalls=2  reads=['A'] writes=['B']
```

## 2. Read the tree and apply a move

Rows print collapsed. `expand` opens them, and `list_moves` names every legal move with the labels it takes.

```python
session.expand(["state1"])
for move in session.list_moves("doall-fusion"):
    print(move.kind, move.labels)

result = session.apply_move("doall-fusion", ["doall2", "doall3"])
print(result.status, result.reason)
print(session.describe(bodies=True))
```

```text
doall-fusion ('doall2', 'doall3')
MoveStatus.APPLIED MapFusionVertical
SDFG 'scale_shift'
`- state1  reads=['A'] writes=['B']
   `- doall4  [_loop_it_0=0:N]  reads=['A'] writes=['B']  num_states=2
      : tmp = A[_loop_it_0] * 2.0
      : B[_loop_it_0] = tmp + 1.0
```

The fused row gets the fresh label `doall4`, and `doall2` and `doall3` are retired. A move that does not apply
returns its refusal and leaves the program unchanged. `session.undo()` takes back the last move. The
[move kinds](moves.rst) page lists every kind and its arguments, and [the structure tree](ir.rst) defines the rows.

## 3. Kernels, placement, and variants

Stage 3 cuts the program into kernels, stage 4 places each kernel on a device, and stage 6 builds and times every
compiler configuration and links the fastest one that matches the kernel's oracle.

```python
print([kernel.name for kernel in session.default_scopes()])
print(session.place().devices)
for kernel in session.list_kernels():
    sweep = session.sweep(kernel.name)
    print(sweep.cells, sweep.winner)
print(session.feedback())
```

```text
['extcall_doall4']
{'extcall_doall4': 'cpu'}
21 g++:contract-fma:cheap
kernel times: extcall_doall4 5.3 us
no hints: every kernel is correct and nothing stands out.
```

`set_scope` and `unset_scope` replace the default scopes, `place` takes a `{kernel: device}` mapping, and
`write_kernel` swaps in hand-written kernel source checked against the oracle. See [stages](stages.rst).

## 4. A bench kernel from start to submission

[examples/quickstart.py](https://github.com/spcl/tactics/blob/main/examples/quickstart.py) loads an HPCAgent-Bench
kernel, runs every stage default, and saves the tree, kernels, generated program, sweep winners, and feedback.

```bash
python examples/quickstart.py --device cpu --out quickstart_out
python examples/quickstart.py --device gpu --kernel jacobi_1d --out quickstart_jacobi
```

A session started from a bench kernel can build the bench submission: `session.finalize()` returns the library to
submit and the source the library was built from.

## 5. A reference solution

A reference solution is a short script that picks moves by what they read and write, without row labels, so the
solution survives label changes. `python -m tactics.replay` replays the script against the default pipeline.

```python
from tactics.replay import Context, Script

KERNEL = "bfs"
CONFIGS = (Context("gpu", 1, "M"),)


def solve(s: Script, ctx: Context) -> None:
    s.session.run_defaults("moves")
    if ctx.device == "gpu":
        s.apply(s.pick("interchange-doall-for", writes=["reach"]))
    s.finish()
```

```bash
python -m tactics.replay reference_solutions/bfs.py
```

## 6. Tactics for an agent

The same calls reach an agent as tools. Through HPCAgent-Bench, point the bench at the plugin and pick a packet:

```bash
export HPCAGENT_BENCH_USER_PLUGIN_DIRS="$PWD/plugin/tactics"
python -m hpcagent_agent.plugins install
python -m hpcagent_bench.plugins check
```

Without the bench, `tactics-mcp` serves the tools over stdio for any MCP client:

```bash
tactics-mcp jacobi_1d --preset S --datatype float64
```

[Phases](phases.rst) lists which tools each phase offers, and the [plugin record](plugin-record.rst) describes what
an episode stores.
