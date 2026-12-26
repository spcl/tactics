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
`- state1  doalls=1  reads=['A'] writes=['B']
```

The two loops are one doall: canonicalization fuses, and runs nothing after its fusion.

## 2. Read the tree and apply a move

Rows print collapsed. `expand` opens them, and `list_moves` names every legal move with the labels it takes.

```python
session.expand(["state1"])
for move in session.list_moves("tile-doall"):
    print(move.kind, move.labels)

result = session.apply_move("tile-doall", ["doall2"], tile_sizes=[64])
print(result.status, result.reason)
print(session.describe(bodies=True))
```

```text
tile-doall ('doall2',)
MoveStatus.APPLIED MapTiling
SDFG 'scale_shift'
`- state1  reads=['A'] writes=['B']
   `- doall3  [tile_i=0:N:64]  reads=['A'] writes=['B']
      `- doall4  [i=tile_i:Min(N - 1, tile_i + 63) + 1]  reads=['A'] writes=['B']  num_states=1
         : tmp2 = A[i] * 2.0
         : B[i] = tmp2 + 1.0
```

The new rows get the fresh labels `doall3` and `doall4`, and `doall2` is retired. A move that does not apply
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
['extcall_doall3']
{'extcall_doall3': 'cpu'}
21 g++:contract-fma:cheap
kernel times: extcall_doall3 5.3 us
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

KERNEL = "tsvc_2_s231"
CONFIGS = (Context("cpu", 72, "M"),)


def solve(s: Script, ctx: Context) -> None:
    s.apply(s.pick("interchange-for-doall", reads=["bb"], writes=["aa"]))
```

`--config` picks another `device:threads:preset` than the script's `CONFIGS`:

```bash
python -m tactics.replay reference_solutions/tsvc_2_s231.py --config cpu:8:S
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
