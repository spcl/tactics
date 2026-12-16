<!-- Copyright 2021-2026 ETH Zurich and the Tactics authors. -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->

# The structure tree: Tactics' IR

[Overview](../README.md) · [Stages](stages.md) · [Code map](README.md)

The agent never reads the SDFG. It reads the **structure tree**: one row per control-flow block, doall and library
call, each with a stable label. A move names its rows by label. Code: `tactics/ir/introspect.py` (rendering),
`tactics/ir/names.py` (labels), `tactics/ir/emit_python.py` and `emit_c.py` (bodies).

## An example

`axpy` repeated `T` times, then a reversed copy and a sum, after canonicalization. Closed, the program is one row:

```text
SDFG 'axpy_then_reverse'
`- state2  doalls=4  reads=['x', 'y', 'z'] writes=['s', 'y', 'z']
```

`view_tree expand=[state2, doall2, doall3, doall4]` opens the state and its doalls; bodies print as Python by default:

```text
`- state2  reads=['x', 'y', 'z'] writes=['s', 'y', 'z']
   |- doall2  [_loop_it_0=0:T]  accum=(y += over _loop_it_0)  reads=['x'] writes=['y']
   |  `- doall3  [_loop_it_1=0:N]  accum=(y +=)  reads=['x'] writes=['y']  num_states=1
   |     : tmp5 = 2.0 * x[_loop_it_1]
   |     : y[_loop_it_1] = y[_loop_it_1] + tmp5
   |     `- state3  reads=['x'] writes=['tmp5']
   |- doall4  [_loop_it_2=0:N]  reads=['y'] writes=['z']  num_states=1
   |  : z[_loop_it_2] = y[N - _loop_it_2 - 1] * 3.0
   |  `- state4  reads=['y'] writes=['z']
   |- lib_reduce0  LIBNODE Reduce [CPU]  reads=['z'] writes=['tmp3']
   `- lib_copy0  LIBNODE Copy [tasklet]  reads=['tmp3'] writes=['s']
```

`view_tree c=[state2]` prints the same bodies as C, and `get_work_depth` gives each row's work and depth.

## Rows

| Row | SDFG object | Meaning |
|---|---|---|
| `for<n>  <var>=<lo>:<hi>` | `LoopRegion` | a sequential loop |
| `while<n>  <cond>` | `LoopRegion` with no known range | a loop until its condition fails |
| `if<n>` and its branches | `ConditionalBlock` | the first branch whose condition holds runs |
| `state<n>` | `SDFGState` | one dataflow step |
| `doall<n>  [<p>=<lo>:<hi>, ...]` | `MapEntry` | a parallel loop: iterations independent |
| `lib_<family><n>  LIBNODE <Kind> [<impl>]` | `LibraryNode` | a library call with its implementation |
| `lib_comm<n>  COMM <Kind>` | communication node | an MPI exchange, with what it sends and receives |
| `: <statement>` | body of a leaf doall | what one iteration computes |

Children print below their parent in execution order, the same on every run. Fields:

- `reads=[..] writes=[..]`: the containers a row reads and writes.
- `doalls=<k>`: the doalls and library calls of a closed state.
- `accum=(<target> <op>= over <axes>)`: an accumulation leaving the doall.
- `num_states=<k>`: the states under an innermost loop or a doall holding a nest.

## Programs that communicate

After every move a program with communication rows keeps four invariants, or the move is undone and refused
([design](design/comm-nodes.md)): the loops and order around each row stay the same, no block touches a buffer
while it is in flight, each row keeps a state of its own, and no kernel holds a row.

## Labels and names

A label is `<kind><n>`, unique across the program and never reused. A row keeps its label while it lives. A move
retires the labels of the rows it consumed and names what it made afresh, so an old label either still names the same
row or is refused as unknown. Generated temporaries are renamed `tmp<n>` (one element) or `Tmp<n>` (an array), so
the tree, the kernel source and a move's `container=` use one name.

## Bodies: Python or C

Bodies print as NumPy-flavoured Python by default. `c=[labels]` prints them as C from the live program, so vector
intrinsics show as written. `python=[labels]` switches back. A row inherits the language of the nearest row around
it.

## View calls change nothing

`view_tree` takes `expand`, `collapse`, `c` and `python` and prints the tree after them. `get_work_depth`,
`list_move_kinds` and `list_moves` are reads too. No read call touches the program. Moves, defaults, scopes,
kernel writes, `get_performance` and `tune_move` are program calls.

## What the tree leaves out

Memlet subsets outside bodies, access nodes, ordering edges, most interstate conditions, storage and schedules. Move
legality is DaCe's check on the full SDFG, never the tree's.
