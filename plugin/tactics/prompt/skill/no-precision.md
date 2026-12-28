## The tree

`get_cpf` and `view_tree` print the program as a tree headed by `SDFG '<name>'`. Each row has a label, its name in
every later call.

Rows print as `for`, `while`, `if`, `state`, `doall` and `lib_*`, with reads, writes and labels.

| field | means |
|---|---|
| `reads=[..] writes=[..]` | the arrays a row reads and writes, where a state leaves out a temporary only it uses |
| `doalls=<k>` | on a closed state: its doalls and library calls |
| `num_states=<k>` | the states under a loop or doall |
| `accum=(y += over i)` | the doall adds into `y` across `i`, and `accum=(y +=)` means each iteration adds into its own element |
| `[<implementation>]` | how a library call is built: the fastest this host has (`OpenBLAS`, `FFTW3`, a device library), until you set another |

- **Names.** Labels are never reused, and a move retires the labels it took. Arguments keep the program's names.
- **What shows.** A closed state is one line. `view_tree expand=[labels]` opens a state (its doalls as rows) or a
  doall (its statements, nested doalls, and the states of its body, where `subgraph-fission` cuts). `collapse=[labels]`
  closes one. Bodies print as Python, `c=[labels]` prints them as C (vectorized tiles, inline assembly), `python=[labels]`
  goes back. None of these changes the program, and a move keeps the view of every row it does not retire.
  `root=<label>` prints only that row's subtree.
- **After a move.** An applied move answers with the subtree it rewrote, under the rows around it: replace those
  lines in the tree you hold, the rest is unchanged. Read the whole tree again only when the answer says
  `The whole tree:` (it then carries it) or you lost track.
- **Order.** Inside a state, doalls are ordered only by the data they share. Between two states everything in the
  first finishes before the second starts, so doalls of different states never fuse: fuse the loops around them.
  Loops and branches hold states.
- **Kernels.** By default each top-level doall (with what it holds) or library call is one kernel, run on CPU threads
  or on the GPU. A kernel is a scope that can hold several rows. A top-level loop stays on the host and launches the
  kernels in it.

## Answers

Answers come as lines: the verdict first (`speedup=… correct=…`), the other fields as `name=value`, lists of
records as tables under a `cells:`, `kernels:` or `transfers:` line.

A move changes how the program runs and keeps what it computes. Each kind says who answers for that:

- **checked**: Tactics' legality check (DaCe's `can_be_applied` or a dependence analysis) shows the rewrite valid for
  every input, or the move is refused. `for-to-doall` with `force=true` skips the write checks.
- **assumed**: valid only if a fact about the inputs holds that Tactics cannot check. You answer for it with a
  required `because`, the fact in plain words, kept in the journal and the report. The oracle check still runs at
  the check sizes, which may not reveal a wrong assumption.
- **checked|assumed**: checked when Tactics proves this application, else refused until `because` states the fact. The
  refusal says what is not proven.
- **Specializing**: `propagate-config` takes a list of values per name (`{"mode": [0, 1]}`). The program runs the
  body specialized for the combination the arguments equal, and the original body for any other value, so it is
  checked. A single-value list is a specialization on that value plus the original branch. `specialize-symbol` (`symbol`,
  `value`, `because`) fixes one name to one value and keeps no original body: use it only for a name the grading
  section does not list with several values. Take config values from the grading section's listed choices. Sizes are
  ranges, drawn fresh per input: never specialize a size.
- **Leaving a loop early**: `early-exit` takes `condition`, tested after each iteration, such as `err < bound` or
  `changed[0] == 0`, and `because`, why the skipped iterations change nothing beyond the task's tolerance. The names are
  those the tree shows, inside a kernel too. The condition takes comparisons, `and`, `or`, `not`, `+ - *` and `abs`
  (no division: write `x < bound * y`). A sum or a maximum it needs (whether a sweep changed anything) must already be a
  scalar of the program: `early-exit` builds none. It closes most other moves on that loop, so apply it late.
- **Leaving a loop that settled**: `exit-on-convergence` builds the test itself. It copies the watched arrays before an
  iteration, compares them after it and leaves the loop when nothing changed. Without arguments it watches everything
  the loop carries and is checked when the body reads no loop counter and hands no symbol on. A `tolerance`, or
  `containers` that leave out carried state, makes it assumed and needs `because`. Each comparison costs a copy and a
  sweep, so a loop that never settles gets slower: measure it, and try `every`. A loop that stops early on the inputs
  you measure may run longer on the graded ones.
- **Narrowing index arrays**: `compress-indices` takes `containers`, read-only integer index arrays, and one `dtype`
  (`uint8`, `uint16`, `int8` or `int16`). A range check on the program's first call (the untimed warmup) picks a body
  reading them narrowed when every value fits, else the original body, and nothing aborts. The check runs again only
  when an array's extent changes, so the move assumes that the arrays hold the same values on every call: it needs a
  `because` saying why they do. Float and other non-integer arrays are refused. `compress-indices-assumed` checks
  nothing and keeps one body, so a value that does not fit wraps: it needs a `because` saying why none does.

## How to work

1. `get_performance measure=half` gives each kernel's time and share. Open the rows of the kernel you work on and, to
   rank its loops, `get_work_depth` them.
2. Pick a move below, `list_moves labels=[...]` for the moves on its rows, `apply_move`, then `get_performance`. To
   pick a tile size or lanes, `tune_move` instead of tiling, measuring and untiling.
3. Hints outrank this page, in their order: a `failed` or `wrong result` kernel first (`rollback`), then `bytes
   spilled` (the body is too big: `doall-fission`), then `loop not vectorized` with the compiler's reason.

| you see | try |
|---|---|
| two doalls of one state, the second reading what the first writes | `doall-fusion` |
| the same in different states or loops | `for-fusion` of the loops, then `doall-fusion` |
| `doall-fusion` refused: one doall reads a slice (`a[:, k]`) the other writes | `snapshot-reads`, then `doall-fusion` |
| `for t: doall i` with a short body | `interchange-for-doall` |
| a doall nest whose inner parameter is not the last subscript (`A[j, i]`, `j` inner) | `interchange-doall-doall` |
| two sequential loops, one alone in the other, whose inner iterator is not the last subscript | `interchange-for-for` |
| a doall over data far larger than the cache, reread | `tile-doall` (sizes: `tune_move`) |
| a loop whose iterations each read the previous along two axes (a stencil that reads values the same sweep updated) | `skew-wavefront` |
| a doall mixing a parallel part with a part that blocks a move | `doall-fission` |
| a `lib_` row beside doalls on the same arrays | `inline-library`, then fuse |
| a statement that uses nothing the iterations change (`s = a * b`) | `hoist-invariant-code` |
| an `if` inside a loop whose condition the loop never changes | `hoist-invariant-guard` |
| a temporary computed before a loop that blocks a fusion | `sink-invariant-code` |
| a loop or doall of a few constant iterations | `unroll-for`, `unroll-doall` |
| an argument that takes a few listed values (`K`, a mode flag) | `propagate-config` |
| an argument the grading section fixes to one value for every call | `specialize-symbol` |
| a loop of a fixed count whose state stops changing (relaxation, propagation) | `exit-on-convergence` |
| a loop of a fixed count that is done once a scalar it computes says so (a residual below a bound) | `early-exit` |
| a `lib_copy` or other call in a loop that never changes its inputs, or between two loops | `lib-before`, `lib-after`, `lib-into` |
| short doall ranges that leave threads idle | `flatten-doalls` |
| iterations of uneven cost, in a CPU kernel | `set-schedule-cpu` with `dynamic` or `guided` |
| a hot leaf doall whose hint says `loop not vectorized` | `vectorize-doall`, last (lanes: `tune_move`) |
| an argument read with a stride no move can change (`M[i, j]` with `i` inner, a matrix used transposed) | `relayout`, first |
| complex matrix products, or complex data no move vectorizes | `complex-to-real`, before other changes |

## Moves

The list below holds every kind this setup offers, one line each:
`kind(rows) arguments [category] device=cpu|gpu reach=program|kernel checked|assumed inverse=<kind>: what it does`
(`?`: may be left out, no `device` or `reach`: both). `list_move_kinds` answers the same list in every phase, with
user moves (`[authored]`) added.

`list_moves` answers every move that is legal right now in the whole program, and in the phase
`scoped` in every kernel.
`labels=[...]` keeps the moves on those rows and `kind=...` those of one kind. An argument it does not fill in is yours
to pass.

The kinds of this setup:

```text
for-fusion(for,for) [locality] checked: two adjacent loops over the same range become one loop.
for-fission(for) [locality] checked: a loop of independent statement groups becomes one loop per group.
doall-fusion(doall,doall) [locality] checked: two doalls of one state become one: a producer with its consumer (recomputed there if need be), or an independent pair.
doall-fission(doall) [locality] checked: a doall becomes one doall per independent group of outputs. Fuse back the pieces that share data (doall-fusion).
split-doall(doall) at [schedule] checked: one parameter's range is cut at a point, and the two parts sit side by side in the same state.
subgraph-fission(doall,state) [locality] checked: a doall whose body holds several states becomes two doalls, cut after the named state.
interchange-for-doall(for,doall) [schedule] checked inverse=interchange-doall-for: for t: doall i: B becomes doall i: for t: B (the doall goes outside).
interchange-doall-for(doall,for) [schedule] checked inverse=interchange-for-doall: doall i: for t: B becomes for t: doall i: B. The loop must be the whole body of the doall.
interchange-doall-doall(doall,doall) [schedule] checked inverse=interchange-doall-doall: a doall trades places with the doall directly inside it.
interchange-for-for(for,for) [schedule] checked: for i: for j: B becomes for j: for i: B. The inner loop must be the whole body of the outer one.
inline-library(lib_<family>) [algorithmic] checked: a library call becomes the plain doalls and statements that compute it.
set-library-implementation(lib_<family>) implementation [algorithmic] checked: a library call is built through the named implementation.
tile-doall(doall) tile_sizes [locality] checked inverse=untile-doall: doall i: B becomes tile doalls over tiles of tile_sizes.
untile-doall(doall,doall) [locality] checked inverse=tile-doall: the inverse of tile-doall: a doall over tiles and the one over a tile's points become one.
flatten-doalls(doall,doall) [mapping] checked inverse=unflatten-doall: doall i: doall j: B becomes doall (i, j): B, one parallel space.
unflatten-doall(doall) [mapping] checked inverse=flatten-doalls: the inverse of flatten-doalls: doall (i, j): B becomes doall i: doall j: B.
doall-to-for(doall) [schedule] checked inverse=for-to-doall: the outer doall runs in order and the doalls inside stay parallel.
snapshot-reads(doall) [locality] checked: a doall that reads a slice another doall writes copies the slice first.
tile-for(for) tile_sizes [locality] checked inverse=untile-for: for i: B becomes a loop over tiles of the given size and a loop over one tile's points.
untile-for(for) [locality] checked inverse=tile-for: the inverse of tile-for: a loop over tiles and the one over a tile's points become one.
unroll-for(for) max_iterations? [isa] checked: a constant-trip loop becomes one copy of its body per iteration.
unroll-doall(doall) max_iterations? [isa] checked: a constant-range doall becomes one copy of its body per iteration.
hoist-invariant-code(for|doall) [algorithmic] checked: statements that use nothing the iterations change run once, before the loop or doall.
sink-invariant-code(for|doall) container [algorithmic] checked: the statements of one temporary move into the loop or doall that reads it, which can open a fusion.
hoist-invariant-guard(for|doall) [algorithmic] checked inverse=sink-invariant-guard: for i: if c: B becomes if c: for i: B, and doall i: if c: B becomes if c: doall i: B.
drop-implied-guard(doall) [algorithmic] checked: doall i: if count != 0 and flag[i]: S becomes doall i: if flag[i]: S.
sink-invariant-guard(if) [algorithmic] checked inverse=hoist-invariant-guard: the inverse of hoist-invariant-guard: the test runs every iteration.
vectorize-doall(doall) lanes isa? [isa] device=cpu checked: the innermost doalls run as vector code of the given lanes, for the given isa.
lib-before(lib_<family>,state|doall) [schedule] checked: a library call leaves its state for a new state just before the named block.
lib-after(lib_<family>,state|doall) [schedule] checked: as lib-before, into a new state just after the named block.
lib-into(lib_<family>,state) [schedule] checked: a library call joins an existing state beside it, where it can fuse with what is there.
propagate-config() config_values [algorithmic] reach=program checked: the program gets one body specialized for each combination of the listed values, and keeps the original for any other.
specialize-symbol() symbol value [algorithmic] reach=program assumed: the program is built for one value of the symbol and has no body for any other.
early-exit(for) condition [algorithmic] assumed: for i: B becomes for i: B, if condition: break. A reduction the condition needs (nothing changed) must already be a scalar of the program: the move builds none.
exit-on-convergence(for) containers? tolerance? every? [algorithmic] reach=program checked|assumed: the loop breaks after an iteration that changed nothing watched. Proven without a tolerance when all it carries is watched and the body reads no counter.
compress-indices() containers dtype [layout] reach=program assumed: index arrays are read narrowed when a range check on the first call finds that every value fits, else as they were. The arrays must hold the same values on every call.
compress-indices-assumed() containers dtype [layout] reach=program assumed: the index arrays are read narrowed, with no check and no other body.
persistent-kernel(for|state|doall,...) scope [mapping] reach=kernel checked: consecutive rows of one kernel run as one persistent kernel.
run-on-cpu(...) [mapping] device=cpu reach=kernel checked: the kernels run on the CPU, as OpenMP code.
run-on-gpu(...) [mapping] device=gpu reach=kernel checked: the kernels run on the GPU. Every other kernel keeps its device.
run-on-cpu-persistent(...) [mapping] device=cpu reach=kernel checked: the longest chain of doalls and loops in a kernel runs as one persistent kernel on the CPU.
run-on-gpu-persistent(...) [mapping] device=gpu reach=kernel checked: as run-on-cpu-persistent, on the GPU.
relayout() operation [layout] reach=program checked: the program works on the argument as the operation lays it out.
complex-to-real() [layout] reach=program checked: complex data is stored as real and imaginary arrays, and a complex product runs as real products.
lift-transient(doall) container [layout] checked inverse=privatize-transient: a temporary the doall's body allocates moves out to the program, one slab per iteration.
privatize-transient() container [layout] checked inverse=lift-transient: the inverse of lift-transient: the temporary moves into the one doall body that uses it.
set-lifetime() container lifetime [layout] checked: the temporary is allocated per scope, once per call, or once across calls.
rollback() checked: back to the program before the last move or default stage.
stage-loads-shared(doall) block [locality] device=gpu reach=kernel checked: a GPU kernel runs one thread block per tile, staging reused tiles in shared memory.
set-pipeline-depth(for) depth? [schedule] device=gpu reach=kernel checked: a kernel loop's staged loads run as a pipeline of depth stages.
skew-wavefront(for) tile_sizes? [schedule] checked: a wavefront nest becomes a sequential loop over diagonals, each run as a doall.
for-to-doall(for) force? [schedule] checked inverse=doall-to-for: for i: B becomes doall i: B where DaCe proves independence (force vouches for the arrays).
set-schedule-cpu(doall) scope schedule chunk? threads? [mapping] device=cpu reach=kernel checked: an outermost doall of a kernel runs under the schedule, chunk and team size.
set-schedule-gpu(doall) scope block? schedule? chunk? [mapping] device=gpu reach=kernel checked: block sets the threads of one block, and a doall inside it takes sequential, static, dynamic or guided.
```
