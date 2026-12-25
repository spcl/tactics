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

Every move keeps the program's results: it changes only how loops run.

- **checked**: Tactics' legality check (DaCe's `can_be_applied` or a dependence analysis) shows the rewrite valid for
  every input, or the move is refused. `for-to-doall` with `force=true` skips the write checks.
- **assumed**: valid only if a fact about the inputs holds that Tactics cannot check. You answer for it with a
  required `because`, the fact in plain words, kept in the journal and the report. The oracle check still runs at
  the check sizes, which may not reveal a wrong assumption.
- **Specializing**: `propagate-config` takes a list of values per name (`{"istep": [1, 2]}`). The program runs the
  body specialized for the combination the arguments equal, and the original body for any other value, so it is
  checked. A single-value list is a specialization on that value plus the original branch. `specialize-symbol` (`symbol`,
  `value`, `because`) fixes one name to one value and keeps no original body: use it only for a name the grading
  section does not list with several values. Take config values from the grading section's listed choices. Sizes are
  ranges, drawn fresh per input: never specialize a size.
- **Leaving a loop early**: `early-exit` takes `condition`, tested after each iteration, such as `rs < tol * tol` or
  `delta[0] == 0`, and `because`, why the skipped iterations change nothing beyond the task's tolerance. The names are
  those the tree shows, inside a kernel too. The condition takes comparisons, `and`, `or`, `not`, `+ - *` and `abs`
  (no division: write `x < tol * y`). A sum or a maximum it needs (whether a sweep changed anything) must already be a
  scalar of the program: the move builds none. It closes most other moves on that loop, so apply it late.
- **Narrowing index arrays**: `compress-indices` takes `containers`, read-only integer index arrays, and one `dtype`
  (`uint8`, `uint16`, `int8` or `int16`). A range check on the program's first call (the untimed warmup) picks a body
  reading them narrowed when every value fits, else the original body, and nothing aborts. The check runs again only
  when an array's extent changes: an array of the same extent that holds new values later is not checked. Float and
  other non-integer arrays are refused. `compress-indices-assumed` checks nothing and keeps one body, so a value that
  does not fit wraps: it needs a `because` saying why none does.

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
| the same in two sequential loops, one alone in the other | `interchange-for-for` |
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
| a loop of a fixed count that is done early (a converged solver, a sweep that changes nothing) | `early-exit` |
| a `lib_copy` or other call in a loop that never changes its inputs, or between two loops | `lib-before`, `lib-after`, `lib-into` |
| short doall ranges that leave threads idle | `flatten-doalls` |
| iterations of uneven cost, in a CPU kernel | `set-schedule-cpu` with `dynamic` or `guided` |
| a hot leaf doall whose hint says `loop not vectorized` | `vectorize-doall`, last (lanes: `tune_move`) |
| an argument read with a stride no move can change (`trans[i, j]` with `i` inner, a matrix used transposed) | `relayout`, first |
| complex matrix products, or complex data no move vectorizes | `complex-to-real`, before other changes |

## Moves

`list_move_kinds` answers every kind this setup offers in one line,
`kind(rows) arguments [category] device=cpu|gpu reach=program|kernel checked|assumed inverse=<kind>: what it does`
(`?`: may be left out, no `device` or `reach`: both), user moves (`[authored]`) included. `list_moves labels=[...]`
lists only the moves on those rows.

The kinds of this setup:

```text
for-fusion(for,for) [locality] checked
for-fission(for) [locality] checked
doall-fusion(doall,doall) [locality] checked
doall-fission(doall) [locality] checked
split-doall(doall) at [schedule] checked
subgraph-fission(doall,state) [locality] checked
interchange-for-doall(for,doall) [schedule] checked inverse=interchange-doall-for
interchange-doall-for(doall,for) [schedule] checked inverse=interchange-for-doall
interchange-doall-doall(doall,doall) [schedule] checked inverse=interchange-doall-doall
interchange-for-for(for,for) [schedule] checked
inline-library(lib_<family>) [algorithmic] checked
set-library-implementation(lib_<family>) implementation [algorithmic] checked
tile-doall(doall) tile_sizes [locality] checked inverse=untile-doall
untile-doall(doall,doall) [locality] checked inverse=tile-doall
flatten-doalls(doall,doall) [mapping] checked inverse=unflatten-doall
unflatten-doall(doall) [mapping] checked inverse=flatten-doalls
doall-to-for(doall) [schedule] checked inverse=for-to-doall
snapshot-reads(doall) [locality] checked
tile-for(for) tile_sizes [locality] checked inverse=untile-for
untile-for(for) [locality] checked inverse=tile-for
unroll-for(for) max_iterations? [isa] checked
unroll-doall(doall) max_iterations? [isa] checked
hoist-invariant-code(for|doall) [algorithmic] checked
sink-invariant-code(for|doall) container [algorithmic] checked
hoist-invariant-guard(for|doall) [algorithmic] checked inverse=sink-invariant-guard
drop-implied-guard(doall) [algorithmic] checked
sink-invariant-guard(if) [algorithmic] checked inverse=hoist-invariant-guard
vectorize-doall(doall) lanes isa? [isa] device=cpu checked
lib-before(lib_<family>,state|doall) [schedule] checked
lib-after(lib_<family>,state|doall) [schedule] checked
lib-into(lib_<family>,state) [schedule] checked
propagate-config() config_values [algorithmic] reach=program checked
specialize-symbol() symbol value [algorithmic] reach=program assumed
early-exit(for) condition [algorithmic] assumed
compress-indices() containers dtype [layout] reach=program checked
compress-indices-assumed() containers dtype [layout] reach=program assumed
persistent-kernel(for|state|doall,...) scope [mapping] reach=kernel checked
run-on-cpu(...) [mapping] device=cpu reach=kernel checked
run-on-gpu(...) [mapping] device=gpu reach=kernel checked
run-on-cpu-persistent(...) [mapping] device=cpu reach=kernel checked
run-on-gpu-persistent(...) [mapping] device=gpu reach=kernel checked
relayout() operation [layout] reach=program checked
complex-to-real() [layout] reach=program checked
lift-transient(doall) container [layout] checked inverse=privatize-transient
privatize-transient() container [layout] checked inverse=lift-transient
set-lifetime() container lifetime [layout] checked
rollback() checked
stage-loads-shared(doall) block [locality] device=gpu reach=kernel checked
set-pipeline-depth(for) depth? [schedule] device=gpu reach=kernel checked
skew-wavefront(for) tile_sizes [schedule] checked
for-to-doall(for) force? [schedule] checked inverse=doall-to-for
set-schedule-cpu(doall) scope schedule chunk? threads? [mapping] device=cpu reach=kernel checked
set-schedule-gpu(doall) scope block? schedule? chunk? [mapping] device=gpu reach=kernel checked
```
