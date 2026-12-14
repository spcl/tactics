---
name: tactics
description: "How to read the Tactics tree (for and while loops, doalls, library calls) and pick the moves that rewrite it: fusion, fission, interchange, tiling, hoisting, library calls, layouts, vectorization, schedules, and with the full tool set also scopes and kernel code. Read it whenever Tactics tools are in your tool list, even if you only plan to call finalize."
when: "you call the Tactics tools: read this before your first view_tree or apply_move."
applies: {explicit: true}
---

## The tree

`get_cpf` and `view_tree` print the program as a tree headed by `SDFG '<name>'`. Each row has a label, its name in
every later call.

Rows print as `for`, `while`, `if`, `state`, `doall` and `lib_*`, with reads, writes and labels. Packet guides add
their own deltas, and the columns stay the same.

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
- **Kernels.** A kernel is a scope, not a row: by default each top-level doall (with what it holds) or library call
  is one kernel, run on CPU threads or on the GPU. A top-level loop stays on the host and launches the kernels in it.

## Calls

Every tool is served with what it does and its effect: reads are read-only, `add` changes the program (an inverse or
another call undoes it), `replace` overwrites earlier work. The tool list carries these annotations. The phases run
the tools in order, and packet guides add their own deltas.

Arguments, each meaning one thing: `tile_sizes` (tile extents), `lanes` (vector lanes), `block` (a GPU thread block),
`max_iterations`, `implementation`, `config_values`, `operation`, `container`, `isa`, `schedule`, `chunk`,
`threads`, `force`, `fp_mode`, `dtype`, `scope`, `at` (where `split-doall` cuts), `depth` (a pipeline's stages).

`get_performance` checks correctness at the small check sizes, answering only whether the program is right.
`timing=fast` adds each kernel's time and share at half this run's sizes (refused when halving is unsound for the kernel, and the `get_cpf` answer says whether fast is available for this kernel and why not) in one fixed
build, so two measurements compare. `timing=full` times this run's sizes instead, as `score` grades it (`finalize`'s sweep, what `score`
grades, is faster than any of them). Every move keeps the program's results: it changes how loops run, never what
they compute. Three cases differ: `for-to-doall` with `force=true` skips the write checks, and `set-fp-mode`
and `change-precision` keep the results only within rounding.

Answers come as lines: the verdict first (`speedup=… correct=…`), the other fields as `name=value`, lists of
records as tables under a `cells:`, `kernels:` or `transfers:` line.

## How to work

1. `get_performance timing=fast`. Work on the kernel with the largest share (a move on a 2% kernel cannot pay). Ask for
   `timing=full` before a score. The default check answers only
   whether the program is right, with no kernel times, shares or hints.
2. Open its rows and, if you need to rank loops, `get_work_depth` them.
3. Pick a move below, `list_moves kind=...` for its labels, `apply_move`, then `get_performance`. `get_performance`
   rolls back to the fastest version when the program is more than 3% slower, so measure only when you want to keep the result. To pick a tile size, `tune_move` instead of tiling, measuring and
   untiling.
4. Undo with `rollback`, and prefer it over an inverse move: the exact inverse on rows the last move made is also
   answered as `rollback`. After a move, open only the rows you need. Do not reprint the whole tree.
5. Hints outrank this page, in their order: a `failed` or `wrong result` kernel first (`rollback`), then `bytes
   spilled` (the body is too big: `doall-fission`), then `loop not vectorized` with the compiler's reason.
6. If you think you need a transformation that no move offers (`list_moves` on the rows finds none), do not stop:
   `request_transformation`. Explain what it does and when it is legal, and give at least 5 pairs of small programs
   of your own before and after it, in Python (one `@dace.program` each, run on random inputs) or C (`language: c`,
   compiled), each pair computing the same results. It is kept for a later round and changes nothing now.

| you see | try |
|---|---|
| two doalls of one state, the second reading what the first writes | `doall-fusion` |
| the same in different states or loops | `for-fusion` of the loops, then `doall-fusion` |
| `doall-fusion` refused: one doall reads a slice (`a[:, k]`) the other writes | `snapshot-reads`, then `doall-fusion` |
| `for t: doall i` with a short body | `interchange-for-doall` |
| `for t: doall i` over large rows, `t` carrying a recurrence (prefix sums, a time loop per column) | column slabs: `interchange-for-doall`, `tile-doall` the doall, `interchange-doall-for` the inner pair (`doall ii: for t: doall i`) |
| a doall nest whose inner parameter is not the last subscript (`A[j, i]`, `j` inner) | `interchange-doall-doall` |
| a doall over data far larger than the cache, reread | `tile-doall` (sizes: `tune_move`) |
| a loop whose iterations each read the previous along two axes (a stencil that reads values the same sweep updated) | `skew-wavefront` |
| a doall mixing a parallel part with a part that blocks a move | `doall-fission` |
| a `lib_` row beside doalls on the same arrays | `inline-library`, then fuse |
| a statement that uses nothing the iterations change (`s = a * b`) | `hoist-invariant-code` |
| an `if` inside a loop whose condition the loop never changes | `hoist-invariant-guard` |
| a doall guarded by a count of flags another doall summed (`if count != 0 and flag[i]`) | `drop-implied-guard`, then `doall-fusion` |
| a temporary computed before a loop that blocks a fusion | `sink-invariant-code` |
| a loop or doall of a few constant iterations | `unroll-for`, `unroll-doall` |
| an argument you expect to take one value (`K`, a mode flag) | `propagate-config` |
| a `lib_copy` or other call in a loop that never changes its inputs, or between two loops | `lib-before`, `lib-after`, `lib-into` |
| short doall ranges that leave threads idle | `flatten-doalls` |
| iterations of uneven cost, in a CPU kernel | `set-schedule-cpu` with `dynamic` or `guided` |
| a hot leaf doall whose hint says `loop not vectorized` | `vectorize-doall`, last (lanes: `tune_move`) |
| an argument read with a stride no move can change (`trans[i, j]` with `i` inner, a matrix used transposed) | `relayout`, first |

## Moves

Every kind in one line, `kind(rows) arguments [family] checked|assumed inverse=<kind>` (`?`: may be left out).
`list_move_kinds` answers the same lines with what each does. `list_moves labels=[...]` lists only the moves on
those rows.

<!-- move kinds: generated by scripts/gen_moves_doc.py, do not edit -->
```text
for-fusion(for,for) [fusion] checked
for-fission(for) [fission] checked
doall-fusion(doall,doall) [fusion] checked
doall-fission(doall) [fission] checked
split-doall(doall) at [fission] checked
subgraph-fission(doall,state) [fission] checked
interchange-for-doall(for,doall) [interchange] checked inverse=interchange-doall-for
interchange-doall-for(doall,for) [interchange] checked inverse=interchange-for-doall
interchange-doall-doall(doall,doall) [interchange] checked inverse=interchange-doall-doall
inline-library(lib_<family>) [library] checked
set-library-implementation(lib_<family>) implementation [library] checked
tile-doall(doall) tile_sizes [tiling] checked inverse=untile-doall
untile-doall(doall,doall) [tiling] checked inverse=tile-doall
flatten-doalls(doall,doall) [shape] checked inverse=unflatten-doall
unflatten-doall(doall) [shape] checked inverse=flatten-doalls
doall-to-for(doall) [shape] checked inverse=for-to-doall
snapshot-reads(doall) [fusion] checked
tile-for(for) tile_sizes [tiling] checked inverse=untile-for
untile-for(for) [tiling] checked inverse=tile-for
unroll-for(for) max_iterations? [specialize] checked
unroll-doall(doall) max_iterations? [specialize] checked
hoist-invariant-code(for|doall) [hoisting] checked
sink-invariant-code(for|doall) container [hoisting] checked
hoist-invariant-guard(for|doall) [hoisting] checked inverse=sink-invariant-guard
drop-implied-guard(doall) [hoisting] checked
sink-invariant-guard(if) [hoisting] checked inverse=hoist-invariant-guard
vectorize-doall(doall) lanes isa? [vectorize] checked
lib-before(lib_<family>,state|doall) [library] checked
lib-after(lib_<family>,state|doall) [library] checked
lib-into(lib_<family>,state) [library] checked
split-blocking(lib_<family>) [library] checked
propagate-config() config_values [specialize] checked
compress-indices() container dtype guard? [specialize] checked
set-fp-mode() scope fp_mode [precision] assumed
change-precision() container dtype [precision] assumed
persistent-kernel(for|state|doall,...) scope [schedule] checked
run-on-cpu(...) checked
run-on-gpu(...) checked
run-on-cpu-persistent(...) checked
run-on-gpu-persistent(...) checked
relayout() operation [layout] checked
rollback() checked
stage-loads-shared(doall) block [schedule] checked
copy-to-tma(doall) [schedule] checked
set-pipeline-depth(for) depth? [schedule] checked
skew-wavefront(for) tile_sizes [wavefront] checked
for-to-doall(for) force? [shape] checked inverse=doall-to-for
set-schedule-cpu(doall) scope schedule chunk? threads? [schedule] checked
set-schedule-gpu(doall) scope block? schedule? chunk? [schedule] checked
```
<!-- end of move kinds -->

### Checked and assumed moves

- **checked**: Tactics' legality check (DaCe's `can_be_applied` or a dependence analysis) shows the rewrite valid for
  every input, or the move is refused.
- **assumed**: valid only if a fact about the inputs holds that Tactics cannot check. You answer for it with a
  required `because`, the fact in plain words, kept in the journal and the report. The oracle check still runs at
  the check sizes, which may not reveal a wrong assumption.
- Specializing: a single-value `propagate-config` is a specialization on that value plus a branch with the original
  body for any other value. Take config values from the task prompt's public section, which lists each one's
  possible values. Sizes are ranges, drawn fresh per input: never specialize a size.

Below, each move: the rows it takes, its arguments, what it does, when it pays or is refused.

**Fusion and fission**
- `for-fusion` `[for, for]`: adjacent loops over one range become one. It pays when the second reads what the first wrote.
- `doall-fusion` `[doall, doall]`: producer and consumer become one (the array between a scalar, recomputed, or shared).
- `snapshot-reads` `[doall]`: copies the slice another doall writes, so the two fuse.
- `for-fission` `[for]`, `doall-fission` `[doall]`: one loop or doall per independent group, fuse the pieces onwards.
- `subgraph-fission` `[doall, state]`: cuts the doall's body after the named state, and values between the parts become arrays.
- `split-doall` `[doall]` with `at`: cuts the range in two side by side. Split off halo iterations, then `lib-after` the wait past the rest.

**Interchange**
- `interchange-doall-doall` `[outer, inner]`: contiguous index innermost (also the one map in a nested body).
- `interchange-for-doall` `[for, doall]`: the loop goes inside one doall over a shared axis. Fuse first, because carried reads refuse it.
- `interchange-doall-for` `[doall, for]`: the inverse, where the loop must be the whole body.

**Shape**
- `flatten-doalls` `[outer, inner]` / `unflatten-doall` `[doall]`: one parallel space and back.
- `doall-to-for` `[doall]`: outer runs in order, inner stays parallel (fuse with a loop over levels).
- `for-to-doall` `[for]`: a proven-independent loop becomes a doall, and `force=true` waives write checks with a warning.

**Tiling** (`tile_sizes`)
- `tile-doall` `[doall]` / `tile-for` `[for]`: one size per dimension, found with `tune_move`. `untile-doall` and `untile-for` undo it.
- `skew-wavefront` `[for]` (+ `tile_sizes`): diagonals become doalls, and the move is refused where diagonals are not independent.

**Hoisting**
- `hoist-invariant-code` / `sink-invariant-code` (with `container`): invariant statements out of / into the loop (to fuse).
- `hoist-invariant-guard` / `sink-invariant-guard` `[if]`: an invariant `if` out of / into the loop (to fuse).
- `drop-implied-guard` `[doall]`: drops `if count != 0` where an earlier doall counted it, so the two fuse (a GPU trade).

**Specialization**
- `propagate-config` `[]` with `config_values`: specializes on argument values, so bounds turn constant for unrolls.
- `compress-indices` `[]` with `container`, `dtype` (`uint8`/`uint16`/`int8`/`int16`), optional `guard`: dispatches a body clone reading a read-only integer index array at a narrower dtype when its values fit.
- `unroll-for` `[for]` / `unroll-doall` `[doall]` with `max_iterations`: one body copy per iteration, for constant trip counts only.

**Library calls**
- `lib-before` / `lib-after` `[lib, block]` (or `[lib, doall]`), and `lib-into` `[lib, state]`: move the call out of a loop or between loops so they fuse.
- `split-blocking` `[lib]`: a blocking `Send`/`Recv`/collective becomes start + `Wait`, and separating them overlaps the exchange.
- `inline-library` `[lib]`: the call becomes its doalls, so moves reach inside. Keep the call when the vendor library is faster.
- `set-library-implementation` `[lib]` with `implementation`: another build (`pure`, host or device library). A device library puts the kernel on the GPU.

**Layout, vectorization, schedules**
- `relayout` `[]` with `operation`, first: store an argument as the loops read it (permute, block, split, pad, shuffle, cast, zip/unzip). `finalize` refuses a `cast`.
- `set-fp-mode` `[]` with `scope`, `fp_mode` / `change-precision` `[]` with `container`, `dtype`: per-kernel FP flags / internal precision, both checked within rounding.
- `persistent-kernel` `[for|state|doall ...]` with `scope`: consecutive rows run as one persistent kernel, with one run per kernel.
- `vectorize-doall` `[doall]` with `lanes`, `isa`: outermost doall as SIMD tiles with a masked tail. Apply it last and read it with `c=`.
- `set-schedule-cpu` `[doall]` with `schedule`, `chunk`, `threads` / `set-schedule-gpu` `[doall]` with `block` or `schedule`: OpenMP schedule / GPU block and sharing.
- `stage-loads-shared` `[doall]` with `block`, `copy-to-tma` `[doall]`, `set-pipeline-depth` `[for]` with `depth`: shared tiles, TMA moves, pipelined loads (GPU, last).

## Scopes and kernels (when your tool list has them)

The phases run in order: `structured`, `scopes`, `scoped`, `kernels`.

- `set_scope labels=[...]` makes one kernel of several top-level doalls of one state (library calls among them) or of
  a straight run of blocks. Group doalls that pass an array between them. `unset_scope` undoes it until the kernels
  are fixed.
- `list_scope_moves scope=<kernel>` and `apply_scope_move scope=<kernel> ...` are `list_moves` and `apply_move` inside
  one kernel. `run-on-cpu` and `run-on-gpu` (`apply_scope_move` with the kernels as labels) put kernels on a
  device. `run-on-cpu-persistent` and `run-on-gpu-persistent` merge consecutive kernels into one persistent kernel
  (one launch, a barrier between them). `rollback` takes a placement back. `finalize_scope` places the rest and moves the copies into
  the program, where adjacent GPU kernels share them. Measure after it.
- `list_kernels` shows each kernel's device, arguments and producers. `focus_kernel name=...` picks the kernel that
  `write_kernel` and `tune_kernel` may change.
- `read_kernel` gives the kernel's source. `write_kernel` takes a replacement with the same `extern "C"` entry, in
  `cpp` or the GPU dialect `read_kernel` showed. It is linked only when it matches the kernel's oracle (`unchecked`
  when there is none: only the whole program's check says whether it is right).
- `tune_kernel` sweeps compilers and flags for one kernel and links the fastest correct build. Run it last.
