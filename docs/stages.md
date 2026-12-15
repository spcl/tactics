<!-- Copyright 2021-2026 ETH Zurich and the Tactics authors. -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->
# The seven stages

[Overview](../README.md). One section per stage: what it decides, its default, the agent's call.

## Stage 1: Canonicalize

DaCe canonicalization rewrites the program into the canonical parallel form (CPF): parallel loops become maps,
reductions and scans are lifted, statements are distributed. It runs once, with the target's preset, up to and
excluding the `fuse` stage, so stage 2 owns every fusion decision, then `structural_cleanup` (DaCe's
`StructuralCleanup`: states fused, dead states and symbols dropped, no nested SDFG inlined; then every innermost map
body made one nested SDFG and every reduction moved out of it: `map { nested SDFG } -> access node -wcr->`). No stage
after `fuse` runs, so nothing specializes. It is never searched.

A session's canonicalization leaves wavefronts to the moves (`Targets.wavefront`, off by default: DaCe's
`canonicalize(wavefront=False)`). A loop that carries a dependence along both axes of its nest stays a sequential
loop, and the `skew-wavefront` move, or the default moves, skew it. The Tactics agent and the LLVM-pass agent of the
study start from this program, so canonicalization does neither agent's work.

Right after it, and whenever a move makes a call without one, `set_default_implementations` gives each library call
left to automatic selection the implementation finalization would pick for it: the fastest this host has for the target,
never `pure` while another exists. The tree prints it, and it stays automatic until `set-library-implementation` pins
one.

| | |
|---|---|
| default | `Session.canonicalize()` |
| agent | none |
| code | `tactics/stages/canonicalize.py` |

## Stage 2: Moves

Stage 2 shapes the loop nests. The agent reads the structure tree and asks for moves; it never edits the graph.
Every move is an existing DaCe transformation, checked for legality before it applies.

`describe()` prints the structure tree, the IR the agent reads. [ir.md](ir.md) is its contract: the rows, their fields
(`reads=`, `writes=`, `accum=`; work and depth through `get_work_depth`), the labels, the body languages and the view calls (`expand`, `collapse`,
`set_language`), none of which changes the program. `list_moves(kind)` returns the legal moves as `{kind, labels}`. Map
fusions list data-linked pairs and each map with the next map of its scope, never every pair (CloudSC would list 20k),
while `apply_move` still takes any pair. `apply_move(kind, labels)` returns a `MoveResult` whose status is `applied`,
`illegal` or `not-found`.

Every applied move is followed by `structural_cleanup`, the same as after canonicalization, so the states a move leaves
fusible are fused and every map body is canonical again (the bodies a fusion leaves side by side merge into one nested
SDFG); the agent never calls it. A move retires the labels of the rows it took and names what it made afresh, so a label
read before it either still names the same row or returns `not-found`. `metrics(label)` gives the symbolic work and
depth of one kernel. `list_move_kinds()` (`moves.move_kinds`) is this table as records, the agent's catalog.

| kind | labels | DaCe |
|---|---|---|
| `for-fusion` | first, second loop | `LoopFusion`, then `StateFusion` of the merged body; loops that each hold a doall fuse without LoopFusion's guards against serializing a parallel loop (the doalls inside keep the parallelism) |
| `for-fission` | loop | `LoopFission` |
| `doall-fusion` | two maps | `MapFusionVertical` (in place when the first map updates the array), else `OTFMapFusion` (a window read is recomputed per element), else `MapFusionHorizontal`; when the intermediate is left a transient no one reads, `DeadDataflowElimination` drops its stores |
| `doall-fission` | map | `MapFission`: per computation (independent statement groups, never per tasklet); `doall-fusion` back what shares data |
| `split-doall` | top-level map, step 1 | cuts one parameter's range at `at` (clamped): `[lo, at)` stays, `[at, hi]` is a copy beside it in the same state; always legal, iterations are independent; listed on a doall that reads what an exchange receives, at the first and the last row that read it |
| `subgraph-fission` | map, body block | `SubgraphFission`: per state, cut after the named block |
| `interchange-doall-doall` | outer, inner map | `MapInterchange`; the inner map may be the one map in the nested body of the outer (the body is inlined and its one-iteration maps dropped first) |
| `interchange-for-doall` | loop, its map | `MoveLoopIntoMap`; also a loop whose body is several doalls over one shared axis, in several states or behind ifs (the row names one of them): the loop goes inside one doall over that axis, `cfg_body` + `lane_axis` (DaCe's lane analysis). `doall-fusion` the ones that fuse first |
| `interchange-doall-for` | map, its loop | `MapLoopInterchange` (splits a shared state around the map first) |
| `sink-invariant-guard` | if whose branch ends in one for loop, or is one state of doalls | `MoveIfIntoLoop` for the loop; `push_if_into_maps` (`tactics/stages/sinking.py`) for the doalls: each doall's body becomes a nested SDFG under a copy of the condition |
| `hoist-invariant-guard` | for loop whose only statement is an invariant if, or doall whose body holds an if | for loop: `MoveLoopInvariantIfUp`; doall: `MoveMapInvariantIfUp`, a whole-SDFG pass: tried on a copy, applied only if it lifts exactly one if, above this doall; a doall with other work around the if is unswitched into `if c: doall {A; B} else: doall A` |
| `tile-doall` | doall (+ `tile_sizes`, one per dimension) | `MapTiling` (`divides_evenly=False`) |
| `untile-doall` | tile doall, point doall | `UntileLoops`' map tile pairs, every tile dimension |
| `flatten-doalls` | doall, doall inside it | `MapCollapse` |
| `unflatten-doall` | doall of two or more dimensions | `MapExpansion`, each nested doall keeping the schedule |
| `doall-to-for` | one-dimensional outermost doall that holds a doall | `MapToForLoop`: the outer doall becomes a loop, the doalls inside stay parallel; empty states it leaves are dropped |
| `for-to-doall` | for loop (+ `force`) | `LoopToMap`; with `force`, its permissive check, which waives conflicting writes and some carried-read checks, but not a read its memlet test ties to another iteration's write, a range the body changes, or a symbol one iteration hands the next; Tactics refuses, before DaCe, a body with its own break, continue or return and a loop holding a call with an ordered side effect (communication); the answer of a forced move carries `forced` and a warning |
| `snapshot-reads` | doall that reads a slice (one index per dimension: a map parameter or a value the doall does not change) of an array another doall of its state writes | a doall per slice copies it into a transient and the doall reads the transient, so `doall-fusion` can merge the two doalls; the copy is a doall because a plain copy is folded back by the cleanup |
| `hoist-invariant-code` | for loop holding a loop-invariant statement or sub-block, or doall holding a statement no parameter of its nest changes | `LoopInvariantCodeMotion` on that one row: `hoist_loop_region` for a for loop, `hoist_map_scope` for a doall, judged against the outermost doall of a perfect nest |
| `sink-invariant-code` | for loop or doall (+ `container`, a temporary it reads) | `sink_into_loop` / `sink_into_map` (`tactics/stages/sinking.py`): the tasklets that compute the temporary, in the state just before the row (or above the doall in its state), move to the start of the loop body or into the doall's body as its first state; refused where the temporary is used anywhere else, a statement has a side effect, or the row writes what the statements read |
| `vectorize-doall` | top-level doall (+ `lanes`, per vectorized dimension, innermost last; + `isa`: `auto`, `avx512`, `avx2`, `sve`, `neon`, `scalar`) | `VectorizeMap`: the doall alone is nested and `VectorizeCPUMultiDim` tiles its innermost maps, a masked tile for the remainder, tile nodes expanded into the ISA's tile functions; every other doall stays scalar. `sve` takes its own vector length, so its `lanes` are ignored. Judged when applied, on a copy first. A kernel holding the result has no NumPy oracle (its body is C++), so its builds are `unchecked` and the whole program checks them |
| `relayout` | none (+ `operation`, one operation of the bench's `requests` on an array argument; listed as a transpose of the two innermost dimensions of the first argument that has two) | relayout's `apply_requests` without conversion: the program works on the argument as `permute`, `block` / `unblock`, `split` / `unsplit`, `pad` / `unpad`, `shuffle`, `linear_shuffle` or `cast` lays it out; every operation so far is laid out again from the program before the first. Only before any other change, except on arrays the program makes itself: those are laid out in place instead, at any point (marked `(internal)` in the journal). The operations are the submission's `requests` (`Final.requests`): the harness lays the arguments out before the call and back after it, and Tactics times the program the same way (`stages/layout.py`). `finalize` refuses a `cast` until the bench's entry takes per-argument precisions |
| `lift-transient` | outermost doall of its state (+ `container`, a temporary a nest directly in its body declares) | `lift_one` of dace-extended's `LiftTransients` (`tactics/stages/storage.py`): the temporary moves to the program the doall is in, one slab per iteration, allocated once per call; refused when its lifted shape uses a symbol that is no constant input (`set_lifetime`'s `shape_symbol_reasons`) |
| `privatize-transient` | none (+ `container`, a temporary of the program) | `privatize_transient` of `PrivatizeTransients`: the temporary moves into the one nest that uses it and loses the dimensions its doalls index; refused (`privatize_refusal`) when its value crosses iterations or calls, or several nests use it |
| `set-lifetime` | none (+ `container`, `lifetime`: `scope`, `program` or `persistent`) | `set_lifetime`: `program` and `persistent` only for shapes sized by constant inputs, `scope` always when the lifetime differs; listed per temporary and lifetime it would change |
| `skew-wavefront` | for loop whose nest is a wavefront (+ `tile_sizes`, optional: two extents, along the loop and along the diagonal) | `WavefrontSkew`: DaCe derives the skew from the dependences and rewrites the nest into a sequential loop over diagonals (iterator `_skew_t_<n>`) holding a doall per diagonal, or a diagonal of tiles where the dependences allow (64 by 64 by default). A loop that is no wavefront is refused with `WavefrontSkew.plan_or_reason`'s sentence, class `dependence` |
| `tile-for` | for loop (+ `tile_sizes`, one size) | `LoopTiling`: a tile loop holding a clamped point loop |
| `untile-for` | tile for loop | `UntileLoops.untile_loop` |
| `set-library-implementation` | library call (+ `implementation`, one `list_moves` offered) | `LibraryNode.implementation`, pinned (`auto_select_implementation` off) so neither finalization nor the kernel's CPF unit picks another |
| `stage-loads-shared` | GPU kernel inside a GPU scope with its copies inserted (`list_moves(scope=...)` only) | `StageLoadsThroughSharedMemory` on that kernel: it is tiled into thread blocks of `block` threads (the move's argument) (`AddThreadBlockMap`; listed with 32 per dimension, at most three) and each array it only reads and reuses, with a constant footprint per thread, gets a `GPU_Shared` tile (halo included) filled by one block-collective copy and one barrier |
| `copy-to-tma` | GPU kernel `stage-loads-shared` staged | each staged tile copy the TMA unit takes (`memory_engine_bulk_reason` is `None`: CUDA, compute capability 9.0+, a static shared tile, a supported layout) gets the `MemoryEngineBulk` implementation; the others keep theirs |
| `set-pipeline-depth` | loop inside a GPU kernel (`list_moves(scope=...)` only) whose iterations each copy a tile into a buffer first (`find_staged_buffers`); a host loop is refused | sets the loop's `pipeline_depth` to `depth` (2 or more); code generation's `LowerMultipleBuffering` gives the buffer `depth` slots and loads later tiles while an earlier one is read |
| `inline-library` | library call (`lib_<family>`) | `LibraryNode.expand` (`pure`, else `specialize`, until no library call is left), then canonicalization; what canonicalization lifts back (a gemm's maps into an einsum) is expanded once more |

| | |
|---|---|
| default | `default_moves()`: the wavefront skew on every nest it applies to (so the program has the canonical form's wavefronts), then canonicalization's `fuse` stage and the stages after it; a switched-off family ([move-families.md](move-families.md)) skips its part |
| agent | moves, then `finish_moves()` runs the stages after `fuse` (no fusion), keeping the chosen maps |
| code | `tactics/stages/moves.py` |

## Stage 3: Scopes

A scope is the atomic unit later stages optimize. Each scope is outlined into a standalone SDFG and replaced by an
`ExternalCall` library node (`extcall_<row>`) that carries the kernel's Python oracle and boundary, and a `parallel`
flag. `unset_scope(name)` inlines a kernel back (its standalone SDFG, kernel-local containers transient again),
dropping any placement first. `run_defaults("placement")` first gives what no scope covers its default scope; a block
holding a kernel is never taken whole, since no kernel nests another. The session keeps the program from before its first
kernel, and `run_defaults("round")` (`rewind`) goes back to it. Through the bench plugin, moves close at the first
kernel, scopes are fixed from placement on, and a new round reopens both ([phases](README.md#the-phases)).

`persist_temporaries(min_bytes)` is an option, not a scope: the program's heap transients of at least `min_bytes`
(1 MiB by default, at `sizes`) are allocated once at init instead of on every call, which saves the page faults of fresh
memory (1.26x on `fuse_physics_into_scan` at preset M). It needs `sizes`, leaves out transients whose extent names a symbol
`sizes` lacks, and changes no loop (`tactics/build/sdfg.py`, `make_persistent`).

The default (`default_units` in `tactics/stages/scopes.py`) walks the program's top-level blocks:

| top-level block | scopes |
|---|---|
| state | each parallel map and each library call (a black-box doall); sequential work stays in the program |
| loop holding no parallel map | the loop, one sequential kernel (placement keeps it on the CPU) |
| loop whose body holds only parallel maps and loops | each map; each loop in it opened the same way one level deeper (its maps), or the loop when it cannot open |
| loop whose body mixes in other work | the loop |
| conditional | each branch like a loop body; the conditional when a branch cannot open |

Before that, a parallel map holding more than `Targets.max_statements` statements (tasklets, default 200) is split by
`subgraph-fission`, at most twice, at the cut between its body blocks that leaves each piece a quarter of the
statements and passes the fewest containers from one piece to the other. Loops and conditionals are not split.
`set_scope(labels)` makes one scope of several top-level doalls (maps, library calls) of one state or of a straight run of
blocks of one control-flow region, at any depth (a loop and the state after it inside a time loop): the way to fuse
what no stage 2 move can, by writing the fused kernel in stage 5. The labels are one list, as the tree prints them.
It is refused, and nothing changes, when the blocks sit at different levels, when another block or a conditional edge
breaks the run, or when something outside the group runs between its parts.

`list_moves(kind, scope=name)` and `apply_move(kind, labels, ..., scope=name)` run the same moves inside one kernel's
body, its rows labeled as in the program; they change nothing outside it. Before placement they rewrite the body; once
placed, a structured move rewrites the body before placement (kept in `unplaced`) and the kernel is placed again, so the
default lowering keeps it. `stage-loads-shared` rewrites the lowered GPU body instead and needs the copies inserted;
placing again or a later structured move inside the scope drops it, so it comes last.

The schedules are moves of the scopes phase, not of stage 2: `list_scope_moves(scope=name)` gives each doall's
schedule now as `current`, and `apply_scope_move` sets it. `set-schedule-cpu` on an outermost doall of a kernel on
the CPU sets the map's `omp_schedule`, `omp_chunk_size` and `omp_num_threads` (+ `schedule`, `chunk`, `threads`),
which the CPU code generator emits as `schedule(...)` and `num_threads(...)`. `set-schedule-gpu` in a scope placed
on the GPU sets `gpu_block_size` on the kernel doall (+ `block`), or `GPU_ThreadBlock` (static: a constant extent
of at most 1024) / `GPU_ThreadBlock_Dynamic` (dynamic) on a doall directly inside it (+ `schedule`); the session keeps the choice per
kernel and sets it on the placed body after every placement (offloading resets schedules). `persistent-kernel` is served the same way, with the kernel as `scope`: consecutive rows of one region
of its body (for loops, states, a doall standing for its state) run as one persistent kernel (on the GPU one launch
with grid barriers, behind a size test; on the CPU one team with explicit barriers). One run per kernel: roll back
to change it. The tree marks the kernel row `persistent: <blocks>`.

Scalar inputs cross the boundary by value; an array input crosses by pointer, a length-1 one included (a host one
as a pointer to the call's copy of its element).

A scope inside a sequential loop takes the loop's iterator as an argument (`_loop_it_N`). The loop defines it and
nothing declares it, so `default_scopes` declares it on the program, and stages 5 and 6 check the kernel at the middle
of the loop's range unless `sizes` gives a value.

| | |
|---|---|
| default | `default_scopes()` |
| agent | `set_scope(labels)`, `unset_scope(name)` |
| option | `persist_temporaries(min_bytes)` |
| code | `tactics/stages/scopes.py`, `tactics/ir/extract.py`, `tactics/ir/loops.py`, DaCe's `ExternalCall` (`dace/libraries/standard/nodes/external_call.py`) |

## Stage 4: Placement

Stage 4 picks each kernel's device. Without a GPU target every kernel runs on the CPU. With one, the default puts
parallel kernels (a library call is a black-box doall, so its kernel is one) on the GPU and sequential ones on
the CPU. A kernel holding a library call pinned by `set-library-implementation` follows that implementation: a host
library (OpenBLAS, FFTW3) keeps it on the CPU, a device library (cuBLAS, hipBLAS, ...) puts it on the GPU. DaCe's `OffloadToAccelerator` schedules the GPU
kernels and inserts the host/device copies; kernels left on the CPU keep their operands in host memory.

A GPU kernel is lowered inside its call: DaCe's `OffloadToAccelerator` runs on the `ExternalCall`'s body with each
argument in the memory the call passes it in, so the body's maps become `GPU_Device` kernels and its temporaries
device memory, while CPU kernels and the program around the calls are unchanged.
`place(devices)` takes `{kernel: "cpu" | "gpu"}` and returns each kernel's device and the
transfers the [kernel DAG](depends.md) implies: every argument whose producer and consumer sit on different
devices. It passes host memory, so a GPU kernel copies its arguments at its own boundary, inside the call.
`insert_copies()` runs `OffloadToAccelerator` on the program first: the GPU kernels' operands move to device memory,
the copies sit at the kernels' boundaries in the program (a value two GPU kernels pass stays on the device), and the
bodies are lowered over device memory; it returns the copies. Both start from the program before the first placement.
The default runs `place()` when nothing is placed, then `insert_copies()` when a GPU kernel still copies inside its
call; stage 5 builds GPU kernels over device pointers, so the copies are in before it. The agent reaches both through
the scopes phase: a run-on move places the kernels it names (`Session.run_on`), and `finalize_scope` runs the default.

| | |
|---|---|
| default | `place()`, then `insert_copies()` |
| agent | `run-on-cpu`, `run-on-gpu` (and the `-persistent` forms) through `apply_scope_move`, then `finalize_scope` |
| code | `tactics/stages/placement.py` |

## Stage 5: Kernels

Each kernel becomes a static library `lib<kernel>.a` with one `extern "C"` entry, linked into the program.

The default renders the kernel with DaCe's CPF code generator (`cpf.render`): one standalone unit with no DaCe
header or runtime, C++ with OpenMP on the CPU, CUDA on the GPU. The kernel is finalized unspecialized
(`finalize_for_target(..., specialize=False)`, on the GPU after `offload_to_gpu(..., specialize=False)`): its top-level
maps parallel, nested maps sequential, a scatter an atomic update, DaCe's default thread block. No CPU or GPU
specialization pass runs, so the moves are the kernel's only rewrites. The entry takes arrays by pointer and read-only
scalars by value. A GPU kernel is two units, as CPF renders it: `<kernel>.cu` holds the host launcher and
`<kernel>_device.cu` the `__global__` kernels and the launchers it calls; both go into `lib<kernel>.a`. The
compiler vectorizes; stage 6 sweeps its flags.

An agent reads `kernel_source(name)` (a GPU kernel's two units, split by the line `// ---- device unit ----`) and replaces it with `set_kernel_source(name, source, language)`. Tactics
builds the new source, checks it against the kernel's [Python oracle](oracle.md) and links it only when it
matches; the status is `ok`, `refused`, `build-failed` or `wrong`. A kernel with no oracle to match (a symbol only the
running program computes, or an oracle that does not finish) is linked with status `unchecked`, and the whole program
checks it.

| | |
|---|---|
| default | `optimize_kernel(name)` |
| agent | `set_kernel_source(name, source, language)` |
| code | `tactics/stages/kernel.py`, `tactics/build/` |

## Stage 6: Variants

Stage 6 compiles each kernel's current source into variants, checks each against the oracle and keeps the fastest
correct one. It is deterministic, never agent-driven.

A kernel matches its oracle when its outputs pass the bench's grade (`compare_arrays`, the band of each output's
precision, with the reassociation floor `eps_acc * sqrt(l)`; `l` is each output's accumulation length at the checked
sizes, #106). `docs/fp-and-vectorization.md` describes the check; `tactics/build/grading.py` and
`tactics/ir/accumulation.py` implement it. The same gate serves the sweep, `write-kernel` and the hints.

- **CPU.** Compiler on PATH (GNU, LLVM, oneAPI) × FP mode (strict-ieee, contract-fma, fast-math) × vectorizer cost
  model.
- **GPU.** Every nvcc on PATH × FP mode (strict-ieee, contract-fma), all with `-arch=native`.

Every variant is timed. A CPU variant runs in a forked child and a GPU variant in a spawned interpreter, so a crash
or hang is a recorded result, never a dead harness.
[FP modes](fp-and-vectorization.md) lists the flags.

| | |
|---|---|
| default | `sweep(name)` |
| code | `tactics/stages/variants.py`, `tactics/build/arena.py`, `tactics/build/flags.py` |

## Stage 7: Feedback

`feedback()` turns raw evidence into a few ranked hints the agent reads next turn: kernel times, oracle checks,
compiler remarks from one extra compile of the current variant (`-fopt-info-vec-missed`,
`-Rpass-missed=loop-vectorize`, `nvcc -Xptxas -v`). A fixed rule table decides:

| evidence | hint |
|---|---|
| build or run failed | fix the kernel |
| wrong result | check bounds, races, reduction order |
| kernel is half the kernel time or more | optimize it first |
| kernel cut from a tree row (`performance` only) | `<label> is <share> of kernel time, <kind>; moves offered on it: <kinds>` (issue #88) |
| registers spilled | loop body too big, try fission |
| loop not vectorized | the reason, mapped to a move (fission, interchange, hoisting an `if`, `__restrict__`) |

Failures rank first, and within a rule the larger share comes first; the report keeps at most eight hints.

`performance(inputs, reference, sizes=None)` gives every phase's feedback in one record, on a copy completed with the default
scopes and placement; kernels keep the libraries already linked, the rest get the default build. A served session
measures with `codegen="first"`, one configuration, so two measurements with the same sizes compare and a kernel a move left unchanged
keeps its build and verdict; `sizes` sets the sizes the copy measures at (`get_performance` passes the check sizes
for `correctness`, half the session's sizes for `half` (the kernel's declared trip counts — manifest `trip_counts`, such
as `TSTEPS` or `maxiter` — stay at the rung's value, since halving them would change the algorithm; refused with the
bench's reason when its `scaled_sizes` refuses: no size to halve, unscalable kernels, a broken constraint), the session's
sizes for `full`, and the `get_cpf` answer states whether `half` is available for the kernel, from the manifest alone).
`Session.correctness` instead
builds the program and runs it once, answering only whether it is right: the structured report carries no time, and
there are no kernel times or hints. `finalize` keeps the sweep:

- `structured`: the whole program's time, and whether its outputs match `reference` (the bench's own reference,
  graded by the bench's own `grade_outputs` as the judge grades it: the kernel's `rtol`/`atol` with the accumulation
  floor `eps_acc * sqrt(l) * ||expected||_inf`, strict-small checks and graded extent; `mismatch_detail` gives the
  error of each output that fails);
- `offloading`: each kernel's device and every transfer between memories, with bytes;
- `kernels`: each kernel's correctness, time and share, and the hints above.

It is cached until the program or a kernel library changes. `get_performance` keeps one fastest version per
measure that times (the 3% guard, see its help): a correctness measure keeps nothing, and a full score grades the run's sizes
either way. Either measure's guard restores the program to its own fastest version, so a half rollback changes
what the next full measurement times.

| | |
|---|---|
| default | `feedback()`, `performance(inputs, reference, sizes=None)`, `correctness(inputs, reference, sizes)` |
| code | `tactics/stages/feedback.py`, `tactics/stages/performance.py` |

## Pass moves (baseline)

The `tactics-passes` packet offers compiler passes as moves instead of Tactics moves (MLIR then LLVM, CPU kernels
only); see `docs/design/mlir-llvm-agent.md` for the full narrative. Moves answer `applied`, `illegal` (no change),
or `failed`; `get_performance` checks the result, and times it with measure `half` or `full` (3% guard, see its help).

| | |
|---|---|
| agent | `view_ir`, `list_pass_moves`, `apply_pass_move`, `advance_pass_phase` |
| code | `tactics/build/pass_moves.py`, `tactics/session.py` |

## Move catalogue

What each move of `list_move_kinds` (`moves.move_kinds`, the agent's catalog) does, in full; the catalog itself
carries one line per move, and [Stage 2](#stage-2-moves) names the DaCe transformation each runs. The skill page a
prompt carries (`plugin/tactics/prompt/skill/`) has one line per move of its packet's families.

### `for-fusion` (LoopFusion)

two adjacent loops over the same range become one loop.

### `for-fission` (LoopFission)

a loop of independent statement groups becomes one loop per group.

### `doall-fusion` (MapFusionVertical / OTFMapFusion / MapFusionHorizontal)

two maps of one state become one: a producer and its consumer (their intermediate array becomes a scalar, or stays the array when the producer updates it in place), a consumer that recomputes the producer's values it reads on the fly (a stencil), or two independent maps over the same range.

### `doall-fission` (MapFission)

split per computation: one map per independent output group. The pieces often want doall-fusion afterwards: fuse back the ones that share data.

### `split-doall` (split-doall)

cut the range of one parameter at at (e.g. {"i": "2"}): the doall over [lo, at) stays, and the doall over [at, hi] sits beside it in the same state; at is clamped to the range. Use it to separate the iterations that touch a buffer in flight from the rest, then lib-after the wait past the rest's doall (the state splits there, so the wait runs in a state of its own between the parts).

### `subgraph-fission` (SubgraphFission)

split per state: the map's body is a program of states (expand the doall row to see them); the map is cut after the named state, the states up to it in one map and the rest in a second.

### `interchange-for-doall` (MoveLoopIntoMap)

for t: doall i: B becomes doall i: for t: B (the doall goes outside). A body of several doalls over one shared axis, in several states or behind ifs, becomes doall i: for t: { A; B; ... } when no column touches another's elements; the row names one of the doalls. doall-fusion the ones that fuse first.

### `interchange-doall-for` (MapLoopInterchange)

map i: for t: B becomes for t: map i: B; the loop must be the whole body of the map.

### `interchange-doall-doall` (MapInterchange)

swap a map with the map directly inside it; also the one map in the nested body of a map (the body is inlined and its one-iteration maps dropped first).

### `inline-library` (LibraryNode.expand (pure, else specialize), then canonicalization)

a library call (lib_blas, lib_fft, lib_reduce, lib_scan, ...) becomes the plain maps and tasklets that compute it, in canonical parallel form, so fusion, fission and interchange reach inside it; unexpanded, it stays a vendor or library call built on its own.

### `set-library-implementation` (LibraryNode.implementation (implementation, one list_moves offers))

a library call, a black-box doall, keeps its row and is built through the named implementation: loops (pure), the host vendor library (OpenBLAS, FFTW3) or, with a GPU target, the device one (cuBLAS, hipBLAS, ...), which also decides the device its kernel runs on.

### `tile-doall` (MapTiling (tile_sizes, one per dimension))

doall i: B becomes doall i0 (step = tile size): doall i (one tile): B; each tile's working set fits a cache or a thread block. A size need not divide the range.

### `untile-doall` (UntileLoops (map tile pairs))

the inverse: a tile doall and its point doall become one.

### `flatten-doalls` (MapCollapse)

doall i: doall j: B becomes doall (i, j): B, one parallel space.

### `unflatten-doall` (MapExpansion)

the inverse: doall (i, j): B becomes doall i: doall j: B.

### `doall-to-for` (MapToForLoop)

doall k: doall j: B becomes for k: doall j: B: the outer doall runs in order and the doalls inside stay parallel, so its body can for-fusion with a sequential loop over the same range (a physics pass into the level scan it feeds).

### `for-to-doall` (LoopToMap (force, optional))

for i: B becomes doall i: B where DaCe proves that no iteration reads or writes what another writes. With force, you vouch for the arrays: DaCe's checks of conflicting writes are waived, and some of its checks of carried reads, so a wrong program is yours to find. Force only what you can argue (an index array that is a permutation); bounds, a break, continue or return in the body, calls with ordered side effects and scalars carried between iterations are refused either way, and DaCe still refuses a read its memlet test ties to another iteration's write.

### `set-schedule-cpu` (the map's OpenMP schedule (schedule, chunk and threads; in a CPU kernel only))

doall i: B keeps what it computes and runs under schedule(static|dynamic|guided[, chunk]) num_threads(t). Dynamic or guided pays when iterations differ in cost (triangular nests, sparse rows). Only an outermost doall of a kernel takes one.

### `set-schedule-gpu` (the kernel's thread block (gpu_block_size), or the schedule of a doall inside it (in a GPU kernel only))

on the kernel doall, block=[bx, by] sets the threads of one block. On a doall directly inside it: sequential (each thread runs it whole), static (one iteration per thread of the block, GPU_ThreadBlock), dynamic (the block's threads take iterations from a shared queue, GPU_ThreadBlock_Dynamic) or guided (the same queue, taking half of what is left of a range per round, so the batches shrink). chunk=c with dynamic or guided takes at least c round widths per round instead of a whole range. The block comes from one place only: the kernel doall, or the doalls inside it.

### `snapshot-reads` (a doall of its own that copies each slice (SnapshotReads))

a doall that reads a slice of an array (path[:, k], path[k, :]: one index per dimension, a map parameter or a value the doall does not change) which another doall of the state writes copies the slice into a transient first, so the two doalls no longer touch one array and doall-fusion can merge them.

### `skew-wavefront` (WavefrontSkew (tile_sizes, optional: the extents along the loop and along the diagonal))

a sequential loop whose iterations depend on each other along a diagonal (Gauss-Seidel, LU, dynamic programming) becomes a sequential loop over diagonals, each run as a parallel doall, or a diagonal of tiles where the dependences allow. It applies only where DaCe proves the diagonals independent; DaCe picks the skew.

### `tile-for` (LoopTiling (tile_sizes, one size))

for i: B becomes for i0 (step = tile size): for i (one tile): B, the same iterations in the same order.

### `untile-for` (UntileLoops)

the inverse: a loop over tiles and its loop over one tile's points become one.

### `unroll-for` (LoopUnroll (max_iterations, the largest trip count you accept))

for i in 0:3: B becomes B(0); B(1); B(2): one copy of the body per iteration, the loop gone. Only a loop with a constant trip count unrolls (propagate-config can give its bounds values).

### `unroll-doall` (MapUnroll (max_iterations, the largest trip count you accept))

a doall with a constant range, not inside another doall of its state, becomes one copy of its body per iteration, the doall gone.

### `hoist-invariant-guard` (MoveLoopInvariantIfUp on a for loop; MoveMapInvariantIfUp.apply_to_map on a doall (tried on a copy; lifts this doall's if only))

for i: if c: B becomes if c: for i: B, and doall i: if c: B becomes if c: doall i: B, where c reads neither the loop variable nor what the loop writes; the test runs once. A for loop's if must be its only statement; a doall that also holds work outside the if is unswitched: if c: doall i: {A; B} else: doall i: A.

### `drop-implied-guard` (drop_implied_guard of DaCe's DropImpliedGuards, on this doall's guards only)

doall i: if count != 0 and flag[i]: S becomes doall i: if flag[i]: S, where a doall before it added at least 1 to count wherever flag[i] holds and nothing negative elsewhere; count is then dead and the two doalls can fuse. The early exit (no work when count is 0) goes: a choice for the GPU, not the CPU.

### `sink-invariant-guard` (MoveIfIntoLoop on a branch that ends in one for loop; push_if_into_maps on a branch that is one state of doalls)

if c: for i: B becomes for i: if c: B, and if c: doall i: B becomes doall i: if c: B (each doall of the branch takes a copy of the test), the inverse of hoist-invariant-guard: the test runs every iteration, and the loop or doall can fuse with its neighbors.

### `sink-invariant-code` (sink_into_loop or sink_into_map (container, the temporary to sink))

the inverse of hoist-invariant-code for one temporary: t = a * b; for i: ... t ... becomes for i: {t = a * b; ... t ...}. The statements run every iteration instead of once, t no longer lives across the loop, and a doall no longer has an input that ties it to the statements before it. Only plain statements sink, from the state just before the loop or doall (or above the doall in its state); t must be used nowhere else, and the loop must not write what the statements read.

### `hoist-invariant-code` (LoopInvariantCodeMotion on this for loop or doall)

the loop's invariant statements (an expression or load whose inputs no iteration changes) run once, before the loop; for a for loop also whole sub-blocks that use neither the loop variable nor what the loop writes. The pass picks them; the loop stays. In a perfect doall nest, a statement invariant only in an inner doall stays, so the nest stays whole.

### `lib-before` (a state of its own, checked against the read and write sets of every block it crosses)

a library call whose memlets are its whole effect (lib_copy, lib_reduce, lib_blas, ...; not a communication or a kernel), or a host lib_sync (a device or stream barrier, which crosses no block that issues device work or touches what device work touches), leaves its state for a new state just before the named block, of the call's region or of a loop around it. Hoist a copy or call whose inputs a loop never changes out of it (it then runs once, not every iteration), or take one from between two loops so they become adjacent for for-fusion. Refused when a crossed block writes what the call touches or reads what it writes, when a loop it leaves is not proven to run at least once, or when it would leave a branch or enter a block.

### `lib-after` (a state of its own, checked against the read and write sets of every block it crosses)

the same, into a new state just after the named block: sink a call to its consumer, or out of a loop when nothing in the loop reads what it writes. A communication row may also name a doall that shares its state: the state splits at the doall (what it needs first), and the row lands between the parts.

### `split-blocking` (Isend / Irecv / nonblocking collective, and Wait)

a blocking communication row (Send, Recv, Allreduce, Bcast, ...) becomes the operation that starts it, writing a fresh request, and a Wait in a new state right after. Nothing changes until motion separates the two: then lib-before on the start and lib-after on the wait overlap the exchange with the work between. Refused for an average, a strided buffer of a collective, and an operation with no nonblocking form.

### `lib-into` (the named state, ordered there by its access nodes and empty edges)

the same call joins an existing state of its region or of a loop around it instead of a new one: it reads the array from the access node that state last writes it to (or writes the access node that state reads), and runs after (when it comes from a later point) or before every other access there that conflicts with it. Refused for an accumulation there, two unordered writes of one array, a cycle, and, for a lib_sync, a state whose device work it would run ahead of.

### `rollback` (the session's history (the last 8 changes))

back to the program before the last move or default stage: its tree labels and applied_moves too; a label handed out since is never reused. Apply it again for the change before.

### `propagate-config` (ConfigPropagation (config_values: for each scalar argument or free symbol, the list of values you expect at run time))

the program becomes if (arguments equal one of the listed value tuples): the program specialized for them, else: the program as it was. Each combination of the listed values has its own specialized branch; any other draw runs the generic program, so results stay correct. The moves reach inside the specialized branch, where bounds are constant (unroll-for, unroll-doall).

### `specialize-symbol` (specialize_variant (symbol: a scalar argument or free symbol; value: the one value it has on every call))

the program is fixed to that value and keeps no body for any other, so a call with another value is wrong. Assumed: it takes a `because` naming the fact (for example "ldeepatmo is 0 on every call"), refused when empty before anything changes. A scalar argument stops being an argument of the specialized body and every read of it folds to the value. Refused for an array, a name the program writes or assigns, and once the program has kernels. The oracle checks the program at the check sizes only, so a wrong value shows only when those sizes differ in it. A `propagate-config` with one value is the same rewrite plus the branch with the original body.

### `vectorize-doall` (VectorizeMap (lanes: per vectorized dimension, innermost last; isa))

the doall's innermost maps run as tiles of lanes for isa (auto, avx512, avx2, sve, neon, scalar; sve takes its own vector length, so its lanes are ignored), with a masked tile for the remainder; the body becomes tile loads, tile operations and tile stores. Every other doall stays scalar. view_tree with c shows the body as the ISA's tile functions; judged when applied, on a copy first.

### `set-fp-mode` (the compiler's floating-point flags of one kernel (scope; fp_mode: strict-ieee, contract-fma, fast-math))

the kernel is built in that mode only: get_performance measures it and finalize's sweep keeps to it. strict-ieee keeps every rounding, contract-fma fuses multiply-adds, fast-math also reassociates and assumes no NaN or infinity. Unset, the kernel's sweep picks the fastest correct mode. The result is checked against the reference at get_performance, not proven.

### `persistent-kernel` (MegakernelLoops (consecutive rows inside scope, the kernel))

the rows (for loops, states, doalls for their states), consecutive in one region of the kernel's body, run as one persistent kernel with a barrier where a launch or an implicit barrier was: on the GPU one launch, behind a runtime test that the largest doall fits the resident threads (else the rows launch as before); on the CPU the doalls share one OpenMP team and synchronize explicitly. Pays when launches and barriers cost more than the doalls. A kernel holds one persistent run: to change it, roll back and apply a longer list.

### `run-on-cpu` (the placement of kernels (labels: kernel names))

the kernels run on the CPU, as OpenMP code; every other kernel keeps its device. Rollback takes it back.

### `run-on-gpu` (the placement of kernels (labels: kernel names))

the kernels run on the GPU: their arguments are copied to the device at their boundary until the scopes phase ends, whose copies then move into the program between the kernels. Every other kernel keeps its device. Rollback takes it back.

### `run-on-cpu-persistent` (MegakernelLoops over kernels (labels: kernel names, consecutive in one region))

one kernel runs its longest run of loops and states with doalls as one persistent kernel on the CPU (one OpenMP team, explicit barriers); several kernels named are first merged into one kernel, with a barrier where one kernel ended and the next began. Refused when the kernels are not consecutive or MegakernelLoops fuses nothing of them.

### `run-on-gpu-persistent` (MegakernelLoops over kernels (labels: kernel names, consecutive in one region))

as run-on-cpu-persistent, on the GPU: one launch with a grid barrier where a launch was, behind a runtime test that the largest doall fits the resident threads (else the kernels launch as before).

### `change-precision` (a new element type of one internal array (container; dtype: float32, float64))

the array is stored, read and written in dtype; every statement converts at the array, so the arithmetic around it is unchanged. Only an array the program makes itself, read and written by statements alone. The result is checked against the reference at get_performance, not proven; an argument's type changes with relayout cast.

### `relayout` (relayout's apply_requests (operation: one operation of the bench's requests on an array argument))

the program works on the argument as the operation lays it out (permute, block / unblock, split / unsplit, pad / unpad, shuffle, linear_shuffle, cast), and the operation goes to the bench as the submission's requests: the harness lays the argument out before the call and reads it back after it, outside the timing. Every operation so far is laid out again from the program before the first, so a later one names the digits the earlier ones left. Lay arguments out first: refused after any other change. An array the program makes itself is laid out in place at any point, zip and unzip included, with no request; linear_shuffle is the XOR swizzle.

### `set-pipeline-depth` (LoopRegion.pipeline_depth, lowered by LowerMultipleBuffering (depth: the stages))

a loop in a GPU kernel whose iterations each copy a tile into a buffer first runs as a pipeline: the buffer gets depth slots, and later iterations copy their tiles while an earlier tile is read.

### `copy-to-tma` (CopyLibraryNode implementation MemoryEngineBulk)

a GPU kernel whose loads stage-loads-shared staged copies each tile between global and shared memory with the TMA unit (Hopper or newer, CUDA): one thread issues the copy and the block waits on a barrier.

### `stage-loads-shared` (StageLoadsThroughSharedMemory (block: the thread block))

a GPU kernel inside a GPU scope runs one thread block per tile, and each block first copies the tile (halo included) of every array it only reads and reuses into shared memory, so global memory is read once.
