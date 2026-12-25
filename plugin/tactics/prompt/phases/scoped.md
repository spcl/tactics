## Phase: scoped
Moves inside the kernels: `list_moves` answers those of every kernel, or of one with `scope=<kernel>`, and `apply_move`
with the same `scope` takes the rows of its body:
`vectorize-doall` (with `isa`), `stage-loads-shared` and `set-pipeline-depth` (GPU), `set-library-implementation` (an
implementation the kernel's device runs), and the structured moves on the kernel's body. Nothing runs unless you ask:
`get_performance` after a move or a few. `advance_phase` goes on to `kernels`. `undo_phase` takes this phase back.
