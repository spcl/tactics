## Phase: schedule
Only when this setup schedules by hand. You order the work of GPU kernels and of
persistent CPU kernels yourself. A CPU kernel without a persistent run has nothing to schedule. `list_schedule_moves`
names each kernel's doalls (`doall<k>`), syncs (`sync<k>`) and edges (`edge<k>`) with what each stands for, and the
moves on them: `assign-stream` puts a GPU doall and what is connected to it on stream 0 to 3, `insert-sync` adds a
host wait for a stream (`sync stream`) or the whole GPU (`sync device`) after an edge leaving GPU work, or a barrier
of every thread (`sync grid`) between two stages of a persistent kernel, and `remove-sync` takes one out. A
persistent CPU kernel with a `sync grid` places every barrier itself: each of its doalls then ends without its
implicit barrier (nowait). `apply_schedule_move` checks every
move: two accesses of one array on different streams, a host read of what a stream other than 0 wrote, and two
stages of a persistent kernel touching one array must be ordered by a sync, and a nowait doall may share an array
with work after it in its stage only element by element (the same element at the same iteration). A move that leaves a race is refused, and the refusal names the edge and
the arrays. Every move is an assumption: `because` (required) says why the ordering stays
correct, and the answer repeats it as `assumes: ...`. With `verify stress` (the default) the program also runs 5 times at the small check sizes and must match
the serial schedule bit for bit. Labels change after every move: list again. `rollback` takes one move back.
`advance_phase` goes on to `scoped`. A later move that changes a scheduled kernel's doalls makes its schedule fail to
apply, and `return_to_phase schedule` schedules it again. `undo_phase` takes this phase back.
