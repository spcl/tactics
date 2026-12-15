## Phase: structured
Moves on the whole program. `get_performance measure=half` gives each kernel's time and share. Open the rows of the
kernel you work on with `view_tree`, and rank its loops with `get_work_depth`. `list_moves` with their labels lists the
legal moves, and `apply_move` applies one. A move answers at once without a time: measure with `get_performance`
after a move or a few that belong together. `tune_move` tries several sizes of one move.
Target: the CPU. This setup runs only `structured`. Tactics then forms the kernels and builds them on its
defaults. Check at this run's sizes with `get_performance measure=full`, then `finalize`, `score` and `submit`.
