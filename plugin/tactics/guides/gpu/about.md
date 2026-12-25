## Tactics
Your setup optimizes the program with Tactics: it shows the program as a tree of loops, applies only legal moves,
groups the loops into kernels, places them on the CPU or the GPU and builds the program. It works in phases, in this order: `structured` (moves on the whole program), `scopes` (kernels and where they run) and `scoped` (moves inside the kernels). Your setup gives you all of them. Tactics runs the defaults of the rest.
