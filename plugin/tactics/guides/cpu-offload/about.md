## Tactics
Your setup optimizes the program with Tactics: it shows the program as a tree of loops, applies only legal moves,
groups the loops into kernels, places them on the CPU or the GPU and builds the program. It works in phases, in this order: `structured` (moves on the whole program) and `scopes` (kernels and how they run on the CPU). Your setup gives you both. Tactics runs the defaults of the rest.
