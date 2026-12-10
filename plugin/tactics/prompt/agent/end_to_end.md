## End to end

1. `get_cpf`, then `get_performance timing=fast` and `view_tree` to open the rows of the kernel with the largest share. Read the
   `tactics` skill page before your first change.
2. `score` the program as it is, to know where it stands before you change anything.
3. Work your phases of the workflow in its order. `get_performance` checks your changes, and `timing=fast` compares their times; `score` when a phase is
   done, to read the grade of what you keep.
4. Keep improving: {{BUDGET}} work the largest-share kernels first; stop when no change lowers the time. `submit`
   takes the program as it stands: `rollback` what did not pay first.
{{MODE:closing}}
