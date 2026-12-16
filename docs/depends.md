<!-- Copyright 2021-2026 ETH Zurich and the Tactics authors. -->
<!-- SPDX-License-Identifier: GPL-3.0-or-later -->

# Kernel DAG

[Overview](../README.md) · [3 Scopes](stages.md#stage-3-scopes) · [4 Placement](stages.md#stage-4-placement)

`kernel_dependencies(sdfg)` (`tactics/ir/depends.py`) computes reaching producers for every `ExternalCall` argument
without modifying the SDFG. Stage 4 uses it to report cross-device transfers, and `list_kernels` / `describe(deps=True)`
surface it to agents.

```text
extcall_doall6: A <- extcall_doall10.A | program [carried: for0], N <- program
extcall_doall10: B <- extcall_doall6.B, N <- program
exit: A <- extcall_doall10.A | program, B <- extcall_doall6.B | program
```

- **Producers**: `program` (input/free symbol), `<kernel>.arg` (kernel output), or `host:<state>` (host write).
- **Granularity**: whole-container analysis; views resolve to their root array.
- **Control flow**: branches merge producers; loops iterate to a fixpoint and tag loop-carried edges `[carried: <loop>]`.
- **Refusals**: raises `UnsupportedProgram` for `Reference` containers, unbound views, nested kernels, missing
  `abi_order`, or unmodeled control flow.
