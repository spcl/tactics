.. Copyright 2021-2026 ETH Zurich and the Tactics authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

Python oracle
=============

Each outlined kernel carries a generated Python function matching its SDFG semantics and ``extern "C"`` ABI parameter
order (``tactics/corpus/translate.py``, ``tactics/ir/lower.py``, ``tactics/ir/emit_python.py``). Stages 5
and 6 verify compiled kernel variants against this oracle.

Emission
--------

Before emitting Python from a copy of the kernel SDFG:

1. **Library calls**: nodes with fast NumPy equivalents (``Cholesky``, ``MatMul``, ``Gemm``, ``Transpose``, ``Reduce``,
   ``Fill``, ``Copy``, ``FFT``, ``IFFT``, ``ScatterConflictCheck``) emit direct NumPy calls; simple nodes without one
   (``Scan``, ``FindFirst``, ``ArgReduce``) expand to ``pure`` loops in the oracle copy only.
2. **Inlining**: nested SDFGs are inlined, tasklet connectors are rewritten to direct array accesses
   (``InlineTaskletConnectors``), and remaining connectors are uniquified (``unique_connectors``).
3. **Code generation**: maps emit ``for`` loops, loops emit ``while``, conditionals emit ``if``/``elif``, WCRs combine
   updates, and copies emit slice assignments.

Cost and timeout
----------------

The oracle executes in a forked child under ``ORACLE_TIMEOUT_S``, first at preset ``S`` and then at graded sizes if fast
enough. Slow or unrunnable oracles fall back to checking at ``S`` (or ``unchecked``) while whole-program grading still
checks graded sizes against the benchmark reference.

Contract
--------

- **Caller allocates**: all input, output, and scratch arrays are passed in-place; only scalars are local. Kernels with
  runtime-sized scratch (``KernelScope.runtime_sized``) have no oracle, stay on CPU, and rely on whole-program checks.
- **Python tasklets only**: non-Python tasklets (e.g., C++ SIMD or expanded ``dft``) are refused and never translated.
- **Fail loudly**: unsupported constructs raise ``UnsupportedNest``.
