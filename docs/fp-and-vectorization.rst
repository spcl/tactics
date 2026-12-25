.. Copyright 2021-2026 ETH Zurich and the Tactics authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

FP modes and vectorization
==========================

By default, compiler auto-vectorization handles SIMD: Stage 5 emits CPF loops and Stage 6 sweeps compiler, FP mode, and
vectorizer cost model (``tactics/build/flags.py``). On request, ``vectorize-doall`` rewrites a single doall into
explicit ISA SIMD tiles via DaCe (verified at whole-program level since its C++ body has no Python oracle).

FP modes
--------

``FP_LEVELS`` defines three modes, strictest first (GPU sweeps use ``strict-ieee`` and ``contract-fma`` only; oneAPI
sets an explicit model because it defaults to fast-math):

.. list-table::
   :header-rows: 1

   * - Mode
     - GNU
     - LLVM
     - oneAPI
   * - ``strict-ieee``
     - ``-ffp-contract=off -fexcess-precision=standard``
     - ``-ffp-contract=off``
     - ``-fp-model=strict``
   * - ``contract-fma``
     - ``-ffp-contract=fast -fexcess-precision=standard``
     - ``-ffp-contract=fast``
     - ``-fp-model=precise``
   * - ``fast-math``
     - ``-ffast-math -mrecip``
     - ``-ffast-math -mrecip``
     - ``-fp-model=fast=2 -ftz``

Grading
-------

``tactics/build/grading.py`` grades kernel outputs with HPCAgent-Bench's ``compare_arrays``, precision tolerance bands,
and FP check knobs, including the reassociation floor ``eps_acc * sqrt(l)``. Because kernel outputs are often transients
not named in the benchmark spec, ``tactics/ir/accumulation.py`` derives each output's accumulation length ``l`` from the
kernel SDFG (counting self-updating write chains, falling back to the largest input array extent when uncountable). If
the floor exceeds the tolerance band, grading defers to the whole-program check.

Vectorizer cost models
----------------------

``COST_MODELS`` sweeps ``default`` (compiler default), ``cheap`` (GCC ``-fvect-cost-model=cheap``, deduplicated onto
``default`` for other compilers), and ``no-vec`` (scalar baseline).
