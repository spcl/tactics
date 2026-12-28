.. Copyright 2021-2026 ETH Zurich and the Tactics authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

FP modes and vectorization
==========================

By default, the compiler vectorizes. Stage 6 tries compilers, FP modes and vectorizer cost models
(``tactics/build/flags.py``). The move ``vectorize-doall`` instead rewrites one doall into SIMD tiles of one ISA. Its
C++ body has no Python oracle, so only the whole program checks it.

FP modes
--------

``FpMode`` has three modes, strictest first. GPU sweeps use only ``strict-ieee`` and ``contract-fma``. oneAPI gets
an explicit model in every mode, because its own default is fast math.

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

``tactics/build/grading.py`` grades kernel outputs with ``compare_arrays`` of HPCAgent-Bench and its tolerance bands.
The bands include an error floor that grows with the accumulation length. ``tactics/ir/accumulation.py`` derives that
length from the kernel SDFG, because many kernel outputs are temporaries the bench does not know. If the floor exceeds
the band, only the whole program grades the output.

Vectorizer cost models
----------------------

``COST_MODELS`` has ``default``, ``cheap`` (GCC only) and ``no-vec``, the scalar baseline.
