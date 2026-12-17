.. Copyright 2026 ETH Zurich and the Tactics authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

Packages
========

Tactics sits at the top of a strict dependency hierarchy. Packages may only import packages above them.

.. code-block:: text

   dace-extended
    ├── dace-fortran        (2.x)
    └── dace-relayout
         ├── fp-arena       (blocked FP layouts + precision casts)
         ├── hpcagent-bench
         └── dace-tactics   (also imports fp-arena and hpcagent-bench)

.. list-table::
   :header-rows: 1

   * - Package (import)
     - Role
   * - ``dace-extended`` (``dace``)
     - DaCe extensions branch published on PyPI
   * - ``dace-fortran`` (``dace_fortran``)
     - Fortran frontend (2.x targets ``dace-extended``, 1.x targets upstream DaCe)
   * - ``dace-relayout`` (``relayout``)
     - Layout transformations for DaCe and NumPy (zip/unzip, blocking, MPI layouts)
   * - ``fp-arena`` (``fp_arena``)
     - Precision transformations, sensitivity analysis, and blocked-FP lowering
   * - ``hpcagent-bench`` (``hpcagent_bench``)
     - Benchmark corpus, reference data, timing, and grading infrastructure
   * - ``dace-tactics`` (``tactics``)
     - Checked-move optimization framework and HPCAgent-Bench user plugin

Rules
-----

- **Acyclic imports**: ``hpcagent-bench`` never imports ``dace-tactics`` (it discovers ``plugin/tactics`` via
  ``HPCAGENT_BENCH_USER_PLUGIN_DIRS``), and ``dace-relayout`` never imports ``fp-arena``.
- **Release order**: ``dace-extended`` -> ``dace-fortran`` -> ``dace-relayout`` -> ``fp-arena`` -> ``hpcagent-bench`` ->
  ``dace-tactics``. Each package pins minimum (``>=``) floors to the latest releases (``helpers/release_patch.sh``).
