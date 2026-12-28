.. Copyright 2021-2026 ETH Zurich and the Tactics authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

Build and runtime linking
=========================

``tactics/build/`` compiles programs and kernels with explicit compilers, flags and runtimes. It calls kernels
through ``ctypes``. The timing therefore excludes the argument handling of ``CompiledSDFG``.

Program and kernel builds
-------------------------

- **Whole programs** (``build_linked_program``). DaCe's CMake builds them with LLVM ``libomp`` as the only OpenMP
  runtime. ``BuiltSDFG`` binds ``__dace_init_*``, ``__program_*`` and ``__dace_exit_*``.
- **Kernel archives** (``build_archive``). Each kernel becomes a static archive ``lib<kernel>.a``, which the program
  links. A shared library of the same kernel serves checks and timing. Separate archives keep DaCe's flag sorting
  from dropping objects.

Register arrays
---------------

On the CPU, Tactics keeps register-bound and scope-lived arrays of a map on the stack. This avoids a heap allocation
per call. GPU builds use DaCe's ``experimental`` CUDA code generator. It moves per-thread arrays of symbolic size
to global memory.

Process isolation
-----------------

Generated code never runs in the session process.

- **CPU** (``run_isolated``): a forked child with a time limit. Tactics stops the OpenMP thread pools before the fork.
- **GPU** (``run_spawned``): a new interpreter, because a CUDA or HIP context does not survive a fork.

A child returns a validated ``Result`` or ``Failure``.

Runtime libraries (Linux)
-------------------------

Every link passes ``-Wl,--as-needed`` and names its runtimes.

- **OpenMP.** GNU, LLVM and oneAPI code all use LLVM ``libomp``, so they share one thread pool. Tactics asks the
  compiler, then ``llvm-config``, ``LD_LIBRARY_PATH`` and ``LIBRARY_PATH``.
- **Vendor libraries.** A top-level library node never falls back to serial loops silently. CPU tensor transposes
  need HPTT (``scripts/setup_hptt.sh``, ``HPTT_ROOT``). BLAS nodes need OpenBLAS (``scripts/setup_apt.sh``, or
  ``CPATH``, ``LIBRARY_PATH`` and ``LD_LIBRARY_PATH``).
- **CUDA and HIP.** GPU kernels link the device runtime of their own compiler.
