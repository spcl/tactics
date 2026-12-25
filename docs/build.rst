.. Copyright 2021-2026 ETH Zurich and the Tactics authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

Build and runtime linking
=========================

``tactics/build/`` compiles programs and kernels with explicit compilers, flags, and runtimes, invoking kernels through
``ctypes`` to avoid ``CompiledSDFG`` marshaling overhead during timing.

Program and kernel builds
-------------------------

- **Whole programs** (``compile_linked_program``): builds via DaCe's CMake with LLVM ``libomp`` as the sole OpenMP
  runtime and binds ``__dace_init_*``, ``__program_*``, and ``__dace_exit_*`` (``BuiltSDFG``).
- **Kernel archives** (``build_archive``): compiles each kernel's CPF unit into its own static archive ``lib<kernel>.a``
  (linked by ``ExternalCall``) plus a ``--whole-archive`` shared library for standalone ``ctypes`` validation and
  timing. Separate archives prevent DaCe's flag sorting from dropping object members.

Register arrays
---------------

On CPU, register-bound and scope-lived arrays inside maps are pinned to ``Register(force=True)``
(``force_register_arrays``) so they stay stack-allocated instead of heap-allocated per call. GPU builds select DaCe's
``experimental`` CUDA codegen so ``MoveArrayOutOfKernel`` hoists symbolic-size per-thread arrays to global memory.

Process isolation
-----------------

- **CPU** (``run_isolated`` in ``isolation.py``): executes generated code in a forked child under a wall-clock timeout,
  returning a validated pydantic ``Result`` or ``Failure``. ``pause_openmp_pools`` shuts down active OpenMP pools before
  ``os.fork()``.
- **GPU** (``run_spawned``): executes in a freshly spawned interpreter because CUDA/HIP contexts do not survive fork.

Runtime libraries (Linux)
-------------------------

All links pass ``-Wl,--as-needed`` and link required runtimes explicitly:

- **OpenMP**: LLVM ``libomp`` is used across GNU (``GOMP_*``), LLVM, and oneAPI (``__kmpc_*``) so all compilers share
  one thread pool. Discovered via compiler/LLVM driver, ``llvm-config``, ``LD_LIBRARY_PATH``, or ``LIBRARY_PATH``;
  missing ``libomp`` raises ``LookupError``.
- **Vendor libraries**: top-level library nodes refuse silent fallback to serial ``pure`` loops
  (``SilentPureLowering``). CPU tensor transposes require HPTT (``scripts/setup_hptt.sh``, ``HPTT_ROOT``); BLAS nodes
  require OpenBLAS (``scripts/setup_apt.sh`` or ``CPATH``/``LIBRARY_PATH``/``LD_LIBRARY_PATH``).
- **CUDA / HIP**: GPU kernels link the device runtime from the active compiler toolchain.
