.. Copyright 2021-2026 ETH Zurich and the Tactics authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

Upstream requests to HPCAgent-Bench
===================================

Tactics needs these from HPCAgent-Bench for distributed support, mixed-precision finalization and study baselines.
Tactics does not monkey-patch them.

.. list-table::
   :header-rows: 1

   * - ID
     - Request
     - Enables
     - Status
   * - B1
     - Render distributed ``<base>_mpi`` entry from CPF
     - Distributed ``finalize``
     - Open
   * - B2
     - ``/profile`` accepts ``ranks`` and returns per-rank-count ``time_us`` + ``mpi_time_us``
     - Distributed profiling
     - Done
   * - B3
     - DaCe MPI forms (``<kernel>_dace_mpi.py``) for distributed references
     - Distributed baselines
     - Done
   * - B4
     - Pass ``Residency.DISTRIBUTED`` to tuner episodes
     - Distributed tuner columns
     - Open
   * - B5
     - Specify composition order of ``relayout`` + ``distribute`` requests
     - ``relayout`` on distributed arrays
     - Open
   * - B6
     - Per-argument entry precisions for ``cast`` requests
     - Finalizing argument casts (``change-precision``)
     - Done: ``finalize`` declares each cast in the spec it renders
   * - B7
     - Include ``message_index`` on ``RouteRequest``
     - Per-message token accounting
     - Low priority
   * - B8
     - ``plugin_api.Unsupported(reason)`` exception for tuner flavors
     - Clean unsupported status
     - Open
   * - B9
     - Include resolved ``packet`` name on ``RouteRequest``
     - Route hardening
     - Low priority
   * - B10
     - Fix ``mypy`` ``TypeAdapter`` error in ``hpcagent_bench/config.py``
     - Clean type checks
     - Open
   * - B11
     - Judge anti-cheat rule verifying no new MPI/NCCL/RCCL symbols added
     - Distributed anti-cheat
     - Open
   * - B12
     - Distributed application tasks for ICON dynamical core and OMEN
     - Application study
     - Open
   * - B13
     - ``llvm-passes`` baseline packet (LLVM ``opt`` + Polly + allowed ``clang`` flags on CPF C++)
     - Compiler-pass baseline
     - Open
   * - B14
     - Evaluate GEAK harness plugin as a GPU baseline
     - GPU baseline
     - Open
   * - B15
     - Allow code agents to request a named build or Tactics' variant sweep
     - Controlled code-agent comparison
     - Open
   * - B16
     - Build judge-image MLIR with ``MLIR_ENABLE_CUDA_RUNNER=ON`` (``libmlir_cuda_runtime.so``)
     - GPU MLIR/LLVM pass agent
     - Open

Key design notes for open items
-------------------------------

- **B1 (distributed entry)**: add ``Target.DISTRIBUTED`` to ``cpf.bridge.render_canonical``. It emits
  ``<base>_mpi(local tiles, local scalars, MPI_Fint comm, workspace, workspace_size)``. It binds distributed symbols to
  local extents, rejects ``MPI_COMM_WORLD`` and returns the MPI flags.
- **B4 and B8 (distributed tuners)**: pass ``mpi.grade_distributed`` into ``task_of``. A flavor declares its
  ``residencies``. ``plugin_api.Unsupported`` keeps unsupported tasks from counting as crashes.
- **B5 (layout and distribution order)**: requests apply in list order, so names reflect earlier requests.
- **B11 (communication anti-cheat)**: a submitted library may add no MPI, NCCL or RCCL symbol to the baseline build.
- **B12 (ICON and OMEN tasks)**: add manifests, references and an ``indexed`` distribution with owned index lists and
  halo lists. The driver can then scatter and gather unstructured grids.
- **B13 and B15 (baselines and build parity)**: add an ``llvm-passes`` baseline from the non-wavefront CPF C++ with
  OpenMP and Polly. Let code agents pick a named build or the variant sweep, so the build does not confound code
  quality.
- **B16 (MLIR CUDA runtime)**: ship ``libmlir_cuda_runtime.so`` beside ``libmlir_c_runner_utils.so``. Host code of
  ``gpu-to-llvm`` then links the ``mgpu*`` calls.
