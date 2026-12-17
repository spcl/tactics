.. Copyright 2021-2026 ETH Zurich and the Tactics authors.
.. SPDX-License-Identifier: GPL-3.0-or-later

Upstream requests to HPCAgent-Bench
===================================

Capabilities needed from HPCAgent-Bench to complete distributed support, mixed-precision finalization, and study
baselines. Tactics does not monkey-patch these locally.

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
     - Finalizing ``relayout`` casts
     - Open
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

- **B1 (Distributed entry)**: extend ``cpf.bridge.render_canonical`` with ``Target.DISTRIBUTED`` emitting
  ``<base>_mpi(local tiles, local scalars, MPI_Fint comm, workspace, workspace_size)``, binding distributed axis symbols
  to local extents, rejecting ``MPI_COMM_WORLD``, and returning MPI compile/link flags.
- **B4 / B8 (Distributed tuners)**: propagate ``mpi.grade_distributed`` residency into ``task_of``, allow flavors to
  declare supported ``residencies``, and provide ``plugin_api.Unsupported`` so unsupported tasks do not count as
  crashes.
- **B5 (Layout + distribution order)**: define requests as applying sequentially in list order so dimension names
  reflect prior operations.
- **B6 (Argument casts)**: accept ``cast`` requests in ``render_canonical`` and convert inputs/outputs untimed around
  the kernel call.
- **B11 (Communication anti-cheat)**: verify submitted libraries introduce no undefined MPI/NCCL/RCCL symbols beyond the
  canonical baseline build.
- **B12 (ICON & OMEN tasks)**: add manifests, references, and an ``indexed`` unstructured distribution scheme (owned
  index lists + neighbor halo lists) so the driver can scatter/gather unstructured grids.
- **B13 / B15 (Baselines & build parity)**: add an ``llvm-passes`` baseline starting from Tactics' non-wavefront CPF C++
  with OpenMP pragmas and Polly enabled; allow code-editing packets to opt into a named compiler/flag set or the shared
  variant sweep so build configuration is not confounded with code quality.
- **B16 (MLIR CUDA runtime)**: ship ``libmlir_cuda_runtime.so`` beside ``libmlir_c_runner_utils.so`` in the NVIDIA judge
  image so ``gpu-to-llvm`` host code can link ``mgpu*`` runtime calls.
