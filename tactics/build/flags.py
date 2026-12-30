# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The compile flags stage 6 sweeps: FP mode times vectorizer cost model, per compiler family. Intel is its own
family because its compilers default to ``-fp-model=fast``."""

from __future__ import annotations

import functools
from collections.abc import Callable
from dataclasses import dataclass

from dace.codegen import cpf

from tactics.build.toolchain import Backend, Family
from tactics.records import Name


class FpMode(Name):
    """The floating-point modes a kernel builds in, strictest first."""

    STRICT_IEEE = "strict-ieee"
    CONTRACT_FMA = "contract-fma"
    FAST_MATH = "fast-math"


class CostModel(Name):
    """The vectorizer cost models. ``cheap`` exists for gcc only. A GPU compiler has none."""

    DEFAULT = "default"
    CHEAP = "cheap"
    NO_VEC = "no-vec"
    NONE = "none"


@dataclass(frozen=True, slots=True)
class Cell:
    """One cell of a flag matrix and the compile flags its axes compose to."""

    fp_mode: FpMode
    cost_model: CostModel
    flags: tuple[str, ...]


#: FP-mode flags per family and mode.
FP: dict[Family, dict[FpMode, list[str]]] = {
    Family.GNU: {
        FpMode.STRICT_IEEE: ["-ffp-contract=off", "-fexcess-precision=standard"],
        FpMode.CONTRACT_FMA: ["-ffp-contract=fast", "-fexcess-precision=standard"],
        FpMode.FAST_MATH: ["-ffast-math", "-mrecip"],
    },
    Family.LLVM: {
        FpMode.STRICT_IEEE: ["-ffp-contract=off"],
        FpMode.CONTRACT_FMA: ["-ffp-contract=fast"],
        FpMode.FAST_MATH: ["-ffast-math", "-mrecip"],
    },
    Family.INTEL: {
        FpMode.STRICT_IEEE: ["-fp-model=strict"],
        FpMode.CONTRACT_FMA: ["-fp-model=precise"],
        FpMode.FAST_MATH: ["-fp-model=fast=2", "-ftz"],
    },
}

#: The cost models a CPU kernel sweeps.
COST_MODELS = (CostModel.DEFAULT, CostModel.CHEAP, CostModel.NO_VEC)

#: The per-family flags of the ``no-vec`` cost model.
NO_VEC_FLAGS: dict[Family, list[str]] = {
    Family.GNU: ["-fno-tree-vectorize"],
    Family.LLVM: ["-fno-vectorize", "-fno-slp-vectorize"],
    Family.INTEL: ["-fno-vectorize", "-fno-slp-vectorize"],
}

#: The per-family flags of the ``cheap`` cost model (only gcc has the knob).
CHEAP_FLAGS: dict[Family, list[str]] = {
    Family.GNU: ["-fvect-cost-model=cheap"],
}


#: The prefix every cell shares.
BASE_FLAGS: tuple[str, ...] = ("-O3", "-march=native", "-fPIC", "-shared")


def fp_flags(family: Family, mode: FpMode) -> list[str]:
    """FP-mode flags for ``family`` at ``mode``."""
    return list(FP[family][mode])


def cost_flags(family: Family, model: CostModel) -> list[str]:
    """Vectorizer cost-model flags for ``family``. Empty where it has no such knob."""
    if model is CostModel.NO_VEC:
        return list(NO_VEC_FLAGS[family])
    if model is CostModel.CHEAP:
        return list(CHEAP_FLAGS.get(family, []))
    return []


def flag_matrix(family: Family) -> list[Cell]:
    """The cells of ``family``, one per distinct flag set."""
    cells: dict[tuple[str, ...], Cell] = {}
    for mode in FpMode:
        for model in COST_MODELS:
            flags = (*BASE_FLAGS, *fp_flags(family, mode), *cost_flags(family, model))
            cells.setdefault(flags, Cell(mode, model, flags))
    return list(cells.values())


#: Device and host FP flags per GPU mode. nvcc has no fast-math mode that matches the CPU one.
DEVICE_FP: dict[Backend, dict[FpMode, list[str]]] = {
    Backend.CUDA: {
        FpMode.STRICT_IEEE: ["--fmad=false", "-Xcompiler=-ffp-contract=off"],
        FpMode.CONTRACT_FMA: ["--fmad=true", "-Xcompiler=-ffp-contract=fast"],
    },
    Backend.HIP: {
        FpMode.STRICT_IEEE: ["-ffp-contract=off"],
        FpMode.CONTRACT_FMA: ["-ffp-contract=fast"],
    },
}


def cuda_base_flags() -> list[str]:
    """The CPF CUDA flags plus the shared prefix. ``NVTX_DISABLE`` keeps NVTX loader calls away from the judge's
    timer audit."""
    return [*cpf.CUDA_BUILD_FLAGS, "-O3", "-arch=native", "-Xcompiler=-fPIC", "-DNVTX_DISABLE", "-shared"]


@functools.lru_cache(maxsize=None, typed=True)
def hip_arch() -> str:
    """The GFX target the bench grades, probed once per process (``rocminfo`` is a subprocess)."""
    from hpcagent_bench import flags as bench_flags

    gfx: str = bench_flags.detect_gfx()
    return gfx


def hip_base_flags() -> list[str]:
    """The shared HIP flags for the bench's GFX target. A node without a visible GPU needs ``HPCAGENT_BENCH_GFX``."""
    return ["-std=c++20", "-O3", f"--offload-arch={hip_arch()}", "-fPIC", "-shared"]


#: The flags every cell of a backend shares, composed when asked: HIP's probe the machine.
DEVICE_BASE_FLAGS: dict[Backend, Callable[[], list[str]]] = {
    Backend.CUDA: cuda_base_flags,
    Backend.HIP: hip_base_flags,
}


def device_flag_matrix(backend: Backend) -> list[Cell]:
    """The cells of nvcc or hipcc. A GPU cell has no cost model to sweep."""
    base = DEVICE_BASE_FLAGS[backend]()
    return [Cell(mode, CostModel.NONE, (*base, *fp)) for mode, fp in DEVICE_FP[backend].items()]
