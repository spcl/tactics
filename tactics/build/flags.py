# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The compile-flag matrix stage 6 sweeps: FP mode crossed with vectorizer cost model, per compiler family.
``intel`` is its own family because icx, icpx and ifx default to ``-fp-model=fast``."""

from __future__ import annotations

import functools
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from tactics.build.toolchain import Family
from tactics.records import Name


class FpMode(Name):
    """The floating-point modes a kernel builds in, strictest first."""

    STRICT_IEEE = "strict-ieee"
    CONTRACT_FMA = "contract-fma"
    FAST_MATH = "fast-math"


class CostModel(Name):
    """The vectorizer cost models: the compiler's own, fewer vectorizations (gcc only), and no vectorization. A GPU
    compiler has none to sweep."""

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


#: Device and host FP flags per mode a GPU kernel sweeps. ``--fmad`` fuses multiply-adds on the device. nvcc has
#: no fast-math mode that matches the CPU one.
CUDA_FP: dict[FpMode, list[str]] = {
    FpMode.STRICT_IEEE: ["--fmad=false", "-Xcompiler=-ffp-contract=off"],
    FpMode.CONTRACT_FMA: ["--fmad=true", "-Xcompiler=-ffp-contract=fast"],
}


def cuda_base_flags(build_flags: Sequence[str]) -> list[str]:
    """``build_flags`` (what a CPF CUDA unit needs), then the prefix every GPU cell shares. ``NVTX_DISABLE`` keeps CUB's
    NVTX out of the library, since its loader calls fail the judge's timer audit."""
    return [*build_flags, "-O3", "-arch=native", "-Xcompiler=-fPIC", "-DNVTX_DISABLE", "-shared"]


def gpu_flag_matrix(base_flags: Sequence[str], table: Mapping[FpMode, list[str]]) -> list[Cell]:
    """The GPU cells: ``base_flags`` with each row of ``table`` (CUDA and HIP share the shape,
    only the base and the table differ)."""
    return [Cell(mode, CostModel.NONE, (*base_flags, *fp)) for mode, fp in table.items()]


def cuda_flag_matrix(build_flags: Sequence[str]) -> list[Cell]:
    """The cells of nvcc."""
    return gpu_flag_matrix(cuda_base_flags(build_flags), CUDA_FP)


#: What a CPF HIP unit needs (CPF names no build flags for its HIP dialect).
HIP_BUILD_FLAGS: tuple[str, ...] = ("-std=c++20",)

#: Device and host FP flags per mode a HIP kernel sweeps: hipcc is clang, so one contraction switch covers both.
HIP_FP: dict[FpMode, list[str]] = {
    FpMode.STRICT_IEEE: ["-ffp-contract=off"],
    FpMode.CONTRACT_FMA: ["-ffp-contract=fast"],
}


@functools.lru_cache(maxsize=None, typed=True)
def hip_arch() -> str:
    """The GFX target the bench grades, probed once per process (``rocminfo`` is a subprocess)."""
    from hpcagent_bench import flags as bench_flags

    gfx: str = bench_flags.detect_gfx()
    return gfx


def hip_base_flags(build_flags: Sequence[str] = HIP_BUILD_FLAGS) -> list[str]:
    """``build_flags``, then the prefix every HIP cell shares, compiled for the bench's GFX target and never ``native``.
    The probe needs a visible GPU (``rocminfo``), and a node without one needs ``HPCAGENT_BENCH_GFX`` set."""
    return [*build_flags, "-O3", f"--offload-arch={hip_arch()}", "-fPIC", "-shared"]


def hip_flag_matrix(build_flags: Sequence[str] = HIP_BUILD_FLAGS) -> list[Cell]:
    """The cells of hipcc."""
    return gpu_flag_matrix(hip_base_flags(build_flags), HIP_FP)
