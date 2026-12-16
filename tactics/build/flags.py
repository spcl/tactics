# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The compile-flag matrix stage 6 sweeps: FP mode crossed with vectorizer cost model, per compiler family.
``intel`` is its own family because icx, icpx and ifx default to ``-fp-model=fast``."""

from __future__ import annotations

import functools
from collections.abc import Mapping, Sequence

from ordered_set import OrderedSet

#: FP modes, strictest first.
FP_LEVELS: tuple[str, ...] = ("strict-ieee", "contract-fma", "fast-math")

#: FP-mode flags per family and mode.
FP: dict[str, dict[str, list[str]]] = {
    "gnu": {
        "strict-ieee": ["-ffp-contract=off", "-fexcess-precision=standard"],
        "contract-fma": ["-ffp-contract=fast", "-fexcess-precision=standard"],
        "fast-math": ["-ffast-math", "-mrecip"],
    },
    "llvm": {
        "strict-ieee": ["-ffp-contract=off"],
        "contract-fma": ["-ffp-contract=fast"],
        "fast-math": ["-ffast-math", "-mrecip"],
    },
    "intel": {
        "strict-ieee": ["-fp-model=strict"],
        "contract-fma": ["-fp-model=precise"],
        "fast-math": ["-fp-model=fast=2", "-ftz"],
    },
}

#: Vectorizer cost models: the compiler's own, fewer vectorizations (gcc only), and none.
COST_MODELS: tuple[str, ...] = ("default", "cheap", "no-vec")

#: The per-family flags of the ``no-vec`` cost model, hoisted out of :func:`cost_flags` so the matrix builds no dict
#: per cell.
NO_VEC_FLAGS: dict[str, list[str]] = {
    "gnu": ["-fno-tree-vectorize"],
    "llvm": ["-fno-vectorize", "-fno-slp-vectorize"],
    "intel": ["-fno-vectorize", "-fno-slp-vectorize"],
}

#: The per-family flags of the ``cheap`` cost model (only gcc has the knob).
CHEAP_FLAGS: dict[str, list[str]] = {
    "gnu": ["-fvect-cost-model=cheap"],
}


#: The prefix every cell shares.
BASE_FLAGS: tuple[str, ...] = ("-O3", "-march=native", "-fPIC", "-shared")


def fp_flags(family: str, level: str) -> list[str]:
    """FP-mode flags for ``family`` at ``level``."""
    return list(FP[family][level])


def cost_flags(family: str, model: str) -> list[str]:
    """Vectorizer cost-model flags for ``family``; empty where it has no such knob."""
    if model == "no-vec":
        return list(NO_VEC_FLAGS.get(family, []))
    if model == "cheap":
        return list(CHEAP_FLAGS.get(family, []))
    return []


def flag_matrix(family: str) -> list[tuple[str, str, list[str]]]:
    """``(fp_level, cost_model, flags)`` per cell for ``family``, one per distinct flag set."""
    matrix: list[tuple[str, str, list[str]]] = []
    seen: OrderedSet[tuple[str, ...]] = OrderedSet([])
    base = list(BASE_FLAGS)
    for level in FP_LEVELS:
        for model in COST_MODELS:
            flags = base + fp_flags(family, level) + cost_flags(family, model)
            key = tuple(flags)
            if key in seen:
                continue
            seen.add(key)
            matrix.append((level, model, flags))
    return matrix


#: Device and host FP flags per mode a GPU kernel sweeps; ``--fmad`` fuses multiply-adds on the device. nvcc has
#: no fast-math mode that matches the CPU one.
CUDA_FP: dict[str, list[str]] = {
    "strict-ieee": ["--fmad=false", "-Xcompiler=-ffp-contract=off"],
    "contract-fma": ["--fmad=true", "-Xcompiler=-ffp-contract=fast"],
}

#: The cost model of a GPU cell: nvcc has none to sweep.
NO_COST_MODEL = "none"


def cuda_base_flags(build_flags: Sequence[str]) -> list[str]:
    """``build_flags`` (what a CPF CUDA unit needs), then the prefix every GPU cell shares. ``NVTX_DISABLE`` keeps CUB's
    header-only NVTX out of the library: its loader calls (``dlopen``, ``dlsym``) are what the judge's timer audit refuses."""
    return [*build_flags, "-O3", "-arch=native", "-Xcompiler=-fPIC", "-DNVTX_DISABLE", "-shared"]


def gpu_flag_matrix(base_flags: Sequence[str], table: Mapping[str, list[str]]) -> list[tuple[str, list[str]]]:
    """``(fp_level, flags)`` per GPU cell: ``base_flags`` with each row of ``table`` (CUDA and HIP share the shape,
    only the base and the table differ)."""
    return [(level, [*base_flags, *fp]) for level, fp in table.items()]


def cuda_flag_matrix(build_flags: Sequence[str]) -> list[tuple[str, list[str]]]:
    """``(fp_level, flags)`` per GPU cell."""
    return gpu_flag_matrix(cuda_base_flags(build_flags), CUDA_FP)


#: What a CPF HIP unit needs (CPF names no build flags for its HIP dialect).
HIP_BUILD_FLAGS: tuple[str, ...] = ("-std=c++20",)

#: Device and host FP flags per mode a HIP kernel sweeps: hipcc is clang, so one contraction switch covers both.
HIP_FP: dict[str, list[str]] = {
    "strict-ieee": ["-ffp-contract=off"],
    "contract-fma": ["-ffp-contract=fast"],
}


@functools.lru_cache(maxsize=None, typed=True)
def hip_arch() -> str:
    """The GFX target the bench grades, probed once per process (``rocminfo`` is a subprocess)."""
    from hpcagent_bench import flags as bench_flags

    gfx: str = bench_flags.detect_gfx()
    return gfx


def hip_base_flags(build_flags: Sequence[str] = HIP_BUILD_FLAGS) -> list[str]:
    """``build_flags``, then the prefix every HIP cell shares, compiled for the GFX target the bench builds the
    finalized library for, never ``native``: a target other than the graded one faults on an MI300A. The probe
    needs a visible GPU (``rocminfo``); a build on a node without one needs ``HPCAGENT_BENCH_GFX`` set."""
    return [*build_flags, "-O3", f"--offload-arch={hip_arch()}", "-fPIC", "-shared"]


def hip_flag_matrix(build_flags: Sequence[str] = HIP_BUILD_FLAGS) -> list[tuple[str, list[str]]]:
    """``(fp_level, flags)`` per HIP cell."""
    return gpu_flag_matrix(hip_base_flags(build_flags), HIP_FP)
