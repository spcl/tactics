# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The blocked-FP Heat3D sample: one small FP64 stencil lowered into blocked storage and run through the checked
wrapper, next to an independent NumPy simulation that refits every tile a store touches and the unquantized FP64
reference.

The sample prints the grid geometry, the block and scale counts of both interfaces, the checked status of every
store, and the observed numerical error against both references. A store no scale can hold is an explicit failed
run: the wrapper raises instead of wrapping or saturating."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from fp_arena import BlockedLoweringResult, check_blocked_status
from fp_arena.corpus.heat3d import heat3d_kernel

from tactics.stages.blocked_fp import BlockedArraySpec, lower_blocked_fp

#: The grid edge: one symbolic ``N`` throughout, two interfaces of shape ``(N, N, N)``.
N = 5

#: The time steps the sample advances; the interior updates run for ``t in range(1, TSTEPS)``.
TSTEPS = 2

#: The tile both interfaces take: X, Y, Z, the final contiguous axis first.
TILE = (4, 2, 2)

#: The signed quantum every block fits its payload to.
QUANTUM = 127

#: The policy both interfaces fit their scales by.
POLICY = "linear"


@dataclass(frozen=True, slots=True)
class Blocked:
    """One interface's blocked storage: payloads, scales, and the geometry they were fitted by."""

    values: np.ndarray
    scales: np.ndarray
    shape: tuple[int, ...]
    tile: tuple[int, int, int]
    policy: str


def widths(tile: tuple[int, int, int], rank: int) -> tuple[int, ...]:
    """The per-dimension tile widths: the reversed tile's first ``rank`` entries, outermost first."""
    return tuple(reversed(tile))[3 - rank :]


def fitted_scale(block: np.ndarray, policy: str) -> np.float64:
    """One block's scale: its largest magnitude over the quantum, by the policy the sample runs."""
    maximum = np.max(np.abs(block), initial=np.float64(0.0))
    if maximum == 0:
        return np.float64(1.0)
    if policy == "linear":
        return np.float64(maximum / QUANTUM)
    if policy == "power_of_two":
        return np.float64(np.ldexp(1.0, int(np.ceil(np.log2(maximum / QUANTUM)))))
    raise ValueError(f"unknown scale policy {policy!r}")


def encode(native: np.ndarray, tile: tuple[int, int, int], policy: str) -> Blocked:
    """Fit each block from its valid lanes, then round-to-nearest-even into int8 payloads; padding stays zero."""
    extents = widths(tile, native.ndim)
    grid = tuple((extent + width - 1) // width for extent, width in zip(native.shape, extents, strict=True))
    values = np.zeros(grid + extents, dtype=np.int8)
    scales = np.ones(grid, dtype=np.float64)
    for block in np.ndindex(grid):
        valid = tuple(
            slice(index * width, min((index + 1) * width, extent))
            for index, width, extent in zip(block, extents, native.shape, strict=True)
        )
        scale = fitted_scale(native[valid], policy)
        scales[block] = scale
        physical = tuple(slice(index, index + 1) for index in block) + tuple(
            slice(0, section.stop - section.start) for section in valid
        )
        values[physical] = np.rint(native[valid] / scale).astype(np.int8)
    return Blocked(values, scales, native.shape, tile, policy)


def decode(state: Blocked) -> np.ndarray:
    """Decode only logical lanes; padding can never reach the native result."""
    extents = widths(state.tile, len(state.shape))
    native = np.empty(state.shape, dtype=np.float64)
    for coordinate in np.ndindex(state.shape):
        block = tuple(index // width for index, width in zip(coordinate, extents, strict=True))
        within = tuple(index % width for index, width in zip(coordinate, extents, strict=True))
        native[coordinate] = np.float64(state.values[block + within]) * state.scales[block]
    return native


def update(source: np.ndarray) -> np.ndarray:
    """One native FP64 seven-point update with unwritten boundaries preserved by the caller."""
    result = source.copy()
    result[1:-1, 1:-1, 1:-1] = (
        0.125 * (source[2:, 1:-1, 1:-1] - 2.0 * source[1:-1, 1:-1, 1:-1] + source[:-2, 1:-1, 1:-1])
        + 0.125 * (source[1:-1, 2:, 1:-1] - 2.0 * source[1:-1, 1:-1, 1:-1] + source[1:-1, :-2, 1:-1])
        + 0.125 * (source[1:-1, 1:-1, 2:] - 2.0 * source[1:-1, 1:-1, 1:-1] + source[1:-1, 1:-1, :-2])
        + source[1:-1, 1:-1, 1:-1]
    )
    return result


def refit_store(state: Blocked, interior: np.ndarray) -> Blocked:
    """Store one update: every tile the update writes into is decoded, updated, fitted anew and encoded whole.
    Other tiles keep their payload and scale, and so does a tile holding a value that is not finite."""
    buffer = decode(state)
    buffer[1:-1, 1:-1, 1:-1] = interior[1:-1, 1:-1, 1:-1]
    extents = widths(state.tile, len(state.shape))
    values, scales = state.values.copy(), state.scales.copy()
    for block in np.ndindex(scales.shape):
        bounds = tuple(zip(block, extents, state.shape, strict=True))
        if not all(index * width < extent - 1 and (index + 1) * width > 1 for index, width, extent in bounds):
            continue
        valid = tuple(slice(index * width, min((index + 1) * width, extent)) for index, width, extent in bounds)
        if not np.all(np.isfinite(buffer[valid])):
            continue
        tile = encode(buffer[valid], state.tile, state.policy)
        values[block], scales[block] = tile.values[0, 0, 0], tile.scales[0, 0, 0]
    return Blocked(values, scales, state.shape, state.tile, state.policy)


def refit_reference(initial_a: np.ndarray, initial_b: np.ndarray) -> tuple[np.ndarray, np.ndarray, Blocked, Blocked]:
    """Quantize the inputs, then store each update with a fresh scale per touched tile."""
    state_a = encode(initial_a, TILE, POLICY)
    state_b = encode(initial_b, TILE, POLICY)
    for _ in range(1, TSTEPS):
        state_b = refit_store(state_b, update(decode(state_a)))
        state_a = refit_store(state_a, update(decode(state_b)))
    return decode(state_a), decode(state_b), state_a, state_b


def native_reference(initial_a: np.ndarray, initial_b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unquantized FP64 reference with the same source-level operation order."""
    a = np.array(initial_a, dtype=np.float64, copy=True)
    b = np.array(initial_b, dtype=np.float64, copy=True)
    for _ in range(1, TSTEPS):
        computed_b = update(a)
        b[1:-1, 1:-1, 1:-1] = computed_b[1:-1, 1:-1, 1:-1]
        computed_a = update(b)
        a[1:-1, 1:-1, 1:-1] = computed_a[1:-1, 1:-1, 1:-1]
    return a, b


def error_bound(*fits: Blocked) -> float:
    """The L-infinity quantization bound of a chain of fits: half the largest scale of each, summed. The update
    averages with non-negative weights, so it never grows the error an earlier fit left."""
    return sum(0.5 * float(np.max(state.scales)) for state in fits)


def fields() -> tuple[np.ndarray, np.ndarray]:
    """The deterministic sample inputs: one spike, two mid-range cells, and a zero counter-interface."""
    a = np.zeros((N, N, N), dtype=np.float64)
    a[2, 2, 2] = 254.0
    a[1, 1, 1] = 127.0
    a[4, 4, 4] = 128.0
    return a, np.zeros_like(a)


def checked_run(
    result: BlockedLoweringResult,
    initial_a: np.ndarray,
    initial_b: np.ndarray,
    state_a: Blocked,
    state_b: Blocked,
) -> tuple[np.ndarray, np.ndarray]:
    """Invoke the lowered program and reduce its status outputs; a failed store is an explicit failed run."""
    actual_a = initial_a.copy()
    actual_b = initial_b.copy()
    statuses = {
        result.arrays["A"].status: np.full(state_a.values.shape, -1, dtype=np.int32),
        result.arrays["B"].status: np.full(state_b.values.shape, -1, dtype=np.int32),
    }
    program = result.sdfg.compile()
    program(TSTEPS=TSTEPS, A=actual_a, B=actual_b, N=N, **statuses)
    check_blocked_status(statuses)
    assert all(np.all(status == 0) for status in statuses.values()), "a blocked store failed"
    return actual_a, actual_b


def main() -> None:
    """Run the sample end to end: lower, invoke checked, and compare with both references."""
    native = heat3d_kernel.to_sdfg(simplify=True)
    native.name = "blocked_fp_heat3d"
    request = {
        name: BlockedArraySpec(name, tile=TILE, scale_policy=POLICY, compute_dtype="float64") for name in ("A", "B")
    }
    result = lower_blocked_fp(native, request)
    initial_a, initial_b = fields()
    expected_a, expected_b, state_a, state_b = refit_reference(initial_a, initial_b)
    actual_a, actual_b = checked_run(result, initial_a, initial_b, state_a, state_b)
    native_a, native_b = native_reference(initial_a, initial_b)
    # B's input is zero and therefore exact: only A's input fit and the two store fits add error
    bound = error_bound(encode(initial_a, TILE, POLICY), state_b, state_a)
    print(f"grid          {state_a.scales.shape} blocks over tile {state_a.tile} (X, Y, Z), policy {POLICY}")
    print(f"interfaces    A and B of shape ({N}, {N}, {N}), {TSTEPS} time steps")
    print(f"blocks        {state_a.scales.size} per interface, {state_a.scales.size * 2} scales total, status all zero")
    print(f"refit         max |A - expected| = {np.max(np.abs(actual_a - expected_a))}")
    print(f"native        max |A - native|   = {np.max(np.abs(actual_a - native_a))}")
    print(f"native bound  {bound}")
    np.testing.assert_array_equal(actual_a, expected_a)
    np.testing.assert_array_equal(actual_b, expected_b)
    assert np.max(np.abs(actual_a - native_a)) <= bound
    print("BLOCKED FP HEAT3D OK")


if __name__ == "__main__":
    main()
