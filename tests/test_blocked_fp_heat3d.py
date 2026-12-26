# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The blocked-FP Heat3D numerics: the composed program against an independent NumPy simulation that refits every
tile a store touches, the unquantized FP64 reference, and the checked failure of a store no scale can hold."""

from __future__ import annotations

from dataclasses import dataclass

import dace
import numpy as np
import pytest
from fp_arena import BlockedLoweringResult, BlockedStoreError, check_blocked_status
from fp_arena.corpus.heat3d import heat3d_kernel

from tactics.stages.blocked_fp import BlockedArraySpec, lower_blocked_fp

N = dace.symbol("N")
GRID = 5
TSTEPS = 2
TILE = (4, 2, 2)
QUANTUM = 127
POLICIES = ("linear", "power_of_two")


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
    """One block's scale: its largest magnitude over the quantum, by the policy the case runs."""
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


def refit_reference(
    initial_a: np.ndarray, initial_b: np.ndarray, policy: str
) -> tuple[np.ndarray, np.ndarray, Blocked, Blocked]:
    """Quantize the inputs, then store each update with a fresh scale per touched tile."""
    state_a = encode(initial_a, TILE, policy)
    state_b = encode(initial_b, TILE, policy)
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


def specifications(policy: str) -> dict[str, BlockedArraySpec]:
    """Both Heat3D interfaces as one request of the policy the case runs."""
    return {
        name: BlockedArraySpec(name, tile=TILE, scale_policy=policy, compute_dtype="float64") for name in ("A", "B")
    }


def native() -> dace.SDFG:
    """The Heat3D kernel in its simplified native form, named for the case it serves."""
    sdfg = heat3d_kernel.to_sdfg(simplify=True)
    sdfg.name = "blocked_fp_heat3d"
    return sdfg


def lowered(policy: str) -> BlockedLoweringResult:
    """The Heat3D kernel lowered once per policy, for the cases that share it."""
    return lower_blocked_fp(native(), specifications(policy))


def invoke(
    result: BlockedLoweringResult,
    initial_a: np.ndarray,
    initial_b: np.ndarray,
    state_a: Blocked,
    state_b: Blocked,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Run the lowered program on fresh copies, with the status arrays of both references."""
    statuses = {
        result.arrays["A"].status: np.full(state_a.values.shape, -1, dtype=np.int32),
        result.arrays["B"].status: np.full(state_b.values.shape, -1, dtype=np.int32),
    }
    program = result.sdfg.compile()
    a = initial_a.copy()
    b = initial_b.copy()
    program(TSTEPS=TSTEPS, A=a, B=b, N=GRID, **statuses)
    return a, b, statuses


def smooth_fields() -> tuple[np.ndarray, np.ndarray]:
    """A tightly bounded field: a small constant interior, zero boundaries, and a zero counter-interface."""
    a = np.zeros((GRID, GRID, GRID), dtype=np.float64)
    a[1:-1, 1:-1, 1:-1] = 1.0
    return a, np.zeros_like(a)


def spike_fields() -> tuple[np.ndarray, np.ndarray]:
    """Deliberately different block scales: one spike, two mid-range cells, and a zero counter-interface."""
    a = np.zeros((GRID, GRID, GRID), dtype=np.float64)
    a[2, 2, 2] = 254.0
    a[1, 1, 1] = 127.0
    a[4, 4, 4] = 128.0
    return a, np.zeros_like(a)


@pytest.mark.parametrize("policy", POLICIES)
def test_smooth_field_matches_the_refit_simulation(policy: str) -> None:
    """A tightly bounded field runs end to end with every store encoded, and the result is exactly the
    independent refit simulation."""
    result = lowered(policy)
    initial_a, initial_b = smooth_fields()
    expected_a, expected_b, state_a, state_b = refit_reference(initial_a, initial_b, policy)
    actual_a, actual_b, statuses = invoke(result, initial_a, initial_b, state_a, state_b)
    check_blocked_status(statuses)
    assert all(np.all(status == 0) for status in statuses.values())
    np.testing.assert_array_equal(actual_a, expected_a)
    np.testing.assert_array_equal(actual_b, expected_b)


@pytest.mark.parametrize("policy", POLICIES)
def test_block_scales_stay_local_to_their_own_blocks(policy: str) -> None:
    """Blocks with deliberately different maxima fit deliberately different scales, the boundaries between
    them never blend, and the result is still exactly the independent simulation."""
    result = lowered(policy)
    initial_a, initial_b = spike_fields()
    expected_a, expected_b, state_a, state_b = refit_reference(initial_a, initial_b, policy)
    assert set(np.unique(encode(initial_a, TILE, policy).scales)) >= {1.0, 2.0}
    assert len(np.unique(state_a.scales)) > 1
    actual_a, actual_b, statuses = invoke(result, initial_a, initial_b, state_a, state_b)
    check_blocked_status(statuses)
    assert all(np.all(status == 0) for status in statuses.values())
    np.testing.assert_array_equal(actual_a, expected_a)
    np.testing.assert_array_equal(actual_b, expected_b)


def test_ragged_partial_tiles_never_reach_the_result() -> None:
    """A grid edge no tile width divides leaves partial tiles in every axis; the padded lanes stay zero and
    never reach the native result, which stays exactly the independent simulation."""
    result = lowered("linear")
    initial_a, initial_b = smooth_fields()
    expected_a, expected_b, state_a, state_b = refit_reference(initial_a, initial_b, "linear")
    padded = np.prod(state_a.values.shape) - GRID**3
    assert padded > 0
    actual_a, actual_b, statuses = invoke(result, initial_a, initial_b, state_a, state_b)
    check_blocked_status(statuses)
    assert all(np.all(status == 0) for status in statuses.values())
    np.testing.assert_array_equal(actual_a, expected_a)
    np.testing.assert_array_equal(actual_b, expected_b)


@pytest.mark.parametrize("policy", POLICIES)
def test_values_outgrowing_the_first_scale_are_stored(policy: str) -> None:
    """A destination whose first fit cannot hold its output is refitted by the store: no failure, a larger scale,
    and exactly the independent simulation."""
    result = lowered(policy)
    a = np.zeros((GRID, GRID, GRID), dtype=np.float64)
    a[2, 2, 2] = 16129.0
    b = np.zeros_like(a)
    expected_a, expected_b, state_a, state_b = refit_reference(a, b, policy)
    assert np.max(np.abs(expected_b)) > QUANTUM * np.max(encode(b, TILE, policy).scales)
    actual_a, actual_b, statuses = invoke(result, a, b, state_a, state_b)
    check_blocked_status(statuses)
    assert all(np.all(status == 0) for status in statuses.values())
    np.testing.assert_array_equal(actual_a, expected_a)
    np.testing.assert_array_equal(actual_b, expected_b)


@pytest.mark.parametrize("policy", POLICIES)
def test_non_finite_store_is_reported_and_keeps_its_tile(policy: str) -> None:
    """An update that overflows FP64 has no scale: the store reports the non-finite code, no other code appears,
    and the refused tile keeps its old values rather than wrapping to -128 or saturating to 127."""
    result = lowered(policy)
    a = np.zeros((GRID, GRID, GRID), dtype=np.float64)
    a[2, 2, 2] = 1e308
    b = np.zeros_like(a)
    with np.errstate(over="ignore"):
        expected_a, expected_b, state_a, state_b = refit_reference(a, b, policy)
    actual_a, actual_b, statuses = invoke(result, a, b, state_a, state_b)
    with pytest.raises(BlockedStoreError) as failure:
        check_blocked_status(statuses)
    assert failure.value.code == 2
    b_status = statuses[result.arrays["B"].status]
    assert np.any(b_status == 2)
    assert not np.any((b_status != 0) & (b_status != 2))
    assert actual_b[2, 2, 2] == 0.0
    np.testing.assert_array_equal(actual_a, expected_a)
    np.testing.assert_array_equal(actual_b, expected_b)


@pytest.mark.parametrize("policy", POLICIES)
def test_native_error_stays_within_the_quantization_bound(policy: str) -> None:
    """The blocked result stays within the L-infinity quantization bound of the unquantized FP64 reference:
    half the largest scale of A's input fit and of both store fits, summed along the B<-A then A<-B path. B's input
    is zero and therefore exact."""
    result = lowered(policy)
    initial_a, initial_b = spike_fields()
    _, _, state_a, state_b = refit_reference(initial_a, initial_b, policy)
    native_a, native_b = native_reference(initial_a, initial_b)
    actual_a, actual_b, statuses = invoke(result, initial_a, initial_b, state_a, state_b)
    check_blocked_status(statuses)
    bound = error_bound(encode(initial_a, TILE, policy), state_b, state_a)
    assert np.max(np.abs(actual_a - native_a)) <= bound
    assert np.max(np.abs(actual_b - native_b)) <= bound
