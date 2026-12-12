# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The blocked-FP composition's record path: the literal zip/unzip pipeline runs, the actual names the split
returns reach the binding, and a reintroduced bypass -- renaming arrays and declaring scales directly, with no
record formed -- fails the spies. The atomic preflight refusals and FP-Arena's public empty-request refusal are
covered alongside."""

from __future__ import annotations

import json

import dace
import pytest
from fp_arena import BlockedLoweringError
from fp_arena.corpus.heat3d import heat3d_kernel
from relayout.passes.sdfg.unzip_array import unzip_array
from relayout.passes.sdfg.zip_arrays import zip_arrays

from tactics.stages import blocked_fp
from tactics.stages.blocked_fp import BlockedArraySpec, lower_blocked_fp

TILE = (4, 2, 2)


def specifications() -> dict[str, BlockedArraySpec]:
    """Both Heat3D interfaces as one request of the default policy."""
    return {
        name: BlockedArraySpec(name, tile=TILE, scale_policy="linear", compute_dtype="float64") for name in ("A", "B")
    }


def native() -> dace.SDFG:
    """The Heat3D kernel in its simplified native form, named for the case it serves."""
    sdfg = heat3d_kernel.to_sdfg(simplify=True)
    sdfg.name = "blocked_fp_composition"
    return sdfg


def snapshot(sdfg: dace.SDFG) -> str:
    """The serialized SDFG, sorted so equal graphs compare equal however they were built."""
    return json.dumps(sdfg.to_json(), sort_keys=True)


# Reproducer: the rename-only bridge skipped the zip/unzip record pass and still passed every contract (blocked-fp phase B rejection).
def test_the_record_path_runs_and_returns_actual_names(monkeypatch: pytest.MonkeyPatch) -> None:
    """``zip_arrays`` and ``unzip_array`` both run on the true path -- the former fusing the values and scale
    sources into one record per argument at its logical rank, the latter splitting it back -- the actual names
    the split returns reach the binding, and no record descriptor survives in the result."""
    zips: list[tuple[tuple[str, ...], str, int | None, str]] = []
    unzips: list[tuple[str, tuple[str, ...], tuple[str, ...]]] = []

    def spying_zip(
        sdfg: dace.SDFG,
        fields: tuple[str, ...],
        into: str,
        dim: int | None = None,
        *,
        outer_rank: int | None = None,
    ) -> str:
        record = str(zip_arrays(sdfg, fields, into, dim, outer_rank=outer_rank))
        zips.append((fields, into, outer_rank, record))
        return record

    def spying_unzip(sdfg: dace.SDFG, name: str, into: list[str], dim: int | None = None) -> list[str]:
        returned = list(unzip_array(sdfg, name, into, dim))
        unzips.append((name, tuple(into), tuple(returned)))
        return returned

    monkeypatch.setattr(blocked_fp, "zip_arrays", spying_zip)
    monkeypatch.setattr(blocked_fp, "unzip_array", spying_unzip)
    result = lower_blocked_fp(native(), specifications())
    assert zips, "the record pass runs: the values and scale sources fuse into one record per argument"
    assert unzips, "the record pass runs: each record splits back into the independent SoA pair"
    actual_names = {name for _, _, returned in unzips for name in returned}
    for source, binding in result.arrays.items():
        assert binding.values in actual_names, f"{source}'s values name comes from the split's actual names"
        assert binding.scales in actual_names, f"{source}'s scales name comes from the split's actual names"
    for _, _, rank, _ in zips:
        assert rank == 3, "the record fuses at the argument's logical rank"
    lowered = result.sdfg
    assert not any(isinstance(descriptor, dace.data.ContainerArray) for descriptor in lowered.arrays.values()), (
        "the ephemeral record never survives the split"
    )
    lowered.validate()


# Reproducer: a cross-source alias reached checked_plan first and died as a missing argument, not atomically (blocked-fp scope).
def test_cross_source_aliases_are_refused_atomically() -> None:
    """One request naming two sources whose internal names alias is refused before any mutation: the caller's
    serialized graph never changes."""
    program = native()
    before = snapshot(program)
    request = {
        "A": BlockedArraySpec("A", tile=TILE, compute_dtype="float64"),
        "A_values": BlockedArraySpec("A_values", tile=TILE, compute_dtype="float64"),
    }
    with pytest.raises(ValueError, match="distinct"):
        lower_blocked_fp(program, request)
    assert snapshot(program) == before


# Reproducer: an empty request could return the unprepared native graph instead of FP-Arena's refusal (blocked-fp scope).
def test_empty_requests_follow_the_arena_refusal() -> None:
    """An empty request follows FP-Arena's public refusal: it never returns an unprepared native graph, and the
    caller's serialized graph never changes."""
    program = native()
    before = snapshot(program)
    with pytest.raises(BlockedLoweringError):
        lower_blocked_fp(program, {})
    assert snapshot(program) == before
