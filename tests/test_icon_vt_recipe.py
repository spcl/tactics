# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""Execution tests for the ICON velocity_tendencies recipe, which casts no
array: it lifts temporaries and sets their lifetime with the storage moves instead."""

from __future__ import annotations

import dace
import numpy as np
import pytest
from test_storage_moves import transient_in_a_doall_body

from tactics import IconVtConfig, Session, apply_icon_vt_recipe, optimize_icon_vt_sdfg
from tactics.corpus.bench import corpus_kernel, preset_sizes
from tactics.recipes.icon_vt import run_storage_moves
from tactics.stages.compress_indices import compress_index_arrays
from tactics.stages.moves import COMPRESS_INDICES, PROPAGATE_CONFIG, config_names
from tactics.stages.storage import LIFT_TRANSIENT, SET_LIFETIME

N = dace.symbol("N")
NLEV = dace.symbol("NLEV")
NPROMA = dace.symbol("NPROMA")


@dace.program
def icon_vt_mini(
    vn: dace.float64[NLEV, NPROMA],
    vt: dace.float64[NLEV, NPROMA],
    edge_idx: dace.int32[NPROMA],
    out: dace.float64[NLEV, NPROMA],
    lvn_only: dace.int32,
) -> None:
    tmp = np.empty((NLEV, NPROMA), dtype=np.float64)
    for k in dace.map[0:NLEV]:
        for e in dace.map[0:NPROMA]:
            tmp[k, e] = vn[k, edge_idx[e]] * 0.5
    if lvn_only == 0:
        for k in dace.map[0:NLEV]:
            for e in dace.map[0:NPROMA]:
                out[k, e] = tmp[k, e] + vt[k, e]
    else:
        for k in dace.map[0:NLEV]:
            for e in dace.map[0:NPROMA]:
                out[k, e] = tmp[k, e]


def test_optimize_icon_vt_sdfg_runs_config_prop_and_tiling_end_to_end_and_casts_no_array() -> None:
    sdfg = icon_vt_mini.to_sdfg(simplify=True)
    dtypes_before = {name: desc.dtype for name, desc in sdfg.arrays.items() if not desc.transient}
    cfg = IconVtConfig(target="cpu", config_values={"lvn_only": 0}, tile_sizes=(16,))

    optimized, report = optimize_icon_vt_sdfg(sdfg, cfg)

    assert {"config-prop", "parallelize-and-fuse", "tile"} <= set(report.applied())
    kept = {name: desc.dtype for name, desc in optimized.arrays.items() if name in dtypes_before}
    assert kept == {name: dtypes_before[name] for name in kept} and "edge_idx" in kept
    assert not [name for name in optimized.arrays if name not in sdfg.arrays and not optimized.arrays[name].transient]
    nlev, nproma = 8, 64
    rng = np.random.default_rng(0)
    vn = rng.standard_normal((nlev, nproma))
    vt = rng.standard_normal((nlev, nproma))
    edge_idx = rng.integers(0, nproma, size=nproma, dtype=np.int32)
    out = np.zeros((nlev, nproma), dtype=np.float64)

    compiled = optimized.compile()
    compiled(vn=vn, vt=vt, edge_idx=edge_idx, out=out, lvn_only=np.int32(0), NLEV=nlev, NPROMA=nproma)
    expected = vn[:, edge_idx] * 0.5 + vt
    np.testing.assert_allclose(out, expected)


def test_apply_icon_vt_recipe_drives_session_moves_and_compresses_no_index() -> None:
    sdfg = icon_vt_mini.to_sdfg(simplify=True)
    session = Session(sdfg, sizes={"NLEV": 8, "NPROMA": 64})
    cfg = IconVtConfig(target="cpu", config_values={"lvn_only": 0}, tile_sizes=(16,))

    report = apply_icon_vt_recipe(session, cfg)

    applied = set(report.applied())
    assert {"config-prop", "scopes-and-placement"} <= applied
    assert "lift-transients" in [step.name for step in report.steps]
    assert "compress-indices" not in [step.name for step in report.steps]
    assert any(move.kind == "propagate-config" for move in session.applied)
    assert not [move for move in session.applied if move.kind == COMPRESS_INDICES]
    assert session.kernels()


def test_the_recipe_lifts_a_body_temporary_and_keeps_it_across_calls_with_the_storage_moves() -> None:
    session = Session(transient_in_a_doall_body(), sizes={"N": 5, "K": 4})

    steps = run_storage_moves(session, persistent=True)

    assert [(step.name, step.status) for step in steps] == [("lift-transients", "applied"), ("set-lifetime", "applied")]
    assert [move.kind for move in session.applied] == [LIFT_TRANSIENT, SET_LIFETIME]
    assert session.sdfg.arrays["tmp"].lifetime is dace.AllocationLifetime.Persistent


@pytest.mark.integration
@pytest.mark.timeout(1800)
def test_the_recipe_lifts_all_twelve_body_temporaries_of_the_bench_vt_kernel() -> None:
    # Reproducer (never remove): the cleanup after the first lift re-nested every map body the stages after fusion
    # had flattened, so the other 11 temporaries left their doalls and only 1 of 12 lifts applied (ault 937666).
    kernel = corpus_kernel("icon_velocity_tendencies")
    assert kernel is not None
    session = Session(kernel.to_sdfg(), sizes=preset_sizes(kernel, "S"))
    names = config_names(session.sdfg)
    config = {name: [value] for name, value in {"istep": 1, "lvn_only": 0, "ldeepatmo": 0}.items() if name in names}
    session.apply_move(PROPAGATE_CONFIG, (), config_values=config)
    session.run_defaults("moves")
    listed = session.list_moves(LIFT_TRANSIENT)

    run_storage_moves(session, persistent=False)

    assert len(listed) == 12
    assert len([move for move in session.applied if move.kind == LIFT_TRANSIENT]) == 12
    assert session.list_moves(LIFT_TRANSIENT) == []
    session.sdfg.validate()


# Reproducer (never remove): prepend_convert_state passed region.sdfg=None after deepcopy on GPU-offloaded SDFGs (ault job 937207).
def test_optimize_icon_vt_sdfg_gpu_target_attaches_sdfg_before_convert_state() -> None:
    sdfg = icon_vt_mini.to_sdfg(simplify=True)
    cfg = IconVtConfig(target="gpu", config_values={"lvn_only": 0})
    optimized, report = optimize_icon_vt_sdfg(sdfg, cfg)
    assert {"config-prop", "gpu-offload"} <= set(report.applied())
    # the recipe casts no array: the compress-indices move on the offloaded copy is what reached prepend_convert_state
    name = next(name for name in optimized.arrays if name.endswith("edge_idx"))

    count = compress_index_arrays(optimized, (name,), dace.uint16)

    assert count == 1
    assert any(name.endswith("edge_idx_uint16") for name in optimized.arrays)
    optimized.validate()
