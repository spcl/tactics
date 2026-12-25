# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""Execution tests for the ICON velocity_tendencies recipe, which casts no
array: it lifts temporaries and sets their lifetime with the storage moves instead."""

from __future__ import annotations

from itertools import combinations, product

import dace
import networkx as nx
import numpy as np
import pytest
from dace.sdfg.state import ConditionalBlock, ControlFlowBlock, ControlFlowRegion, SDFGState
from test_storage_moves import transient_in_a_doall_body

from tactics import IconTarget, IconVtConfig, Session, apply_icon_vt_recipe, optimize_icon_vt_sdfg
from tactics.corpus.bench import corpus_kernel, preset_sizes
from tactics.recipes.icon_vt import ICON_VT_FIXED_CONFIG, run_perfect_nests, run_storage_moves
from tactics.server import Setup, bench_draw, started_session
from tactics.session import Codegen
from tactics.stages.compress_indices import compress_index_arrays
from tactics.stages.moves import COMPRESS_INDICES, PROPAGATE_CONFIG, config_names
from tactics.stages.placement import device_copies, edge_copies, library_copies
from tactics.stages.storage import LIFT_TRANSIENT, SET_LIFETIME
from tactics.wire import Stage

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
    cfg = IconVtConfig(target=IconTarget.CPU, config_values={"lvn_only": 0}, tile_sizes=(16,))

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
    cfg = IconVtConfig(target=IconTarget.CPU, config_values={"lvn_only": 0}, tile_sizes=(16,))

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
    assert session.sdfg.arrays["tmp"].lifetime == dace.AllocationLifetime.Persistent


@dace.program
def levels_around_cells(a: dace.float64[NLEV, NPROMA], b: dace.float64[NLEV, NPROMA], c: dace.float64[NLEV, N]) -> None:
    for k in dace.map[0:NLEV]:
        for e in dace.map[0:NPROMA]:
            b[k, e] = a[k, e] * 0.5
        for i in dace.map[0:N]:
            c[k, i] = a[k, 0] + i


# Reproducer (never remove): ICON VT kept GPU kernels over the levels alone, with the cells run in order inside each
# thread (269 ms on a GH200 where the OpenACC version takes 2.4 ms).
def test_a_doall_over_levels_around_doalls_over_cells_becomes_doalls_over_both() -> None:
    session = Session(levels_around_cells.to_sdfg(simplify=True), sizes={"NLEV": 4, "NPROMA": 8, "N": 6})
    a = np.random.default_rng(3).random((4, 8))
    b, c = np.zeros((4, 8)), np.zeros((4, 6))

    step = run_perfect_nests(session, depth=2)

    doalls = [n for n, _ in session.sdfg.all_nodes_recursive() if isinstance(n, dace.nodes.MapEntry)]
    assert step.status == "applied", step
    assert sorted(len(entry.map.params) for entry in doalls) == [2, 2], session.describe()
    session.sdfg(a=a, b=b, c=c, NLEV=4, NPROMA=8, N=6)
    np.testing.assert_array_equal(b, a * 0.5)
    np.testing.assert_array_equal(c, a[:, :1] + np.arange(6))
    assert run_perfect_nests(session, depth=2).status == "skipped"


# Reproducer (never remove): dace-extended 1.2.0 gives a program's temporaries the default lifetime, and the recipe kept
# only those of the program lifetime, so ICON VT allocated every GPU temporary on each call.
@pytest.mark.parametrize("lifetime", ["Automatic", "SDFG"])
def test_the_recipe_keeps_a_temporary_of_the_program_itself_across_calls(lifetime: str) -> None:
    sdfg = transient_in_a_doall_body()
    size = dace.symbol("N", dtype=dace.int64)
    sdfg.add_transient("between", [size], dace.float64, lifetime=dace.dtypes.AllocationLifetime[lifetime])
    first = sdfg.add_state_before(sdfg.start_block, "fill", is_start_block=True)
    first.add_mapped_tasklet("fill", {"i": "0:N"}, {}, "o = 1.0", {"o": dace.Memlet("between[i]")}, external_edges=True)
    session = Session(sdfg, sizes={"N": 5, "K": 4})

    run_storage_moves(session, persistent=True)

    assert session.sdfg.arrays["between"].lifetime == dace.dtypes.AllocationLifetime.Persistent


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
    session.run_defaults(Stage.MOVES)
    listed = session.list_moves(LIFT_TRANSIENT)

    run_storage_moves(session, persistent=False)

    assert len(listed) == 12
    assert len([move for move in session.applied if move.kind == LIFT_TRANSIENT]) == 12
    assert session.list_moves(LIFT_TRANSIENT) == []
    session.sdfg.validate()


# Reproducer (never remove): prepend_convert_state passed region.sdfg=None after deepcopy on GPU-offloaded SDFGs (ault job 937207).
def test_optimize_icon_vt_sdfg_gpu_target_attaches_sdfg_before_convert_state() -> None:
    sdfg = icon_vt_mini.to_sdfg(simplify=True)
    cfg = IconVtConfig(target=IconTarget.GPU, config_values={"lvn_only": 0})
    optimized, report = optimize_icon_vt_sdfg(sdfg, cfg)
    assert {"config-prop", "gpu-offload"} <= set(report.applied())
    # the recipe casts no array: the compress-indices move on the offloaded copy is what reached prepend_convert_state
    name = next(name for name in optimized.arrays if name.endswith("edge_idx"))

    count = compress_index_arrays(optimized, (name,), dace.uint16)

    assert count == 1
    assert any(name.endswith("edge_idx_uint16") for name in optimized.arrays)
    optimized.validate()


def exclusive(one: SDFGState, other: SDFGState) -> bool:
    """Whether the states sit in different branches of one conditional, so a run reaches at most one of them."""

    def branches(state: SDFGState) -> dict[ControlFlowBlock, ControlFlowRegion]:
        inside, taken = state.parent_graph, {}
        while not isinstance(inside, dace.SDFG):
            if isinstance(inside.parent_graph, ConditionalBlock):
                taken[inside.parent_graph] = inside
            inside = inside.parent_graph
        return taken

    first, second = branches(one), branches(other)
    return any(first[block] is not second[block] for block in first.keys() & second.keys())


def sent_twice(sdfg: dace.SDFG) -> list[str]:
    """The host arrays one run of ``sdfg`` may copy to the device more than once."""
    sends = [
        (src, state)
        for nested in sdfg.all_sdfgs_recursive()
        for state in nested.states()
        for src, dst in edge_copies(state) + library_copies(state)
        if nested.arrays[dst].storage == dace.StorageType.GPU_Global != nested.arrays[src].storage
    ]
    return [src for (src, at), (again, then) in combinations(sends, 2) if src == again and not exclusive(at, then)]


def round_trips(copies: list[tuple[str, str]], storage: dict[str, dace.data.Data]) -> list[str]:
    """The host arrays ``copies`` (in program order) send to the device after a copy brought them back from it."""
    back: set[str] = set()
    found: list[str] = []
    for src, dst in copies:
        if storage[src].storage == dace.StorageType.GPU_Global:
            back.add(dst)
        elif src in back:
            found.append(src)
    return found


@pytest.mark.integration
@pytest.mark.timeout(1800)
def test_the_bench_vt_kernel_runs_on_the_gpu_and_sends_only_a_one_element_array_back_mid_program() -> None:
    # Owner ruling (2026-12-16): ICON VT runs fully on the GPU, as its OpenACC version does; only a length-1 array is
    # copied back to the host. Static: every kernel is rendered for the GPU, nothing is compiled or run.
    session = started_session(
        Setup(kernel="icon_velocity_tendencies", preset="S", datatype="float64", gpu=True), codegen=Codegen.FIRST
    )
    names = config_names(session.sdfg)
    fixed = {**ICON_VT_FIXED_CONFIG, "istep": 1, "lvn_only": 0}
    session.apply_move(PROPAGATE_CONFIG, (), config_values={n: [v] for n, v in fixed.items() if n in names})
    session.run_defaults(Stage.MOVES)
    session.default_scopes()
    session.finalize_scope()
    storage = {name: desc for sd in session.sdfg.all_sdfgs_recursive() for name, desc in sd.arrays.items()}

    with dace.config.set_temporary("compiler", "cuda", "backend", value="cuda"):
        rendered = [session.default_kernel(name) for name in session.devices()]
    copies = device_copies(session.sdfg)
    back = [dst for src, dst in copies if storage[src].storage == dace.StorageType.GPU_Global]

    assert set(session.devices().values()) == {"gpu"} and len(rendered) == len(session.devices())
    assert [name for name in back if storage[name].transient and storage[name].total_size != 1] == []
    assert sent_twice(session.sdfg) == [], "a run sends each host array once: the specialized version or the fallback"
    assert round_trips(copies, storage) == []


# Reproducer (never remove): nests stayed one doall over the levels around doalls over the cells, so a GPU kernel had a
# thread per level, each running 94752 cells: 1332 ms at preset L against 0.7 ms at S.
@pytest.mark.integration
@pytest.mark.timeout(1800)
def test_the_recipe_leaves_no_kernel_of_the_bench_vt_that_loops_over_the_cells_in_one_thread() -> None:
    session = started_session(
        Setup(kernel="icon_velocity_tendencies", preset="S", datatype="float64", gpu=True), codegen=Codegen.FIRST
    )

    run_perfect_nests(session)

    around_cells = [
        label
        for label, (row, state) in session.row_index().items()
        if isinstance(row, dace.nodes.MapEntry)
        and state is not None
        and state.entry_node(row) is None
        and "nproma" not in str(row.map.range)
        and any(
            isinstance(inner, dace.nodes.MapEntry) and "nproma" in str(inner.map.range)
            for node in state.scope_children()[row]
            for inner in (
                [n for n, _ in node.sdfg.all_nodes_recursive()] if isinstance(node, dace.nodes.NestedSDFG) else [node]
            )
        )
    ]
    assert around_cells == []
    session.sdfg.validate()


def fills_not_before_their_reduction(sdfg: dace.SDFG) -> list[str]:
    """``state: container`` wherever one top-level doall or node of a state stores a container, another reduces into it,
    and nothing orders the store before the reduction."""
    found: list[str] = []
    for nested in sdfg.all_sdfgs_recursive():
        for state in nested.states():
            order = nx.DiGraph((edge.src, edge.dst) for edge in state.edges())
            scopes = state.scope_dict()
            writes = [(edge, node.data) for node in state.data_nodes() for edge in state.in_edges(node)]
            stores = [(e.src, name) for e, name in writes if not e.data.is_empty() and e.data.wcr is None]
            reductions = [(e.src, name) for e, name in writes if e.data.wcr is not None]
            for (store, name), (reduction, reduced) in product(stores, reductions):
                # the scope of an exit is its own entry, so a doall's writes sit at the top when that entry does
                entry = scopes[reduction] if isinstance(reduction, dace.nodes.MapExit) else reduction
                filler = scopes[store] if isinstance(store, dace.nodes.MapExit) else store
                if name != reduced or entry is filler or scopes[entry] is not None or scopes[filler] is not None:
                    continue
                if not nx.has_path(order, store, entry):
                    found.append(f"{state.label}: {name}")
    return found


# Reproducer (never remove): hoist-invariant-guard pruned an output nothing wrote, and with it the only path from the
# fill of levelmask to the OR into it. The fill ran last, so the extra diffusion of clipped levels never ran. The bench
# sets lextra_diffu to 0, which switches that diffusion off, so the values did not show it.
@pytest.mark.integration
@pytest.mark.timeout(1800)
def test_the_recipe_keeps_every_fill_of_the_bench_vt_before_the_reduction_into_it() -> None:
    session = started_session(
        Setup(kernel="icon_velocity_tendencies", preset="S", datatype="float64", gpu=True), codegen=Codegen.FIRST
    )
    assert fills_not_before_their_reduction(session.sdfg) == []

    apply_icon_vt_recipe(
        session, IconVtConfig(target=IconTarget.GPU, config_values={**ICON_VT_FIXED_CONFIG, "istep": 1, "lvn_only": 0})
    )

    assert any(e.data.wcr is not None for state in session.sdfg.states() for e in state.edges())
    assert fills_not_before_their_reduction(session.sdfg) == []


# Reproducer (never remove): the recipe fixed lextra_diffu to 1 and the bench passes 0, so the bench never entered the
# version the recipe tunes and every time measured was the general one's.
def test_the_values_the_recipe_fixes_are_the_ones_the_bench_passes() -> None:
    _, data, _ = bench_draw(Setup(kernel="icon_velocity_tendencies", preset="S", datatype="float64", gpu=False))

    fixed = {**ICON_VT_FIXED_CONFIG, "istep": 1, "lvn_only": 0}

    assert {name: int(data[name]) for name in fixed} == fixed
