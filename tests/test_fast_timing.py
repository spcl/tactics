# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""The performance defaults: a plain ``get_performance`` only checks correctness at the small check sizes, and
timing is asked for explicitly (``fast`` at half the run's preset, ``full`` at it, as ``score`` grades)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import dace
import numpy as np
import pytest
from pydantic import ValidationError

from tactics import server
from tactics.corpus.bench import CorpusKernel, corpus_kernel, iter_dace_kernels
from tactics.server import FAST_REPS, FEEDBACK_CODEGEN, FastBundle, Setup, timed_call
from tactics.session import (
    TIMING_CHECK,
    TIMING_DEFAULT,
    TIMING_FAST,
    TIMING_FULL,
    TIMING_MODES,
    CheckData,
    Session,
    Sweep,
)
from tactics.stages.authored import AuthoredMove
from tactics.stages.canonicalize import Targets
from tactics.stages.performance import OffloadReport, Performance, ProgramReport, Reference
from tactics.wire import TOOLS, GetPerformance, Timing

N = dace.symbol("N", dtype=dace.int64)


@dace.program
def doubled(a: dace.float64[N], b: dace.float64[N]) -> None:
    for i in dace.map[0:N]:
        b[i] = 2.0 * a[i] + 1.0


def test_timing_defaults_to_check_and_spells_all_three_modes() -> None:
    assert TIMING_DEFAULT == TIMING_CHECK == "check"
    assert TIMING_MODES == ("check", "fast", "full")
    assert TIMING_FAST == "fast" and TIMING_FULL == "full"
    assert TOOLS["get_performance"].args is GetPerformance
    assert GetPerformance().timing == "check"


def fake_kernel(
    parameters: dict[str, dict[str, object]],
    short_name: str = "fake_kernel",
    constraints: tuple[str, ...] = (),
    init: SimpleNamespace | None = None,
    declared_trips: tuple[str, ...] = (),
) -> CorpusKernel:
    """A corpus kernel with a manifest holding ``parameters`` and no constants or knobs, unless ``init`` carries the
    fixed constants and scalars; ``constraints`` are its manifest's coupling invariants. ``declared_trips`` is the
    manifest's ``trip_counts``."""
    spec = SimpleNamespace(
        init=init, parameters=parameters, config_names=[], constraints=constraints, trip_counts=declared_trips
    )
    return cast("CorpusKernel", SimpleNamespace(short_name=short_name, spec=spec))


def half_sizes(parameters: dict[str, dict[str, object]]) -> dict[str, int]:
    return server.half_preset_sizes(fake_kernel(parameters), "L")


# Reproducer: the fast timing had no size scaling of its own (tactics/server.py half_preset_sizes, spcl/tactics#131).
def test_half_preset_sizes_halves_per_dim_down_to_one() -> None:
    assert half_sizes({"L": {"N": 100, "M": 3}}) == {"N": 50, "M": 1}
    assert half_sizes({"L": {"N": 1}}) == {"N": 1}
    assert half_sizes({"L": {"N": "auto", "M": 8}}) == {"M": 4}, "a non-numeric size does not halve"
    assert half_sizes({"L": {}}) == {}, "with no integer size halving is ill-defined"


def untimed_report() -> Performance:
    """A correct report with nothing behind it: the stub's stands for a measured program."""
    return Performance(
        structured=ProgramReport(time_us=10.0, correct=True),
        offloading=OffloadReport(devices={}, transfers=None, transfer_bytes=None),
        kernels=[],
        hints="",
    )


class RecordingSession(Session):
    """A session recording its measurements in ``calls``; the reports it returns are correct and timed. It builds no
    program, so nothing but the three measuring methods works."""

    def __init__(self, calls: dict[str, Any]) -> None:
        self.calls = calls

    def performance(self, *args: Any, **kwargs: Any) -> Performance:
        self.calls["performance"] = (args, kwargs)
        return untimed_report()

    def keep_fastest(self, report: ProgramReport, timing: Timing = TIMING_FULL) -> None:
        self.calls["keep_fastest"] = (report, timing)

    def correctness(self, *args: Any, **kwargs: Any) -> Performance:
        self.calls["correctness"] = (args, kwargs)
        return untimed_report()


def recording_stub(calls: dict[str, Any]) -> Session:
    return RecordingSession(calls)


# Reproducer: every layer re-checked the timing its own way (tactics/server.py parse_timing).
def test_parse_timing_takes_the_three_spellings_and_defaults_to_check() -> None:
    assert server.parse_timing({}) == TIMING_CHECK
    assert [server.parse_timing({"timing": mode}) for mode in TIMING_MODES] == list(TIMING_MODES)
    with pytest.raises(ValueError, match="timing takes"):
        server.parse_timing({"timing": "Full"})


# Reproducer: only a get_performance at full timing runs on the session-size data (tactics/server.py loads_session_data).
def test_only_a_full_timing_loads_the_session_sizes() -> None:
    assert server.loads_session_data("apply_moves", {}, True)
    assert server.loads_session_data("get_performance", {"timing": "full"}, True)
    assert not server.loads_session_data("get_performance", {"timing": "full"}, False)
    assert not server.loads_session_data("get_performance", {"timing": "fast"}, True)
    assert not server.loads_session_data("get_performance", {}, True)


# Reproducer: an unknown timing silently timed the full program (tactics/server.py timed_performance, spcl/tactics#131).
def test_an_unknown_timing_is_refused_not_timed() -> None:
    with pytest.raises(ValidationError):
        GetPerformance.model_validate({"timing": "sideways"})

    calls: dict[str, Any] = {}
    with pytest.raises(ValueError, match="timing takes"):
        timed_call(recording_stub(calls), "get_performance", {"timing": "sideways"}, None)
    assert "keep_fastest" not in calls and "performance" not in calls


# Reproducer: the default get_performance timed the full program instead of checking S (spcl/tactics#131).
def test_a_default_call_checks_the_small_sizes_without_time_or_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, Any] = {}
    inputs = {"a": np.zeros(4)}
    check = CheckData(inputs, None, {"N": 4})
    monkeypatch.setattr(server, "check_data", lambda setup, session: check)

    reply = timed_call(recording_stub(calls), "get_performance", {}, None, setup=Setup("k", "S", "float64", False))

    assert calls["correctness"] == ((inputs, None, {"N": 4}), {})
    assert "keep_fastest" not in calls, "a check carries no time and keeps nothing"
    assert reply.result is None
    assert reply.performance is not None and reply.performance.structured.correct is True


# Reproducer: fast timing measured at the session's sizes (tactics/server.py timed_performance, spcl/tactics#131).
def test_a_fast_call_times_once_at_half_the_sizes_with_its_own_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, Any] = {}
    inputs = {"a": np.zeros(50)}
    half = {"N": 50}
    monkeypatch.setattr(server, "fast_data", lambda setup, session: (inputs, None, half))

    reply = timed_call(
        recording_stub(calls), "get_performance", {"timing": "fast"}, None, setup=Setup("k", "L", "float64", False)
    )

    assert calls["performance"] == ((inputs, None, FAST_REPS, FEEDBACK_CODEGEN), {"sizes": half})
    assert calls["keep_fastest"][1] == TIMING_FAST, "fast times never compare with full ones"
    assert reply.performance is not None


# Reproducer: a second fast call remeasured on fresh data (tactics/server.py timed_performance, spcl/tactics#131).
def test_a_fast_call_reuses_its_bundle_instead_of_reloading(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: dict[str, Any] = {}
    bundle: FastBundle = ({"a": np.zeros(50)}, None, {"N": 50})

    def no_load(setup: Setup, session: Session) -> FastBundle:
        raise AssertionError("a cached fast bundle is measured on, not reloaded")

    monkeypatch.setattr(server, "fast_data", no_load)

    reply = timed_call(
        recording_stub(calls),
        "get_performance",
        {"timing": "fast"},
        None,
        setup=Setup("k", "L", "float64", False),
        fast=bundle,
    )

    assert calls["performance"] == ((bundle[0], bundle[1], FAST_REPS, FEEDBACK_CODEGEN), {"sizes": bundle[2]})
    assert reply.performance is not None


# Reproducer: a fast timing at unhalvable sizes silently read as a fast time (tactics/server.py fast_data).
def test_a_fast_call_without_a_size_to_halve_is_refused_not_retimed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        server, "corpus_kernel", lambda name: fake_kernel({"L": {"nsteps": 40}}, declared_trips=("nsteps",))
    )
    monkeypatch.setattr(server, "size_rung", lambda preset: "L")

    with pytest.raises(ValueError, match="counts loop trips"):
        server.fast_data(Setup("k", "L", "float64", False), cast("Session", None))


# Reproducer: the full timing stopped measuring at the session's sizes (tactics/server.py timed_performance,
# spcl/tactics#131). The score grades the full program, so the full timing is what it runs on.
def test_a_full_call_times_the_programs_own_sizes_for_its_own_guard() -> None:
    calls: dict[str, Any] = {}
    inputs = {"a": np.zeros(100)}
    reference = Reference({"b": np.zeros(100)}, 0.0, 0.0)

    reply = timed_call(recording_stub(calls), "get_performance", {"timing": "full"}, (inputs, reference))

    assert calls["performance"] == ((inputs, reference), {"codegen": FEEDBACK_CODEGEN})
    assert "sizes" not in calls["performance"][1], "full measures at the session's own sizes"
    assert calls["keep_fastest"][1] == TIMING_FULL
    assert reply.performance is not None


# Reproducer: fast times compared with full ones, rolling back across timings (spcl/tactics#131).
def test_fast_times_keep_their_own_fastest_version(tmp_path: Path) -> None:
    sut = doubled_session(tmp_path)
    before = sut.describe()

    assert sut.keep_fastest(ProgramReport(time_us=10.0, correct=True), TIMING_FAST) is None
    assert sut.fastest is None and sut.fastest_fast is not None and sut.fastest_fast[0] == 10.0

    move = sut.list_moves("tile-doall")[0]
    sut.apply_move("tile-doall", move.labels, tile_sizes=[8])
    restored = sut.keep_fastest(ProgramReport(time_us=30.0, correct=True), TIMING_FAST)

    assert restored is not None and restored.rolled_back == 1
    assert sut.describe() == before, "a slow fast timing rolls back to the fastest fast one"
    assert sut.fastest is None, "fast times never touch the full version"


# Reproducer: a rollback past the fast version orphaned its bucket, neutering the guard (spcl/tactics#131).
def test_a_rollback_past_the_fast_version_adopts_what_stands(tmp_path: Path) -> None:
    sut = doubled_session(tmp_path)
    move = sut.list_moves("tile-doall")[0]
    sut.apply_move("tile-doall", move.labels, tile_sizes=[8])
    assert sut.keep_fastest(ProgramReport(time_us=10.0, correct=True), TIMING_FAST) is None
    sut.undo()

    assert sut.keep_fastest(ProgramReport(time_us=50.0, correct=True), TIMING_FAST) is None
    assert sut.fastest_fast is not None and sut.fastest_fast[0] == 50.0
    assert sut.applied == [], "adopting the version that stands changes nothing"


def test_a_check_and_a_full_time_leave_the_other_buckets_alone(tmp_path: Path) -> None:
    sut = doubled_session(tmp_path)

    assert sut.keep_fastest(ProgramReport(time_us=10.0, correct=True), TIMING_FAST) is None
    assert sut.keep_fastest(ProgramReport(time_us=1000.0, correct=True), TIMING_FULL) is None
    assert sut.keep_fastest(ProgramReport(time_us=5.0, correct=True), TIMING_CHECK) is None

    assert sut.fastest_fast is not None and sut.fastest_fast[0] == 10.0
    assert sut.fastest is not None and sut.fastest[0] == 1000.0


def doubled_session(tmp_path: Path) -> Session:
    sut = Session(doubled.to_sdfg(simplify=True), work_dir=str(tmp_path), sizes={"N": 8})
    sut.canonicalize()
    return sut


# Reproducer: the default get_performance had no correctness-only path (tactics/session.py correctness,
# spcl/tactics#131).
def test_correctness_reports_right_or_wrong_without_a_time(tmp_path: Path) -> None:
    sut = doubled_session(tmp_path)
    a = np.arange(8, dtype=np.float64)
    right = Reference({"b": 2.0 * a + 1.0}, 0.0, 0.0)

    done = sut.correctness({"a": a, "b": np.zeros(8)}, right, {"N": 8})

    assert done.structured.correct is True
    assert done.structured.time_us is None, "a check says whether the program is right, not how fast it is"
    assert done.kernels == [] and done.hints == ""

    wrong = sut.correctness({"a": a, "b": np.zeros(8)}, Reference({"b": np.zeros(8)}, 0.0, 0.0), {"N": 8})

    assert wrong.structured.correct is False
    assert wrong.structured.mismatched == ["b"] and wrong.structured.time_us is None


# Reproducer: correctness swept under codegen="sweep" (tactics/session.py correctness, spcl/tactics#131).
def test_correctness_builds_the_first_config_even_under_sweep_codegen(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sut = Session(doubled.to_sdfg(simplify=True), work_dir=str(tmp_path), sizes={"N": 8}, codegen="sweep")
    sut.canonicalize()

    def no_sweep(self: Session, name: str) -> Sweep:
        raise AssertionError("a check builds once, never sweeps")

    monkeypatch.setattr(Session, "sweep", no_sweep)
    a = np.arange(8, dtype=np.float64)
    done = sut.correctness({"a": a, "b": np.zeros(8)}, Reference({"b": 2.0 * a + 1.0}, 0.0, 0.0), {"N": 8})

    assert done.structured.correct is True
    assert done.structured.time_us is None


# Reproducer: halving destroyed a factored size (tactics/server.py halving_refusal, spcl/tactics#131).
def test_halving_refuses_a_factored_size_it_would_destroy() -> None:
    kernel = fake_kernel({"L": {"R": 8, "K": 8, "N": 64}}, constraints=("N == R * K",))

    assert server.halving_refusal(kernel, "L") == "halving breaks the manifest constraint 'N == R * K'"


# Reproducer: halving destroyed a coupled cube (tactics/server.py halving_refusal, spcl/tactics#131).
def test_halving_refuses_a_coupled_cube_it_would_destroy() -> None:
    kernel = fake_kernel({"L": {"N": 8, "N3": 512}}, constraints=("N3 == N ** 3",))

    assert server.halving_refusal(kernel, "L") == "halving breaks the manifest constraint 'N3 == N ** 3'"


# Reproducer: halving destroyed a load-validated coupling (tactics/server.py halving_refusal, spcl/tactics#131).
def test_halving_refuses_a_validated_coupling_it_would_destroy() -> None:
    kernel = fake_kernel({"L": {"M": 70, "N": 71}}, constraints=("N == M + 1",))

    assert server.halving_refusal(kernel, "L") == "halving breaks the manifest constraint 'N == M + 1'"


# Reproducer: halving destroyed a derived count (tactics/server.py halving_refusal, spcl/tactics#131).
def test_halving_refuses_a_derived_symbol_it_would_destroy() -> None:
    kernel = fake_kernel({"L": {"NV": 8, "NE": 28}}, constraints=("NE == NV * (NV - 1) // 2",))

    assert server.halving_refusal(kernel, "L") == "halving breaks the manifest constraint 'NE == NV * (NV - 1) // 2'"


# Reproducer: the constraint row omitted a fixed init trip count, so constraint_holds read its missing name as
# undecided and halving passed a constraint it breaks (tactics/server.py halving_refusal, spcl/tactics#135 review).
def test_halving_refuses_a_constraint_over_a_fixed_trip_count() -> None:
    init = SimpleNamespace(constants={}, scalars={"niter": 100}, output_args=("a",))
    kernel = fake_kernel({"L": {"N": 100}}, init=init, constraints=("N >= niter",), declared_trips=("niter",))

    assert server.halving_refusal(kernel, "L") == "halving breaks the manifest constraint 'N >= niter'"


# Reproducer: an unevaluable constraint (a non-integer size in arithmetic) crashed halving_refusal instead of
# refusing (tactics/server.py halving_refusal, spcl/tactics#135 review).
def test_halving_refuses_a_constraint_it_cannot_evaluate(monkeypatch: pytest.MonkeyPatch) -> None:
    kernel = fake_kernel({"L": {"N": 71, "M": "auto"}}, constraints=("N == M + 1",))

    reason = server.halving_refusal(kernel, "L")

    assert reason is not None
    assert reason.startswith("cannot check halving against the manifest constraint")

    monkeypatch.setattr(server, "corpus_kernel", lambda name: kernel)
    monkeypatch.setattr(server, "size_rung", lambda preset: "L")
    with pytest.raises(ValueError, match="cannot check halving"):
        server.fast_data(Setup("k", "L", "float64", False), cast("Session", None))


# Reproducer: halving corrupted a fixed constant (tactics/server.py halving_refusal, spcl/tactics#131).
def test_halving_refuses_a_fixed_constant_it_would_corrupt() -> None:
    init = SimpleNamespace(constants={"KSTART": 2}, scalars={}, output_args=("a",))
    kernel = fake_kernel({"L": {"N": 100}}, init=init)

    assert server.halving_refusal(kernel, "L") == "fixes KSTART outside the size table, which halving would corrupt"


# Reproducer: halving corrupted a fixed trip count (tactics/server.py halving_refusal, spcl/tactics#131).
def test_halving_leaves_a_fixed_trip_count_at_its_value() -> None:
    init = SimpleNamespace(constants={}, scalars={"niter": 50}, output_args=("a",))
    kernel = fake_kernel({"L": {"N": 100}}, init=init, declared_trips=("niter",))

    assert server.halving_refusal(kernel, "L") is None
    assert server.half_preset_sizes(kernel, "L") == {"N": 50}, "the trip count stands, only the size halves"


# Reproducer: halving silently changed a rung-table trip count (tactics/server.py halving_refusal, spcl/tactics#131).
def test_halving_leaves_a_rung_table_trip_count_at_its_value() -> None:
    kernel = fake_kernel({"L": {"N": 100, "nsteps": 40, "ncycles": 3}}, declared_trips=("nsteps", "ncycles"))

    assert server.halving_refusal(kernel, "L") is None
    assert server.half_preset_sizes(kernel, "L") == {"N": 50}, "declared trip counts stand at the rung's value"


# Reproducer: the fast timing refused poisson_cg_3d (niter), mg_vcycle (ncycles), fv3_dycore and minife (nsteps)
# outright because a halved trip count stood among soundly halvable sizes (tactics/server.py halving_refusal).
def test_halving_keeps_the_named_kernels_trip_counts_at_the_rung_value() -> None:
    trips = {
        "scientific_computing/structured_grids/poisson_cg_3d/poisson_cg_3d": "niter",
        "scientific_computing/structured_grids/mg_vcycle/mg_vcycle": "ncycles",
        "scientific_computing/structured_grids/fv3_dycore/fv3_dycore": "nsteps",
        "scientific_computing/sparse_linear_algebra/minife/minife": "nsteps",
    }

    for short_name, trip in trips.items():
        kernel = corpus_kernel(short_name)

        assert kernel is not None
        assert server.halving_refusal(kernel, "L") is None, short_name
        half = server.half_preset_sizes(kernel, "L")
        assert trip not in half, short_name
        assert half, f"{short_name} halves its problem sizes"


# Reproducer: the name list halved TSTEPS/maxiter/Nt/n_iter trip counts it never named, and a name list cannot tell
# heat3d_tiled_sym's tile T from hmm_forward's sequence T (tactics/server.py half_preset_sizes, spcl/tactics#135 review).
def test_halving_keeps_only_the_declared_trip_counts() -> None:
    kernel = fake_kernel({"L": {"N": 100, "TSTEPS": 40, "T": 8}}, declared_trips=("TSTEPS", "T"))

    assert server.halving_refusal(kernel, "L") is None
    assert server.half_preset_sizes(kernel, "L") == {"N": 50}, "declared trip counts stand at the rung's value"


def test_halving_scales_a_T_the_kernel_declares_no_trip_count_for() -> None:
    kernel = fake_kernel({"L": {"T": 100, "K": 8}}, declared_trips=())

    assert server.half_preset_sizes(kernel, "L") == {"T": 50, "K": 4}, "a sequence-length T is a problem size"


# Reproducer: halving maxiter changed mandelbrot_escape_count/stamp's result, whatever name list preceded the declaration
# (tactics/server.py half_preset_sizes, spcl/tactics#135 review).
def test_halving_never_changes_a_declared_maxiter() -> None:
    declared = fake_kernel({"L": {"maxiter": 200, "xn": 1000}}, declared_trips=("maxiter",))

    assert server.half_preset_sizes(declared, "L") == {"xn": 500}


# Reproducer: the name list missed the trip counts of the kernels spcl/tactics#135's review named, and T in
# hmm_forward/viterbi is a sequence length a name list would wrongly keep (tactics/server.py half_preset_sizes).
def test_the_named_kernels_keep_their_trip_counts_and_hmm_halves_its_T() -> None:
    trips = {
        "scientific_computing/structured_grids/adi/adi": ("TSTEPS",),
        "scientific_computing/structured_grids/heat_3d/heat_3d": ("TSTEPS",),
        "scientific_computing/structured_grids/jacobi_1d/jacobi_1d": ("TSTEPS",),
        "scientific_computing/structured_grids/jacobi_2d/jacobi_2d": ("TSTEPS",),
        "scientific_computing/structured_grids/rb_sor/rb_sor": ("TSTEPS",),
        "scientific_computing/structured_grids/seidel_2d/seidel_2d": ("TSTEPS",),
        "loop_level_reasoning/jacobi_2d_tile_2lvl_too_big/jacobi_2d_tile_2lvl_too_big": ("TSTEPS",),
        "loop_level_reasoning/jacobi_2d_tile_4lvl_silly/jacobi_2d_tile_4lvl_silly": ("TSTEPS",),
        "loop_level_reasoning/jacobi_2d_tile_swapped_dims/jacobi_2d_tile_swapped_dims": ("TSTEPS",),
        "loop_level_reasoning/jacobi_2d_tile_w7/jacobi_2d_tile_w7": ("TSTEPS",),
        "loop_level_reasoning/heat3d_tiled_sym/heat3d_tiled_sym": ("T",),
        "loop_level_reasoning/jacobi2d_tiled_sym/jacobi2d_tiled_sym": ("T",),
        "scientific_computing/map_reduce/mandelbrot_escape_count/mandelbrot_escape_count": ("maxiter",),
        "scientific_computing/map_reduce/mandelbrot_escape_stamp/mandelbrot_escape_stamp": ("maxiter",),
        "scientific_computing/structured_grids/cavity_flow/cavity_flow": ("nit", "nt"),
        "scientific_computing/structured_grids/channel_flow/channel_flow": ("nit",),
        "scientific_computing/n_body_methods/nbody/nbody": ("Nt",),
        "scientific_computing/sparse_linear_algebra/cp2k_density_matrix_trs4/cp2k_density_matrix_trs4": ("n_iter",),
    }

    for short_name, symbols in trips.items():
        kernel = corpus_kernel(short_name)

        assert kernel is not None, short_name
        half = server.half_preset_sizes(kernel, "L")
        assert half, f"{short_name} halves its problem sizes"
        for sym in symbols:
            assert sym not in half, f"{short_name} keeps {sym} at the rung's value"

    for short_name in (
        "scientific_computing/graphical_models/hmm_forward/hmm_forward",
        "scientific_computing/graphical_models/viterbi/viterbi",
    ):
        kernel = corpus_kernel(short_name)

        assert kernel is not None, short_name
        rung = kernel.spec.parameters["L"]
        assert server.half_preset_sizes(kernel, "L")["T"] == rung["T"] // 2, f"{short_name} halves its sequence T"


# Reproducer: halving a declared TSTEPS with no other size to halve must refuse, not measure unchanged sizes
# (tactics/server.py halving_refusal, spcl/tactics#135 review).
def test_halving_refuses_a_kernel_whose_only_size_counts_trips() -> None:
    kernel = fake_kernel({"L": {"TSTEPS": 40}}, declared_trips=("TSTEPS",))

    assert server.halving_refusal(kernel, "L") == (
        "counts loop trips (TSTEPS), not problem sizes, and names no integer size to halve"
    )


# Reproducer: dist_adamw_zero's fixed `step` sits in beta**step, so halving it changed the bias correction and fast
# was refused for a fixed symbol; the declared trip count keeps it and fast is allowed
# (tactics/server.py half_preset_sizes, spcl/tactics#135 review).
def test_halving_keeps_dist_adamw_zeros_step() -> None:
    init = SimpleNamespace(constants={}, scalars={"step": 1000}, output_args=("out",))
    declared = fake_kernel(
        {"L": {"num_params": 1000}},
        short_name="machine_learning/dist_adamw_zero/dist_adamw_zero",
        init=init,
        declared_trips=("step",),
    )

    assert server.half_preset_sizes(declared, "L") == {"num_params": 500}

    kernel = corpus_kernel("machine_learning/dist_adamw_zero/dist_adamw_zero")
    assert kernel is not None
    assert server.halving_refusal(kernel, "L") is None
    assert "step" not in server.half_preset_sizes(kernel, "L")


# Reproducer: halving scaled a kernel the bench never scales (tactics/server.py halving_refusal, spcl/tactics#131).
def test_halving_refuses_a_no_scale_short_name() -> None:
    kernel = fake_kernel({"L": {"NV": 512, "NE": 4096}}, short_name="triangle_count")

    assert server.halving_refusal(kernel, "L") == "triangle_count is in the bench NO_SCALE list"


# Reproducer: halving scaled a kernel the bench never scales (tactics/server.py halving_refusal, spcl/tactics#131).
def test_halving_refuses_a_real_no_scale_kernel() -> None:
    kernel = corpus_kernel("scientific_computing/dense_linear_algebra/seissol_batched_gemm/seissol_batched_gemm")

    assert kernel is not None
    assert server.halving_refusal(kernel, "L") == "seissol_batched_gemm is in the bench NO_SCALE list"


# Reproducer: sound halvings fell back to the check sizes (tactics/server.py halving_refusal, spcl/tactics#131).
def test_halving_accepts_plain_sizes() -> None:
    assert server.halving_refusal(fake_kernel({"L": {"N": 100}}), "L") is None


# Reproducer: the prompts open with timing=fast, which 47 kernels refuse, and nothing said so before the call
# (tactics/server.py fast_availability, spcl/tactics#135 review).
def test_fast_availability_says_available_or_why_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "size_rung", lambda preset: "L")
    monkeypatch.setattr(server, "corpus_kernel", lambda name: fake_kernel({"L": {"N": 100}}))

    assert server.fast_availability(Setup("k", "L", "float64", False)) == (
        "timing=fast: available for this kernel, at half this run's sizes"
    )

    monkeypatch.setattr(
        server, "corpus_kernel", lambda name: fake_kernel({"L": {"NV": 512}}, short_name="triangle_count")
    )

    assert server.fast_availability(Setup("k", "L", "float64", False)) == (
        "timing=fast: refused for this kernel (triangle_count is in the bench NO_SCALE list); "
        "use the default check or timing=full"
    )


# Reproducer: the first answer of a session never said whether timing=fast would be refused for its kernel
# (tactics/server.py timed_call get_cpf, spcl/tactics#135 review).
def test_the_first_answer_states_fast_availability(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "size_rung", lambda preset: "L")
    monkeypatch.setattr(server, "corpus_kernel", lambda name: fake_kernel({"L": {"N": 100}}))

    reply = timed_call(doubled_session(tmp_path), "get_cpf", {}, None, setup=Setup("k", "L", "float64", False))

    assert isinstance(reply.result, str) and reply.result.endswith(
        "timing=fast: available for this kernel, at half this run's sizes"
    )

    monkeypatch.setattr(
        server, "corpus_kernel", lambda name: fake_kernel({"L": {"NV": 512}}, short_name="triangle_count")
    )
    refused = timed_call(doubled_session(tmp_path), "get_cpf", {}, None, setup=Setup("k", "L", "float64", False))

    assert isinstance(refused.result, str) and "timing=fast: refused for this kernel (triangle_count" in refused.result


# Reproducer: a fast rollback restored what the full timing then measured (tactics/session.py keep_fastest,
# spcl/tactics#131).
def test_a_fast_rollback_restores_the_program_a_full_timing_then_measures(tmp_path: Path) -> None:
    sut = doubled_session(tmp_path)
    before = sut.describe()

    assert sut.keep_fastest(ProgramReport(time_us=10.0, correct=True), TIMING_FAST) is None
    move = sut.list_moves("tile-doall")[0]
    sut.apply_move("tile-doall", move.labels, tile_sizes=[8])
    assert len(sut.applied) == 1
    restored = sut.keep_fastest(ProgramReport(time_us=30.0, correct=True), TIMING_FAST)

    assert restored is not None and restored.rolled_back == 1
    assert sut.describe() == before, "the fast guard restores the program"
    assert sut.fastest is None, "the fast guard never touches the full version"
    assert sut.keep_fastest(ProgramReport(time_us=1000.0, correct=True), TIMING_FULL) is None
    assert sut.fastest is not None and sut.fastest[0] == 1000.0


# Reproducer: a first fast timing left the session without check sizes, so its kernels were probed uncapped on seeded
# inputs and minife's oracle failed the whole call (tactics/server.py fast_data, T50-44).
def test_a_fast_bundle_gives_a_session_without_its_data_its_check_sizes(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "corpus_kernel", lambda name: fake_kernel({"L": {"N": 100}}))
    monkeypatch.setattr(server, "size_rung", lambda preset: "L")
    monkeypatch.setattr(server, "session_inputs", lambda setup, session, preset, override=None: ({}, None))
    monkeypatch.setattr(server, "check_rung_sizes", lambda setup, session: {"N": 4})
    monkeypatch.setattr(server, "keep_check_rung_inputs", lambda setup, session: None)
    session = SimpleNamespace(sizes={"N": 100}, sdfg=SimpleNamespace(free_symbols=set()), check_sizes=None)

    _, _, sizes = server.fast_data(Setup("k", "L", "float64", False), cast("Session", session))

    assert sizes == {"N": 50}
    assert session.check_sizes == {"N": 4}, "the first fast timing probes its kernels at the check sizes"


def test_a_fast_bundle_keeps_check_sizes_the_session_data_set(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(server, "corpus_kernel", lambda name: fake_kernel({"L": {"N": 100}}))
    monkeypatch.setattr(server, "size_rung", lambda preset: "L")
    monkeypatch.setattr(server, "session_inputs", lambda setup, session, preset, override=None: ({}, None))
    monkeypatch.setattr(server, "check_rung_sizes", lambda setup, session: {"N": 1})
    monkeypatch.setattr(server, "keep_check_rung_inputs", lambda setup, session: None)
    session = SimpleNamespace(sizes={"N": 100}, sdfg=SimpleNamespace(free_symbols=set()), check_sizes={"N": 4})

    server.fast_data(Setup("k", "L", "float64", False), cast("Session", session))

    assert session.check_sizes == {"N": 4}


def counted_listings(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """One entry per call of :meth:`Session.list_moves`, recorded around the real one."""
    calls: list[int] = []
    listing = Session.list_moves

    def counted(self: Session, kind: str | None = None, scope: str | None = None) -> list[Any]:
        calls.append(1)
        return listing(self, kind, scope)

    monkeypatch.setattr(Session, "list_moves", counted)
    return calls


# Reproducer: every get_performance listed every legal move again for its origins, 46 s a call on fv3_dycore
# (tactics/session.py origins, T50-44).
def test_origins_are_listed_once_while_the_program_stands(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sut = doubled_session(tmp_path)
    calls = counted_listings(monkeypatch)

    first = sut.origins()
    snapshot = dict(first)
    dropped = next(iter(first))
    del first[dropped]
    first["bogus"] = snapshot[dropped]  # mutate the returned copy, not the memo
    again = sut.origins()

    assert len(calls) == 1
    assert again == snapshot and again is not first, "a copy, so a caller cannot change the kept origins"


def test_origins_are_listed_again_after_a_move(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sut = doubled_session(tmp_path)
    before = sut.origins()
    calls = counted_listings(monkeypatch)

    move = sut.list_moves("tile-doall")[0]
    sut.apply_move("tile-doall", move.labels, tile_sizes=[8])
    calls.clear()
    after = sut.origins()

    assert len(calls) == 1
    assert after.keys() != before.keys(), "the tiled program has rows the first listing never saw"


def test_origins_are_listed_again_after_an_undo(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sut = doubled_session(tmp_path)
    before = sut.origins()
    move = sut.list_moves("tile-doall")[0]
    sut.apply_move("tile-doall", move.labels, tile_sizes=[8])
    tiled = sut.origins()
    sut.undo()
    calls = counted_listings(monkeypatch)

    restored = sut.origins()

    assert len(calls) == 1
    assert restored.keys() == before.keys() and restored.keys() != tiled.keys()


def test_origins_are_listed_again_when_state_the_listing_reads_is_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sut = doubled_session(tmp_path)
    sut.origins()
    calls = counted_listings(monkeypatch)

    sut.gpu_choices = dict(sut.gpu_choices)
    sut.origins()
    sut.kernel_modes = frozenset({("extcall_doall0", "strict-ieee")})
    sut.origins()

    assert len(calls) == 2, "a GPU choice or a kernel mode can change which moves are offered"


# Reproducer: list_moves reads targets and distributed, but the origins memo did not, so replacing either left
# stale offered moves in get_performance (tactics/session.py listing_state, spcl/tactics#135 review).
def test_origins_are_listed_again_when_targets_or_distributed_are_replaced(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sut = doubled_session(tmp_path)
    sut.origins()
    calls = counted_listings(monkeypatch)

    sut.targets = Targets()
    sut.origins()
    sut.distributed = frozenset({"phantom"})
    sut.origins()

    assert len(calls) == 2, "list_moves reads the target device and the distributed arguments"


# Reproducer: the session aliased the caller's authored catalogue, so deleting an entry from the caller's dict
# silently changed what the session offered (tactics/session.py __init__, spcl/tactics#135 review).
def test_a_session_copies_the_catalogue_it_is_given(tmp_path: Path) -> None:
    caller: dict[str, AuthoredMove] = {}
    sut = Session(doubled.to_sdfg(simplify=True), work_dir=str(tmp_path), sizes={"N": 8}, catalogue=caller)
    caller["expand-doall"] = cast("AuthoredMove", object())
    del caller["expand-doall"]
    caller["expand-doall"] = cast("AuthoredMove", object())

    assert sut.authored is not caller and sut.authored == {}, "the caller's later edits do not reach the session"


def fast_bundle_sizes(
    monkeypatch: pytest.MonkeyPatch, session_sizes: dict[str, int], drawn: dict[str, np.ndarray]
) -> dict[str, int]:
    """The sizes :func:`server.fast_data` binds for a kernel with rung ``N=100, TSTEPS=40`` and a declared ``TSTEPS``."""
    kernel = fake_kernel({"L": {"N": 100, "TSTEPS": 40}}, declared_trips=("TSTEPS",))
    monkeypatch.setattr(server, "corpus_kernel", lambda name: kernel)
    monkeypatch.setattr(server, "size_rung", lambda preset: "L")
    monkeypatch.setattr(server, "session_inputs", lambda setup, session, preset, override=None: (drawn, None))
    monkeypatch.setattr(server, "check_rung_sizes", lambda setup, session: {"N": 4})
    monkeypatch.setattr(server, "keep_check_rung_inputs", lambda setup, session: None)
    session = SimpleNamespace(sizes=session_sizes, sdfg=SimpleNamespace(free_symbols={"TSTEPS"}), check_sizes=None)
    return cast("dict[str, int]", server.fast_data(Setup("k", "L", "float64", False), cast("Session", session))[2])


# Reproducer: nothing checked the final fast bundle's trip counts, so data that rebound a declared trip count timed a
# different algorithm than the full timing (tactics/server.py fast_data, spcl/tactics#135 audit).
def test_a_fast_bundle_that_changes_a_declared_trip_count_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match=r"trip count: TSTEPS is 20 in the bundle and 40 at the run's sizes"):
        fast_bundle_sizes(monkeypatch, {"N": 100, "TSTEPS": 40}, {"TSTEPS": np.asarray(20)})


def test_a_fast_bundle_that_keeps_a_declared_trip_count_is_bound(monkeypatch: pytest.MonkeyPatch) -> None:
    assert fast_bundle_sizes(monkeypatch, {"N": 100, "TSTEPS": 40}, {"TSTEPS": np.asarray(40)}) == {
        "N": 50,
        "TSTEPS": 40,
    }


# Reproducer: the corpus trip-count tests passed on a corpus that declares none, or whose declarations the rung tables
# never carry (tests/test_fast_timing.py, spcl/tactics#135 audit).
def test_the_corpus_declares_trip_counts_that_the_rung_tables_carry() -> None:
    declaring = [k for k in iter_dace_kernels() if k.spec.trip_counts]

    assert len(declaring) >= 20, "the corpus tests of trip counts would be vacuous"
    for kernel in declaring:
        carried = server.preset_sizes(kernel, "L")
        assert any(trip in carried for trip in kernel.spec.trip_counts), kernel.short_name
