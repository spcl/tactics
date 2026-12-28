# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""Reproducers for a review of the stages: owner checks of authored moves, label-paired twin implementations,
empty-memlet blindness of the host-touch check, multi-suffix kernel labels, shared runnable comparison, the named
fuse-stage error, the oracle's loop detector and scale gate, timed-error verdicts, cross-space copy detection,
nested precision changes, scalar draws, sink plans, error kernel reports and narrow vectorizer refusals."""

import hashlib
from pathlib import Path
from typing import Any, NoReturn, cast

import dace
import numpy as np
import pytest
from dace.memlet import Memlet
from dace.sdfg import InterstateEdge, nodes
from dace.sdfg.state import LoopRegion, SDFGState
from dace.transformation.dataflow import MapExpansion
from relayout.ops import Precision
from relayout.requests import parse_operation

from tactics.answer_models import Device
from tactics.build.flags import FpMode
from tactics.build.grading import Expected
from tactics.build.isolation import Failure
from tactics.corpus.translate import Prepared
from tactics.ir.extract import Boundary
from tactics.run_settings import RunSettings
from tactics.stages import canonicalize as canonicalize_module
from tactics.stages import expand as expand_module
from tactics.stages import kernel as kernel_module
from tactics.stages import requests as requests_module
from tactics.stages import vectorize as vectorize_module
from tactics.stages.authored import AuthoredMove, apply_authored, load_move, matches
from tactics.stages.canonicalize import Targets, after_fusion
from tactics.stages.categories import GROUPS, Group
from tactics.stages.expand import (
    device_implementations,
    implementation_target,
)
from tactics.stages.feedback import Evidence, Origin, Rank, failed_hint, hints, kernel_label
from tactics.stages.finalize import host_touched
from tactics.stages.gate import GATE_REPS, GATE_SEED, example_failures
from tactics.stages.kernel import (
    CPU_FORM,
    GPU_FORMS,
    KernelForm,
    KernelNumbers,
    KernelSource,
    KernelVerdict,
    Probe,
    Workload,
    bounded_probe,
    build_cpu_library,
    build_cuda_library,
    build_hip_library,
    cpu_runtime_libraries,
    cuda_runtime_libraries,
    hip_runtime_libraries,
    measure_kernel,
    with_megakernel_blocks,
)
from tactics.stages.layout import layout_operation, local_operation
from tactics.stages.performance import array_bytes, kernel_reports, offload_report
from tactics.stages.phases import AUTO_PHASE_ORDER, PHASE_ORDER, checked_phases
from tactics.stages.placement import Placement, edge_copies, place
from tactics.stages.precision import nested_arrays, set_precision, use_refusal
from tactics.stages.requests import (
    FLOAT_LITERAL,
    Example,
    canonical_code,
    drawn,
    named_code,
    pattern_key,
    same_result,
)
from tactics.stages.scopes import kernel_name
from tactics.stages.sinking import SinkPlan, plan_loop, plan_map
from tactics.stages.vectorize import vectorize_config, vectorize_refusal

N = dace.symbol("N", dtype=dace.int64)


@dace.program
def grid(a: dace.float64[N, N], b: dace.float64[N, N]) -> None:
    for i, j in dace.map[0:N, 0:N]:
        b[i, j] = a[i, j] * 2.0


@dace.program
def wide(a: dace.float64[N], b: dace.float64[N]) -> None:
    for i in dace.map[0:N]:
        b[i] = a[i] * 2.0


@dace.program
def two_mm(
    a: dace.float64[N, N], b: dace.float64[N, N], c: dace.float64[N, N], d: dace.float64[N, N], e: dace.float64[N, N]
) -> None:
    c[:] = a @ b
    e[:] = c @ d


def expand_move() -> AuthoredMove:
    return AuthoredMove("expand-doall", MapExpansion, ("map_entry",), "a doall becomes one doall per dimension")


# Reproducer: apply_authored indexed rows[0] with no guard (stages review, authored.py).
def test_apply_authored_with_no_rows_is_refused() -> None:
    sdfg = grid.to_sdfg(simplify=True)

    assert apply_authored(sdfg, expand_move(), []) == "expand-doall takes 1 rows, not 0."


# Reproducer: apply_authored resolved the owner from rows[0] only (stages review, authored.py).
def test_apply_authored_across_two_sdfgs_is_refused() -> None:
    sdfg = dace.SDFG("twoowners")
    sdfg.add_array("A", [8], dace.float64)
    sdfg.add_array("B", [8], dace.float64)
    state = sdfg.add_state("s", is_start_block=True)
    (top, _) = state.add_map("top", {"i": "0:8"})
    inner = dace.SDFG("inner")
    inner.add_array("T", [8], dace.float64, transient=True)
    istate = inner.add_state("body", is_start_block=True)
    (sub, _) = istate.add_map("sub", {"i": "0:8"})
    state.add_nested_sdfg(inner, {"T"}, {"T"})
    move = AuthoredMove("pair", MapExpansion, ("map_entry", "other"), "two rows")

    refused = apply_authored(sdfg, move, [top, sub])

    assert isinstance(refused, str) and "different SDFGs" in refused


# Reproducer: matches never called can_be_applied despite its docstring (stages review, authored.py).
def test_matches_skips_sites_can_be_applied_rejects(monkeypatch: pytest.MonkeyPatch) -> None:
    sdfg = grid.to_sdfg(simplify=True)
    move = expand_move()

    assert list(matches(sdfg, move)), "the 2-D map is a site before the filter"

    monkeypatch.setattr(MapExpansion, "can_be_applied_to", classmethod(lambda cls, *a, **k: False))

    assert list(matches(sdfg, move)) == []


# Reproducer: set_default_implementations zipped the original and twin node order (stages review, expand.py); it now
# asks DaCe's choose_fast_implementation per call, so each call must get the choice made for that call.
def test_set_default_implementations_gives_each_call_the_choice_made_for_it(monkeypatch: pytest.MonkeyPatch) -> None:
    sdfg = two_mm.to_sdfg(simplify=True)
    libs = [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.LibraryNode)]
    assert len(libs) == 2, "two calls, so a choice landing on the other call shows"
    assert all(n.implementation is None and n.auto_select_implementation for n in libs)
    libs[0].label, libs[1].label = "mm_first", "mm_second"
    monkeypatch.setattr(expand_module, "choose_fast_implementation", lambda node, state, device: f"impl_{node.label}")

    expand_module.set_default_implementations(sdfg, Targets(gpu=True))

    assert [node.implementation for node in libs] == ["impl_mm_first", "impl_mm_second"]


# Reproducer: device and host implementations were told apart by two hand-rolled rules (stages review, expand.py).
def test_implementation_target_is_the_single_rule_for_devices_and_hosts() -> None:
    assert implementation_target("OpenBLAS") is Device.CPU
    assert implementation_target("pure") is None
    assert implementation_target("MPI") is None
    assert all(implementation_target(name) is Device.GPU for name in device_implementations("Gemm"))


# Reproducer: host_touched counted empty (ordering-only) memlets (stages review, finalize.py).
def test_host_touched_ignores_an_ordering_only_edge() -> None:
    sdfg = dace.SDFG("ordering")
    sdfg.add_array("x", [4], dace.float64)
    sdfg.add_array("d", [4], dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state("s", is_start_block=True)
    x = state.add_access("x")
    d = state.add_access("d")
    state.add_nedge(x, d, dace.Memlet())

    assert host_touched(sdfg, "x") is False
    assert host_touched(sdfg, "d") is False


# Reproducer: kernel_label stripped one _<n> suffix only (stages review, feedback.py).
def test_kernel_label_strips_every_split_suffix() -> None:
    assert kernel_label("extcall_doall1_0_1", {"doall1": 0}) == "doall1"
    assert kernel_label("extcall_doall1_0", {"doall1_0": 0, "doall1": 1}) == "doall1_0"
    assert kernel_label("extcall_7", {}) is None


# Reproducer: failure attribution was string surgery on the hint (stages review, feedback.py).
def test_failed_hints_name_the_row_and_last_change() -> None:
    origin = Origin("lib_blas0", "opaque library call (Gemv)", ("inline-library",))
    verdict = KernelVerdict(FpMode.STRICT_IEEE, float("inf"), False, float("inf"), "KeyError: '_out_gemv'")
    (ranked,) = hints(Evidence("extcall_lib_blas0", verdict, ""), 0.0, origin, "inline-library on lib_blas0")

    assert ranked[0] == 0
    assert ranked[1] == failed_hint("extcall_lib_blas0", "KeyError: '_out_gemv'", origin, "inline-library on lib_blas0")
    assert ranked[1].startswith("extcall_lib_blas0 (cut from lib_blas0, opaque library call (Gemv)): failed after ")
    assert len(Rank) == 7


# Reproducer: the gate timed with time_program(..., 1, False), ignoring the session GPU (stages review, gate.py).
def test_gate_names_its_reps_and_seed() -> None:
    assert (GATE_REPS, GATE_SEED) == (1, 0)


RETURNING_AFTER = """
N = dace.symbol("N")


@dace.program
def scaled(a: dace.float64[N, N], b: dace.float64[N, N]):
    for i in dace.map[0:N]:
        for j in dace.map[0:N]:
            b[i, j] = a[i, j] * 2.0
    return b
"""

RETURNING_BEFORE = """
N = dace.symbol("N")


@dace.program
def scaled(a: dace.float64[N, N], b: dace.float64[N, N]):
    for i, j in dace.map[0:N, 0:N]:
        b[i, j] = a[i, j] * 2.0
    return b
"""

EXPAND_MOVE = """
from dace.transformation.dataflow import MapExpansion

TRANSFORMATION = MapExpansion
ROWS = ("map_entry",)
TEXT = "a doall over several dimensions becomes one doall per dimension, nested"
"""


def catalogue_entry(tmp_path: Path) -> Path:
    folder = tmp_path / "expand-doall"
    folder.mkdir()
    (folder / "move.py").write_text(EXPAND_MOVE)
    return folder


# Reproducer: computes_like ignored what the programs return (stages review, gate.py).
@pytest.mark.parametrize("returned, differs", [("b", False), ("b + 1.0", True), ("b[0]", True), ("(b, a)", True)])
def test_gate_compares_what_the_move_and_after_return(tmp_path: Path, returned: str, differs: bool) -> None:
    """Reproducer (never remove): the trial dropped its return value, so every returning example failed the gate."""
    move = load_move(catalogue_entry(tmp_path))
    after = RETURNING_AFTER.replace("return b", f"return {returned}")

    failures = example_failures(move, [Example(before=RETURNING_BEFORE, after=after)], tmp_path)

    assert len(failures) == differs
    assert all("example 0" in failure and "return" in failure for failure in failures)


# Reproducer: after_fusion indexed the fuse stage with no named error (stages review, canonicalize.py).
def test_after_fusion_without_a_fuse_stage_raises_a_named_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(canonicalize_module, "stage_labels", lambda target: ["prepare", "finish"])

    with pytest.raises(RuntimeError, match="no 'fuse' stage"):
        after_fusion(Targets())


# Reproducer: move_cleanup duplicated structural_cleanup (stages review, canonicalize.py).
def test_move_cleanup_is_structural_cleanup_without_copy_forwarding(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, object] = {}
    monkeypatch.setattr(
        canonicalize_module,
        "structural_cleanup",
        lambda sdfg, forward_copies=True, normalize_bodies=True: seen.update(
            forward_copies=forward_copies, normalize_bodies=normalize_bodies
        ),
    )

    canonicalize_module.move_cleanup(dace.SDFG("x"), normalize_bodies=False)

    assert seen == {"forward_copies": False, "normalize_bodies": False}


# Reproducer: checked-name validation was duplicated (stages review, categories.py and phases.py).
def test_checked_names_refuse_unknown_names() -> None:
    with pytest.raises(ValueError, match="no move category"):
        RunSettings.model_validate({"disabled": ["nope"]})
    with pytest.raises(ValueError, match="no phase"):
        checked_phases(["nope"])
    assert RunSettings.model_validate({"disabled": [Group.ALL]}).disabled == frozenset(GROUPS)
    assert checked_phases([]) == AUTO_PHASE_ORDER
    assert checked_phases([], manual=True) == PHASE_ORDER
    assert [p.value for p in checked_phases(["scopes", "structured"])] == ["structured", "scopes"]


# Reproducer: a 0-D map got a 1-D thread block (stages review, kernel.py).
def test_with_megakernel_blocks_leaves_a_dimensionless_map_without_a_block() -> None:
    sdfg = dace.SDFG("zerod")
    sdfg.add_array("a", [1], dace.float64)
    loop = LoopRegion("loop", "loop_i < 4", "loop_i", "loop_i = 0", "loop_i = loop_i + 1")
    sdfg.add_node(loop, is_start_block=True)
    body = loop.add_state("body", is_start_block=True)
    (entry, _) = body.add_map("flat", {})
    boundary = Boundary(inputs=[], outputs=[], symbols=[], nsdfg_node=None, state=None, standalone_sdfg=sdfg)

    with_megakernel_blocks(boundary, {"loop"})

    assert not entry.map.gpu_block_size


# Reproducer: MAX_BLOCK_DIMS was defined twice (stages review, kernel.py).
def test_a_megakernel_block_of_a_four_dimensional_doall_has_the_three_dimensions_a_gpu_offers() -> None:
    sdfg = dace.SDFG("deep")
    loop = LoopRegion("loop", "i < 4", "i", "i = 0", "i = i + 1")
    sdfg.add_node(loop, is_start_block=True)
    loop.add_state("body", is_start_block=True).add_map("deep", dict.fromkeys("abcd", "0:4"))
    boundary = Boundary(inputs=[], outputs=[], symbols=[], nsdfg_node=None, state=None, standalone_sdfg=sdfg)

    blocked = with_megakernel_blocks(boundary, {"loop"}).standalone_sdfg

    (entry,) = [node for node, _ in blocked.all_nodes_recursive() if isinstance(node, nodes.MapEntry)]
    assert len(entry.map.gpu_block_size) == 3


# Reproducer: one kernel form per backend for builds and runtimes (stages review, kernel.py).
def test_each_backend_builds_and_links_through_its_one_form() -> None:
    forms = {"cpu": CPU_FORM, **{backend.value: form for backend, form in GPU_FORMS.items()}}
    assert {name: (form.build, form.runtime) for name, form in forms.items()} == {
        "cpu": (build_cpu_library, cpu_runtime_libraries),
        "cuda": (build_cuda_library, cuda_runtime_libraries),
        "hip": (build_hip_library, hip_runtime_libraries),
    }


def oracle_boundary() -> Boundary:
    sdfg = dace.SDFG("nosyms")
    sdfg.add_array("a", [4], dace.float64)
    sdfg.add_array("o", [4], dace.float64)
    return Boundary(inputs=["a"], outputs=["o"], symbols=["n"], nsdfg_node=None, state=None, standalone_sdfg=sdfg)


def oracle_prep(source: str) -> Prepared:
    return Prepared(name="k", numpy_source=source, args=("a", "o"))


def counting_oracle(monkeypatch: pytest.MonkeyPatch, seconds: float) -> list[dict[str, int]]:
    calls: list[dict[str, int]] = []

    def oracle(
        prep: object, boundary: Boundary, inputs: dict[str, np.ndarray], sizes: Any, timeout: float
    ) -> tuple[dict[str, np.ndarray], float]:
        calls.append(dict(sizes))
        return ({"o": np.zeros(4)}, seconds)

    monkeypatch.setattr(kernel_module, "bounded_oracle", oracle)
    monkeypatch.setattr(kernel_module, "make_inputs", lambda boundary, sizes, seed=0, bench=(): {})
    return calls


# Reproducer: the oracle regex missed while(True): (stages review, kernel.py).
def test_bounded_probe_sees_a_while_loop_without_a_space(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = counting_oracle(monkeypatch, 1.0)
    source = "def k(a, o):\n    while(True):\n        break\n    o[:] = a"

    probe = bounded_probe(oracle_prep(source), oracle_boundary(), {"n": 100}, {"n": 4}, full=True)

    assert len(calls) == 1, "a loop scales from the first run; the full size is not tried"
    assert probe.checked.sizes == {"n": 4}


# Reproducer: an empty symbol intersection scaled by a prod of nothing (stages review, kernel.py).
def test_bounded_probe_skips_the_full_size_oracle_without_a_scaling_symbol(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = counting_oracle(monkeypatch, 0.001)
    boundary = oracle_boundary()
    boundary = Boundary(
        inputs=boundary.inputs,
        outputs=boundary.outputs,
        symbols=[],
        nsdfg_node=None,
        state=None,
        standalone_sdfg=boundary.standalone_sdfg,
    )
    source = "def k(a, o):\n    for i in range(64):\n        o[i] = a[i]"

    probe = bounded_probe(oracle_prep(source), boundary, {"n": 64}, {"n": 4}, full=True)

    assert len(calls) == 1, "with no shared symbol the scale is meaningless; the full size is not tried"
    assert probe.checked.sizes == {"n": 4}


# Reproducer (never remove): an oracle out of time at the check sizes repaid its whole budget on every retry
# (tactics/stages/kernel.py bounded_probe, spcl/tactics#136).
def test_a_check_size_oracle_failure_is_not_repaid(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[dict[str, int]] = []

    def oracle(prep: object, boundary: Boundary, inputs: dict[str, np.ndarray], sizes: Any, timeout: float) -> Failure:
        calls.append(dict(sizes))
        return Failure(error="oracle timed out")

    monkeypatch.setattr(kernel_module, "bounded_oracle", oracle)
    monkeypatch.setattr(kernel_module, "make_inputs", lambda boundary, sizes, seed=0, bench=(): {})
    prep, boundary = oracle_prep("def k(a, o):\n    o[:] = a"), oracle_boundary()

    first = bounded_probe(prep, boundary, {"n": 100}, {"n": 4}, full=True)
    second = bounded_probe(prep, boundary, {"n": 100}, {"n": 4}, full=False, known_failure=first.unchecked)

    assert len(calls) == 1, "the retry spends no oracle budget on an oracle that already failed at check sizes"
    assert first.unchecked and second.unchecked == first.unchecked and second.oracle == {}
    verdict = measure_kernel(Path("never-built.a"), cast("KernelSource", None), second, 1, FpMode.STRICT_IEEE)
    assert verdict.unchecked == first.unchecked and not verdict.ok, "the kernel stays unchecked, never correct"


def counting_form(calls: list[dict[str, int]]) -> KernelForm:
    def measure(
        shared: Path,
        src: KernelSource,
        inputs: dict[str, np.ndarray],
        expected: Expected | None,
        sizes: Any,
        reps: int,
    ) -> KernelNumbers | Failure:
        calls.append(dict(sizes))
        if expected is None:
            return Failure(error="timed blew up")
        return KernelNumbers(md_rel=0.0, within=True, time_us=1.0)

    return KernelForm(
        language="c",
        suffix=".c",
        schedule=lambda boundary: boundary.standalone_sdfg,
        build=lambda *args: None,
        measure=measure,
        runtime=lambda compiler: [],
    )


def kernel_probe_source() -> tuple[KernelSource, Probe]:
    sdfg = dace.SDFG("k")
    boundary = Boundary(inputs=[], outputs=[], symbols=[], nsdfg_node=None, state=None, standalone_sdfg=sdfg)
    src = KernelSource(name="k", unit=Path("k.cpp"), abi_order=[], boundary=boundary, device=Device.CPU)
    workload = Workload(inputs={}, sizes={"n": 4})
    return src, Probe(timed=workload, checked=workload, oracle={})


# Reproducer: the timed probe was skipped by identity, not by sizes (stages review, kernel.py).
def test_measure_kernel_skips_the_timed_run_at_the_checked_sizes(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls: list[dict[str, int]] = []
    monkeypatch.setattr(kernel_module, "kernel_form", lambda device: counting_form(calls))
    src, same = kernel_probe_source()

    verdict = measure_kernel(tmp_path / "libk.a", src, same, 1, FpMode.STRICT_IEEE)

    assert verdict.ok and len(calls) == 1


# Reproducer: layout twins and operation checks were duplicated (stages review, layout.py).
def test_layout_operations_refuse_what_their_actions_exclude() -> None:
    program = dace.SDFG("p")
    zipped = parse_operation({"action": "zip", "arrays": ["a", "b"], "into": "z"}, "operation")
    cast_t = parse_operation({"action": "cast", "array": "t", "to": "fp32"}, "operation")

    with pytest.raises(ValueError, match="takes one of"):
        layout_operation(zipped, program)
    with pytest.raises(ValueError, match="on an internal array"):
        local_operation(cast_t)


# Reproducer: cross-space copies were detected twice (stages review, placement.py).
def test_edge_copies_lists_cross_space_edges_but_no_ordering_edge() -> None:
    sdfg = dace.SDFG("cross")
    sdfg.add_array("h", [4], dace.float64)
    sdfg.add_array("h2", [4], dace.float64)
    sdfg.add_array("d", [4], dace.float64, storage=dace.StorageType.GPU_Global)
    state = sdfg.add_state("s", is_start_block=True)
    host = state.add_access("h")
    host2 = state.add_access("h2")
    device = state.add_access("d")
    state.add_edge(host, None, device, None, dace.Memlet(data="h", subset="0:4"))
    state.add_edge(host, None, host2, None, dace.Memlet(data="h", subset="0:4"))
    state.add_nedge(host2, device, dace.Memlet())

    assert edge_copies(state) == [("h", "d")]
    assert place(sdfg, {}) == Placement(devices={}, copies=(("h", "d"),))


# Reproducer: two hand-rolled nest walks in precision (stages review, precision.py).
def test_set_precision_reaches_arrays_passed_into_nests() -> None:
    inner = dace.SDFG("inner")
    inner.add_array("t", [4], dace.float64, transient=True)
    istate = inner.add_state("body", is_start_block=True)
    task = istate.add_tasklet("neg", {"a"}, {"b"}, "b = -a")
    istate.add_edge(istate.add_read("t"), None, task, "a", Memlet(data="t", subset="0:4"))
    istate.add_edge(task, "b", istate.add_write("t"), None, Memlet(data="t", subset="0:4"))
    outer = dace.SDFG("outer")
    outer.add_array("t", [4], dace.float64, transient=True)
    ostate = outer.add_state("top", is_start_block=True)
    nested = ostate.add_nested_sdfg(inner, {"t": None}, {"t": None})
    ostate.add_edge(ostate.add_read("t"), None, nested, "t", Memlet(data="t", subset="0:4"))
    ostate.add_edge(nested, "t", ostate.add_write("t"), None, Memlet(data="t", subset="0:4"))

    assert use_refusal(outer, "t") == ""
    assert list(nested_arrays(outer, "t")) == [(inner, "t")]

    set_precision(outer, "t", Precision.FP32)

    assert outer.arrays["t"].dtype == dace.float32
    assert inner.arrays["t"].dtype == dace.float32


# Reproducer: scalar draws excluded 0 and negatives (stages review, requests.py).
def test_scalar_draws_cover_zero_and_negatives() -> None:
    float_rng = np.random.default_rng(1)
    floats = [drawn(dace.float64, {}, float_rng) for _ in range(200)]
    int_rng = np.random.default_rng(2)
    ints = [drawn(dace.int32, {}, int_rng) for _ in range(200)]

    assert any(f < 0 for f in floats) and any(i == 0 for i in ints)


# Reproducer: a degenerate regex on scalar-only programs (stages review, requests.py).
def test_pattern_key_without_names_hashes_the_code_like_a_c_pair(monkeypatch: pytest.MonkeyPatch) -> None:
    code = "float x = 2.0;"
    monkeypatch.setattr(requests_module, "named_code", lambda program, targets: (code, []))
    before = "import dace\n\n@dace.program\ndef f(a: dace.float64):\n    pass\n"
    after = "import dace\n\n@dace.program\ndef g(a: dace.float64):\n    pass\n"

    key = pattern_key(Example(before=before, after=after), Targets())

    text = f"{code}\n\x00\n{code}"
    assert key == hashlib.sha256(FLOAT_LITERAL.sub("<c>", text).encode()).hexdigest()


# Reproducer: an asymmetric None return crashed the comparison (stages review, requests.py).
def test_same_result_matches_none_only_with_none() -> None:
    assert same_result(None, None)
    assert not same_result(None, np.zeros(2))
    assert not same_result(np.zeros(2), None)
    assert same_result(np.zeros(2), np.zeros(2))


def test_same_result_compares_shapes_and_several_returns() -> None:
    """Reproducer (never remove): allclose broadcasts, so a scalar matched an array of its value."""
    assert not same_result(0.0, np.zeros(7))
    assert same_result(0.0, np.zeros(1)), "DaCe returns a scalar as an array of one element"
    assert same_result((np.zeros(2), 1.0), (np.zeros(2), np.ones(1)))
    assert not same_result((np.zeros(2),), (np.zeros(2), 1.0))


# Reproducer: named_code duplicated canonical_code (stages review, requests.py).
def test_named_code_shares_the_render_of_canonical_code() -> None:
    assert named_code(wide, Targets())[0] == canonical_code(wide, Targets())


# Reproducer: the scopes prefix and the feedback prefix were two literals (stages review, scopes.py).
def test_kernel_names_share_the_feedback_prefix() -> None:
    assert kernel_name("doall0") == "extcall_doall0"


def computed_reader() -> tuple[dace.SDFG, SDFGState, nodes.MapEntry]:
    """A top-level map reading a transient its own state computes."""
    sdfg = dace.SDFG("sinkplan")
    sdfg.add_array("c", [8], dace.float64)
    sdfg.add_array("o", [8], dace.float64)
    sdfg.add_array("t", [8], dace.float64, transient=True)
    state = sdfg.add_state("work", is_start_block=True)
    task = state.add_tasklet("double", {"a"}, {"b"}, "b = 2 * a")
    state.add_edge(state.add_read("c"), None, task, "a", Memlet(data="c", subset="0:8"))
    both = state.add_access("t")
    state.add_edge(task, "b", both, None, Memlet(data="t", subset="0:8"))
    _, entry, _ = state.add_mapped_tasklet(
        "m",
        {"i": "0:8"},
        {"x": Memlet(data="t", subset="0:8")},
        "y = x",
        {"y": Memlet(data="o", subset="0:8")},
        input_nodes={"t": both},
        output_nodes={"o": state.add_write("o")},
        external_edges=True,
    )
    return sdfg, state, entry


# Reproducer: plan mixed statement search with conflict checks (stages review, sinking.py).
def test_plan_map_sinks_statements_and_plan_loop_refuses_no_container() -> None:
    _, state, entry = computed_reader()
    loop_sdfg = dace.SDFG("sinkloop")
    pre = loop_sdfg.add_state("pre", is_start_block=True)
    loop = LoopRegion("lp", "i < 4", "i", "i = 0", "i = i + 1")
    loop_sdfg.add_node(loop, is_start_block=False)
    loop_sdfg.add_edge(pre, loop, InterstateEdge())

    planned = plan_map(state, entry, "t")

    assert isinstance(planned, SinkPlan) and planned.computed == {"t"} and planned.inputs == {"c"}
    assert plan_loop(loop, "missing") == "missing is no container of sinkloop."


# Reproducer: error verdicts reported correct=False against the docstring (stages review, performance.py).
def test_an_error_verdict_is_not_reported_as_an_incorrect_kernel() -> None:
    verdict = KernelVerdict(FpMode.STRICT_IEEE, float("inf"), False, float("inf"), "boom")
    (reported,) = kernel_reports([Evidence("extcall_0", verdict, "")], {"extcall_0": Device.CPU})

    assert reported.correct is None and reported.time_us is None


# Reproducer: a refused transfer analysis totalled 0 traffic (stages review, performance.py).
def test_refused_transfers_leave_the_total_unknown_not_zero() -> None:
    sdfg = dace.SDFG("x")

    reported = offload_report(sdfg, {"extcall_0": Device.CPU}, None, {})

    assert reported.transfers is None and reported.transfer_bytes is None


# Reproducer: array_bytes was forked from the build (stages review, performance.py).
def test_scalar_bytes_still_come_from_the_descriptor() -> None:
    sdfg = dace.SDFG("s")
    sdfg.add_scalar("s", dace.float64, transient=False)

    assert array_bytes(sdfg, "s", {}) == 8
    assert array_bytes(sdfg, "missing", {}) is None


# Reproducer: vectorize caught CRASHES on the trial (stages review, vectorize.py).
def test_vectorize_refusal_propagates_non_vectorizer_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args: Any, **kwargs: Any) -> NoReturn:
        raise RuntimeError("boom")

    monkeypatch.setattr(vectorize_module, "VectorizeMap", boom)
    config = vectorize_config("auto", [8])
    assert not isinstance(config, str)
    sdfg = wide.to_sdfg(simplify=True)
    (state,) = sdfg.states()
    (entry,) = [n for n in state.nodes() if isinstance(n, nodes.MapEntry)]

    with pytest.raises(RuntimeError, match="boom"):
        vectorize_refusal(state, entry, config)


# Reproducer: vectorize refusals stay refusals (stages review, vectorize.py).
def test_vectorize_refusal_keeps_narrow_refusals(monkeypatch: pytest.MonkeyPatch) -> None:
    def nope(*args: Any, **kwargs: Any) -> NoReturn:
        raise ValueError("nope")

    monkeypatch.setattr(vectorize_module, "VectorizeMap", nope)
    config = vectorize_config("auto", [8])
    assert not isinstance(config, str)
    sdfg = wide.to_sdfg(simplify=True)
    (state,) = sdfg.states()
    (entry,) = [n for n in state.nodes() if isinstance(n, nodes.MapEntry)]

    refused = vectorize_refusal(state, entry, config)

    assert refused is not None and "blocked by VectorizeMap" in refused and "nope" in refused
