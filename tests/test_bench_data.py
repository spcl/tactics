# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""bench_data: the bench's inputs and reference outputs, named as the generated program names them."""

from typing import Never

import hpcagent_bench.numerical_oracle as oracle_mod
import pytest
from helpers import corpus_kernel
from hpcagent_bench.plugin_api import ReferenceUnavailable

from tactics.bench_data import (
    KERNELBENCH_DIR_KEY,
    Setup,
    bench_data,
    check_data,
    keep_check_rung,
    session_preset,
    size_rung,
)
from tactics.server import started_session
from tactics.session import Codegen


def test_a_renamed_argument_reaches_the_program_by_its_new_name() -> None:
    """graupel_substep_sedimentation's generator renames ``frac`` to ``__frac``; under the old name the program ran
    on zeros."""
    assert corpus_kernel("graupel_substep_sedimentation").renames() == {"frac": "__frac"}
    inputs, reference = bench_data(
        Setup(kernel="graupel_substep_sedimentation", preset="S", datatype="float64", gpu=False)
    )
    assert "__frac" in inputs and "frac" not in inputs
    assert inputs["__frac"].any(), "the bench's fractions, not zeros"
    assert reference is not None and set(reference.outputs) == {"G", "fl", "prec", "q"}


def test_the_reference_carries_the_bench_rule_for_every_output() -> None:
    """The program is graded as the judge grades it: every output has an accumulation length under its bench name."""
    _, reference = bench_data(Setup(kernel="graupel_substep_sedimentation", preset="S", datatype="float64", gpu=False))
    assert reference is not None and reference.rule is not None
    rule = reference.rule
    assert set(rule.bench_names) == set(reference.outputs)
    assert {rule.bench_names[name] for name in reference.outputs} <= set(rule.lengths)
    assert all(length > 0 for length in rule.lengths.values()) and rule.eps_acc > 0.0


def test_a_kernel_without_renames_keeps_its_names() -> None:
    assert corpus_kernel("tsvc_2_s231").renames() == {}


# Reproducer (never remove): a kernel without the bench's reference fell back to its NumPy function, then ran with
# its outputs unchecked; a missing reference now raises and names the setting that points at one.
def test_a_missing_kernelbench_reference_raises_and_names_the_setting_that_points_at_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_submodule(spec: object, data: object) -> Never:
        raise ReferenceUnavailable("torch reference: not in the KernelBench submodule at /site-packages")

    monkeypatch.setattr(oracle_mod, "compiled_reference", no_submodule)

    with pytest.raises(ReferenceUnavailable, match=KERNELBENCH_DIR_KEY):
        bench_data(Setup(kernel="conv3d_gn_mean", preset="S", datatype="float64", gpu=False))


# Reproducer (never remove): every apply_moves batch ran the bench's reference again at the check rung, because its
# check bundle was keyed on the program version that every batch moves forward
def test_the_check_reference_is_computed_once_per_session(monkeypatch: pytest.MonkeyPatch) -> None:
    runs: list[object] = []

    def counted(spec: object, data: object) -> dict[str, object]:
        runs.append(spec)
        return {}

    monkeypatch.setattr(oracle_mod, "compiled_reference", counted)
    setup = Setup(kernel="tsvc_2_s000", preset="S", datatype="float64", gpu=False)
    session = started_session(setup, codegen=Codegen.FIRST)
    first = check_data(setup, session)
    session.program_version += 1  # what an applied batch does

    second = check_data(setup, session)

    assert len(runs) == 1
    assert second.reference is first.reference and second.sizes == first.sizes


def test_a_fuzzed_token_runs_a_session_on_its_rung() -> None:
    """A judge on ``XL+fuzz`` hands the token to the reference flavor and ``fuzzed`` to the agent's route."""
    assert [size_rung(token) for token in ("S", "M+fuzz", "XL+fuzz", "fuzzed")] == ["S", "M", "XL", "XL"]


# Reproducer: an L+fuzz judge started every Tactics session at XL and OOMed on a Mac (T48-34, jacobi_1d, f58cc92)
def test_a_session_of_a_fuzzed_judge_keeps_the_anchor_rung() -> None:
    """``resolve_preset("L+fuzz")`` leaves ``fuzzed`` and moves L into ``fuzz.anchor``; the session's token must
    carry L, since the spawned session process does not see that override."""
    from hpcagent_bench import config, fuzz
    from hpcagent_bench.categories import Preset
    from hpcagent_bench.spec import resolve_preset

    try:
        resolved = resolve_preset("L+fuzz")
        assert resolved is Preset.FUZZED
        assert session_preset(resolved.text) == "L+fuzz"
        assert size_rung(session_preset(resolved.text)) == "L"
        assert size_rung(session_preset(resolve_preset("XL+fuzz").text)) == "XL"
        assert [session_preset(kept) for kept in ("S", "M+fuzz", "XL")] == ["S", "M+fuzz", "XL"]
    finally:
        config.clear_override("fuzz.anchor")
        config.clear_override(fuzz.PRESET_SEED_KEY)


# Reproducer (never remove): a float32 judge got a session on the float64 program, and only finalize failed, in g++.
def test_a_kernel_graded_in_another_datatype_starts_no_session() -> None:
    setup = Setup(kernel="gemm", preset="S", datatype="float32", gpu=False)

    with pytest.raises(LookupError, match="grades 'gemm' in float32, and Tactics starts from its float64 program"):
        started_session(setup, codegen=Codegen.FIRST)


def test_the_check_sizes_are_those_of_the_check_data() -> None:
    """Reproducer (never remove): the preset's nominal nnz won over the matrix's own in the check sizes, so the kept
    CSR arrays did not fit them (spmv: 65536 against 65516)."""
    setup = Setup(kernel="spmv", preset="M", datatype="float64", gpu=False)
    session = started_session(setup, Codegen.FIRST)

    keep_check_rung(setup, session)

    (kept,) = session.bench_inputs.values()
    assert session.check_sizes is not None
    assert (session.check_sizes["nnz"],) == kept["A_indices"].shape


def test_a_complex_scalar_of_the_bench_reaches_the_program(monkeypatch: pytest.MonkeyPatch) -> None:
    from hpcagent_bench.frameworks.benchmark import Benchmark

    drawn = Benchmark.get_data
    monkeypatch.setattr(Benchmark, "get_data", lambda self, **kw: {**drawn(self, **kw), "shift": 1.0 + 2.0j})
    monkeypatch.setattr("hpcagent_bench.numerical_oracle.compiled_reference", lambda spec, data: {})

    inputs, _ = bench_data(Setup(kernel="tsvc_2_s000", preset="S", datatype="float64", gpu=False))

    assert inputs["shift"] == 1.0 + 2.0j
