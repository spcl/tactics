# Copyright 2021 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""tactics.replay: label-free picks, the script guard rails, the s231 reference at preset S, the Markdown splice."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Never, cast

import pytest
from dace.sdfg.state import LoopRegion
from helpers import applied_move, one_kernel_session, s231_session
from hpcagent_bench.flags import openmp_launch_env

from tactics import session as session_module
from tactics.answer_models import Move, MoveResult
from tactics.corpus.bench import corpus_kernel, preset_sizes
from tactics.paths import REPO_ROOT
from tactics.records import MoveStatus
from tactics.replay import (
    DIRTY_SUFFIX,
    REPLAYED,
    AppliedMove,
    Context,
    ReplayError,
    Script,
    VariantRecord,
    distribution_commit,
    load_solution,
    main,
    markdown,
    markers,
    openmp_env,
    pins,
    replay_started,
    run_variant,
    short,
    splice,
    started,
    with_speedups,
)
from tactics.session import Session
from tactics.stages.canonicalize import Targets
from tactics.stages.categories import MoveName
from tactics_bench import solution_paths

# CI does not replay a solution with CI_SKIP, which says why
SOLUTIONS = [path for path in solution_paths() if not load_solution(path).ci_skip]
S231 = REPO_ROOT / "reference_solutions" / "tsvc_2_s231.py"
#: Where CI replays every solution: correctness only, so the smallest preset on one CPU thread.
CI_CONTEXT = Context("cpu", 1, "S")
#: DaCe warns of a possible index -1 here: the kernel reads ``s[k - 1]`` only where ``k != 0``, and the range DaCe merges
#: over the levels leaves that guard out.
GUARDED_READ = pytest.mark.filterwarnings(
    r"ignore:Potential negative out-of-bounds memlet subset. .*\(s\(dyn\) \[-1.NLEV, :UserWarning:dace\."
)
#: The solutions as test cases, with the one warning ``fuse_physics_into_scan`` is known to raise.
SOLUTION_CASES = [
    pytest.param(path, id=path.stem, marks=[GUARDED_READ] if path.stem == "fuse_physics_into_scan" else [])
    for path in SOLUTIONS
]
#: Timed calls per variant in the end-to-end test; the time is not asserted.
QUICK_REPS = 1


def top_loops(session: Session) -> list[LoopRegion]:
    return [block for block in session.sdfg.nodes() if isinstance(block, LoopRegion)]


def test_context_parse_round_trip() -> None:
    ctx = Context.parse("cpu:72:M")
    assert ctx == Context("cpu", 72, "M")
    assert Context.parse(ctx.spelling) == ctx
    assert ctx.key == "cpu-72-M"
    with pytest.raises(ValueError):
        Context.parse("tpu:1:M")


def test_the_command_line_takes_a_solutions_configurations(tmp_path: Path) -> None:
    # Reproducer (never remove): python -m tactics.replay refused every solution, since its Context came from
    # tactics.replay and the check used the one of __main__.
    solution = tmp_path / "unknown.py"
    solution.write_text(
        "from tactics.replay import Context\n"
        'KERNEL = "no_such_kernel"\n'
        'CONFIGS = (Context("cpu", 1, "S"),)\n'
        "def solve(script, ctx): ...\n"
    )

    ran = subprocess.run([sys.executable, "-m", "tactics.replay", str(solution)], capture_output=True, text=True)

    assert ran.returncode != 0
    assert "no_such_kernel" in ran.stderr.splitlines()[-1], ran.stderr


def test_pick_finds_the_one_interchange() -> None:
    session = s231_session()
    move = Script(session).pick("interchange-for-doall", reads=["bb"], writes=["aa"])
    assert move.kind == "interchange-for-doall"
    assert set(move.labels) <= set(session.row_index())
    assert len(move.labels) == 2


def test_pick_refuses_a_filter_nothing_matches() -> None:
    script = Script(s231_session())
    with pytest.raises(ReplayError, match="no move of interchange-for-doall"):
        script.pick("interchange-for-doall", writes=["bb"])


def test_apply_refuses_a_move_whose_rows_a_move_retired() -> None:
    script = Script(s231_session())
    move = script.pick("interchange-for-doall")
    script.apply(move)
    with pytest.raises(ReplayError, match="not_found"):
        script.apply(move)
    assert [m.kind for m in script.applied] == ["interchange-for-doall"]


def test_apply_after_finish_is_refused() -> None:
    script = Script(s231_session())
    move = script.pick("interchange-for-doall")
    script.finish()
    with pytest.raises(ReplayError, match="after finish"):
        script.apply(move)


def test_s231_reference_puts_the_loop_inside_the_map() -> None:
    solution = load_solution(S231)
    assert solution.kernel == "tsvc_2_s231"
    session = s231_session()
    assert top_loops(session), "stage 1 leaves for j { map i } on the CPU"
    reference = Script(session.trial())
    solution.solve(reference, Context("cpu", 72, "S"))
    reference.finish()
    assert [m.kind for m in reference.applied] == ["interchange-for-doall"]
    assert not top_loops(reference.session), "the j loop moved into the map"


def column_scan_script() -> Script:
    kernel = corpus_kernel("column_scan_nlev_nproma")
    assert kernel is not None
    session = Session(kernel.to_sdfg(), Targets(gpu=False), sizes=preset_sizes(kernel, "S"))
    session.canonicalize()
    return Script(session)


def test_scope_refuses_a_filter_nothing_matches() -> None:
    script = column_scan_script()
    script.defaults()
    with pytest.raises(ReplayError, match="no top-level block"):
        script.scope(writes=["no_such_container"])


@pytest.mark.integration
# icon_aes_graupel runs stage 2 three times after a long canonicalization: 850-900 s on a CI runner, so the
# suite-wide 900 s cut it off mid-run (run 45573051650); 1800 s still catches a hang
@pytest.mark.timeout(1800)
@pytest.mark.parametrize("path", SOLUTION_CASES)
def test_every_solution_replays_correctly_and_rolls_back_to_the_canonical_program(
    path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every reference solution still applies on these pins, and every variant matches the oracle at preset S. Rolling
    back every change the solution made, one ``rollback`` at a time, gives back the canonical program and its tree;
    halfway back, the program is a valid SDFG. One test for both, as starting a big kernel costs minutes."""
    solution = load_solution(path)
    monkeypatch.setattr(session_module, "UNDO_DEPTH", 10_000)  # every change of the solution stays in reach
    canonical = started(solution, CI_CONTEXT)

    report = replay_started(solution, CI_CONTEXT, canonical, reps=QUICK_REPS)

    names = [v.name for v in report.variants]
    assert names == ["baseline", "reference"]
    for variant in report.variants:
        assert variant.error == "" and variant.correct is True, variant
        assert variant.time_ms is not None and variant.speedup is not None
    assert report.variants[0].speedup == pytest.approx(1.0)
    assert set(report.pins) == {"tactics", "dace", "hpcagent_bench"}
    assert markdown([report]).count("| cpu, 1 thread(s), preset S |") == len(names)

    sut = canonical[0].trial()
    before = (sut.sdfg.hash_sdfg(), sut.describe())
    solution.solve(Script(sut), CI_CONTEXT)
    changes = len(sut.history)
    halfway = [sut.apply_move(MoveName.ROLLBACK, []) for _ in range(changes // 2)]
    sut.sdfg.validate()
    rest = [sut.apply_move(MoveName.ROLLBACK, []) for _ in range(changes - changes // 2)]

    assert all(result.status is MoveStatus.APPLIED for result in halfway + rest)
    assert (sut.sdfg.hash_sdfg(), sut.describe()) == before
    assert sut.history == []


def test_every_solution_names_its_file_and_a_bench_kernel() -> None:
    for path in solution_paths():
        kernel = load_solution(path).kernel
        assert path.stem == kernel, f"{path.name} solves {kernel}"
        assert corpus_kernel(kernel) is not None, f"{kernel} is no bench kernel"


def test_splice_replaces_only_its_kernels_section() -> None:
    begin, end = markers("tsvc_2_s231")
    other_begin, other_end = markers("tsvc_2_s233")
    doc = f"# solutions\n\n{begin}\nold table\n{end}\n\n{other_begin}\nkept\n{other_end}\n"
    out = splice(doc, "tsvc_2_s231", "new table\n")
    assert "old table" not in out and "new table" in out and "kept" in out
    assert splice(out, "tsvc_2_s231", "new table\n") == out
    assert splice("# solutions\n", "tsvc_2_s231", "t\n") == f"# solutions\n\n{begin}\nt\n{end}\n"


def test_openmp_env_carries_the_bench_launch_env() -> None:
    env = openmp_env(Context("cpu", 72, "M"))
    assert env["OMP_NUM_THREADS"] == "72" and env["OMP_PROC_BIND"] == "close"
    assert openmp_launch_env().items() <= env.items()


# Reproducer: Script.apply dropped Move.lanes (with block, depth, at, fp_mode, dtype), so replaying a listed
# vectorize-doall passed lanes=() and was refused (tactics/replay.py AppliedMove).
def test_apply_replays_a_vectorize_move_with_its_lanes() -> None:
    script = Script(s231_session())
    move = script.pick("vectorize-doall", reads=["bb"], writes=["aa"])

    assert move.lanes == (8,)
    done = script.apply(move)

    assert done.lanes == (8,)
    assert script.applied == [done]


def test_every_move_field_replays() -> None:
    assert set(Move.model_fields) == set(AppliedMove.model_fields) - {"reason"}


# Reproducer: REPLAYED hand-mirrored AppliedMove and drifted (tactics/replay.py REPLAYED).
def test_replayed_fields_are_move_fields_without_current() -> None:
    assert REPLAYED == set(Move.model_fields) - {"current"}
    assert set(AppliedMove.model_fields) - {"reason"} == set(Move.model_fields)


# Reproducer: int() escaped Context.parse with the literal's message (tactics/replay.py Context.parse).
def test_a_config_with_non_integer_threads_says_so() -> None:
    with pytest.raises(ValueError, match="threads"):
        Context.parse("cpu:x:M")
    assert Context.parse("cpu:72:M") == Context("cpu", 72, "M")


# Reproducer: short() kept a dirty SHA whole (tactics/replay.py short).
def test_short_strips_the_dirty_suffix_before_cutting() -> None:
    assert short("a" * 40 + DIRTY_SUFFIX) == "a" * 9
    assert short("a" * 40) == "a" * 9
    assert short("v1.2" + DIRTY_SUFFIX) == "v1.2" + DIRTY_SUFFIX


# Reproducer: a trial that fails to copy escaped run_variant instead of becoming its record
# (tactics/replay.py run_variant).
def test_a_trial_that_fails_to_copy_is_the_variants_record() -> None:
    from tactics.replay import run_variant

    class UncopyableStub(Session):
        def __init__(self) -> None:
            pass

        def trial(self, sizes: object = None) -> Session:
            raise RuntimeError("no copy")

    record = run_variant(
        UncopyableStub(),
        Context("cpu", 1, "S"),
        "reference",
        lambda script, ctx: None,
        ({}, None),
        1,
    )
    assert record.error == "RuntimeError: no copy" and record.moves == ()


def make_variant(time_ms: float | None) -> VariantRecord:
    return VariantRecord(name="reference", time_ms=time_ms)


# Reproducer: with_speedups divided by a possibly-None time (tactics/replay.py with_speedups).
def test_with_speedups_leaves_unmeasured_variants_alone() -> None:
    assert with_speedups([make_variant(2.0), make_variant(1.0)])[1].speedup == pytest.approx(2.0)
    assert with_speedups([make_variant(None), make_variant(1.0)])[1].speedup is None
    assert with_speedups([make_variant(2.0), make_variant(None)])[1].speedup is None
    assert with_speedups([make_variant(None), make_variant(None)])[0].speedup is None


# Reproducer: max() over an empty config list failed with a bare ValueError (tactics/replay.py main).
def test_main_without_configs_is_a_usage_error(tmp_path: Path) -> None:
    solution = tmp_path / "no_configs.py"
    solution.write_text('KERNEL = "tsvc_2_s231"\nCONFIGS = []\ndef solve(script, ctx):\n    return None\n')
    assert main([str(solution)]) == 2


# Reproducer: a solution's KERNEL reached the filesystem unchecked (tactics/replay.py load_solution).
def test_load_solution_rejects_kernel_paths(tmp_path: Path) -> None:
    traversal = tmp_path / "traversal.py"
    traversal.write_text('KERNEL = "../evil"\nCONFIGS = []\ndef solve(script, ctx):\n    return None\n')
    with pytest.raises(ImportError, match="not a kernel name"):
        load_solution(traversal)
    empty = tmp_path / "empty.py"
    empty.write_text('KERNEL = ""\nCONFIGS = []\ndef solve(script, ctx):\n    return None\n')
    with pytest.raises(ImportError, match="not a kernel name"):
        load_solution(empty)


def test_a_replay_report_names_the_dace_it_ran_on() -> None:
    """Reproducer (never remove): the distribution is dace-extended, so every report said dace was not installed."""
    assert pins()["dace"] == distribution_commit("dace-extended") != "not installed"


def test_a_script_applies_a_move_in_the_kernel_it_was_picked_from() -> None:
    """Reproducer (never remove): Script.apply sent its own scope argument (None), not the picked move's."""
    sent: list[dict[str, Any]] = []

    def apply_move(**arguments: Any) -> MoveResult:
        sent.append(arguments)
        return applied_move()

    script = Script(cast(Any, SimpleNamespace(apply_move=apply_move)), finished=True)
    script.apply(Move(kind="tile-doall", labels=("doall0",), scope="kernel_0"))

    assert [arguments["scope"] for arguments in sent] == ["kernel_0"]


def test_a_variant_that_raises_is_recorded_and_the_replay_goes_on(tmp_path: Path) -> None:
    session, _ = one_kernel_session(tmp_path, 64)

    def broken(script: object, ctx: object) -> Never:
        raise ValueError("no such schedule")

    record = run_variant(session, Context("cpu", 1, "S"), "broken", broken, ({}, None), 1)

    assert record.error == "ValueError: no such schedule" and record.time_ms is None
