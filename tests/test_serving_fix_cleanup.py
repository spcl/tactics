# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""Serving-loop and review-cleanup regressions: one reproducer per fix of the batched review pass."""

from __future__ import annotations

import json
import signal
from concurrent.futures import ThreadPoolExecutor
from http import HTTPStatus
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import Any, cast

import dace
import pytest
from dace.sdfg.state import LoopRegion
from hpcagent_agent.plugins import Plugin

from tactics import server
from tactics.answer_models import (
    BatchResult,
    BatchStatus,
    Move,
    MoveResult,
    PhaseStep,
    Restored,
    StepStatus,
    TunedValue,
    TunedValueStatus,
    TuneResult,
)
from tactics.bench_data import Setup, keep_check_rung
from tactics.pass_phase import apply_pass_move, view_ir
from tactics.paths import REPO_ROOT
from tactics.plugin_record import LoggedCall, episode_record, keep_capped
from tactics.records import KernelStatus, MoveStatus, Refusal
from tactics.replay import (
    DIRTY_SUFFIX,
    REPLAYED,
    AppliedMove,
    Context,
    Script,
    VariantRecord,
    distribution_commit,
    load_solution,
    main,
    pins,
    short,
    with_speedups,
)
from tactics.run_settings import RunSettings
from tactics.server import (
    CALLS,
    TOOL_DATA,
    TOOL_PHASES,
    Reply,
    applied,
    apply_moves_refusal,
    may_have_changed,
    needs_data,
    phase_refusal,
    run_defaults_refusal,
    serve,
    stale_check,
    started_session,
    timed_call,
    wants_check,
)
from tactics.session import Codegen, KernelFocus, KernelOutcome, PlaceResult, Session
from tactics.stages.finalize import Final
from tactics.stages.moves import ROLLBACK
from tactics.stages.phases import PhaseName
from tactics.stages.schedule import SyncMode
from tactics.tune import forget_stopped_verdicts
from tactics.wire import TOOLS as wire_tools
from tactics.wire import GotoPhase, VerifyMode, WriteKernel


def applied_move() -> MoveResult:
    return MoveResult(status=MoveStatus.APPLIED, kind="doall-fusion", labels=("doall0", "doall1"), reason="MapFission")


# Reproducer: applied() defaulted unknown result types to APPLIED (tactics/server.py applied).
def test_applied_ignores_results_that_changed_nothing() -> None:
    assert may_have_changed(applied_move())
    assert may_have_changed(PlaceResult(status=MoveStatus.APPLIED))
    assert may_have_changed(KernelOutcome(kernel="k0", status=KernelStatus.OK))
    assert may_have_changed(KernelOutcome(kernel="k0", status=KernelStatus.UNCHECKED))
    assert may_have_changed(PhaseStep(status=StepStatus.MOVED, phase="structured"))
    assert may_have_changed(BatchResult(status=BatchStatus.APPLIED, results=()))
    assert not may_have_changed(
        MoveResult(status=MoveStatus.ILLEGAL, kind="fuse", labels=(), reason="no", refusal=Refusal.DEPENDENCE)
    )
    assert not may_have_changed(KernelOutcome(kernel="k0", status=KernelStatus.REFUSED, reason="no"))
    assert not may_have_changed(PhaseStep(status=StepStatus.REFUSED, phase="structured", reason="no"))
    assert not may_have_changed(BatchResult(status=BatchStatus.REFUSED, reason="no"))
    assert not may_have_changed("a tree")
    assert not may_have_changed(None)
    assert not may_have_changed([applied_move()])
    assert may_have_changed(TuneResult(kind="tile-doall", labels=(), values=[]))
    assert may_have_changed(Restored(fastest_us=1.0, now_us=2.0, rolled_back=0))
    assert applied("view_tree", Reply(result=applied_move()))
    assert not applied("view_tree", Reply(result=applied_move(), error="ValueError: gone"))
    assert not applied("view_tree", Reply(result="a tree"))
    assert applied("view_tree", Reply(result=KernelFocus(kernel="kernel_0", files={}, read_only=())))


# Reproducer: a dozen one-line CALLS forwarders hid the session calls they wrap (tactics/server.py CALLS).
def test_calls_point_at_the_session_calls() -> None:
    assert CALLS["view_ir"] is view_ir
    assert CALLS["apply_pass_move"] is apply_pass_move


# Reproducer: the verify gate was spelled out twice and drifted (tactics/server.py needs_data/serve).
def test_wants_check_is_the_one_verify_gate() -> None:
    assert wants_check("apply_moves", {}, True)
    assert wants_check("apply_moves", {"verify": "batch"}, True)
    assert wants_check("apply_moves", {"verify": "each"}, True)
    assert not wants_check("apply_moves", {"verify": "none"}, True)
    assert not wants_check("apply_moves", {}, False)
    assert not wants_check("list_moves", {}, True)
    assert not wants_check("finalize", {}, True)
    assert wants_check("apply_schedule_move", {"kind": "insert-sync"}, True)
    # Reproducer (never remove): a rollback loaded the check data first, and failed where no reference could be built.
    assert not wants_check("apply_schedule_move", {"kind": ROLLBACK}, True)
    assert needs_data("apply_moves", {}, True)
    assert not needs_data("apply_moves", {"verify": "none"}, True)


# Reproducer: TIMED/MEASURING/TAKES_DATA were re-encoded by hand (tactics/server.py TOOL_DATA).
def test_tool_traits_derive_the_measuring_sets() -> None:
    assert {tool for tool, traits in TOOL_DATA.items() if "timed" in traits} == {
        "write_kernel",
        "get_performance",
    }
    assert {tool for tool, traits in TOOL_DATA.items() if "measuring" in traits} == {
        "write_kernel",
        "get_performance",
        "finalize",
        "tune_move",
        "apply_moves",
        "time_kernel",
        "apply_schedule_move",
    }
    assert {tool for tool, traits in TOOL_DATA.items() if "takes_data" in traits} == {"tune_move"}
    assert needs_data("time_kernel", {}, True), "time_kernel measures on the bench's data the session keeps"
    assert "apply_moves" not in {
        tool for tool, traits in TOOL_DATA.items() if "timed" in traits or "takes_data" in traits
    }


class ProgramStub(Session):
    """The least a check bundle keys on: the session's program clock."""

    def __init__(self, version: int) -> None:
        self.program_version = version


# Reproducer: a verify-batch after a retreat reused the check sizes of the program before it
# (tactics/server.py serve).
def test_stale_check_rebuilds_once_the_program_changed() -> None:
    staying = ProgramStub(7)
    assert stale_check(None, staying, None)
    assert stale_check(None, staying, 7)
    assert not stale_check(cast("Any", object()), staying, 7)
    assert stale_check(cast("Any", object()), staying, 8)
    assert stale_check(cast("Any", object()), ProgramStub(0), 8)


# Reproducer: two batches naming the same kind and labels shared one check bundle although the
# program changed between them (tactics/server.py stale_check keyed on the change's name).
def test_stale_check_rebuilds_when_only_the_parameters_changed() -> None:
    before = ProgramStub(3)
    after = ProgramStub(4)
    assert stale_check(cast("Any", object()), after, 3)


# Reproducer: a checkpoint restored a timeout verdict forget_stopped_verdicts had dropped, so the
# next measurement read the timeout instead of re-measuring (tactics/tune.py forget_stopped_verdicts).
def test_forget_clears_timeout_verdicts_in_checkpoints_too() -> None:
    def timed_out() -> Any:
        return SimpleNamespace(verdict=SimpleNamespace(error="timeout after 10s (runaway kernel)", timeout_s=10.0))

    live = {"k": timed_out()}
    kept = {"k": timed_out()}
    session = cast("Session", SimpleNamespace(builds=live, first_builds={}, history=[SimpleNamespace(builds=kept)]))
    forget_stopped_verdicts(session, 10)

    assert live["k"].verdict is None
    assert kept["k"].verdict is None


# Reproducer: assert vanished under python -O left a TypeError where the caller reads a LookupError
# (tactics/server.py timed_call).
def test_a_timed_call_without_its_data_is_a_lookup_error() -> None:
    session = cast("Session", None)
    with pytest.raises(LookupError, match="tune_move measures"):
        timed_call(session, "tune_move", {}, None)
    with pytest.raises(LookupError, match="get_performance is timed"):
        timed_call(session, "get_performance", {}, None)


# Reproducer: TOOL_PHASES restated the wire table's phases (tactics/server.py TOOL_PHASES).
def test_tool_phases_come_from_the_wire_table() -> None:
    assert TOOL_PHASES == {name: tool.phases for name, tool in wire_tools.items() if tool.phases}
    assert TOOL_PHASES == {
        "list_moves": frozenset({PhaseName.STRUCTURED, PhaseName.SCOPED}),
        "apply_move": frozenset({PhaseName.STRUCTURED, PhaseName.SCOPED}),
        "apply_moves": frozenset({PhaseName.STRUCTURED, PhaseName.SCOPED}),
        "tune_move": frozenset({PhaseName.STRUCTURED, PhaseName.SCOPED}),
        "run_defaults": frozenset({PhaseName.STRUCTURED, PhaseName.SCOPES}),
        "set_scope": frozenset({PhaseName.SCOPES}),
        "unset_scope": frozenset({PhaseName.SCOPES}),
        "list_scope_moves": frozenset({PhaseName.SCOPES}),
        "apply_scope_move": frozenset({PhaseName.SCOPES}),
        "finalize_scope": frozenset({PhaseName.SCOPES}),
        "list_schedule_moves": frozenset({PhaseName.SCHEDULE}),
        "apply_schedule_move": frozenset({PhaseName.SCHEDULE}),
        "list_kernels": frozenset({PhaseName.KERNELS}),
        "focus_kernel": frozenset({PhaseName.KERNELS}),
        "write_kernel": frozenset({PhaseName.KERNELS}),
        "time_kernel": frozenset({PhaseName.KERNELS}),
        "done_kernel": frozenset({PhaseName.KERNELS}),
    }


def structured_session() -> Session:
    import dace
    from dace.sdfg import nodes

    N = dace.symbol("N", dtype=dace.int64)

    @dace.program
    def three_stages(A: dace.float64[N], C: dace.float64[N]) -> None:
        T = dace.define_local([N], dtype=dace.float64)
        for i in dace.map[0:N]:
            T[i] = A[i] + 1.0
        for i in dace.map[0:N]:
            C[i] = T[i] * 2.0

    session = Session(three_stages.to_sdfg(simplify=True))
    session.canonicalize()
    session.enter_first_phase()
    assert any(isinstance(obj, nodes.MapEntry) for _, (obj, _) in session.row_index().items())
    return session


# Reproducer: phase_refusal grew past review shape with its batch and stage branches inline
# (tactics/server.py apply_moves_refusal/run_defaults_refusal).
def test_the_phase_helpers_refuse_batches_stages_and_scopes() -> None:
    session = structured_session()
    assert "phase scopes" in str(phase_refusal(session, "set_scope", {"labels": ["doall0"]}))
    assert "scoped" in str(phase_refusal(session, "list_moves", {"scope": "anything"}))
    assert "a stage of the phase scopes" in str(run_defaults_refusal(session, "placement"))
    assert run_defaults_refusal(session, "moves") is None
    assert "not a stage" in str(run_defaults_refusal(session, "round"))
    assert apply_moves_refusal(session, [{"kind": "doall-fusion", "labels": ["doall0"]}]) is None
    scoped = apply_moves_refusal(session, [{"kind": "tile-doall", "labels": ["doall0"], "scope": "k0"}])
    assert str(scoped).startswith("move 0: ")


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


# Reproducer: the two wire copies drifted apart before (tactics/wire.py, plugin/tactics/wire.py); the plugin now
# reads the one table.
def test_the_plugin_reads_the_same_wire_table(tactics_plugin: tuple[Plugin, ...]) -> None:
    from hpcagent_bench_plugins.tactics.routes import tactics as route

    assert route.TOOLS is wire_tools
    assert not (REPO_ROOT / "plugin" / "tactics" / "wire.py").exists()


# Reproducer: GotoPhase took any string and refused it at the session (tactics/wire.py GotoPhase).
def test_goto_phase_validates_its_phase() -> None:
    from pydantic import ValidationError

    assert GotoPhase.model_validate({"phase": "scopes"}).phase == "scopes"
    assert GotoPhase.model_validate({"phase": "kernels"}).phase == "kernels"
    with pytest.raises(ValidationError):
        GotoPhase.model_validate({"phase": "sideways"})


# Reproducer: the journal's write_kernel checked:False had no wire spelling (plugin/tactics/routes/tactics.py).
def test_write_kernel_spells_the_repeats_unchecked_build() -> None:
    call = {"files": {"k0.cpp": "void k0() {}"}, "checked": False}
    assert WriteKernel.model_validate(call).model_dump(exclude_unset=True).get("checked") is not True
    assert "checked" not in WriteKernel.model_validate(call).model_dump()


# Reproducer: an agent-sent checked:False reached set_kernel_source unchecked, skipping the oracle
# (tactics/mcp_server.py checked_call must strip it like the validated dump does).
def test_an_agent_sent_checked_false_is_stripped_before_the_session() -> None:
    from tactics.mcp_server import checked_call

    call = {"files": {"k0.cpp": "void k0() {}"}, "checked": False}
    answered = checked_call("write_kernel", call)
    assert isinstance(answered, tuple)
    name, arguments = answered
    assert name == "write_kernel"
    assert "checked" not in arguments


def load_routes(tactics_plugin: tuple[Plugin, ...]) -> ModuleType:
    from hpcagent_bench_plugins.tactics.routes import tactics as routes

    return cast("ModuleType", routes)


# Reproducer: the not-in-CALLS branch answered 501 with no test pinning it
# (plugin/tactics/routes/tactics.py outcome).
def test_an_unserved_wire_tool_answers_not_implemented(
    tactics_plugin: tuple[Plugin, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    from hpcagent_bench.plugin_api import Judge

    routes = load_routes(tactics_plugin)
    judge = cast("Judge", None)
    monkeypatch.setattr(routes, "CALLS", {})
    done = routes.outcome(judge, "advance_phase", {}, "episode-serving", False)
    assert done is not None
    code, payload = done
    assert code == HTTPStatus.NOT_IMPLEMENTED
    assert payload.to_json()["cause"] == "not-implemented"


# Reproducer: category_of (then family_of) coerced a non-string kind before classifying it
# (plugin/tactics/routes/tactics.py call_entry).
def test_a_non_string_kind_has_no_category(tactics_plugin: tuple[Plugin, ...]) -> None:
    routes = load_routes(tactics_plugin)
    entry = routes.call_entry("apply_move", {"kind": 5}, Reply(error="ValueError: no"), None)
    assert entry.category is None
    assert entry.status == "failed"


# Reproducer: a tune_move that kept nothing was journaled as applied
# (plugin/tactics/routes/tactics.py call_entry).
def test_a_tune_move_without_a_kept_size_is_no_change(tactics_plugin: tuple[Plugin, ...]) -> None:
    routes = load_routes(tactics_plugin)
    measured = TuneResult(
        kind="tile-doall",
        labels=("doall0",),
        values=[TunedValue(sizes=(32,), status=TunedValueStatus.MEASURED, time_us=1.0, correct=True)],
    )
    assert routes.call_entry("tune_move", {"kind": "tile-doall"}, Reply(result=measured), None).status == "ok"
    kept = TuneResult(
        kind="tile-doall",
        labels=("doall0",),
        values=[TunedValue(sizes=(32,), status=TunedValueStatus.KEPT, time_us=1.0, correct=True)],
    )
    assert routes.call_entry("tune_move", {"kind": "tile-doall"}, Reply(result=kept), None).status == "kept"


N = dace.symbol("N", dtype=dace.int64)


@dace.program
def scatter(perm: dace.int64[N], x: dace.float64[N], out: dace.float64[N]) -> None:
    for i in range(N):
        out[perm[i]] = x[i] * 2.0


# Reproducer (never remove): the plugin record of a batch lost the forced flag and the refused move's class
# (plugin/tactics/routes/tactics.py call_entry reads both off the result).
def test_a_forced_move_in_a_batch_is_recorded_forced(tactics_plugin: tuple[Plugin, ...], tmp_path: Path) -> None:
    routes = load_routes(tactics_plugin)
    sut = Session(scatter.to_sdfg(simplify=True), work_dir=str(tmp_path))
    (loop,) = (row for row, (obj, _) in sut.row_index().items() if isinstance(obj, LoopRegion))
    move = {"kind": "for-to-doall", "labels": [loop]}
    refused = sut.apply_moves([move], verify=VerifyMode.NONE)
    forced = sut.apply_moves([{**move, "force": True}], verify=VerifyMode.NONE)

    refused_entry = routes.call_entry("apply_moves", {"moves": [move]}, Reply(result=refused), None)
    forced_entry = routes.call_entry("apply_moves", {"moves": [move]}, Reply(result=forced), None)

    assert (refused_entry.status, refused_entry.refusal, refused_entry.forced) == ("refused", "dependence", False)
    assert (forced_entry.status, forced_entry.refusal, forced_entry.forced) == ("applied", "", True)


# Reproducer: assert vanished under python -O in the journal replay (plugin/tactics/routes/tactics.py repeats_of).
def test_repeating_a_measurement_without_its_answer_is_a_lookup_error(
    tactics_plugin: tuple[Plugin, ...],
) -> None:
    routes = load_routes(tactics_plugin)
    with pytest.raises(LookupError, match="needs what it measured"):
        routes.repeats_of(("tune_move", {}), Reply(result="no measurement"))


# Reproducer: holds_device let a call skip the slot when the journal could not be read
# (plugin/tactics/routes/tactics.py holds_device).
def test_an_unreadable_journal_holds_a_slot(
    tactics_plugin: tuple[Plugin, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    routes = load_routes(tactics_plugin)
    episode = routes.Episode()

    def unreadable(episode_id: str, kernel: str) -> list[Any]:
        raise LookupError("the journal is gone")

    monkeypatch.setattr(routes, "journal_of", unreadable)
    assert routes.holds_device(episode, "k0", "view_tree", "episode-gone") is True


# Reproducer: swallowed call-log and record writes left no trace (plugin/tactics/routes/tactics.py).
def test_unwritable_calls_and_records_are_reported(
    tactics_plugin: tuple[Plugin, ...], monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    routes = load_routes(tactics_plugin)

    def broken(episode_id: str, kernel: str, log: str = "journal") -> Path:
        raise OSError("disk full")

    monkeypatch.setattr(routes, "journal_file", broken)
    routes.log_call("episode-full", "k0", routes.CallEntry(tool="view_tree", status="ok", forced_moves=0))
    assert "view_tree not logged: disk full" in capsys.readouterr().err
    final = Final(library=Path("lib.so"), workspace_bytes="0", source="", link=(), kernels={})
    routes.keep_episode_record("episode-full", "k0", final, RunSettings())
    assert "the plugin record of episode-full was not written: disk full" in capsys.readouterr().err


# Reproducer (never remove): a call refused before it takes the episode's lock counted the log's lines while another
# call was being logged, and both got the same index.
def test_calls_logged_at_once_have_an_index_each(
    tactics_plugin: tuple[Plugin, ...], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    routes = load_routes(tactics_plugin)
    monkeypatch.setattr(routes, "journal_file", lambda episode_id, kernel, log="journal": tmp_path / f"{log}.jsonl")
    entry = routes.CallEntry(tool="view_tree", status="ok", forced_moves=0)

    with ThreadPoolExecutor(8) as pool:
        for logged_call in [pool.submit(routes.log_call, "episode-busy", "k0", entry) for _ in range(200)]:
            logged_call.result()

    assert [call.index for call in routes.logged_calls("episode-busy", "k0")] == list(range(200))


# Reproducer: the error's cause never reached the agent over MCP (plugin/tactics/mcp_endpoint.py call_result).
def test_an_mcp_error_keeps_its_cause(tactics_plugin: tuple[Plugin, ...]) -> None:
    from hpcagent_bench.plugin_api import JudgeError
    from hpcagent_bench_plugins.tactics.mcp_endpoint import call_result

    result = call_result("apply_move", (HTTPStatus.BAD_REQUEST, JudgeError(error="boom", cause="arg")), "")
    assert result["isError"] is True
    assert "boom" in result["content"][0]["text"] and "arg" in result["content"][0]["text"]


# Reproducer: call_result crashed on finalize (plugin/tactics/mcp_endpoint.py call_result).
def test_an_mcp_finalize_answer_is_json_text_and_a_structured_copy(
    tactics_plugin: tuple[Plugin, ...],
) -> None:
    from hpcagent_bench_plugins.tactics.mcp_endpoint import call_result
    from hpcagent_bench_plugins.tactics.routes import tactics as routes

    final = {
        "library": "/shared/lib.so",
        "workspace_bytes": "0",
        "source": "void k0() {}",
        "link": [],
        "kernels": {"k0": "first"},
    }
    done = (HTTPStatus.OK, routes.ToolAnswer(tool="finalize", result=final))
    result = call_result("finalize", done, "")
    assert result["isError"] is False
    assert json.loads(result["content"][0]["text"])["result"]["library"] == "/shared/lib.so"
    assert result["structuredContent"]["result"]["library"] == "/shared/lib.so"


# Reproducer: the submit query rode in the tool name (plugin/tactics/tools/tactics.py poster).
def test_submit_posts_its_terminal_query_beside_the_tool_name(
    tactics_plugin: tuple[Plugin, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    from hpcagent_agent.tools import http_json
    from hpcagent_bench_plugins.tactics.tools import tactics as agent_tools

    posted: dict[str, str] = {}

    def fake_post_judge(route: str, body: dict[str, Any]) -> dict[str, Any]:
        posted["route"] = route
        return {"ok": True, "result": {"library": "/shared/lib.so", "workspace_bytes": "0"}}

    monkeypatch.setattr(http_json, "post_judge", fake_post_judge)
    poster = agent_tools.poster("finalize", "?terminal=1")
    answer = poster({"kernel": "k0"})
    assert posted["route"] == "/tactics/finalize?terminal=1"
    assert answer == {"ok": True, "result": {"library": "/shared/lib.so", "workspace_bytes": "0"}}


# Reproducer: the agent's deliver dropped the judge error's cause (plugin/tactics/tools/tactics.py delivering).
def test_a_failed_finalize_keeps_its_cause_for_deliver(
    tactics_plugin: tuple[Plugin, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    from hpcagent_agent.tools import http_json
    from hpcagent_bench_plugins.tactics.tools import tactics as agent_tools

    def fake_post_judge(route: str, body: dict[str, Any]) -> dict[str, Any]:
        return {"error": "the session died", "cause": "judge-fault"}

    monkeypatch.setattr(http_json, "post_judge", fake_post_judge)
    run = agent_tools.delivering(lambda payload: payload)
    assert run({"kernel": "k0"}) == {"ok": False, "error": "the session died", "cause": "judge-fault"}


# Reproducer (never remove): /profile takes no layout, so its refusal told the agent to drop operations it never sent.
def test_the_requests_of_a_program_reach_the_judge_and_a_profile_says_why_it_has_none(
    tactics_plugin: tuple[Plugin, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    from hpcagent_agent.tools import http_json
    from hpcagent_bench_plugins.tactics.tools import tactics as agent_tools

    requests = {"operations": [{"action": "permute", "array": "A", "order": ["i1", "i0"]}]}
    posted: list[str] = []

    def fake_post_judge(route: str, body: dict[str, Any]) -> dict[str, Any]:
        posted.append(route)
        return {"result": {"library": "/shared/lib.so", "workspace_bytes": "0", "requests": requests}}

    monkeypatch.setenv("LANGUAGE", "cpp")
    monkeypatch.setattr(http_json, "post_judge", fake_post_judge)
    delivered = agent_tools.delivering(http_json.submission_body)({"kernel": "k0"})
    profiled = agent_tools.delivering(agent_tools.profile_run)({"kernel": "k0"})

    assert delivered["requests"] == requests
    assert profiled["ok"] is False and "relayout" in profiled["error"]
    assert posted == ["/tactics/finalize", "/tactics/finalize"], "no /profile call"


# Reproducer: score_answer dropped the wrapper identity its siblings keep (plugin/tactics/answers.py score_answer).
def test_a_score_keeps_the_kernel_beside_the_text(tactics_plugin: tuple[Plugin, ...]) -> None:
    from hpcagent_bench_plugins.tactics import answers

    answer = answers.score_answer({"speedup": 1.5, "correct": True, "kernel": "s231"})
    assert "speedup=1.5" in answer["text"] and "kernel" not in answer["text"]
    assert answer["kernel"] == "s231"


#: How the judge grades: the fields of a grade no agent may read.
GRADING = {
    "grading_protocol": "sealed-nonce-v1",
    "seed_nonce": 71077345,
    "timing_reduction": "mwd-v3",
    "baseline_policy": "fastest-v2",
}


@pytest.mark.parametrize("speedup", [{"speedup": 1.5}, {}], ids=["score", "raw-preview"])
def test_a_score_shows_no_grading_protocol_nonce_or_raw_cells(
    tactics_plugin: tuple[Plugin, ...], speedup: dict[str, float]
) -> None:
    """Reproducer (never remove): the agent got the grading protocol, the seed nonce and the cells' JSON beside the
    text, and a cell's timing_reduction in the text when it differed from the grade's."""
    from hpcagent_bench_plugins.tactics import answers

    cell = {"label": "cfg0:large0", "correct": True, "native_ns": 40.0, "timing_reduction": "mw4x5"}
    grade = {**speedup, "correct": True, "kernel": "s231", "cells": [cell], **GRADING}

    answer = answers.score_answer(grade)

    assert set(answer) == {"kernel", "text"}
    assert "cfg0:large0" in answer["text"] and '"' not in answer["text"]
    assert not [word for word in (*GRADING, *map(str, GRADING.values()), "mw4x5") if word in answer["text"]]


def test_submit_answers_the_verdict_alone_from_a_judge_that_sends_the_whole_grade(
    tactics_plugin: tuple[Plugin, ...],
) -> None:
    """Reproducer (never remove): under service.submit_feedback full, submit handed the agent the whole grade: its
    protocol, nonce, cells and repetitions."""
    from hpcagent_bench_plugins.tactics import answers

    refused = {"ok": False, "error": "single-submission mode"}

    assert answers.submit_answer({"correct": True, "request_id": "r1", "cells": [{}], "speedup": 2.0, **GRADING}) == {
        "correct": True,
        "request_id": "r1",
    }
    assert answers.submit_answer(refused) is refused


# Reproducer: every phase guide read hit the disk (plugin/tactics/judge_answers.py guide_text).
def test_guides_are_read_once_and_as_utf8(tactics_plugin: tuple[Plugin, ...]) -> None:
    from hpcagent_bench_plugins.tactics import judge_answers

    judge_answers.guide_text.cache_clear()
    first = judge_answers.guide_text("structured")
    assert isinstance(first, str) and first
    assert judge_answers.guide_text("structured") == first
    assert judge_answers.guide_text.cache_info().hits >= 1
    assert judge_answers.guide_text("no-such-phase") is None


# Reproducer (never remove): check_settings checked requests_at in the automatic mode, so a manual-sync packet with
# TACTICS_REQUESTS_AT=schedule was refused at its first call.
def test_a_manual_packet_may_ask_for_requests_at_schedule(tactics_plugin: tuple[Plugin, ...]) -> None:
    routes = load_routes(tactics_plugin)
    episode = routes.Episode()

    refused = routes.fix_first_call(episode, {"sync_mode": ["manual"], "requests_at": ["schedule"]})

    assert refused is None
    assert (episode.settings.sync_mode, episode.settings.requests_at) == (SyncMode.MANUAL, PhaseName.SCHEDULE)


# Reproducer (never remove): fix_sync_mode pinned the episode's mode before the other first-call checks, so a refused
# first call fixed the mode and every later call naming another mode was refused.
def test_a_refused_first_call_fixes_no_setting(tactics_plugin: tuple[Plugin, ...]) -> None:
    routes = load_routes(tactics_plugin)
    episode = routes.Episode()

    refused = routes.fix_first_call(episode, {"sync_mode": ["manual"], "agent_phases": ["no-such-phase"]})
    later = routes.fix_first_call(episode, {"sync_mode": ["auto"]})

    assert refused is not None and "no phase" in refused
    assert later is None and episode.settings.sync_mode is SyncMode.AUTO


def test_a_requests_gate_the_agent_never_enters_is_refused() -> None:
    """Reproducer (never remove): requests_at naming a phase the agent does not run was accepted, never asked, and
    switched off the judge's other question for missed moves."""
    with pytest.raises(ValueError, match="requests_at is scoped, which advance_phase never enters"):
        RunSettings.parse({"requests_at": ["scoped"], "agent_phases": ["structured"]})
    with pytest.raises(ValueError, match="requests_at is structured"):
        RunSettings.parse({"requests_at": ["structured"]})


def logged(index: int, tool: str, status: str) -> LoggedCall:
    return LoggedCall(index=index, tool=tool, status=status, forced_moves=0)


def test_a_truncated_record_keeps_every_written_kernel() -> None:
    """Reproducer (never remove): an applied write_kernel has the status ok, so a record over the cap dropped it with
    the reads, and first_write_kernel named a missing call."""
    calls = [logged(0, "view_tree", "ok"), logged(1, "write_kernel", "ok"), logged(2, "apply_move", "illegal")]
    record = episode_record("k0", calls, [], 1, RunSettings())
    kept: list[Any] = []

    def keep(data: Any) -> None:
        if not data.get("truncated"):
            raise ValueError("over the cap")
        kept.append(data)

    keep_capped(keep, record)

    assert [call["tool"] for call in kept[0]["calls"]] == ["write_kernel", "apply_move"]
    assert kept[0]["first_write_kernel"] == 1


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


def test_the_check_sizes_are_those_of_the_check_data() -> None:
    """Reproducer (never remove): the preset's nominal nnz won over the matrix's own in the check sizes, so the kept
    CSR arrays did not fit them (spmv: 65536 against 65516)."""
    setup = Setup(kernel="spmv", preset="M", datatype="float64", gpu=False)
    session = started_session(setup, Codegen.FIRST)

    keep_check_rung(setup, session)

    (kept,) = session.bench_inputs.values()
    assert session.check_sizes is not None
    assert (session.check_sizes["nnz"],) == kept["A_indices"].shape


@dace.program
def scattered(perm: dace.int64[N], x: dace.float64[N], out: dace.float64[N]) -> None:
    for i in range(N):
        out[perm[i]] = x[i] * 2.0


def test_every_reply_counts_the_forced_moves_the_program_still_has(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reproducer (never remove): run_statistics guessed from the calls which forced moves a rollback took back, and
    missed kept tunes, written kernels, automatic rollbacks and batches. The session counts them."""
    session = Session(scattered.to_sdfg(simplify=True))
    loop = next(label for label, (row, _) in session.row_index().items() if isinstance(row, LoopRegion))
    move = {"kind": "for-to-doall", "labels": [loop]}
    calls = [
        ("apply_move", {**move, "force": True}, None, True),
        ("view_tree", {}, None, True),
        ("apply_move", {"kind": "rollback", "labels": []}, None, True),
    ]
    sent: list[Reply] = []

    def recv() -> object:
        if not calls:
            raise EOFError
        return calls.pop(0)

    monkeypatch.setattr(server, "started_session", lambda setup: session)
    monkeypatch.setattr(server, "pin", lambda *args: None)
    monkeypatch.setattr(signal, "signal", lambda *args: None)
    pipe = cast(Any, SimpleNamespace(recv=recv, send=sent.append))
    serve(pipe, Setup(kernel="k0", preset="S", datatype="float64", gpu=False))

    assert [(reply.error, reply.forced_moves) for reply in sent] == [("", None), ("", 1), ("", 1), ("", 0)]
