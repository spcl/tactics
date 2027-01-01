# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The functions of the plugin's route, its MCP endpoint and its agent-side tools, each called without a judge: how a call
is journaled and logged, what it answers when refused, and malformed JSON-RPC params."""

import json
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor
from http import HTTPMethod, HTTPStatus
from pathlib import Path
from types import ModuleType
from typing import Any, cast

import pytest
from dace.sdfg.state import LoopRegion
from helpers import scatter
from hpcagent_agent.plugins import Plugin
from hpcagent_bench.harness.routes import RouteRequest

from tactics.answer_models import TunedValue, TunedValueStatus, TuneResult
from tactics.paths import REPO_ROOT
from tactics.run_settings import RunSettings
from tactics.server import Reply
from tactics.session import Session
from tactics.stages.finalize import Final
from tactics.stages.phases import PhaseName
from tactics.stages.schedule import SyncMode
from tactics.wire import TOOLS as wire_tools
from tactics.wire import VerifyMode


# Reproducer: the two wire copies drifted apart before (tactics/wire.py, plugin/tactics/wire.py); the plugin now
# reads the one table.
def test_the_plugin_reads_the_same_wire_table(tactics_plugin: tuple[Plugin, ...]) -> None:
    from hpcagent_bench_plugins.tactics.routes import tactics as route

    assert route.TOOLS is wire_tools
    assert not (REPO_ROOT / "plugin" / "tactics" / "wire.py").exists()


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


#: JSON-RPC's code for params that are not what the method takes.
INVALID_PARAMS = -32602
#: The request id the answers below echo.
MESSAGE_ID = 1


def rpc_request(method: str, params: object, message_id: object = MESSAGE_ID) -> RouteRequest:
    """One JSON-RPC ``request`` for ``method``; ``params=None`` sends no params member at all."""
    body: dict[str, object] = {"jsonrpc": "2.0", "method": method, "id": message_id}
    if params is not None:
        body["params"] = params
    return RouteRequest(HTTPMethod.POST, ["tactics", "mcp"], {}, body, "episode-cleanup")


# Reproducer: assert isinstance on untrusted params vanished under python -O (plugin/tactics/mcp_endpoint.py ~60)
def test_non_object_params_are_invalid_params(tactics_plugin: tuple[Plugin, ...]) -> None:
    """A ``params`` member that is not an object answers ``-32602`` and never reaches the tool."""
    from hpcagent_bench.plugin_api import Judge
    from hpcagent_bench_plugins.tactics.mcp_endpoint import Outcome, mcp_answer

    def unreachable(judge: Judge, name: str, body: Mapping[str, object], episode_id: str, terminal: bool) -> Outcome:
        raise AssertionError("invalid params must never reach the tool")

    judge = cast("Judge", None)
    done = mcp_answer(judge, rpc_request("tools/list", ["not", "an", "object"]), unreachable)

    assert done is not None
    code, payload = done
    answer: dict[str, Any] = payload.to_json()
    assert code == HTTPStatus.OK
    assert answer["id"] == MESSAGE_ID
    assert answer["error"]["code"] == INVALID_PARAMS


# Reproducer: assert isinstance on untrusted arguments vanished under python -O (plugin/tactics/mcp_endpoint.py ~75)
def test_non_object_arguments_are_invalid_params(tactics_plugin: tuple[Plugin, ...]) -> None:
    """An ``arguments`` member that is not an object answers ``-32602`` and never reaches the tool."""
    from hpcagent_bench.plugin_api import Judge
    from hpcagent_bench_plugins.tactics.mcp_endpoint import Outcome, mcp_answer

    def unreachable(judge: Judge, name: str, body: Mapping[str, object], episode_id: str, terminal: bool) -> Outcome:
        raise AssertionError("invalid arguments must never reach the tool")

    judge = cast("Judge", None)
    params: dict[str, object] = {"name": "list_moves", "arguments": "labels", "_meta": {}}
    done = mcp_answer(judge, rpc_request("tools/call", params), unreachable)

    assert done is not None
    code, payload = done
    answer: dict[str, Any] = payload.to_json()
    assert code == HTTPStatus.OK
    assert answer["id"] == MESSAGE_ID
    assert answer["error"]["code"] == INVALID_PARAMS


# Reproducer: assert isinstance on untrusted _meta vanished under python -O (plugin/tactics/mcp_endpoint.py ~75)
def test_non_object_meta_is_invalid_params(tactics_plugin: tuple[Plugin, ...]) -> None:
    """A ``_meta`` member that is not an object answers ``-32602`` and never reaches the tool."""
    from hpcagent_bench.plugin_api import Judge
    from hpcagent_bench_plugins.tactics.mcp_endpoint import Outcome, mcp_answer

    def unreachable(judge: Judge, name: str, body: Mapping[str, object], episode_id: str, terminal: bool) -> Outcome:
        raise AssertionError("invalid _meta must never reach the tool")

    judge = cast("Judge", None)
    params: dict[str, object] = {"name": "list_moves", "arguments": {}, "_meta": "kernel"}
    done = mcp_answer(judge, rpc_request("tools/call", params), unreachable)

    assert done is not None
    code, payload = done
    answer: dict[str, Any] = payload.to_json()
    assert code == HTTPStatus.OK
    assert answer["id"] == MESSAGE_ID
    assert answer["error"]["code"] == INVALID_PARAMS


# Reproducer: -32602 answers went to notifications, which take no answer (red-team review of PR #131).
def test_a_notification_with_bad_params_gets_no_answer(tactics_plugin: tuple[Plugin, ...]) -> None:
    """A notification (no ``id``) with non-object ``params`` gets no answer, per JSON-RPC."""
    from hpcagent_bench.plugin_api import Judge
    from hpcagent_bench_plugins.tactics.mcp_endpoint import Outcome, mcp_answer

    def unreachable(judge: Judge, name: str, body: Mapping[str, object], episode_id: str, terminal: bool) -> Outcome:
        raise AssertionError("invalid params must never reach the tool")

    judge = cast("Judge", None)
    body: dict[str, object] = {"jsonrpc": "2.0", "method": "tools/list", "params": ["not", "an", "object"]}
    request = RouteRequest(HTTPMethod.POST, ["tactics", "mcp"], {}, body, "episode-cleanup")
    assert mcp_answer(judge, request, unreachable) is None


def test_missing_params_still_default_to_empty(tactics_plugin: tuple[Plugin, ...]) -> None:
    """Omitted ``params``, ``arguments`` and ``_meta`` still mean empty: the guards only reject non-objects."""
    from hpcagent_bench.plugin_api import Judge
    from hpcagent_bench_plugins.tactics.mcp_endpoint import Outcome, mcp_answer
    from hpcagent_bench_plugins.tactics.routes import tactics as route

    seen: dict[str, Any] = {}

    def capture(judge: Judge, name: str, body: Mapping[str, object], episode_id: str, terminal: bool) -> Outcome:
        seen["name"] = name
        seen["body"] = dict(body)
        seen["episode"] = episode_id
        seen["terminal"] = terminal
        return HTTPStatus.OK, route.ToolAnswer(tool=name, result=[])

    judge = cast("Judge", None)
    listed = mcp_answer(judge, rpc_request("tools/list", None), capture)
    assert listed is not None
    assert listed[0] == HTTPStatus.OK
    assert "tools" in listed[1].to_json()["result"]

    called = mcp_answer(judge, rpc_request("tools/call", {"name": "list_moves"}), capture)
    assert called is not None
    assert seen == {"name": "list_moves", "body": {}, "episode": "episode-cleanup", "terminal": False}


@pytest.mark.parametrize(
    "meta",
    [
        {"tool_texts": "gpu/tools.yaml"},
        {"phase_guides": ["gpu", "structured"]},
        {"requests_at": [3]},
        {"packet_tools": "request_transformation"},
    ],
)
def test_a_malformed_packet_setting_is_refused_by_name(
    tactics_plugin: tuple[Plugin, ...], meta: dict[str, object]
) -> None:
    from hpcagent_bench.plugin_api import Judge
    from hpcagent_bench_plugins.tactics.mcp_endpoint import Outcome, mcp_answer

    def unreachable(judge: Judge, name: str, body: Mapping[str, object], episode_id: str, terminal: bool) -> Outcome:
        raise AssertionError("a malformed setting must never reach the tool")

    params: dict[str, object] = {"name": "list_moves", "_meta": meta}
    done = mcp_answer(cast("Judge", None), rpc_request("tools/call", params), unreachable)

    assert done is not None
    answer: dict[str, Any] = done[1].to_json()
    assert answer["id"] == MESSAGE_ID
    assert answer["error"]["code"] == INVALID_PARAMS
    assert next(iter(meta)) in answer["error"]["message"]


@pytest.mark.parametrize("message_id", [True, 1.5, ["a"]])
def test_an_id_json_rpc_does_not_allow_is_answered_with_a_null_id(
    tactics_plugin: tuple[Plugin, ...], message_id: object
) -> None:
    from hpcagent_bench.plugin_api import Judge
    from hpcagent_bench_plugins.tactics.mcp_endpoint import mcp_answer
    from hpcagent_bench_plugins.tactics.routes import tactics as route

    done = mcp_answer(cast("Judge", None), rpc_request("ping", None, message_id), route.outcome)

    assert done is not None
    answer: dict[str, Any] = done[1].to_json()
    assert answer.get("id") is None
    assert answer["error"]["code"] == INVALID_PARAMS


def test_a_call_passes_the_identity_fields_of_its_meta_and_nothing_else(tactics_plugin: tuple[Plugin, ...]) -> None:
    from hpcagent_bench.plugin_api import Judge
    from hpcagent_bench_plugins.tactics.mcp_endpoint import Outcome, mcp_answer
    from hpcagent_bench_plugins.tactics.routes import tactics as route

    seen: list[tuple[Mapping[str, object], bool]] = []

    def capture(judge: Judge, name: str, body: Mapping[str, object], episode_id: str, terminal: bool) -> Outcome:
        seen.append((body, terminal))
        return HTTPStatus.OK, route.ToolAnswer(tool=name, result=[])

    meta = {"kernel": "k0", "rank": 2, "requests_at": ["schedule"], "progressToken": 7, "terminal": True}
    params: dict[str, object] = {"name": "list_moves", "arguments": {"kernel": "other"}, "_meta": meta}
    mcp_answer(cast("Judge", None), rpc_request("tools/call", params), capture)

    assert seen == [({"kernel": "k0", "rank": 2, "requests_at": ["schedule"]}, True)]


@pytest.mark.parametrize("method", ["ping", "tools/list", "no/such/method"])
def test_every_answer_names_the_json_rpc_version_and_its_request(
    tactics_plugin: tuple[Plugin, ...], method: str
) -> None:
    from hpcagent_bench.plugin_api import Judge
    from hpcagent_bench_plugins.tactics.mcp_endpoint import mcp_answer
    from hpcagent_bench_plugins.tactics.routes import tactics as route

    done = mcp_answer(cast("Judge", None), rpc_request(method, None), route.outcome)

    assert done is not None
    answer: dict[str, Any] = done[1].to_json()
    assert (answer["jsonrpc"], answer["id"]) == ("2.0", MESSAGE_ID)
