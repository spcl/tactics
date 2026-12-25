# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Cleanup tests for the Tactics bench plugin: the MCP endpoint answers malformed JSON-RPC params with
``-32602`` instead of asserting on (or silently swallowing) untrusted input."""

from collections.abc import Mapping
from http import HTTPMethod, HTTPStatus
from typing import Any, cast

from hpcagent_agent.plugins import Plugin
from hpcagent_bench.harness.routes import RouteRequest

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
