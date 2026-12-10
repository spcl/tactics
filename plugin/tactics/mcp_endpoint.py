# Copyright 2021 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``POST /tactics/mcp``: the tactics tools over MCP, inside the judge.

The body is one JSON-RPC message of MCP's streamable HTTP transport (JSON answers, no stream), beside the judge's own
``episode_id`` and ``rank``. ``tools/list`` gives every served tool with the schema of its pydantic model
(:func:`~hpcagent_bench_plugins.tactics.wire.mcp_tools`); ``tools/call`` runs exactly what
``POST /tactics/<tool>`` runs, with the identity
fields (``kernel``, ``tokens``, ``disabled_families``, ``agent_phases``) in ``params._meta``, and answers the text the
agent-side tool shows (:func:`~hpcagent_bench_plugins.tactics.answers.agent_answer`). Plain dicts, so the judge needs
no MCP library.
"""

import json
from collections.abc import Callable, Mapping
from http import HTTPStatus
from importlib.metadata import version
from typing import Any

from hpcagent_bench.plugin_api import Judge, JudgeAnswer, RouteRequest
from hpcagent_bench_plugins.tactics.answers import agent_answer
from hpcagent_bench_plugins.tactics.wire import IDENTITY, MOVE_DEFAULTS, mcp_tools

from tactics.server import CALLS

#: The MCP revision the endpoint speaks when the client names none.
PROTOCOL = "2025-06-18"
#: The JSON-RPC version every answer carries.
JSONRPC_VERSION = "2.0"
#: JSON-RPC's code for a method the endpoint does not serve.
NO_METHOD = -32601
#: JSON-RPC's code for a request whose params are not what the method takes.
INVALID_PARAMS = -32602

#: A route's answer: the HTTP status and the payload; ``None`` when the client left before it.
Outcome = tuple[int, JudgeAnswer] | None
#: The route's tool call: ``(judge, tool, body, episode_id, terminal)`` -> its answer.
ToolCall = Callable[[Judge, str, Mapping[str, object], str, bool], Outcome]


class RpcAnswer(JudgeAnswer):
    """One JSON-RPC answer; a notification's is empty."""

    jsonrpc: str = JSONRPC_VERSION
    id: int | str | None = None
    result: dict[str, Any] | None = None
    error: dict[str, Any] | None = None


def call_result(name: str, done: tuple[int, JudgeAnswer]) -> dict[str, Any]:
    """The route's answer to ``name`` as an MCP tool result: the agent's text and rendered answer, or the error with
    its cause, so a client acting on the class reads it."""
    code, payload = done
    body = payload.to_json()
    if code != HTTPStatus.OK:
        text = str(body.get("error", body))
        if body.get("cause"):
            text += f" (cause: {body['cause']})"
        return {"content": [{"type": "text", "text": text}], "isError": True}
    shown = agent_answer(name, body, MOVE_DEFAULTS)
    return {
        "content": [{"type": "text", "text": json.dumps(shown)}],
        "structuredContent": shown,
        "isError": False,
    }


def invalid_params(message_id: int | str | None, message: str) -> Outcome:
    """A JSON-RPC ``-32602`` answer: the request's params are not what the method takes."""
    error: dict[str, Any] = {"code": INVALID_PARAMS, "message": message}
    return HTTPStatus.OK, RpcAnswer(jsonrpc=JSONRPC_VERSION, id=message_id, error=error)


def refused(body: Mapping[str, object], answer_id: int | str | None, message: str) -> Outcome:
    """A JSON-RPC ``-32602`` answer to ``body``, or ``None`` for a notification, which takes no answer."""
    return None if "id" not in body else invalid_params(answer_id, message)


def mcp_answer(judge: Judge, request: RouteRequest, call: ToolCall) -> Outcome:
    """The answer to the JSON-RPC message in ``request.body``; tool calls go through ``call``, the route's own."""
    body = request.body
    method, message_id = body.get("method"), body.get("id")
    if (
        "id" in body
        and message_id is not None
        and (isinstance(message_id, bool) or not isinstance(message_id, (int, str)))
    ):
        return invalid_params(None, "id must be a string, a number or null")
    answer_id: int | str | None = (
        message_id if isinstance(message_id, (int, str)) and not isinstance(message_id, bool) else None
    )
    raw_params = body.get("params")
    if "params" in body and not isinstance(raw_params, dict):
        return refused(body, answer_id, "params must be an object")
    params: Mapping[str, object] = raw_params if isinstance(raw_params, dict) else {}
    if method == "initialize":
        result: dict[str, Any] = {
            "protocolVersion": params.get("protocolVersion") or PROTOCOL,
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "tactics", "version": version("dace-tactics")},
        }
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        result = {"tools": mcp_tools(CALLS)}
    elif method == "tools/call":
        name = str(params.get("name") or "")
        raw_arguments = params.get("arguments")
        if "arguments" in params and not isinstance(raw_arguments, dict):
            return refused(body, answer_id, "arguments must be an object")
        raw_meta = params.get("_meta")
        if "_meta" in params and not isinstance(raw_meta, dict):
            return refused(body, answer_id, "_meta must be an object")
        arguments: Mapping[str, object] = raw_arguments if isinstance(raw_arguments, dict) else {}
        meta: Mapping[str, object] = raw_meta if isinstance(raw_meta, dict) else {}
        identity = {key: value for key, value in meta.items() if key in IDENTITY}
        # ``terminal`` only when the client sends it in ``_meta``: the packet's meta map does not, so the agent's
        # calls queue behind a grading submit and submit's own ``?terminal=1`` posts do not.
        done = call(judge, name, {**arguments, **identity}, request.episode_id, bool(meta.get("terminal")))
        if done is None:
            return None
        result = call_result(name, done)
    elif message_id is None:
        # a notification (``notifications/initialized``): accepted, nothing to answer
        return HTTPStatus.ACCEPTED, RpcAnswer()
    else:
        error = {"code": NO_METHOD, "message": f"the tactics endpoint serves no {method!r}"}
        return HTTPStatus.OK, RpcAnswer(jsonrpc=JSONRPC_VERSION, id=answer_id, error=error)
    return HTTPStatus.OK, RpcAnswer(jsonrpc=JSONRPC_VERSION, id=answer_id, result=result)
