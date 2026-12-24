# Copyright 2021 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``POST /tactics/mcp``: JSON-RPC MCP endpoint inside the judge serving ``tools/list`` and ``tools/call`` over
``tactics.wire`` without requiring an MCP library dependency."""

import json
from collections.abc import Callable, Mapping
from http import HTTPStatus
from importlib.metadata import version
from pathlib import Path
from typing import Any

from hpcagent_bench.plugin_api import Judge, JudgeAnswer, RouteRequest
from hpcagent_bench_plugins.tactics.answers import agent_answer

from tactics.server import CALLS
from tactics.wire import IDENTITY, MOVE_DEFAULTS, TOOL_TEXTS_ENV, mcp_tools

#: The MCP revision the endpoint speaks when the client names none.
PROTOCOL = "2025-06-18"
#: The JSON-RPC version every answer carries.
JSONRPC_VERSION = "2.0"
#: JSON-RPC's code for a method the endpoint does not serve.
NO_METHOD = -32601
#: JSON-RPC's code for a request whose params are not what the method takes.
INVALID_PARAMS = -32602

#: The plugin's own folder: the only place the judge reads a packet's tool texts from.
PLUGIN_ROOT = Path(__file__).resolve().parent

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


def call_result(name: str, done: tuple[int, JudgeAnswer], guides: str, asks: bool = False) -> dict[str, Any]:
    """The route's answer to ``name`` as an MCP tool result: the agent's text and rendered answer (a phase tool's with
    the guide from the folder ``guides`` names, and the missed-move question when the packet ``asks``), or the error
    with its cause, so a client acting on the class reads it."""
    code, payload = done
    body = payload.to_json()
    if code != HTTPStatus.OK:
        text = str(body.get("error", body))
        if body.get("cause"):
            text += f" (cause: {body['cause']})"
        return {"content": [{"type": "text", "text": text}], "isError": True}
    shown = agent_answer(name, body, MOVE_DEFAULTS, guides, asks)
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


def packet_setting(meta: Mapping[str, object], key: str) -> str:
    """The one value of the packet setting ``key`` in a call's ``_meta`` (sent as a list of names), or ``""``.

    :raises ValueError: It is not a list of at most one string."""
    sent = meta.get(key, [])
    if not isinstance(sent, list) or len(sent) > 1 or not all(isinstance(value, str) for value in sent):
        raise ValueError(f"_meta.{key} must be a list of at most one path, got {sent!r}")
    return str(sent[0]) if sent else ""


def asks_for_requests(meta: Mapping[str, object]) -> bool:
    """Whether the step into the kernels phase asks for missed moves: the packet offers ``request_transformation``
    (``_meta.packet_tools``) and sets no ``requests_at`` gate, which asks before the step instead.

    :raises ValueError: ``packet_tools`` is not a list, or ``requests_at`` not a list of at most one name."""
    tools = meta.get("packet_tools", [])
    if not isinstance(tools, list):
        raise ValueError(f"_meta.packet_tools must be a list of tool names, got {tools!r}")
    return "request_transformation" in tools and not packet_setting(meta, "requests_at")


def listed_tools(meta: Mapping[str, object]) -> list[dict[str, Any]]:
    """The tools with the texts of the packet that asks (``_meta.tool_texts``), so packets sharing one judge each read
    their own.

    :raises ValueError: The file is outside the plugin's folder: the path comes from the agent's side, and a file of
        the judge must not be read, or quoted in an error, for it.
    :raises FileNotFoundError: The file does not exist."""
    texts = packet_setting(meta, "tool_texts")
    if texts and not Path(texts).resolve().is_relative_to(PLUGIN_ROOT):
        raise ValueError(f"the packet's {TOOL_TEXTS_ENV} {texts} is not below the plugin's folder")
    return mcp_tools(CALLS, texts)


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
    raw_meta = params.get("_meta")
    if "_meta" in params and not isinstance(raw_meta, dict):
        return refused(body, answer_id, "_meta must be an object")
    meta: Mapping[str, object] = raw_meta if isinstance(raw_meta, dict) else {}
    if method == "initialize":
        result: dict[str, Any] = {
            "protocolVersion": params.get("protocolVersion") or PROTOCOL,
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "tactics", "version": version("dace-tactics")},
        }
    elif method == "ping":
        result = {}
    elif method == "tools/list":
        try:
            result = {"tools": listed_tools(meta)}
        except (ValueError, FileNotFoundError) as err:
            return refused(body, answer_id, str(err))
    elif method == "tools/call":
        name = str(params.get("name") or "")
        raw_arguments = params.get("arguments")
        if "arguments" in params and not isinstance(raw_arguments, dict):
            return refused(body, answer_id, "arguments must be an object")
        arguments: Mapping[str, object] = raw_arguments if isinstance(raw_arguments, dict) else {}
        try:
            guides, asks = packet_setting(meta, "phase_guides"), asks_for_requests(meta)
        except ValueError as err:
            return refused(body, answer_id, str(err))
        identity = {key: value for key, value in meta.items() if key in IDENTITY}
        # ``terminal`` only when the client sends it in ``_meta``: the packet's meta map does not, so the agent's
        # calls queue behind a grading submit and submit's own ``?terminal=1`` posts do not.
        done = call(judge, name, {**arguments, **identity}, request.episode_id, bool(meta.get("terminal")))
        if done is None:
            return None
        result = call_result(name, done, guides, asks)
    elif message_id is None:
        # a notification (``notifications/initialized``): accepted, nothing to answer
        return HTTPStatus.ACCEPTED, RpcAnswer()
    else:
        error = {"code": NO_METHOD, "message": f"the tactics endpoint serves no {method!r}"}
        return HTTPStatus.OK, RpcAnswer(jsonrpc=JSONRPC_VERSION, id=answer_id, error=error)
    return HTTPStatus.OK, RpcAnswer(jsonrpc=JSONRPC_VERSION, id=answer_id, result=result)
