# Copyright 2021 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``POST /tactics/mcp``: a JSON-RPC MCP endpoint in the judge. It serves ``tools/list`` and ``tools/call`` from
``tactics.wire`` and needs no MCP library."""

import json
from collections.abc import Callable, Mapping
from http import HTTPStatus
from importlib.metadata import version
from typing import Annotated, Any

import pydantic
from hpcagent_bench.plugin_api import Judge, JudgeAnswer, RouteRequest
from hpcagent_bench_plugins.tactics.judge_answers import PLUGIN_ROOT, agent_answer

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

#: A route's answer: the HTTP status and the payload; ``None`` when the client left before it.
Outcome = tuple[int, JudgeAnswer] | None
#: The route's tool call: ``(judge, tool, body, episode_id, terminal)`` -> its answer.
ToolCall = Callable[[Judge, str, Mapping[str, object], str, bool], Outcome]


#: A packet setting, sent as a list of at most one name.
PacketSetting = Annotated[list[str], pydantic.Field(max_length=1)]


class RpcRequest(pydantic.BaseModel):
    """The envelope of one JSON-RPC message. A notification sends no ``id``."""

    id: pydantic.StrictInt | pydantic.StrictStr | None = None
    method: str = ""


class Meta(pydantic.BaseModel):
    """The ``_meta`` of a call: the packet's settings. The extra fields carry the caller's identity."""

    model_config = pydantic.ConfigDict(extra="allow")

    tool_texts: PacketSetting = []
    phase_guides: PacketSetting = []
    requests_at: PacketSetting = []
    packet_tools: list[str] = []
    #: The packet's meta map never sends it, so the agent's calls queue behind a grading submit and submit's own
    #: ``?terminal=1`` posts do not.
    terminal: bool = False

    def asks_for_requests(self) -> bool:
        """Whether the step into the kernels phase asks for missed moves. The packet must offer
        ``request_transformation`` and set no ``requests_at``."""
        return "request_transformation" in self.packet_tools and not any(self.requests_at)

    def identity(self) -> dict[str, object]:
        """The fields the client sent that the session takes beside a tool's arguments."""
        return {key: value for key, value in self.model_dump(exclude_unset=True).items() if key in IDENTITY}


class RpcParams(pydantic.BaseModel):
    """The ``params`` of every method the endpoint serves."""

    protocol: str = pydantic.Field(PROTOCOL, alias="protocolVersion")
    name: str = ""
    arguments: dict[str, object] = {}
    meta: Meta = pydantic.Field(default_factory=Meta, alias="_meta")


class RpcAnswer(JudgeAnswer):
    """One JSON-RPC answer. A notification gets an empty one. ``to_json`` drops a default, so pass ``jsonrpc``."""

    jsonrpc: str = JSONRPC_VERSION
    id: int | str | None = None
    result: dict[str, Any] | None = None
    error: dict[str, Any] | None = None


def call_result(name: str, done: tuple[int, JudgeAnswer], guides: str, asks: bool = False) -> dict[str, Any]:
    """The route answer to ``name`` as an MCP tool result: the rendered answer, or the error with its cause."""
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


def refused(body: Mapping[str, object], answer_id: int | str | None, message: str) -> Outcome:
    """A JSON-RPC ``-32602`` answer to ``body``, or ``None`` for a notification, which takes no answer."""
    if "id" not in body:
        return None
    error: dict[str, Any] = {"code": INVALID_PARAMS, "message": message}
    return HTTPStatus.OK, RpcAnswer(jsonrpc=JSONRPC_VERSION, id=answer_id, error=error)


def listed_tools(meta: Meta) -> list[dict[str, Any]]:
    """The tools with the texts of the asking packet (``_meta.tool_texts``), so packets can share one judge.

    :raises ValueError: The path leaves the plugin folder. The agent side sends it, so no judge file may be read.
    :raises FileNotFoundError: The file does not exist."""
    texts = "".join(meta.tool_texts)
    path = (PLUGIN_ROOT / texts).resolve()
    if not path.is_relative_to(PLUGIN_ROOT):
        raise ValueError(f"the packet's {TOOL_TEXTS_ENV} {texts} is not below the plugin's folder")
    return mcp_tools(CALLS, str(path) if texts else "")


def mcp_answer(judge: Judge, request: RouteRequest, call: ToolCall) -> Outcome:
    """The answer to the JSON-RPC message in ``request.body``; tool calls go through ``call``, the route's own."""
    body = request.body
    try:
        message = RpcRequest.model_validate(body)
    except pydantic.ValidationError as err:
        return refused(body, None, str(err))
    try:
        params = RpcParams.model_validate(body.get("params", {}))
    except pydantic.ValidationError as err:
        return refused(body, message.id, str(err))
    if message.method == "initialize":
        result: dict[str, Any] = {
            "protocolVersion": params.protocol,
            "capabilities": {"tools": {}},
            "serverInfo": {"name": "tactics", "version": version("dace-tactics")},
        }
    elif message.method == "ping":
        result = {}
    elif message.method == "tools/list":
        try:
            result = {"tools": listed_tools(params.meta)}
        except (ValueError, FileNotFoundError) as err:
            return refused(body, message.id, str(err))
    elif message.method == "tools/call":
        meta = params.meta
        done = call(judge, params.name, {**params.arguments, **meta.identity()}, request.episode_id, meta.terminal)
        if done is None:
            return None
        result = call_result(params.name, done, "".join(meta.phase_guides), meta.asks_for_requests())
    elif message.id is None:
        # a notification (``notifications/initialized``): accepted, nothing to answer
        return HTTPStatus.ACCEPTED, RpcAnswer()
    else:
        error = {"code": NO_METHOD, "message": f"the tactics endpoint serves no {message.method!r}"}
        return HTTPStatus.OK, RpcAnswer(jsonrpc=JSONRPC_VERSION, id=message.id, error=error)
    return HTTPStatus.OK, RpcAnswer(jsonrpc=JSONRPC_VERSION, id=message.id, result=result)
