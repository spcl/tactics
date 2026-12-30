# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""tactics.mcp_server: the tools of tactics.wire as MCP tools, their schemas from the pydantic models, calls checked
before they reach the session."""

import json
import os
import subprocess
import sys
from pathlib import Path

import anyio
import pytest
from mcp import types
from mcp.client.session import ClientSession
from mcp.shared.memory import create_client_server_memory_streams

import tactics.wire as wire
from tactics.answer_models import DEFAULT_ISA, PROBE_PIPELINE_DEPTH, PROBE_UNROLL
from tactics.bench_data import Setup
from tactics.mcp_server import checked_call, listed_tools, server
from tactics.server import CALLS, SessionProcess
from tactics.wire import MAX_TUNED_VALUES, TOOLS, ApplyMove, GotoPhase, TuneMove, WriteKernel


def tool(name: str) -> types.Tool:
    (found,) = [t for t in listed_tools() if t.name == name]
    return found


def test_every_tool_the_session_serves_is_listed_and_no_other() -> None:
    assert {t.name for t in listed_tools()} == set(TOOLS) & set(CALLS)


def test_reads_are_read_only_and_a_replacing_tool_is_destructive() -> None:
    listing, rewrite = tool("list_moves").annotations, tool("write_kernel").annotations

    assert listing is not None and (listing.read_only_hint, listing.destructive_hint) == (True, False)
    assert rewrite is not None and (rewrite.read_only_hint, rewrite.destructive_hint) == (False, True)


def test_arguments_the_model_rejects_never_reach_the_session() -> None:
    refused = checked_call("apply_move", {"kind": "tile-doall"})

    assert isinstance(refused, str) and refused.startswith("apply_move:") and "labels" in refused


def test_an_unknown_tool_is_refused_with_the_served_ones() -> None:
    refused = checked_call("no_such_tool", {})

    assert isinstance(refused, str) and "list_moves" in refused


async def over_mcp(setup: Setup) -> tuple[list[str], types.CallToolResult, types.CallToolResult]:
    session = SessionProcess(setup)
    names: list[str] = []
    answers: list[types.CallToolResult] = []
    try:
        mcp = server(session)
        async with create_client_server_memory_streams() as (client_streams, server_streams):
            async with anyio.create_task_group() as tasks:
                tasks.start_soon(mcp.run, *server_streams, mcp.create_initialization_options())
                async with ClientSession(*client_streams) as client:
                    await client.initialize()
                    names.extend(t.name for t in (await client.list_tools()).tools)
                    answers.append(await client.call_tool("list_moves", {"kind": "interchange-for-doall"}))
                    answers.append(await client.call_tool("apply_move", {"kind": "interchange-for-doall"}))
                tasks.cancel_scope.cancel()
    finally:
        session.close()
    moves, wrong = answers
    return names, moves, wrong


@pytest.mark.integration
def test_a_client_lists_the_tools_and_lists_moves_of_a_real_kernel(tmp_path: Path) -> None:
    names, moves, wrong = anyio.run(
        over_mcp, Setup(kernel="tsvc_2_s231", preset="S", datatype="float64", gpu=False, shared_root=str(tmp_path))
    )

    assert "apply_move" in names
    assert not moves.is_error and moves.structured_content is not None
    assert [m["kind"] for m in moves.structured_content["result"]] == ["interchange-for-doall"]
    assert wrong.is_error, "a call without labels is refused before it reaches the session"


@pytest.mark.integration
def test_the_stdio_server_measures_finalizes_and_prints_only_json_rpc(tmp_path: Path) -> None:
    """Reproducer (never remove): `tactics-mcp` started its session before stdio_server took the protocol's pipe, so the
    session's children printed into it. No get_performance ran without the bench's OpenMP launch environment, and
    finalize built in /shared."""
    unset = ("OMP_NUM_THREADS", "OMP_THREAD_LIMIT", "OMP_STACKSIZE", "HPCAGENT_BENCH_SHARED_DIR")
    environment = {name: value for name, value in os.environ.items() if name not in unset}
    calls = [
        {"method": "tools/call", "params": {"name": name, "arguments": {}}} for name in ("get_performance", "finalize")
    ]
    opening = {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "test", "version": "0"}}
    with subprocess.Popen(
        [sys.executable, "-m", "tactics.mcp_server", "jacobi_1d"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env={**environment, "TMPDIR": str(tmp_path)},
    ) as served:
        assert served.stdin is not None and served.stdout is not None
        answers = []
        for number, message in enumerate([{"method": "initialize", "params": opening}, *calls]):
            print(json.dumps({"jsonrpc": "2.0", "id": number, **message}), file=served.stdin, flush=True)
            answers.append(json.loads(served.stdout.readline()))
            if number == 0:
                ready = {"jsonrpc": "2.0", "method": "notifications/initialized"}
                print(json.dumps(ready), file=served.stdin, flush=True)
        served.stdin.close()
        assert served.stdout.read() == ""

    _, measured, final = (answer["result"] for answer in answers)
    assert not measured["isError"] and measured["structuredContent"]["performance"]["structured"]["correct"] is True
    assert not final["isError"] and Path(final["structuredContent"]["result"]["library"]).is_relative_to(tmp_path)


def test_wire_defaults_match_the_session_probes() -> None:
    assert ApplyMove.model_fields["depth"].default == PROBE_PIPELINE_DEPTH
    assert ApplyMove.model_fields["max_iterations"].default == PROBE_UNROLL
    assert ApplyMove.model_fields["isa"].default == DEFAULT_ISA
    assert TuneMove.model_json_schema()["properties"]["values"]["maxItems"] == MAX_TUNED_VALUES


def test_move_defaults_skip_excluded_fields() -> None:
    assert ApplyMove.model_fields["current"].exclude is True
    assert "current" not in wire.MOVE_DEFAULTS
    assert set(wire.MOVE_DEFAULTS) == {
        name for name, field in ApplyMove.model_fields.items() if not field.is_required() and not field.exclude
    }


def test_run_defaults_has_no_round_stage() -> None:
    assert wire.RunDefaults.model_json_schema()["properties"]["stage"]["enum"] == [
        "moves",
        "finish",
        "scopes",
        "placement",
    ]
    refused = checked_call("run_defaults", {"stage": "round"})
    assert isinstance(refused, str) and refused.startswith("run_defaults:")
    assert isinstance(checked_call("run_defaults", {"stage": "moves"}), tuple)


# Reproducer (never remove): tune_move said it measured "as get_performance measures", whose default times nothing
def test_tune_move_says_it_times_each_size_at_full_size() -> None:
    text = TOOLS["tune_move"].description

    assert "measure full" in text and "full sizes" in text
    assert "as get_performance measures" not in text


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
