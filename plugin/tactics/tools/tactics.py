# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The agent side of Tactics: submit, score and profile. The other tools come from the judge's ``POST /tactics/mcp``
(judge_mcp in plugin.yaml); these three finalize the session's program first, so they stay here."""

import dataclasses
import os
from collections.abc import Callable, Mapping
from typing import Any

import pydantic
from hpcagent_agent.tools import http_json, profile_tool, score, submit
from hpcagent_agent.tools.registry import Hints, Setup, Spec, tool
from hpcagent_bench_plugins.tactics.answers import agent_answer, profile_answer, score_answer

# The agent image has no tactics package, so this side names the few wire constants it needs itself
# (tactics/wire.py holds the judge's tool table).
#: The judge route every tool posts to, as ``/tactics/<tool>`` (``tactics.wire.ROUTE``).
ROUTE = "tactics"
#: The packet setting naming the phases its agent runs (``tactics.wire.AGENT_PHASES_ENV``).
AGENT_PHASES_ENV = "TACTICS_AGENT_PHASES"
#: The MCP annotations of a tool that reads, and of one that adds. Every call reaches only the judge's own session.
READS = Hints(read_only=True, idempotent=True, open_world=False)
ADDS = Hints(read_only=False, destructive=False, open_world=False)


class NoArgs(pydantic.BaseModel):
    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)


#: The packet setting naming what a run switches off, comma-separated: move categories, move kinds, ``authored`` or
#: ``all``. A packet's ``env`` reaches only this side, so every call carries it to the judge, which fixes it at the first.
DISABLED_MOVES_ENV = "TACTICS_DISABLED_MOVES"
#: The packet settings every call carries the same way: the folder of user moves, and the phase entered only after a
#: transformation request (``tactics.stages.authored.CATALOGUE_ENV``, ``tactics.session.Session.requests_at``).
CATALOGUE_ENV = "TACTICS_CATALOGUE"
REQUESTS_AT_ENV = "TACTICS_REQUESTS_AT"
#: The packet setting choosing how streams and syncs are made (``tactics.wire.SYNC_MODE_ENV``).
SYNC_MODE_ENV = "TACTICS_SYNC_MODE"


#: Every ``TACTICS_*`` variable there is: the packet settings, then what the judge, the reports and CI read.
KNOWN_ENV = frozenset(
    {
        *(DISABLED_MOVES_ENV, AGENT_PHASES_ENV, CATALOGUE_ENV, REQUESTS_AT_ENV, SYNC_MODE_ENV),
        *("TACTICS_TOOL_TEXTS", "TACTICS_PHASE_GUIDES"),
        *("TACTICS_CATALOGUE_ROOT", "TACTICS_COMMIT", "TACTICS_SEAL_KEEP", "TACTICS_CI_NO_SKIP"),
    }
)


def check_environment(environ: Mapping[str, str]) -> None:
    """Refuse a ``TACTICS_*`` variable nothing reads: a misspelt or renamed setting would leave its default in force.

    :raises ValueError: One is set."""
    unknown = sorted(name for name in environ if name.startswith("TACTICS_") and name not in KNOWN_ENV)
    if unknown:
        raise ValueError(f"unknown Tactics settings {unknown}; the settings are {sorted(KNOWN_ENV)}")


check_environment(os.environ)


def csv_env(var: str) -> list[str]:
    """Comma-separated ``var`` as names, without blanks."""
    return [name.strip() for name in os.environ.get(var, "").split(",") if name.strip()]


def disabled_moves() -> list[str]:
    return csv_env(DISABLED_MOVES_ENV)


def agent_phases() -> list[str]:
    """The packet's phases for the agent (``TACTICS_AGENT_PHASES``), which every call carries like the disabled moves."""
    return csv_env(AGENT_PHASES_ENV)


def sync_mode() -> list[str]:
    """The packet's synchronization mode (``TACTICS_SYNC_MODE``), which every call carries like the phases."""
    return csv_env(SYNC_MODE_ENV)


def poster(name: str, query: str = "") -> Callable[[dict[str, Any]], dict[str, Any]]:
    """The tool ``name``: its call posted to the judge (``query`` appended to its route), and the answer as the
    agent reads it (:mod:`answers`)."""

    def run(payload: dict[str, Any]) -> dict[str, Any]:
        kernel = http_json.assigned_kernel(payload)
        answer = http_json.post_judge(
            f"/{ROUTE}/{name}{query}",
            {
                **payload,
                "kernel": kernel,
                "disabled_moves": disabled_moves(),
                "agent_phases": agent_phases(),
                "catalogue": csv_env(CATALOGUE_ENV),
                "requests_at": csv_env(REQUESTS_AT_ENV),
                "sync_mode": sync_mode(),
            },
        )
        # only finalize posts here, and its answer takes no move defaults
        return agent_answer(name, answer, {})

    return run


def rendered(
    run: Callable[[dict[str, Any]], dict[str, Any]], render: Callable[[dict[str, Any]], dict[str, Any]]
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """``run``, its answer as the agent reads it (:mod:`answers`)."""

    def answer(payload: dict[str, Any]) -> dict[str, Any]:
        return render(run(payload))

    return answer


def delivering(
    deliver: Callable[[dict[str, Any]], dict[str, Any]], final_tool: str = "finalize", query: str = ""
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """``deliver`` of the library ``final_tool`` builds from the session: the program is what the moves made of it."""

    def run(payload: dict[str, Any]) -> dict[str, Any]:
        # finalize takes no arguments: what the call adds (an instrument, say) is for ``deliver`` alone
        built = poster(final_tool, query)({"kernel": http_json.assigned_kernel(payload)})
        if "error" in built:
            failed: dict[str, Any] = {"ok": False, "error": built["error"]}
            if built.get("cause"):
                failed["cause"] = built["cause"]
            return failed
        final = built.get("result") or {}
        # the argument layouts the program works on; the harness lays the arguments out by them
        laid = {"requests": final["requests"]} if final.get("requests") else {}
        return deliver(
            {**payload, "library": final.get("library"), "workspace_bytes": final.get("workspace_bytes"), **laid}
        )

    return run


SUBMIT = "Finalize the program as your moves left it and submit that library for the recorded grade. Takes no code."
SCORE = "Finalize the program as your moves left it and preview that library's grade. Takes no code; never recorded."
tool(spec=Spec(SUBMIT, NoArgs, submit.PROMPT, ADDS), name="submit", overrides=True)(
    delivering(submit.run, query="?terminal=1")  # the build queues as the /submit it delivers to does
)
tool(spec=Spec(SCORE, NoArgs, f"- `score` -- {SCORE}", READS), name="score", preview=True, overrides=True)(
    rendered(delivering(score.run), score_answer)
)

PROFILE = (
    "Finalize the program as your moves left it and show where that library's time goes. Takes no code; never scored."
)

#: The fewest rank counts a distributed profile run takes: one per row of its runs table.
RANKS_MIN = 1


#: The bench's agent-side ``profile`` does not offer the judge's ``ranks`` (bench B2), so the plugin adds it.
RANKS = pydantic.Field(
    None,
    min_length=RANKS_MIN,
    description="Distributed task only: run the program at each of these rank counts as a grade runs it, never "
    "scored. Each run reports time_us (the timed bracket on the slowest rank), mpi_time_us (the time inside MPI calls "
    "on that rank: what an overlap of communication and compute reduces) and whether the outputs are correct. "
    "No instrument runs with it.",
)


def profile_spec(setup: Setup) -> Spec:
    """The bench's ``profile`` on ``setup`` with its instruments only: the library comes from the session."""
    # Tactics finalizes the configured target even when library mode leaves an ordinary agent's language unenforced.
    profiling = dataclasses.replace(setup, language_enforced=True)
    offered = profile_tool.profile_input(profiling).model_fields
    code = {*http_json.SubmissionInput.model_fields, "language", "requests"}
    fields: dict[str, Any] = {name: (field.annotation, field) for name, field in offered.items() if name not in code}
    if setup.request_actions.distributed and "ranks" not in fields:
        fields["ranks"] = (list[pydantic.PositiveInt] | None, RANKS)
    args = pydantic.create_model("ProfileArgs", __config__=pydantic.ConfigDict(extra="forbid"), **fields)
    prompt = f"- `profile` -- {PROFILE}"
    if gpu_tools := profile_tool.GPU_PROFILE_TOOLS.get(profiling.gpu_track or ""):
        trace, counters = gpu_tools
        prompt += (
            f" On this target, '{trace}' traces device activity; '{counters}' replays a longer run for hardware "
            "counters. The tool schema offers only these target instruments."
        )
    return Spec(PROFILE, args, prompt, READS)


def profile_run(payload: dict[str, Any]) -> dict[str, Any]:
    """The bench's ``/profile`` body, with ``ranks`` when the agent sent it. The judge profiles on the kernel's arrays
    as they are, so a program that works on laid-out or cast arguments has no profile."""
    if payload.get("requests"):
        return {
            "ok": False,
            "error": "profile runs on the arguments as the kernel declares them, and this program's requests (relayout, "
            "change-precision, complex-to-real) change them; get_performance times this program",
        }
    body = profile_tool.profile_body(payload)
    if payload.get("ranks"):
        body["ranks"] = payload["ranks"]
    return http_json.post_judge("/profile", body)


tool(spec=profile_spec, name="profile", preview=True, overrides=True)(rendered(delivering(profile_run), profile_answer))
