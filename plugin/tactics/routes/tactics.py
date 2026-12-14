# Copyright 2021 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""``POST /tactics/<tool>``: the judge half of every Tactics tool. Each episode's kernel is served by its own
session process (:mod:`tactics.server`), so the judge's threads never fork and a crash ends that process only.
A tool in the wire table that the session does not serve answers 501. A session that cannot start is the judge's fault
(500, :data:`JUDGE_FAULT_CAUSE`); 400 is the agent's own call, one that crashed its session included; 503 is a call
that ran out of its budget and goes on when repeated. Moves are journaled on disk before they are answered, so none
of these loses one, nor does a judge restart; a journal that cannot be read or repeated is a judge fault, never a
program without the agent's moves."""

import contextlib
import sys
import threading
from collections.abc import Iterator, Mapping
from http import HTTPMethod, HTTPStatus
from pathlib import Path
from typing import Any
from urllib.parse import quote

import pydantic
from hpcagent_bench.plugin_api import (
    JUDGE_FAULT_CAUSE,
    DeviceSlot,
    EpisodeStore,
    Judge,
    JudgeAnswer,
    JudgeError,
    RouteRequest,
    Target,
    agent_root,
    canonical_parallel_form_target,
    keep_record,
    route,
)
from hpcagent_bench_plugins.tactics.mcp_endpoint import Outcome, mcp_answer

from tactics.plugin_record import (
    JOURNAL_LINE,
    PLUGIN,
    SCHEMA,
    CallEntry,
    JournalCall,
    LoggedCall,
    episode_record,
    journal_entry,
    keep_capped,
)
from tactics.server import (
    CALLS,
    CHANGING,
    MEASURING,
    POLL_S,
    Reply,
    SessionProcess,
    Setup,
    applied,
    move_text,
    session_preset,
)
from tactics.session import Restored, TuneResult
from tactics.stages.authored import load_catalogue
from tactics.stages.families import checked_families, family_of
from tactics.stages.moves import ROLLBACK, size_argument
from tactics.stages.performance import Performance
from tactics.stages.phases import checked_phases
from tactics.stages.schedule import SyncMode, checked_sync_mode
from tactics.wire import CALL_REPORT, IDENTITY, MCP_PATH, ROUTE, TOOLS

#: What a tool that needs no device holds instead of a slot.
NO_SLOT = contextlib.nullcontext(object())

#: Body fields stripped before a tool's arguments are validated: the transport's identity plus the bench's call
#: report; never a tool argument. A module constant, so no call builds the union anew.
STRIPPED = IDENTITY | CALL_REPORT

#: Seconds an unused episode keeps its processes and data; its journal stays. Above any one call's time (client
#: timeout, or budget and stop grace), or a running call's episode could get a second session beside it.
SESSION_IDLE_S = 3600.0


class Episode:
    """One episode's session processes by kernel name. A session answers one call at a time over its pipe, so
    ``lock`` serializes the episode's calls (an agent may send several at once), and ``measuring`` lets one of its
    measuring calls queue for a device slot. ``orphans`` keeps, per kernel, a finished change whose client had left, so
    that the client's retry reads the answer instead of repeating the change."""

    __slots__ = ("families", "lock", "measuring", "orphans", "phases", "sessions", "settings", "sync_mode")

    def __init__(self) -> None:
        #: The move families the episode switches off, fixed by its first call; ``None`` before it.
        self.families: tuple[str, ...] | None = None
        #: The phases the episode's agent runs, fixed by its first call; ``None`` before it.
        self.phases: tuple[str, ...] | None = None
        #: The packet's catalogue folder and requests phase (:data:`PACKET_SETTINGS`), fixed by its first call.
        self.settings: dict[str, str] | None = None
        #: How the episode makes streams and syncs (``TACTICS_SYNC_MODE``), fixed by its first call; ``None`` before it.
        self.sync_mode: str | None = None
        self.lock = threading.Lock()
        self.measuring = threading.Lock()
        self.sessions: dict[str, SessionProcess] = {}
        self.orphans: dict[str, tuple[Call, Reply]] = {}


#: A tool and its validated arguments.
Call = JournalCall

EPISODES: EpisodeStore[Episode] = EpisodeStore(lambda episode: Episode(), idle_seconds=SESSION_IDLE_S)


#: Why an episode without a folder of its own is refused: its journals and call logs would sit in the shared root, where
#: every other episode's agent reads them (owner ruling, 2026-12-14).
SHARED_ROOT_REFUSAL = (
    "Tactics serves only runs with per-agent folders (RUN_DIR holding the agent folder log): in the shared root one "
    "episode's journal reaches every other agent"
)


def episode_root(episode_id: str) -> Path:
    """The folder ``episode_id`` writes, never the shared root; an empty id passes, for the store to refuse.

    :raises ValueError: The episode has no folder of its own."""
    root = agent_root(episode_id)
    if not episode_id:
        return root
    try:
        shared = agent_root(None)
    except ValueError:
        # the bench refuses the shared root itself, so the folder it gave this episode is the episode's own
        return root
    if root.resolve() == shared.resolve():
        raise ValueError(SHARED_ROOT_REFUSAL)
    return root


def episode_of(episode_id: str) -> Episode:
    """The state of ``episode_id``'s attempt: a relaunched attempt has a new folder and starts anew. An empty id stays
    empty, for the store to refuse."""
    return EPISODES.get(episode_id and f"{episode_id}@{episode_root(episode_id)}")


def journal_file(episode_id: str, kernel: str, log: str = "journal") -> Path:
    """Where the journal of ``kernel`` lives (or its ``log``, ``calls``): beside its library. The folder may be shared,
    so the name says whose."""
    return episode_root(episode_id) / "tactics" / f"{log}-{quote(f'{episode_id}@{kernel}', safe='')}.jsonl"


def journal_of(episode_id: str, kernel: str) -> list[Call]:
    """The changes that made ``kernel``'s program, in order; none before the first.

    :raises LookupError: There is a journal and it cannot be read."""
    file = journal_file(episode_id, kernel)
    try:
        return [JOURNAL_LINE.validate_json(line) for line in file.read_text("utf-8").splitlines()]
    except FileNotFoundError:
        return []
    except (OSError, ValueError) as err:
        raise LookupError(f"the journal {file} cannot be read: {err}") from err


def call_entry(name: str, arguments: dict[str, Any], reply: Reply, tokens: object) -> CallEntry:
    """One call as the plugin record counts it, without its arguments: its outcome, the refusal's class, whether
    the agent forced a move past the compiler's check, and the agent's cumulative tokens when it made the call (the
    bench sends them with every call)."""
    result = reply.result
    dumped = result.model_dump(mode="json") if isinstance(result, pydantic.BaseModel) else result
    outcome = dumped if isinstance(dumped, dict) and "status" in dumped else {}
    if reply.error:
        status = "failed"
    elif outcome:
        status = str(outcome["status"])
    elif name == "get_performance":
        status = "restored" if isinstance(result, Restored) and result.rolled_back else "ok"
    elif name == "tune_move":
        kept = list(result.values) if isinstance(result, TuneResult) else []
        status = "kept" if any(value.status == "kept" for value in kept) else "ok"
    else:
        status = "applied" if name in CHANGING else "ok"
    kind = arguments.get("kind")
    return CallEntry(
        tool=name,
        kind=kind if isinstance(kind, str) else None,
        family=family_of(kind) if isinstance(kind, str) else None,
        status=status,
        refusal=str(outcome.get("refusal") or ""),
        forced=bool(outcome.get("forced", False)),
        phase=TOOLS[name].label,
        tokens=tokens if isinstance(tokens, int) else None,
    )


def log_call(episode_id: str, kernel: str, entry: CallEntry) -> None:
    """Append ``entry`` to the episode's call log with its index. A log that cannot be written costs the record a
    line, never the agent its call; :data:`DROPPED` counts what was lost."""
    try:
        file = journal_file(episode_id, kernel, "calls")
        file.parent.mkdir(parents=True, exist_ok=True)
        index = len(file.read_text("utf-8").splitlines()) if file.exists() else 0
        with file.open("a", encoding="utf-8") as log:
            log.write(LoggedCall(index=index, **entry.model_dump()).model_dump_json() + "\n")
    except OSError as err:
        DROPPED["calls"] += 1
        print(f"tactics: call {entry.tool} not logged: {err}", file=sys.stderr)


#: What the plugin failed to write because the disk refused it, by kind: dropped call-log lines and dropped
#: episode records. The agent's calls still went out; the counters say what the record lost.
DROPPED: dict[str, int] = {"calls": 0, "records": 0}


def keep_episode_record(episode_id: str, kernel: str, final: object, families: tuple[str, ...]) -> None:
    """The plugin record of the episode so far (``docs/plugin-record.md``), written at every finalize, since a graded
    submission always follows one; a later write replaces it."""
    try:
        file = journal_file(episode_id, kernel, "calls")
        lines = file.read_text("utf-8").splitlines() if file.exists() else []
        calls = [LoggedCall.model_validate_json(line) for line in lines]
        dumped = final.model_dump(mode="json") if isinstance(final, pydantic.BaseModel) else final
        kernels = dumped.get("kernels") if isinstance(dumped, dict) else None
        journal = [journal_entry(*call) for call in journal_of(episode_id, kernel)]
        kept = episode_record(
            kernel, calls, journal, len(kernels) if isinstance(kernels, dict) else 0, families=families
        )
        keep_capped(lambda data: keep_record(episode_root(episode_id), PLUGIN, SCHEMA, data), kept)
    except (LookupError, OSError, ValueError) as err:
        DROPPED["records"] += 1
        print(f"tactics: the plugin record of {episode_id} was not written: {err}", file=sys.stderr)


def fix_families(episode: Episode, sent: object) -> str | None:
    """Fix the episode's switched-off move families at its first call; why a call is refused, or ``None``. A call
    that names other families than the first did is refused: a run switches families off for its whole length."""
    try:
        fixed: tuple[str, ...] = tuple(sorted(checked_families(str(name) for name in first_call(sent))))
    except ValueError as err:
        return str(err)
    if episode.families is None:
        episode.families = fixed
        return None
    if episode.families != fixed:
        return f"this episode switched off {list(episode.families)} at its first call; a call cannot change that"
    return None


def fix_phases(episode: Episode, sent: object) -> str | None:
    """Fix the phases the episode's agent runs at its first call; why a call is refused, or ``None``. A call naming
    other phases than the first did is refused: a packet fixes them for the whole run."""
    try:
        manual = episode.sync_mode == SyncMode.MANUAL  # fixed before the phases, which depend on it
        fixed = tuple(p.value for p in checked_phases((str(name) for name in first_call(sent)), manual))
    except ValueError as err:
        return str(err)
    if episode.phases is None:
        episode.phases = fixed
        return None
    if episode.phases != fixed:
        return f"this episode's agent runs the phases {list(episode.phases)}, fixed at its first call"
    return None


def fix_sync_mode(episode: Episode, sent: object) -> str | None:
    """Fix the episode's synchronization mode at its first call; why a call is refused, or ``None``. A call naming
    another mode than the first did is refused: a packet fixes it for the whole run, and the phases with it."""
    names = [str(name) for name in first_call(sent)]  # the meta map sends every setting as a comma list
    if len(names) > 1:
        return f"TACTICS_SYNC_MODE names one mode, not {names}"
    try:
        fixed = checked_sync_mode(names[0] if names else "").value
    except ValueError as err:
        return str(err)
    if episode.sync_mode is None:
        episode.sync_mode = fixed
        return None
    if episode.sync_mode != fixed:
        return f"this episode synchronizes {episode.sync_mode}, fixed at its first call"
    return None


#: The packet settings a call carries as one value each (plugin.toml ``[judge_mcp] meta``): the folder of user moves
#: (``TACTICS_CATALOGUE``) and the phase entered only after a transformation request (``TACTICS_REQUESTS_AT``).
PACKET_SETTINGS = ("catalogue", "requests_at")


def sent_setting(key: str, sent: object) -> str:
    """The one value of the packet setting ``key`` a call sent, or ``""``.

    :raises ValueError: It sent more than one."""
    values = [str(value) for value in first_call(sent)]
    if len(values) > 1:
        raise ValueError(f"{key} takes one value, got {values}")
    return values[0] if values else ""


def check_settings(settings: Mapping[str, str]) -> None:
    """Check an episode's packet settings once, at its first call: the catalogue folder loads, the phase is one.

    :raises ValueError: The catalogue is no folder or an entry does not load (``CatalogueError``, naming it), or
        ``requests_at`` is no phase."""
    catalogue, requests_at = settings["catalogue"], settings["requests_at"]
    if catalogue and not Path(catalogue).is_dir():
        raise ValueError(f"the packet's catalogue {catalogue} is no folder")
    if catalogue:
        load_catalogue(Path(catalogue))
    if requests_at:
        checked_phases([requests_at])


def fix_settings(episode: Episode, body: Mapping[str, object]) -> str | None:
    """Fix the episode's :data:`PACKET_SETTINGS` at its first call, checked then; why a call is refused, or ``None``."""
    try:
        sent = {key: sent_setting(key, body.get(key)) for key in PACKET_SETTINGS}
        if episode.settings is None:
            check_settings(sent)
    except ValueError as err:
        return str(err)
    if episode.settings is None:
        episode.settings = sent
        return None
    if episode.settings != sent:
        return f"this episode's packet settings are {episode.settings}, fixed at its first call"
    return None


def first_call(sent: object) -> list[object]:
    """The families or phases a call says it runs (``sent``): a list as sent, else none."""
    return sent if isinstance(sent, list) else []


def record(episode_id: str, kernel: str, call: Call) -> None:
    """Add ``call`` to the journal, before its answer goes out."""
    file = journal_file(episode_id, kernel)
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("a", encoding="utf-8") as journal:
        journal.write(JOURNAL_LINE.dump_json(call).decode() + "\n")


#: A recorded transformation request's arguments as one line of the requests file.
REQUEST_LINE: pydantic.TypeAdapter[dict[str, Any]] = pydantic.TypeAdapter(dict[str, Any])


def record_request(episode_id: str, kernel: str, arguments: dict[str, Any]) -> None:
    """Keep a recorded transformation request whole, examples included, beside the journal: the authoring step between
    rounds reads it there. The journal keeps it too (:func:`run_call`), so a rebuilt session holds the request."""
    file = journal_file(episode_id, kernel, "requests")
    file.parent.mkdir(parents=True, exist_ok=True)
    with file.open("a", encoding="utf-8") as requests:
        requests.write(REQUEST_LINE.dump_json(arguments).decode() + "\n")


class ToolAnswer(JudgeAnswer):
    tool: str
    result: Any = None
    performance: Performance | None = None


def locked(lock: threading.Lock, gone: threading.Event) -> bool:
    """Take ``lock``, unless the client leaves first."""
    while not lock.acquire(timeout=POLL_S):
        if gone.is_set():
            return False
    return True


def holds_device(episode: Episode, kernel: str, name: str, episode_id: str) -> bool:
    """Whether the call ``name`` builds or runs code: a measuring tool, or a call a rebuild has to build for. An
    unreadable journal rebuilds, so it holds a slot too: the rebuild, not the read, decides."""
    if name in MEASURING:
        return True
    session = episode.sessions.get(kernel)
    if session is not None and session.alive:
        return False
    with contextlib.suppress(LookupError):  # session_of answers it
        return any(tool in MEASURING for tool, _ in journal_of(episode_id, kernel))
    return True


@contextlib.contextmanager
def device_slot(
    judge: Judge, episode: Episode, gone: threading.Event, terminal: bool
) -> Iterator[DeviceSlot | object | None]:
    """A device slot, ``None`` if the client left; the episode's other measuring calls wait here, holding none."""
    if not locked(episode.measuring, gone):
        yield None
        return
    try:
        with judge.device_slot(terminal) as slot:
            yield slot
    finally:
        episode.measuring.release()


def repeats_of(call: Call, reply: Reply) -> list[Call]:
    """How a new session repeats an applied change: a written kernel passed its check and a sweep timed its winner, so
    the repeat builds the source, or that winner, without checking or timing again; a sweep without one changed
    nothing. A tune_move repeats as the move at the size it kept, or not at all; a get_performance that restored the
    fastest version as its rollbacks, or not at all; an apply_moves as its moves, one by one, unchecked."""
    name, arguments = call
    if name == "write_kernel":
        return [(name, {**arguments, "checked": False})]
    if name == "tune_move":
        if not isinstance(reply.result, TuneResult):
            raise LookupError(f"repeating {name} needs what it measured, got {reply.result!r}")
        kept = [value.sizes for value in reply.result.values if value.status == "kept"]
        if not kept:
            return []
        move = {
            "kind": arguments["kind"],
            "labels": arguments["labels"],
            size_argument(arguments["kind"]): list(kept[0]),
        }
        return [("apply_move", move if arguments.get("scope") is None else {**move, "scope": arguments["scope"]})]
    if name == "get_performance":
        restored = reply.result.rolled_back if isinstance(reply.result, Restored) else 0
        return [("apply_move", {"kind": ROLLBACK, "labels": []})] * restored
    if name == "apply_moves":
        # each move its own change, as rollback takes them back; checked when the agent applied them
        return [("apply_move", move) for move in arguments["moves"]]
    return [call]


def session_of(
    episode: Episode, judge: Judge, kernel: str, episode_id: str, gone: threading.Event, slot: DeviceSlot | None
) -> SessionProcess:
    """The kernel's session; a new one repeats the episode's changes, so it is the program the agent left. A repeat
    measures nothing, and stops as the call that caused it does.

    :raises LookupError: The session could not start, or could not repeat a change."""
    session = episode.sessions.get(kernel)
    if session is not None and session.alive:
        return session
    episode.sessions.pop(kernel, None)  # its finalizer ends what a dead session left running
    journal = journal_of(episode_id, kernel)
    gpu = canonical_parallel_form_target() is Target.GPU
    root, families, phases = str(episode_root(episode_id)), episode.families or (), episode.phases or ()
    preset, settings = session_preset(judge.cfg.preset.text), episode.settings or {}
    setup = Setup(
        kernel,
        preset,
        judge.cfg.datatype,
        gpu,
        root,
        disabled_families=families,
        agent_phases=phases,
        catalogue=settings.get("catalogue", ""),
        requests_at=settings.get("requests_at", ""),
        sync_mode=episode.sync_mode or "",
    )
    session = SessionProcess(setup)
    for tool, arguments in journal:
        repeated = session.call(tool, arguments, gone, slot=slot, timed=False)
        if not applied(repeated):
            session.close()
            raise LookupError(f"repeating {tool} {arguments} failed: {repeated.error or repeated.result}")
    episode.sessions[kernel] = session
    return session


def crashed(call: Call, reply: Reply) -> Reply:
    """The answer to ``call``, whose session process died answering ``reply``: the agent's error, not the judge's."""
    name, arguments = call
    during = f"{name} ({move_text(arguments)})" if name == "apply_move" else name
    then = (
        "that change was undone and the session restarts from the last good program; try another move"
        if name in CHANGING
        else "the program is unchanged and the session restarts from it"
    )
    return Reply(error=f"{reply.error} during {during}; {then}")


def run_call(
    episode: Episode,
    judge: Judge,
    episode_id: str,
    kernel: str,
    call: Call,
    gone: threading.Event,
    slot: DeviceSlot | None = None,
) -> Reply:
    """``call`` on the kernel's session; a change whose client left keeps its answer for the retry.

    :raises LookupError: The session could not start or rebuild its program."""
    name, arguments = call
    if name in CHANGING:
        orphan = episode.orphans.pop(kernel, None)
        if orphan is not None and orphan[0] == call:
            return orphan[1]
    session = session_of(episode, judge, kernel, episode_id, gone, slot)
    reply = session.call(name, arguments, gone, slot=slot)
    if not session.alive:
        # The call's change is not journaled, so the next session is the program before it.
        del episode.sessions[kernel]
        return crashed(call, reply)
    requested = name == "request_transformation" and applied(reply)
    if requested:
        record_request(episode_id, kernel, arguments)
    changed = name in CHANGING and not reply.error
    # a recorded request is journaled whole too: a rebuilt session holds it, and round 2 reads it from the journal
    journaled = (repeats_of(call, reply) if changed and applied(reply) else []) + ([call] if requested else [])
    for repeat in journaled:
        try:
            record(episode_id, kernel, repeat)
        except OSError as err:
            # Unrecorded, the change would vanish with this session: it goes now, and the agent is told.
            session.close()
            del episode.sessions[kernel]
            return Reply(error=f"the change could not be journaled: {err}", ended=True)
    if changed and gone.is_set():
        episode.orphans[kernel] = (call, reply)
    return reply


def answer(name: str, reply: Reply) -> tuple[int, JudgeAnswer]:
    if reply.ended:
        error = f"{name}: {reply.error}; your moves are kept: the next call repeats them in a fresh session"
        return HTTPStatus.INTERNAL_SERVER_ERROR, JudgeError(error=error, cause=JUDGE_FAULT_CAUSE)
    if reply.stopped:
        return HTTPStatus.SERVICE_UNAVAILABLE, JudgeError(error=reply.error)
    if reply.error:
        return HTTPStatus.BAD_REQUEST, JudgeError(error=f"{name}: {reply.error}")
    return HTTPStatus.OK, ToolAnswer(tool=name, result=reply.result, performance=reply.performance)


def outcome(judge: Judge, name: str, body: Mapping[str, object], episode_id: str, terminal: bool) -> Outcome:
    """The answer to the tool ``name`` called with ``body`` (its arguments and the identity fields) for the episode."""
    entry = TOOLS.get(name)
    if entry is None:
        return HTTPStatus.NOT_FOUND, JudgeError(error=f"no tactics tool {name!r}; tools: {sorted(TOOLS)}")
    if name not in CALLS:
        error = f"{name} ({entry.label} phase) is not implemented yet; this run serves {sorted(CALLS)}"
        return HTTPStatus.NOT_IMPLEMENTED, JudgeError(error=error, cause="not-implemented")
    try:
        episode_root(episode_id)
    except ValueError as err:
        return HTTPStatus.INTERNAL_SERVER_ERROR, JudgeError(error=f"{name}: {err}", cause=JUDGE_FAULT_CAUSE)
    kernel = str(body.get("kernel") or "")
    tokens = body.get("tokens")
    try:
        args = entry.args.model_validate({k: v for k, v in body.items() if k not in STRIPPED})
    except pydantic.ValidationError as err:
        log_call(episode_id, kernel, call_entry(name, dict(body), Reply(error=str(err)), tokens))
        return HTTPStatus.BAD_REQUEST, JudgeError(error=f"{name}: {err}")
    episode = episode_of(episode_id)
    refused = (
        fix_families(episode, body.get("disabled_families"))
        or fix_sync_mode(episode, body.get("sync_mode"))
        or fix_phases(episode, body.get("agent_phases"))
        or fix_settings(episode, body)
    )
    if refused is not None:
        log_call(episode_id, kernel, call_entry(name, args.model_dump(), Reply(error=refused), tokens))
        return HTTPStatus.BAD_REQUEST, JudgeError(error=f"{name}: {refused}")
    # The slot first: a call waiting for a slot blocks nothing of its own episode. Only what builds or runs code takes
    # one; a read or a move answers while other agents measure.
    measuring = holds_device(episode, kernel, name, episode_id)
    with judge.client_left() as gone, device_slot(judge, episode, gone, terminal) if measuring else NO_SLOT as slot:
        if slot is None or not locked(episode.lock, gone):
            return None
        held = slot if isinstance(slot, DeviceSlot) else None
        try:
            reply = run_call(episode, judge, episode_id, kernel, (name, args.model_dump()), gone, held)
            # under the episode's lock, so the log's indices follow the order the calls ran in
            log_call(episode_id, kernel, call_entry(name, args.model_dump(), reply, tokens))
            if name == "finalize" and not reply.error:
                keep_episode_record(episode_id, kernel, reply.result, episode.families or ())
        except LookupError as err:
            error = f"{name}: the session could not start: {err}"
            return HTTPStatus.INTERNAL_SERVER_ERROR, JudgeError(error=error, cause=JUDGE_FAULT_CAUSE)
        finally:
            episode.lock.release()
        return answer(name, reply)


@route(ROUTE, methods=(HTTPMethod.POST,))
def serve(judge: Judge, request: RouteRequest) -> None:
    """``POST /tactics/<tool>``: one tool call; ``POST /tactics/mcp``: the same tools over MCP (:mod:`.mcp`)."""
    name = request.parts[1] if len(request.parts) > 1 else ""
    if name == MCP_PATH:
        done = mcp_answer(judge, request, outcome)
    else:
        done = outcome(judge, name, request.body, request.episode_id, bool(request.query.get("terminal")))
    if done is not None:
        judge.reply(*done)
