# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The HPCAgent-Bench columns of Tactics. ``tactics_reference`` is the column an agent's run is compared against. No
LLM: the kernel's reference solution (``reference_solutions/<kernel>.py``) picks the moves, Tactics' default moves
when the kernel has none, and scopes, placement and code generation run on the same defaults the agent's session uses.
``tactics_stub`` and ``tactics_two_stage`` stand in for an LLM agent in CI, through the tools an agent calls.

A package of its own beside ``tactics``: it imports HPCAgent-Bench, which no ``tactics`` module may."""

import hashlib
import pathlib
import random
import re
import shutil
import sys
import tempfile
import weakref
from typing import Any, ClassVar

import pydantic
from hpcagent_agent.tools import http_json
from hpcagent_bench import config
from hpcagent_bench.flags import ncores
from hpcagent_bench.harness.envelope import Submission
from hpcagent_bench.harness.optimizers import FlavorOptimizer
from hpcagent_bench.harness.requests_api import Requests
from hpcagent_bench.harness.sandbox import shared_dir
from hpcagent_bench.harness.task import Task
from hpcagent_bench.harness.tools import JudgeClient
from hpcagent_bench.spec import resolve_preset

import reference_solutions
from tactics.plugin_record import SCHEMA, JournalCall, episode_record, journal_entry, keep_capped
from tactics.replay import Context, Script, Solution, baseline, load_solution
from tactics.records import KernelStatus, MoveStatus
from tactics.run_settings import RunSettings
from tactics.server import start
from tactics.stages.categories import Group, MoveName
from tactics.session import DEFAULTS_PREFIX, KernelFocus, KernelInfo, KernelOutcome, Session
from tactics.answer_models import Move, MoveResult, PhaseStep, StepStatus
from tactics.bench_data import Setup, session_preset

__all__ = [
    "DefaultOptimizer",
    "NoWaveOptimizer",
    "ReferenceOptimizer",
    "StubAgent",
    "TwoStageStub",
    "reference_solution",
    "solution_paths",
]

#: Where the reference solutions live, one ``<kernel>.py`` each: the installed package, wherever the install put it.
SOLUTIONS = pathlib.Path(reference_solutions.__file__).parent


def solution_paths() -> list[pathlib.Path]:
    """Every reference solution, in name order. The package's own ``__init__.py`` is none."""
    return sorted(path for path in SOLUTIONS.glob("*.py") if path.name != "__init__.py")


def reference_solution(kernel: str) -> Solution | None:
    """The reference solution of ``kernel``, or ``None`` when it has none."""
    path = SOLUTIONS / f"{pathlib.PurePath(kernel).name}.py"
    return load_solution(path) if path.is_file() else None


def applied_journal(session: Session) -> list[JournalCall]:
    """The changes a column made, as the plugin record's journal holds an agent's tool calls."""
    return [journal_call(session, done) for done in session.applied]


def journal_call(session: Session, done: MoveResult) -> JournalCall:
    """The tool call that makes the change ``done``, with its arguments. A written kernel's files are the last ones."""
    if done.move is not None:
        return "apply_move", done.move.model_dump(mode="json", exclude_defaults=True)
    if done.kind.startswith(DEFAULTS_PREFIX):
        return "run_defaults", {"stage": done.kind.removeprefix(DEFAULTS_PREFIX)}
    match done.kind:
        case MoveName.DEFINE_SCOPE:
            return "set_scope", {"labels": list(done.labels)}
        case MoveName.UNSET_SCOPE:
            return "unset_scope", {"name": done.labels[0]}
        case MoveName.WRITE_KERNEL:
            return journal_entry("write_kernel", {"files": session.kernel_files(done.labels[0])})
    raise ValueError(f"no tool call makes the change {done.kind}")


class ReferenceOptimizer(FlavorOptimizer):
    """Replays the kernel's reference moves (default moves without one), then finalizes on Tactics' defaults. Its
    plugin record says which it was."""

    __slots__ = ()
    #: Whether the column reads the kernel's reference solution. The default column does not.
    references: ClassVar[bool] = True
    #: What the column's session fixes. Nothing switched off by default.
    settings: ClassVar[RunSettings] = RunSettings()

    def tune(self, task: Task, pipeline: str) -> Submission:
        gpu = task.image != "cpu"
        service = config.current().service
        # the service's preset is a token ("XL+fuzz"); the judge grades on the preset it resolves to, and a fuzzed
        # one keeps its rung only through session_preset
        preset = session_preset(resolve_preset(service.preset).text)
        session, _, _ = start(
            Setup(kernel=task.kernel, preset=preset, datatype=service.datatype, gpu=gpu, settings=self.settings)
        )
        script = Script(session)
        solution = reference_solution(task.kernel) if self.references else None
        if solution is None and self.references:
            print(f"tactics_reference: {task.kernel} has no reference solution; default moves", file=sys.stderr)
        solve = solution.solve if solution is not None else baseline
        solve(script, Context("gpu" if gpu else "cpu", ncores(), preset))
        # the judge reads an episode's library from the episode's folder, the one writable folder under /shared
        root = self._workdir or pathlib.Path(shared_dir()) / "tactics"
        root.mkdir(parents=True, exist_ok=True)
        out = pathlib.Path(tempfile.mkdtemp(prefix=f"reference-{pathlib.PurePath(task.kernel).name}-", dir=root))
        final = session.finalize(out)
        self.keep_episode_record(task.kernel, applied_journal(session), len(final.kernels), solution is not None)
        submission = Submission(
            language=task.language,
            library=str(final.library),
            workspace_bytes=final.workspace_bytes,
            requests=Requests.validate(final.requests),
        )
        # an episode's folder outlives this process: a deferred /submit grades the library after the run
        if self._workdir is None:
            weakref.finalize(submission, shutil.rmtree, str(out), ignore_errors=True)
        return submission

    def keep_episode_record(self, kernel: str, journal: list[JournalCall], kernels: int, replayed: bool) -> None:
        """The column's plugin record, beside the library in the episode's folder. None without one."""
        if self._workdir is None:
            return
        reference = replayed if self.references else None
        record = episode_record(kernel, [], journal, kernels, self.settings, reference)
        try:
            keep_capped(lambda data: self.keep_record(SCHEMA, data), record)
        except ValueError as err:
            print(f"{self.fname}: the plugin record was not written: {err}", file=sys.stderr)


class DefaultOptimizer(ReferenceOptimizer):
    """Tactics' default moves on every kernel, with no model and no reference solution: the floor every
    comparison starts from."""

    __slots__ = ()
    references: ClassVar[bool] = False


class NoWaveOptimizer(DefaultOptimizer):
    """The canonical form without wavefronts, finished by Tactics' default scopes, placement and code generation:
    every move is off, so the default moves stage skews and fuses nothing. Against ``tactics_default`` it
    gives the default moves' gain, the wavefronts included."""

    __slots__ = ()
    settings: ClassVar[RunSettings] = RunSettings(disabled=frozenset({Group.ALL}))


#: Reads a judge answer's JSON.
ANSWER: pydantic.TypeAdapter[dict[str, Any]] = pydantic.TypeAdapter(dict[str, Any])

#: Moves the stub agent applies at most.
STUB_MOVES = 3


class Finalized(pydantic.BaseModel):
    """What a submission takes of ``finalize``'s answer, whose ``requests`` travel as relayout's JSON."""

    library: str
    workspace_bytes: str
    requests: dict[str, object] = {}


def tool[T](name: str, kernel: str, answer: type[T], /, **args: object) -> T:
    """One Tactics tool call as the agent's tool makes it (``POST /tactics/<name>`` under the episode's identity), its
    result read as an ``answer``. Raises with the judge's error."""
    # the bench's own client: it proves this process to the judge, by the episode's token or the harness's key
    client = JudgeClient(rank=http_json.judge_rank(), timeout=http_json.judge_timeout())
    sent = ANSWER.validate_json(client.post(f"/tactics/{name}", {**args, "kernel": kernel}))
    return pydantic.TypeAdapter(answer).validate_python(sent["result"])


def advance_phase(kernel: str, phase: str) -> None:
    """End the kernel's phase as the agent's ``advance_phase`` tool does. Raises unless Tactics moved it to
    ``phase``."""
    step = tool("advance_phase", kernel, PhaseStep)
    if step.status is not StepStatus.MOVED or step.phase != phase:
        raise RuntimeError(f"advance_phase, expected {phase}: {step}")


def seeded(kernel: str) -> random.Random:
    """A generator seeded by the kernel's name, so a stub's run is repeatable."""
    return random.Random(int.from_bytes(hashlib.sha256(kernel.encode()).digest()[:8], "big"))


def apply_moves(kernel: str, pick: random.Random) -> None:
    """Up to :data:`STUB_MOVES` legal moves, chosen by ``pick``."""
    tool("get_cpf", kernel, str)
    for _ in range(STUB_MOVES):
        moves = tool("list_moves", kernel, list[Move])
        if not moves:
            break
        move = pick.choice(moves)
        tool("apply_move", kernel, MoveResult, kind=move.kind, labels=move.labels)


def finalized(task: Task) -> Submission:
    """The library ``finalize`` builds from the kernel's session, as the submission."""
    final = tool("finalize", task.kernel, Finalized)
    return Submission(
        language=task.language,
        library=final.library,
        workspace_bytes=final.workspace_bytes,
        requests=Requests.validate(final.requests),
    )


def doalls(kernel: str) -> list[str]:
    """The labels of the top-level doalls, read from the tree with its states open."""
    states = re.findall(r"\bstate\d+\b", tool("view_tree", kernel, str))
    return re.findall(r"\bdoall\d+\b", tool("view_tree", kernel, str, expand=states))


def set_one_scope(kernel: str, pick: random.Random) -> None:
    """Make one doall, chosen by ``pick``, a kernel, when the program has a doall."""
    labels = doalls(kernel)
    if labels:
        done = tool("set_scope", kernel, MoveResult, labels=[pick.choice(labels)])
        if done.status is not MoveStatus.APPLIED:
            raise RuntimeError(f"set_scope: {done}")


def write_back(kernel: str, name: str) -> None:
    """``write_kernel`` of the units ``focus_kernel`` showed of the kernel ``name``, unchanged. Refused or wrong
    raises."""
    focused = tool("focus_kernel", kernel, KernelFocus, name=name)
    units = {file: text for file, text in focused.files.items() if file not in focused.read_only}
    done = tool("write_kernel", kernel, KernelOutcome, files=units)
    if done.status not in (KernelStatus.OK, KernelStatus.UNCHECKED):
        raise RuntimeError(f"write_kernel {name}: {done}")


class StubAgent(FlavorOptimizer):
    """``tactics_stub``: the benchmark's CI stand-in for an LLM agent on the Tactics packet. Through the packet's
    own tools it reads the CPF, applies up to :data:`STUB_MOVES` legal moves picked by a generator seeded by the
    kernel's name (so a run is repeatable), finalizes and returns the library to submit."""

    __slots__ = ()

    def tune(self, task: Task, pipeline: str) -> Submission:
        apply_moves(task.kernel, seeded(task.kernel))
        return finalized(task)


class TwoStageStub(FlavorOptimizer):
    """``tactics_two_stage``: the stand-in for an LLM agent on the two-stage packet, structured then unstructured.
    It walks every phase of ``tactics-full`` through the agent's tools and Tactics' phase gate: the moves
    :class:`StubAgent` applies, one scope, the scoped phase passed, each kernel read and written back unchanged,
    then finalize. Repeatable for the same reason."""

    __slots__ = ()

    def tune(self, task: Task, pipeline: str) -> Submission:
        kernel, pick = task.kernel, seeded(task.kernel)
        apply_moves(kernel, pick)
        advance_phase(kernel, "scopes")
        set_one_scope(kernel, pick)
        advance_phase(kernel, "scoped")
        advance_phase(kernel, "kernels")
        for info in tool("list_kernels", kernel, list[KernelInfo]):
            write_back(kernel, info.name)
        return finalized(task)
