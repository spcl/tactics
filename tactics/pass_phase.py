# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The tools of the MLIR and LLVM agent (docs/design/mlir-llvm-agent.rst) on a :class:`~tactics.session.Session`: the
agent's own pass pipeline for every CPU kernel, as text or as compiler passes applied one at a time as moves."""

from __future__ import annotations

import shutil
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

from tactics.answer_models import Device, MoveResult
from tactics.build.pass_moves import (
    KINDS,
    NEEDS,
    PassProgram,
    Pipeline,
    ir_text,
    llvm_after,
    llvm_outline,
    made_move,
    mlir_after,
    mlir_outline,
    outline_text,
    registered,
)
from tactics.build.pipelines import PipelineError, PipelineIr, pipeline_compiler, pipeline_syntax_error, tools
from tactics.records import Refusal, Refused
from tactics.session import Session, illegal
from tactics.stages.categories import MoveName
from tactics.stages.placement import kernel_device


def copied_unit(unit: Path, folder: Path) -> Path:
    """``unit`` copied into ``folder``, which is made."""
    folder.mkdir(parents=True, exist_ok=True)
    return Path(shutil.copy(unit, folder))


def set_pipeline(session: Session, ir: PipelineIr, pipeline: str) -> MoveResult:
    """Build every kernel through the agent's own pass ``pipeline`` from now on (``ir``: ``llvm`` for ``opt
    -passes``, ``mlir`` for ``polygeist-opt --pass-pipeline``): the LLVM and MLIR agents' one setting, undone by
    ``rollback``. The pipeline's syntax is checked now. Each build is checked by the reference at ``performance``
    and never proven."""
    kind = f"{ir}-pipeline"
    try:
        reason = pipeline_syntax_error(ir, pipeline_compiler(), pipeline)
    except PipelineError as err:
        reason = str(err)
    if reason:
        refused = Refused(reason, Refusal.ARGUMENT)
        return illegal(kind, (), refused)

    def change() -> None:
        session.pipeline = Pipeline(ir, pipeline)

    return session.program_change(kind, f"every kernel builds through {pipeline}", change)


def pass_program(session: Session) -> PassProgram:
    """The MLIR and LLVM moves applied so far and the agent's phase."""
    if session.pipeline is not None and isinstance(session.pipeline.spec, PassProgram):
        return session.pipeline.spec
    return PassProgram()


def pass_units(session: Session, folder: Path) -> dict[str, Path]:
    """A copy in ``folder`` of each CPU kernel's CPF unit, as the moves start from it: made on a trial when the
    program has no kernels yet."""
    source = session
    if not session.kernels():
        source = session.trial()
        source.default_scopes()
    try:
        return {
            name: copied_unit(source.default_kernel(name).unit, folder / name)
            for name, ext in source.kernels().items()
            if kernel_device(ext) is Device.CPU
        }
    finally:
        if source is not session:
            shutil.rmtree(source.work_dir, ignore_errors=True)


def pass_ir(session: Session, program: PassProgram, folder: Path) -> dict[str, str]:
    """Each CPU kernel's IR after ``program``'s moves, MLIR in the MLIR phase, LLVM after: built in ``folder``.

    :raises PipelineError: A step failed, with its output."""
    compiler = pipeline_compiler()
    out: dict[str, str] = {}
    for name, copy_of in pass_units(session, folder).items():
        if program.phase is PipelineIr.MLIR:
            out[name] = mlir_after(copy_of, compiler, program.of(PipelineIr.MLIR)).read_text()
        else:
            out[name] = ir_text(llvm_after(copy_of, compiler, program))
    return out


def list_pass_moves(session: Session) -> str:
    """The moves of the agent's phase this machine's tools run, with their arguments and the pass each runs.

    :raises PipelineError: The machine has no clang."""
    compiler = pipeline_compiler()
    phase = pass_program(session).phase
    lines = [f"phase {phase}"]
    for kind, spec in KINDS[phase].items():
        if not registered(compiler, phase, spec.passes):
            continue
        takes = [name for name, _ in spec.options] + [name for name, _ in spec.knobs if name]
        arguments = f" ({', '.join(takes)})" if takes else ""
        lines.append(f"{kind}{arguments}: {spec.passes}{'; ' + spec.help if spec.help else ''}")
    return "\n".join(lines)


def apply_pass_move(session: Session, kind: str, arguments: Mapping[str, object] | None = None) -> MoveResult:
    """Append the move ``kind`` of the agent's phase: refused when it changes no kernel's IR or a tool fails on
    it, with the tool's output. ``rollback`` takes the last move or phase switch back."""
    if kind == MoveName.ROLLBACK:
        return session.undo()
    program = pass_program(session)
    move = made_move(program.phase, kind, dict(arguments or {}))
    if isinstance(move, str):
        return illegal(kind, (), Refused(move, Refusal.ARGUMENT))
    after = PassProgram(program.phase, (*program.moves, move))
    with tempfile.TemporaryDirectory(dir=session.work_dir) as scratch:
        try:
            before_ir = pass_ir(session, program, Path(scratch) / "before")
            after_ir = pass_ir(session, after, Path(scratch) / "after")
        except PipelineError as err:
            return illegal(kind, (), Refused(f"failed: {err}", Refusal.ARGUMENT))
    if before_ir == after_ir:
        return illegal(kind, (), Refused(f"no change: {move.text()} left every kernel as it was", Refusal.ARGUMENT))

    def change() -> None:
        session.pipeline = Pipeline(PipelineIr.MOVES, after)

    return session.program_change(f"{program.phase}-{kind}", f"{move.text()} {' '.join(move.knobs())}".strip(), change)


def advance_pass_phase(session: Session) -> MoveResult:
    """From the MLIR moves to the LLVM moves. The MLIR moves are closed after it."""
    program = pass_program(session)
    if program.phase is PipelineIr.LLVM:
        return illegal("advance-pass-phase", (), Refused("the LLVM phase is the last one", Refusal.ARGUMENT))

    def change() -> None:
        session.pipeline = Pipeline(PipelineIr.MOVES, PassProgram(PipelineIr.LLVM, program.moves))

    return session.program_change("advance-pass-phase", "LLVM moves from now on", change)


def view_ir(session: Session, loops: Sequence[str] = ()) -> str:
    """One row per loop of every CPU kernel after the moves so far: ``for``/``sfor``/``par`` rows of the MLIR
    phase with their bounds, ``loop`` rows of the LLVM phase with their header block and vector width. ``loops``
    names rows whose IR is printed too (the whole function in the LLVM phase)."""
    program = pass_program(session)
    compiler = pipeline_compiler()
    parts = []
    with tempfile.TemporaryDirectory(dir=session.work_dir) as scratch:
        for name, ir in pass_ir(session, program, Path(scratch)).items():
            if program.phase is PipelineIr.MLIR:
                rows = mlir_outline(ir)
            else:
                path = Path(scratch) / name / "view.ll"
                path.write_text(ir)
                rows = llvm_outline(path, tools(compiler, ("opt",), NEEDS)["opt"])
            parts.append(f"{name} ({program.phase}):\n{outline_text(rows)}")
            if any(label in loops for label, _, _ in rows):
                parts.append(ir)
    return "\n\n".join(parts)
