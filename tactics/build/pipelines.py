# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""LLVM and MLIR compiler-pass pipeline builds for kernels: runs ``opt -passes=...`` or ``cgeist`` + ``polygeist-opt``
+ :data:`MLIR_LOWERING` and compiles with ``-disable-llvm-optzns`` into the standard kernel static/shared libraries."""

from __future__ import annotations

import os
import shlex
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from tactics.build.toolchain import (
    COMPILE_TIMEOUT_S,
    CXX_STD,
    ERROR_TAIL,
    PROBE_TIMEOUT_S,
    archive_commands,
    openmp_compile_flags,
    openmp_link_flags,
    sealed_probe,
    sidecar_path,
)
from tactics.build.toolchain import run as toolchain_run
from tactics.records import Name


class PipelineIr(Name):
    """What the agent's own passes run on: the text of an LLVM or an MLIR pipeline, or its named moves, MLIR first and
    then LLVM (:mod:`tactics.build.pass_moves`)."""

    LLVM = "llvm"
    MLIR = "mlir"
    MOVES = "moves"


#: The front end's flags for IR that passes may still change: no optimization, and no ``optnone`` on functions.
#: OpenMP comes from the compiler's own flags in :func:`emit_flags`, not from this constant.
EMIT_FLAGS: tuple[str, ...] = ("-O0", "-Xclang", "-disable-O0-optnone", "-fPIC", "-march=native")
#: The back end's flags: code generation at -O3, with no IR pass of clang's own.
BACKEND_FLAGS: tuple[str, ...] = ("-O3", "-Xclang", "-disable-llvm-optzns", "-fPIC", "-march=native", "-c")
#: cgeist's flags: affine MLIR from the unit (the bench's Polygeist column uses the same).
CGEIST_FLAGS: tuple[str, ...] = ("-S", "-O0", "--raise-scf-to-affine")
#: polygeist-opt's lowering after the agent's pipeline: to the LLVM dialect with bare-pointer memrefs.
MLIR_LOWERING: tuple[str, ...] = (
    "--lower-affine",
    "--convert-scf-to-openmp",
    "--convert-polygeist-to-llvm=use-c-style-memref=1",
)


@lru_cache(maxsize=None, typed=True)
def cgeist_flags(compiler: str) -> tuple[str, ...]:
    """cgeist's flags, with the compiler's own builtin headers (``stddef.h``): Polygeist installs no clang resource
    directory of its own, so without them every unit that includes a C++ standard header fails.

    :raises PipelineError: The compiler names no resource directory, or it holds no headers."""
    done = sealed_probe([compiler, "-print-resource-dir"])
    if done is None or done.returncode != 0:
        raise PipelineError(f"{compiler} -print-resource-dir failed: cgeist needs the compiler's builtin headers")
    resource = Path(done.stdout.strip()) / "include"
    if not resource.is_dir():
        raise PipelineError(f"{compiler} has no builtin headers for cgeist: {resource} is no folder")
    return (*CGEIST_FLAGS, "-I", str(resource))


class PipelineError(RuntimeError):
    """A step of the pipeline failed. The message names the step and ends with the tool's output."""


#: The compiler of a pipeline build: its IR is LLVM's, so it is clang.
PIPELINE_COMPILER = "clang++"


def pipeline_compiler() -> str:
    """The path of :data:`PIPELINE_COMPILER`.

    :raises PipelineError: This machine has none."""
    found = shutil.which(PIPELINE_COMPILER)
    if found is None:
        raise PipelineError(f"no {PIPELINE_COMPILER} on this machine")
    return found


def run_step(step: str, command: Sequence[str], timeout: float | None = COMPILE_TIMEOUT_S) -> None:
    """Run a compiler step under the seal and the timeout of :func:`tactics.build.toolchain.run`, else a
    ``PipelineError``."""
    try:
        toolchain_run(list(command), timeout=timeout)
    except RuntimeError as err:
        raise PipelineError(f"{step} failed: {shlex.join(command)}\n{err}") from err


def sibling(compiler: str, tool: str) -> str | None:
    """``tool`` from the LLVM installation of ``compiler`` (its IR must match the compiler's version), else from
    PATH."""
    found = shutil.which(compiler)
    if found is not None:
        beside = Path(os.path.realpath(found)).parent / tool
        if beside.exists():
            return str(beside)
    return shutil.which(tool)


def tools(compiler: str, names: Sequence[str], needs: str) -> dict[str, str]:
    """The tools ``names`` for ``compiler``.

    :raises PipelineError: The machine lacks one, with what ``needs`` them."""
    found = {name: path for name in names if (path := sibling(compiler, name)) is not None}
    absent = [name for name in names if name not in found]
    if absent:
        raise PipelineError(f"this machine has no {absent}; {needs}")
    return found


def emit_flags(compiler: str) -> list[str]:
    """The front end's flags for ``compiler``: :data:`EMIT_FLAGS` with its own OpenMP compile flags, so a clang
    build selects libomp instead of its default runtime."""
    return [*EMIT_FLAGS, *openmp_compile_flags(compiler)]


def backend_flags(compiler: str) -> list[str]:
    """The back end's flags for ``compiler``: :data:`BACKEND_FLAGS` with its own OpenMP compile flags."""
    return [*BACKEND_FLAGS, *openmp_compile_flags(compiler)]


def archived(compiler: str, objects: Sequence[Path], archive: Path, link: Sequence[str]) -> None:
    """``archive`` from ``objects``, and its shared twin, which the oracle check loads: the one shared
    :func:`tactics.build.toolchain.archive_commands`, issued through :func:`run_step`, with the toolchain's OpenMP link
    flags."""
    archive.unlink(missing_ok=True)
    ar_cmd, link_cmd = archive_commands(
        archive, objects, archive.with_suffix(".so"), compiler, [*openmp_link_flags(compiler), *link]
    )
    run_step("ar", ar_cmd)
    run_step("link", link_cmd)


def compiled_ir(compiler: str, ir: Path) -> Path:
    obj = ir.with_suffix(".o")
    run_step("back end", [compiler, *backend_flags(compiler), str(ir), "-o", str(obj)])
    return obj


def build_llvm_pipeline(units: Sequence[Path], compiler: str, passes: str, archive: Path, link: Sequence[str]) -> None:
    """``archive`` from ``units`` through ``opt -passes=<passes>``, else a ``PipelineError`` with the output."""
    opt = sibling(compiler, "opt")
    if opt is None:
        raise PipelineError(f"no opt beside {compiler} on this machine")
    objects = []
    for unit in units:
        ir, optimized = sidecar_path(unit.parent, unit, ".ll"), sidecar_path(unit.parent, unit, ".opt.ll")
        run_step(
            "front end",
            [compiler, *emit_flags(compiler), f"-std={CXX_STD}", "-emit-llvm", "-S", str(unit), "-o", str(ir)],
        )
        run_step("opt", [opt, f"-passes={passes}", str(ir), "-S", "-o", str(optimized)])
        objects.append(compiled_ir(compiler, optimized))
    archived(compiler, objects, archive, link)


def lowered_to_llvm(unit: Path, moved: Path, found: Mapping[str, str]) -> Path:
    """The affine MLIR ``moved`` of ``unit`` as LLVM IR, beside the unit, by the fixed lowering of the tools
    ``found``."""
    lowered, ir = sidecar_path(unit.parent, unit, ".llvm.mlir"), sidecar_path(unit.parent, unit, ".ll")
    run_step("lowering", [found["polygeist-opt"], str(moved), *MLIR_LOWERING, "-o", str(lowered)])
    run_step("mlir-translate", [found["mlir-translate"], "--mlir-to-llvmir", str(lowered), "-o", str(ir)])
    return ir


def build_mlir_pipeline(
    units: Sequence[Path], compiler: str, pipeline: str, archive: Path, link: Sequence[str]
) -> None:
    """``archive`` from ``units`` through cgeist, ``polygeist-opt --pass-pipeline=<pipeline>`` and the fixed lowering.

    :raises PipelineError: A tool is missing or a step failed, with its output."""
    found = tools(compiler, ("cgeist", "polygeist-opt", "mlir-translate"), "the MLIR pipeline needs Polygeist")
    objects = []
    for unit in units:
        affine, moved = sidecar_path(unit.parent, unit, ".mlir"), sidecar_path(unit.parent, unit, ".opt.mlir")
        run_step("cgeist", [found["cgeist"], str(unit), *cgeist_flags(compiler), "-o", str(affine)])
        run_step("pipeline", [found["polygeist-opt"], str(affine), f"--pass-pipeline={pipeline}", "-o", str(moved)])
        objects.append(compiled_ir(compiler, lowered_to_llvm(unit, moved, found)))
    archived(compiler, objects, archive, link)


@dataclass(frozen=True, slots=True)
class IrTool:
    """The tool that runs passes on one IR, its pipeline option, the option that drops its output, and an empty
    module of the IR, on which a pipeline's syntax is checked."""

    tool: str
    option: str
    quiet: str
    empty: str


IR_TOOLS: dict[PipelineIr, IrTool] = {
    PipelineIr.LLVM: IrTool("opt", "-passes", "-disable-output", ""),
    PipelineIr.MLIR: IrTool("polygeist-opt", "--pass-pipeline", "-o=/dev/null", "module {}\n"),
}


def pipeline_syntax_error(ir: PipelineIr, compiler: str, pipeline: str) -> str:
    """Empty when the tool of ``ir`` parses ``pipeline`` (run on an empty module), else the tool's message."""
    kind = IR_TOOLS[ir]
    tool = sibling(compiler, kind.tool)
    if tool is None:
        return f"this machine has no {kind.tool} for the {ir} pipeline"
    done = sealed_probe([tool, f"{kind.option}={pipeline}", kind.quiet], input_text=kind.empty, timeout=PROBE_TIMEOUT_S)
    if done is None:
        return f"the {ir} pipeline probe failed to run (missing tool or timeout)"
    return "" if done.returncode == 0 else (done.stdout + done.stderr)[-ERROR_TAIL:].strip()
