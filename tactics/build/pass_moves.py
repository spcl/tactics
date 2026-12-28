# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Step-by-step MLIR and LLVM pass moves (``docs/design/mlir-llvm-agent.rst``): runs MLIR moves with
``canonicalize,cse``, lowers to LLVM IR, and runs one ``opt`` per LLVM move."""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import NamedTuple

from pydantic import TypeAdapter

from tactics.build.pipelines import (
    PipelineError,
    PipelineIr,
    archived,
    cgeist_flags,
    compiled_ir,
    lowered_to_llvm,
    pipeline_syntax_error,
    run_step,
    tools,
)
from tactics.build.toolchain import ERROR_TAIL, PROBE_TIMEOUT_S, sealed_probe, sidecar_path

#: The tools the moves run, beside the compiler.
TOOLS = ("cgeist", "polygeist-opt", "mlir-translate", "opt")
NEEDS = "the MLIR and LLVM moves need Polygeist and LLVM"


@dataclass(frozen=True, slots=True)
class PassKind:
    """One kind of move: the pass it runs, and for each argument the pass option (``{name=value}``) or the ``opt``
    knob (``-name=value``) it fills."""

    passes: str
    options: tuple[tuple[str, str], ...] = ()
    knobs: tuple[tuple[str, str], ...] = ()
    help: str = ""


MLIR_KINDS: dict[str, PassKind] = {
    "fuse": PassKind("affine-loop-fusion", (("mode", "mode"),), help="mode: greedy, producer or sibling"),
    "tile": PassKind("affine-loop-tile", (("tile_sizes", "tile-sizes"),), help="tile_sizes: one size per loop"),
    "unroll": PassKind("affine-loop-unroll", (("factor", "unroll-factor"),)),
    "unroll-jam": PassKind("affine-loop-unroll-jam", (("factor", "unroll-jam-factor"),)),
    "scalar-replace": PassKind("affine-scalrep"),
    "hoist-invariant": PassKind("affine-loop-invariant-code-motion"),
    "copy-to-buffer": PassKind("affine-data-copy-generate"),
    "vectorize": PassKind("affine-super-vectorize", (("width", "virtual-vector-size"),)),
    "coalesce": PassKind("affine-loop-coalescing"),
    "peel": PassKind("scf-for-loop-peeling"),
    "parallelize": PassKind("affine-parallelize"),
}
LLVM_KINDS: dict[str, PassKind] = {
    "cleanup": PassKind(
        "cgscc(inline),function(sroa,early-cse,instcombine,simplifycfg)", help="inlines calls, then scalar cleanup"
    ),
    "hoist-invariant": PassKind("loop-mssa(licm)"),
    "interchange": PassKind("loop(loop-interchange)"),
    "fuse": PassKind("loop-fusion"),
    "distribute": PassKind("loop-distribute", knobs=(("", "enable-loop-distribute"),)),
    "flatten": PassKind("loop(loop-flatten)"),
    "unroll-jam": PassKind("loop(loop-unroll-and-jam)", knobs=(("factor", "unroll-and-jam-count"),)),
    "vectorize": PassKind(
        "loop-vectorize",
        knobs=(("width", "force-vector-width"), ("interleave", "force-vector-interleave")),
        help="width: lanes, interleave: vector bodies per iteration",
    ),
    "slp": PassKind("slp-vectorizer"),
    "unroll": PassKind("loop-unroll", knobs=(("factor", "unroll-count"),)),
    "version-aliasing": PassKind("loop-versioning"),
    "prefetch": PassKind("loop-data-prefetch", knobs=(("distance", "prefetch-distance"),)),
    "polly": PassKind("polly", knobs=(("tile_size", "polly-default-tile-size"),)),
}
KINDS: dict[PipelineIr, dict[str, PassKind]] = {PipelineIr.MLIR: MLIR_KINDS, PipelineIr.LLVM: LLVM_KINDS}


@dataclass(frozen=True, slots=True)
class PassMove:
    """One applied move: its phase, kind and arguments (each a string, a list joined by ``,``)."""

    ir: PipelineIr
    kind: str
    arguments: tuple[tuple[str, str], ...] = ()

    def text(self) -> str:
        """The pass string the move runs. For an LLVM move, without its knobs."""
        kind, given = KINDS[self.ir][self.kind], dict(self.arguments)
        options = " ".join(f"{option}={given[name]}" for name, option in kind.options if name in given)
        return f"{kind.passes}{{{options}}}" if options else kind.passes

    def knobs(self) -> list[str]:
        """The ``opt`` flags of an LLVM move."""
        given = dict(self.arguments)
        flags = []
        for name, knob in KINDS[self.ir][self.kind].knobs:
            if not name:
                flags.append(f"-{knob}")
            elif name in given:
                flags.append(f"-{knob}={given[name]}")
        return flags


@dataclass(frozen=True, slots=True)
class PassProgram:
    """The moves applied so far and the phase the agent is in."""

    phase: PipelineIr = PipelineIr.MLIR
    moves: tuple[PassMove, ...] = ()

    def of(self, ir: PipelineIr) -> tuple[PassMove, ...]:
        return tuple(move for move in self.moves if move.ir == ir)


PROGRAM_JSON: TypeAdapter[PassProgram] = TypeAdapter(PassProgram)


@dataclass(frozen=True, slots=True)
class Pipeline:
    """The agent's own passes, which every CPU kernel is built through: a pipeline's text, or the moves of
    :attr:`~tactics.build.pipelines.PipelineIr.MOVES`."""

    ir: PipelineIr
    spec: str | PassProgram

    def text(self) -> str:
        return self.spec if isinstance(self.spec, str) else PROGRAM_JSON.dump_json(self.spec).decode()


def integer_text(value: object) -> str:
    """``value`` as a pass option or knob spells an integer: lists truncate floats silently, so a non-integral
    float is refused instead of becoming its floor."""
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"an integer argument takes an int, not {value!r}")
    if isinstance(value, float) and not value.is_integer():
        raise ValueError(f"an integer argument takes an int, not non-integral {value!r}")
    return str(int(value))


#: What a string argument may hold: one word of a pass option or knob, so no brace or comma closes the option and
#: appends a pass of the agent's own (the column offers named moves only).
ARGUMENT_WORD = re.compile(r"[\w.-]+")


def argument_text(value: object) -> str:
    """An argument as its pass option or knob spells it: a list joined by ``,``."""
    if isinstance(value, (list, tuple)):
        return ",".join(integer_text(item) for item in value)
    if isinstance(value, bool):
        return "true" if value else "false"
    text = str(value)
    if ARGUMENT_WORD.fullmatch(text) is None:
        raise ValueError(f"an argument is one word of letters, digits, '.', '-' or '_', not {text!r}")
    return text


def made_move(ir: PipelineIr, kind: str, arguments: dict[str, object]) -> PassMove | str:
    """The move ``kind`` of phase ``ir`` with ``arguments``, or why it is refused."""
    kinds = KINDS[ir]
    if kind not in kinds:
        return f"{kind} is no {ir} move; the {ir} moves are {sorted(kinds)}."
    takes = {name for name, option in kinds[kind].options} | {name for name, knob in kinds[kind].knobs if name}
    unknown = sorted(set(arguments) - takes)
    if unknown:
        return f"{kind} takes {sorted(takes) or 'no arguments'}; not {unknown}."
    try:
        rendered = tuple(sorted((name, argument_text(value)) for name, value in arguments.items()))
    except ValueError as err:
        return f"{kind} refuses its arguments: {err}."
    return PassMove(ir, kind, rendered)


def mlir_pipeline(moves: Sequence[PassMove]) -> str:
    """The ``polygeist-opt --pass-pipeline`` of the MLIR ``moves``, each followed by ``canonicalize,cse``. With no
    move, ``canonicalize,cse`` alone, so a move that changes nothing leaves the IR as it was."""
    steps = ",".join(f"{move.text()},canonicalize,cse" for move in moves)
    return f"builtin.module(func.func({steps or 'canonicalize,cse'}))"


def front_end_flags(compiler: str) -> tuple[str, ...]:
    """``cgeist`` flags for pass moves: use ``-O2`` so index helpers inline and accesses raise to affine."""
    return tuple("-O2" if flag == "-O0" else flag for flag in cgeist_flags(compiler))


def mlir_after(unit: Path, compiler: str, moves: Sequence[PassMove]) -> Path:
    """The affine MLIR of ``unit`` after the MLIR ``moves``, beside it: always regenerated, so a rebuild never
    reuses a stale ``.mlir`` from an earlier unit or pipeline."""
    found = tools(compiler, TOOLS, NEEDS)
    affine, moved = sidecar_path(unit.parent, unit, ".mlir"), sidecar_path(unit.parent, unit, ".moved.mlir")
    run_step("cgeist", [found["cgeist"], str(unit), *front_end_flags(compiler), "-o", str(affine)])
    run_step(
        "MLIR moves", [found["polygeist-opt"], str(affine), f"--pass-pipeline={mlir_pipeline(moves)}", "-o", str(moved)]
    )
    return moved


#: The comment ``opt`` heads its output with, naming the file it read: two runs in different folders differ there only.
MODULE_ID = re.compile(r"^; ModuleID = .*\n", re.MULTILINE)


def ir_text(path: Path) -> str:
    """The IR at ``path`` without its ``; ModuleID`` line, so the IR of two folders compares equal when the code is."""
    return MODULE_ID.sub("", path.read_text(), count=1)


def llvm_after(unit: Path, compiler: str, program: PassProgram) -> Path:
    """The LLVM IR of ``unit`` after every move of ``program``, beside it."""
    found = tools(compiler, TOOLS, NEEDS)
    ir = lowered_to_llvm(unit, mlir_after(unit, compiler, program.of(PipelineIr.MLIR)), found)
    for number, move in enumerate(program.of(PipelineIr.LLVM)):
        out = sidecar_path(unit.parent, unit, f".llvm{number}.ll")
        run_step(
            f"LLVM move {move.kind}",
            [found["opt"], f"-passes={move.text()}", *move.knobs(), str(ir), "-S", "-o", str(out)],
        )
        ir = out
    return ir


def build_pass_moves(
    units: Sequence[Path], compiler: str, program: PassProgram, archive: Path, link: Sequence[str]
) -> None:
    """``archive`` from ``units`` through the moves of ``program``.

    :raises PipelineError: A tool is missing or a step failed, with its output."""
    archived(compiler, [compiled_ir(compiler, llvm_after(unit, compiler, program)) for unit in units], archive, link)


@lru_cache(maxsize=None, typed=True)
def registered(compiler: str, ir: PipelineIr, passes: str) -> bool:
    """Whether the tool of ``ir`` on this machine parses ``passes`` (``polly`` only with Polly loaded)."""
    pipeline = f"builtin.module(func.func({passes}))" if ir is PipelineIr.MLIR else passes
    return not pipeline_syntax_error(ir, compiler, pipeline)


# The outline of the loops, as view_ir shows it

#: An MLIR loop: ``affine.for %i = 0 to 10 step 2``, ``scf.for %i = %c0 to %n step %c1``, ``scf.parallel``.
MLIR_LOOP = re.compile(r"^(\s*)(?:%\S+\s*=\s*)?(affine\.for|scf\.for|affine\.parallel|scf\.parallel)\s+(.*?)\s*\{\s*$")
MLIR_PREFIX = {"affine.for": "for", "scf.for": "sfor", "affine.parallel": "par", "scf.parallel": "par"}


class OutlineRow(NamedTuple):
    """One loop of an outline: its label, the loops around it, and its bounds or header block."""

    label: str
    depth: int
    header: str


def mlir_outline(text: str) -> list[OutlineRow]:
    """The loops of the MLIR ``text``, in preorder."""
    rows: list[OutlineRow] = []
    counts: dict[str, int] = {}
    indents: list[int] = []
    for line in text.splitlines():
        found = MLIR_LOOP.match(line)
        if found is None:
            continue
        indent = len(found.group(1))
        while indents and indents[-1] >= indent:
            indents.pop()
        prefix = MLIR_PREFIX[found.group(2)]
        counts[prefix] = counts.get(prefix, -1) + 1
        rows.append(OutlineRow(f"{prefix}{counts[prefix]}", len(indents), found.group(3)))
        indents.append(indent)
    return rows


#: ``print<loops>`` heads the loops of each function with ``Loop info for function 'kernel':``, then prints
#: ``Loop at depth 2 containing: %for.body<header><exiting>,%for.inc<latch>`` per loop.
LOOPS_OF = re.compile(r"Loop info for function '(.*)':")
LLVM_LOOP = re.compile(r"Loop at depth (\d+) containing: %([\w.]+)")
#: A function's first line in LLVM IR, a block's label line, and a vector type.
DEFINE = re.compile(r'^define .*?@(?:"([^"]+)"|([\w.$-]+))\(')
BLOCK = re.compile(r"^([\w.]+):")
VECTOR = re.compile(r"<(\d+) x ")


def llvm_outline(ir: Path, opt: str) -> list[OutlineRow]:
    """The loops of the LLVM ``ir``, in preorder: each with its header block and, when its header computes on vectors,
    their widest lane count."""
    done = sealed_probe([opt, "-passes=print<loops>", "-disable-output", str(ir)], timeout=PROBE_TIMEOUT_S)
    if done is None:
        raise PipelineError("print<loops> probe failed to run (missing tool or timeout)")
    if done.returncode != 0:
        raise PipelineError(f"print<loops> failed\n{(done.stdout + done.stderr)[-ERROR_TAIL:]}")
    widths: dict[tuple[str, str], int] = {}  # block names repeat between functions
    function = block = ""
    for line in ir.read_text().splitlines():
        if defined := DEFINE.match(line):
            function, block = defined.group(1) or defined.group(2), ""
        elif line == "}":
            function = block = ""
        elif start := BLOCK.match(line):
            block = start.group(1)
        for lanes in VECTOR.findall(line):
            widths[function, block] = max(widths.get((function, block), 1), int(lanes))
    rows: list[OutlineRow] = []
    for line in (done.stderr + done.stdout).splitlines():
        if heading := LOOPS_OF.search(line):
            function = heading.group(1)
        elif loop := LLVM_LOOP.search(line):
            depth, header = loop.groups()
            lanes = widths.get((function, header), 1)
            vec = f" vec={lanes}" if lanes > 1 else ""
            rows.append(OutlineRow(f"loop{len(rows)}", int(depth) - 1, f"%{header}{vec}"))
    return rows


def outline_text(rows: Sequence[OutlineRow]) -> str:
    return "\n".join(f"{'  ' * row.depth}{row.label}: {row.header}" for row in rows) or "(no loops)"
