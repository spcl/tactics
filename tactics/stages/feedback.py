# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Stage 7: a concise report for the agent. A fixed rule table turns raw evidence (validation, per-kernel times,
compiler remarks) into short hints, most important first."""

from __future__ import annotations

import enum
import re
import subprocess
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from tactics.answer_models import Device
from tactics.build.isolation import sealed_argv
from tactics.build.toolchain import COMPILE_TIMEOUT_S, Family, captured, compiler_family, openmp_compile_flags
from tactics.stages.kernel import KernelSource, KernelVerdict
from tactics.stages.scopes import KERNEL_PREFIX

#: A kernel above this share of the program's kernel time is named as the one to work on.
HOT_SHARE = 0.5

#: Hints a report keeps.
REPORT_LINES = 8

#: Characters of an error line a hint quotes.
HINT_TEXT = 160

#: Distinct vectorizer reasons a kernel's hints quote.
VECTOR_REASONS = 2

#: Vectorizer reasons, by a phrase they contain, and what to try.
VECTOR_ADVICE: tuple[tuple[str, str], ...] = (
    ("control flow", "move the condition out of the loop (hoist-invariant-guard) or make the body branch-free"),
    ("dependen", "fission the dependent statement into its own loop (for-fission / doall-fission)"),
    ("alias", "the kernel source can mark its pointers __restrict__"),
    ("call", "inline or replace the call in the loop body"),
    ("access", "interchange so the innermost loop walks contiguous memory"),
    ("stride", "interchange so the innermost loop walks contiguous memory"),
    ("bound", "give the loop a trip count the compiler can compute"),
)
DEFAULT_VECTOR_ADVICE = "simplify the loop body, or split it with fission"

#: A vectorizer remark that only reports the cost model's choice, which stage 6 already sweeps.
COST_MODEL_VERDICT = "not profitable"


class Rank(enum.IntEnum):
    """The hint ranks, most important first."""

    FAILED = 0
    WRONG = 1
    HOT = 2
    ORIGIN = 3
    SPILLS = 4
    NOT_VECTORIZED = 5
    UNCHECKED = 6


@dataclass(frozen=True, slots=True)
class Evidence:
    """What one kernel's latest build showed."""

    kernel: str
    verdict: KernelVerdict
    remarks: str


@dataclass(frozen=True, slots=True)
class Origin:
    """The tree row a kernel was cut from, in the agent's words: its label, what it is, and the kinds of
    the moves offered on it."""

    label: str
    kind: str
    moves: tuple[str, ...]


def kernel_label(kernel: str, labels: Mapping[str, object]) -> str | None:
    """The label of the row ``kernel`` was cut from, among ``labels``. ``None`` for a kernel no row names. A split
    piece's name carries ``_<n>`` suffixes after the label, one per split."""
    if not kernel.startswith(KERNEL_PREFIX):
        return None
    base = kernel.removeprefix(KERNEL_PREFIX)
    while base not in labels and re.search(r"_\d+$", base) is not None:
        base = base.rpartition("_")[0]
    return base if base in labels else None


def origin_line(origin: Origin, share: float) -> str:
    offered = ", ".join(origin.moves) if origin.moves else "none"
    return f"{origin.label} is {share:.0%} of kernel time, {origin.kind}; moves offered on it: {offered}."


def remark_flags(compiler: str) -> list[str]:
    """The flags that make ``compiler`` explain its vectorizer or register decisions on stderr."""
    if Path(compiler).name.startswith("nvcc"):
        return ["-Xptxas", "-v"]
    if Path(compiler).name.startswith("hipcc"):
        return ["-Rpass-analysis=kernel-resource-usage"]
    if compiler_family(compiler) is Family.LLVM:
        return ["-Rpass-missed=loop-vectorize", "-Rpass-analysis=loop-vectorize"]
    return ["-fopt-info-vec-missed"]


def compiler_remarks(src: KernelSource, compiler: str, flags: list[str]) -> str:
    """The remarks of one extra compile of each of the kernel's units, to objects that are thrown away. The build
    error text when one does not compile. A GPU kernel's register use and spills are in its device unit."""
    extra = [] if src.device == Device.GPU else openmp_compile_flags(compiler)
    kept = [f for f in flags if f != "-shared"]
    with tempfile.TemporaryDirectory(prefix="nf_remarks_") as scratch:
        cmds = [
            [compiler, *kept, *extra, *remark_flags(compiler), "-c", str(unit), "-o", f"{scratch}/{unit.stem}.o"]
            for unit in src.units
        ]
        try:
            done = [captured(sealed_argv(cmd), timeout=COMPILE_TIMEOUT_S) for cmd in cmds]
        except subprocess.TimeoutExpired as err:
            return str(err)
    return "".join(d.stderr for d in done)


def vectorizer_reasons(remarks: str) -> list[str]:
    """Distinct reasons gcc or clang gave for a loop it did not vectorize. The cost model's own verdict is left to
    stage 6, which sweeps the cost model."""
    found = re.findall(r"not vectorized: ([^\[\n]+)", remarks)
    reasons = (reason.strip().rstrip(".") for reason in found)
    return list(dict.fromkeys(r for r in reasons if COST_MODEL_VERDICT not in r))


def vector_advice(reason: str) -> str:
    return next((advice for phrase, advice in VECTOR_ADVICE if phrase in reason.lower()), DEFAULT_VECTOR_ADVICE)


def spills(remarks: str) -> tuple[int, str]:
    """``(registers, spilled)`` from ``ptxas -v`` (registers, spill store bytes) or clang's AMDGPU
    ``kernel-resource-usage`` remarks (VGPRs, spilled SGPRs plus VGPRs): the most registers any function uses, and
    every spill with its unit (empty: none)."""
    registers = [int(n) for n in re.findall(r"Used (\d+) registers", remarks) + re.findall(r"VGPRs: (\d+)", remarks)]
    stored = sum(int(n) for n in re.findall(r"(\d+) bytes spill stores", remarks))
    spilled = sum(int(n) for n in re.findall(r"[SV]GPRs Spill: (\d+)", remarks))
    parts = []
    if stored:
        parts.append(f"{stored} bytes")
    if spilled:
        parts.append(f"{spilled} registers")
    return max(registers, default=0), " and ".join(parts)


def failed_hint(kernel: str, error: str, origin: Origin | None, last: str) -> str:
    """A failed kernel's hint, naming the row it was cut from and the change that came last, so
    the agent knows which move to take back and which row to look at."""
    where = f" (cut from {origin.label}, {origin.kind})" if origin is not None else ""
    after = f" after {last}" if last else ""
    return (
        f"{kernel}{where}: failed{after}: {error.splitlines()[0][:HINT_TEXT]} -> fix the kernel so it builds and runs."
    )


def hints(ev: Evidence, share: float, origin: Origin | None = None, last: str = "") -> list[tuple[Rank, str]]:
    """``(rank, text)`` for every rule ``ev`` triggers. A lower rank is more important."""
    k, verdict = ev.kernel, ev.verdict
    if verdict.error:
        return [(Rank.FAILED, failed_hint(k, verdict.error, origin, last))]
    if verdict.unchecked:
        return [(Rank.UNCHECKED, f"{k}: not checked alone: {verdict.unchecked}.")]
    out: list[tuple[Rank, str]] = []
    if not verdict.ok:
        wrong = f"{k}: wrong result, max rel err {verdict.md_rel:.2g} at {verdict.fp_mode}"
        out.append((Rank.WRONG, f"{wrong} -> check index bounds, races and reduction order."))
    if share >= HOT_SHARE:
        out.append((Rank.HOT, f"{k} is {share:.0%} of kernel time ({verdict.time_us:.1f} us) -> optimize it first."))
    registers, spilled = spills(ev.remarks)
    if spilled:
        out.append((Rank.SPILLS, f"{k}: {spilled} spilled at {registers} registers -> loop body too big, try fission."))
    reasons = vectorizer_reasons(ev.remarks)[:VECTOR_REASONS]
    out += [(Rank.NOT_VECTORIZED, f"{k}: loop not vectorized: {r} -> {vector_advice(r)}.") for r in reasons]
    return out


def no_times_head(evidence: list[Evidence]) -> str:
    """The first line of a report with no kernel timed: a failure only when some kernel failed or computed wrong. When
    every kernel was only not checkable alone, the whole program checks them, which is not a failure."""
    if not evidence:
        return "no kernels to time: the report has no evidence, so there is nothing to hint at"
    if all(ev.verdict.unchecked and not ev.verdict.error for ev in evidence):
        return "no kernel timed alone: none can run standalone, the whole program checks them"
    return "no kernel ran correctly"


def report(
    evidence: list[Evidence],
    origins: Mapping[str, Origin] | None = None,
    limit: int = REPORT_LINES,
    last: str = "",
) -> str:
    """The hints of every kernel, most important first, at most ``limit`` lines. ``origins`` holds the rows of the
    program by label. A kernel cut from one gets a line in its words, and a failed one names its row and ``last``,
    the change applied last."""
    origins = origins if origins is not None else {}
    total = sum(ev.verdict.time_us for ev in evidence if ev.verdict.ok)
    ranked: list[tuple[Rank, float, str]] = []
    for ev in evidence:
        portion = ev.verdict.time_us / total if ev.verdict.ok and total > 0 else 0.0
        # one kernel is never the hot one among others
        label = kernel_label(ev.kernel, origins)
        origin = origins[label] if label is not None else None
        for rank, text in hints(ev, portion if len(evidence) > 1 else 0, origin, last):
            ranked.append((rank, -portion, text))
        if origin is not None and portion > 0:
            ranked.append((Rank.ORIGIN, -portion, origin_line(origin, portion)))
    # within a rank the larger share first, so the hottest rows lead
    lines = [text for _, _, text in sorted(ranked, key=lambda hint: hint[:2])[:limit]]
    times = ", ".join(f"{ev.kernel} {ev.verdict.time_us:.1f} us" for ev in evidence if ev.verdict.ok)
    head = f"kernel times: {times}" if times else no_times_head(evidence)
    untimed = [ev.kernel for ev in evidence if not ev.verdict.ok]
    if times and untimed:
        head += f"; not timed: {', '.join(untimed)}, so a share is of the timed kernels' time only"
    return "\n".join([head, *lines]) if lines else f"{head}\nno hints: every kernel is correct and nothing stands out."
