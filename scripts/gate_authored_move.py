# Copyright 2021 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Gate a candidate authored move against its cluster examples, cleanup fixed point, corpus matches, and unit suite::

    python scripts/gate_authored_move.py candidates/<kind> --examples examples.json \\
        [--kernels jacobi_2d heat_3d ...] [--preset S] [--suite] --out gate.json
"""

import argparse
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
from typing import Literal

import pydantic
from hpcagent_bench.plugin_api import ReferenceUnavailable

from tactics.build.grading import DEFAULT_DATATYPE
from tactics.corpus.bench import iter_dace_kernels
from tactics.paths import REPO_ROOT
from tactics.server import Setup, start
from tactics.stages.authored import CATALOGUE_ENV, load_move
from tactics.stages.gate import GateReport, example_failures, site_failures
from tactics.stages.requests import Example

#: The ``--examples`` file: a list of input and output pairs.
EXAMPLES: pydantic.TypeAdapter[list[Example]] = pydantic.TypeAdapter(list[Example])


class GateOutcome(pydantic.BaseModel):
    """The gate's verdict on an authored move, written for its review; ``suite`` is ``None`` when not run."""

    model_config = pydantic.ConfigDict(extra="forbid", frozen=True)

    kind: str
    examples: int
    example_failures: list[str]
    sites: int
    site_failures: list[str]
    suite: bool | None
    gate: Literal["passed", "failed"]
    review: Literal["pending"] = "pending"


#: The tests the suite step runs: the marker expression of CI's unit job (``.github/workflows/ci.yml``).
SUITE_MARKERS = "not integration and not judge and not bench_episodes and not cloudsc and not gpu and not vendor"
#: Seconds a suite test may take before pytest-timeout stops it, as CI's unit job.
SUITE_TIMEOUT = 900
#: A catalogue kind is a folder name: lowercase, digits and hyphens only.
KIND_RE = re.compile(r"^[a-z0-9-]+$")


def suite_passes(catalogue: pathlib.Path) -> bool:
    """Tactics' unit suite with ``catalogue`` loaded in every session it starts."""
    env = os.environ | {CATALOGUE_ENV: str(catalogue)}
    command = [
        sys.executable,
        "-m",
        "pytest",
        "-q",
        "-x",
        "-m",
        SUITE_MARKERS,
        "-n",
        "auto",
        f"--timeout={SUITE_TIMEOUT}",
    ]
    return subprocess.run(command, cwd=REPO_ROOT, env=env, check=False).returncode == 0


def validated_kind(raw: str) -> str:
    """``raw`` as a catalogue kind, or refuse: it becomes a folder name under the gate's work directory."""
    if not KIND_RE.match(raw):
        raise SystemExit(f"refusing catalogue kind {raw!r}: names are lowercase letters, digits and hyphens")
    return raw


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("entry", type=pathlib.Path, help="the candidate's folder, holding move.py")
    parser.add_argument("--examples", type=pathlib.Path, required=True)
    parser.add_argument("--kernels", nargs="*", help="corpus kernels to try every site of; default: all")
    parser.add_argument("--preset", default="S")
    parser.add_argument("--suite", action="store_true", help="also run the unit suite with the move loaded")
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()

    move = load_move(args.entry)
    kind = validated_kind(move.kind)
    examples = EXAMPLES.validate_json(args.examples.read_text("utf-8"))
    previous = os.environ.get(CATALOGUE_ENV)
    with tempfile.TemporaryDirectory(prefix="gate-") as work_dir:
        work = pathlib.Path(work_dir)
        catalogue = work / "catalogue"
        shutil.copytree(args.entry, catalogue / kind)
        os.environ[CATALOGUE_ENV] = str(catalogue)  # every session the corpus step starts loads this move alone
        try:
            report = GateReport(kind, example_failures(move, examples, work))
            for kernel in args.kernels or [k.short_name for k in iter_dace_kernels()]:
                try:
                    session, inputs, reference = start(
                        Setup(kernel=kernel, preset=args.preset, datatype=DEFAULT_DATATYPE, gpu=False)
                    )
                except ReferenceUnavailable as err:
                    report.site_failures.append(str(err))
                    continue
                sites, failures = site_failures(session, kind, inputs, reference)
                report.sites += sites
                report.site_failures += failures
            suite = suite_passes(catalogue) if args.suite else None
        finally:
            if previous is None:
                os.environ.pop(CATALOGUE_ENV, None)
            else:
                os.environ[CATALOGUE_ENV] = previous
    passed = report.passed and suite is not False
    outcome = GateOutcome(
        kind=kind,
        examples=len(examples),
        example_failures=report.example_failures,
        sites=report.sites,
        site_failures=report.site_failures,
        suite=suite,
        gate="passed" if passed else "failed",
    )
    args.out.write_text(outcome.model_dump_json(indent=2) + "\n")
    print(f"{kind}: gate {'passed' if passed else 'failed'} ({report.sites} sites) -> {args.out}")
    sys.exit(0 if passed else 1)


if __name__ == "__main__":
    main()
