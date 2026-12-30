# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""HPCAgent-Bench imports Tactics, so importing Tactics must never load HPCAgent-Bench. FP-Arena is Tactics' own
optional extra, so importing Tactics must never load it either: the cast adapter imports it lazily, at the cast."""

import subprocess
import sys
from pathlib import Path

from tactics.paths import REPO_ROOT


def test_importing_tactics_never_loads_hpcagent_bench() -> None:
    """HPCAgent-Bench drives Tactics, so a top-level import the other way would close an import cycle."""
    script = (
        "import importlib, pkgutil, sys\n"
        "import tactics\n"
        "for info in pkgutil.walk_packages(tactics.__path__, tactics.__name__ + '.'):\n"
        "    importlib.import_module(info.name)\n"
        "leaked = sorted(m for m in sys.modules if m.startswith(('hpcagent_bench', 'numpyto')))\n"
        "sys.stdout.write(','.join(leaked))\n"
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, cwd=REPO_ROOT)
    assert result.returncode == 0, result.stderr
    leaked = [name for name in result.stdout.strip().split(",") if name]
    assert not leaked, f"importing tactics modules loaded: {leaked}"


def test_importing_tactics_never_loads_fp_arena() -> None:
    """FP-Arena is tactics' optional extra (``fparena``): a plain import must not pull it in, since the cast
    adapter's own import waits at the cast itself."""
    script = (
        "import importlib, pkgutil, sys\n"
        "import tactics\n"
        "for info in pkgutil.walk_packages(tactics.__path__, tactics.__name__ + '.'):\n"
        "    importlib.import_module(info.name)\n"
        "leaked = sorted(m for m in sys.modules if m.startswith('fp_arena'))\n"
        "sys.stdout.write(','.join(leaked))\n"
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, cwd=REPO_ROOT)
    assert result.returncode == 0, result.stderr
    leaked = [name for name in result.stdout.strip().split(",") if name]
    assert not leaked, f"importing tactics modules loaded: {leaked}"


def test_casting_without_fp_arena_names_the_missing_extra() -> None:
    """Without the ``fparena`` extra, the cast adapter reports the missing package at the cast itself instead of
    breaking a plain import."""
    script = (
        "import sys\n"
        "sys.modules['fp_arena'] = None  # the extra is not installed\n"
        "import dace\n"
        "from relayout.ops import Precision\n"
        "from tactics.stages.fp_arena import cast_array\n"
        "sdfg = dace.SDFG('t')\n"
        "sdfg.add_array('A', (4,), dace.float64)\n"
        "try:\n"
        "    cast_array(sdfg, 'A', Precision.FP32)\n"
        "except ImportError as err:\n"
        "    sys.stdout.write(str(err))\n"
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, cwd=REPO_ROOT)
    assert result.returncode == 0, result.stderr
    assert "fp_arena" in result.stdout, (result.stdout, result.stderr)


# Reproducer (never remove): without the bench extra a sweep called every variant wrong and named no missing install (0.3.0)
def test_a_sweep_without_the_bench_names_the_missing_extra(tmp_path: Path) -> None:
    script = (
        "import sys\n"
        "sys.modules['hpcagent_bench'] = None  # the extra is not installed\n"
        "import dace\n"
        "from tactics.session import Session\n"
        "from tactics.stages.canonicalize import Targets\n"
        "sdfg = dace.SDFG('double')\n"
        "sdfg.add_symbol('N', dace.int64)\n"
        "for name in 'AB':\n"
        "    sdfg.add_array(name, ('N',), dace.float64)\n"
        "read, write = {'a': dace.Memlet('A[i]')}, {'b': dace.Memlet('B[i]')}\n"
        "sdfg.add_state().add_mapped_tasklet('m', {'i': '0:N'}, read, 'b = a * 2.0', write, external_edges=True)\n"
        "session = Session(sdfg, targets=Targets(gpu=False), sizes={'N': 8}, work_dir=sys.argv[1])\n"
        "session.canonicalize()\n"
        "session.default_scopes()\n"
        "session.place()\n"
        "try:\n"
        "    session.sweep(session.list_kernels()[0].name)\n"
        "except ImportError as err:\n"
        "    sys.stdout.write(str(err))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)], capture_output=True, text=True, cwd=REPO_ROOT
    )
    assert result.returncode == 0, result.stderr
    assert "dace-tactics[bench]" in result.stdout, (result.stdout, result.stderr)


# Reproducer (never remove): without the bench extra tactics-mcp stopped in a bare import error (0.3.0)
def test_the_mcp_server_without_the_bench_names_the_missing_extra() -> None:
    script = (
        "import sys\n"
        "sys.modules['hpcagent_bench'] = None  # the extra is not installed\n"
        "from tactics.mcp_server import main\n"
        "try:\n"
        "    main(['jacobi_1d'])\n"
        "except ImportError as err:\n"
        "    sys.stdout.write(str(err))\n"
    )
    result = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, cwd=REPO_ROOT)
    assert result.returncode == 0, result.stderr
    assert "dace-tactics[bench]" in result.stdout, (result.stdout, result.stderr)


# Reproducer (never remove): the PR #141 merge imported dace.ordered, which dace-extended 1.2.0 deletes (tactics/session.py and ten more, 0.3.0 review)
def test_no_source_file_reads_dace_ordered() -> None:
    sources = [
        path
        for folder in ("tactics", "tactics_bench", "plugin", "scripts")
        for path in (REPO_ROOT / folder).rglob("*.py")
    ]

    assert len(sources) > 0
    assert [str(path) for path in sources if "dace.ordered" in path.read_text(encoding="utf-8")] == []
