# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""Helpers several test modules share."""

from __future__ import annotations

import copy
import ctypes
import hashlib
import importlib.util
import inspect
import json
import os
import re
import subprocess
import sys
import tempfile
from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType
from typing import Any

import dace
import numpy as np
import yaml
from dace import SDFG, symbolic
from dace.codegen import compiler as dace_compiler
from dace.frontend.python.parser import DaceProgram
from dace.libraries.standard.nodes.external_call import ExpandExternCall, ExternalCall
from dace.sdfg import nodes
from dace.sdfg.state import SDFGState

from tactics.answer_models import Move, MoveResult
from tactics.build import toolchain
from tactics.build.flags import FpMode
from tactics.build.sdfg import (
    BuildOptions,
    BuiltSDFG,
    build_commands,
    build_linked_program,
    generate_program,
)
from tactics.build.toolchain import CType, SymbolValue, parse_params, raw_signature, signature
from tactics.corpus import bench
from tactics.corpus.bench import CorpusKernel, preset_sizes
from tactics.corpus.translate import Prepared, prepare
from tactics.ir.emit_python import kernel_args, kernel_arrays, load_emitted, render, scratch_arrays
from tactics.ir.extract import Boundary, CfgNest, extract_blocks, extract_map_nest
from tactics.ir.introspect import body_lines, lowered_twin, tree_rows
from tactics.ir.lower import lower, oracle_sdfg, widen_scratch
from tactics.ir.names import ScopeChildren, in_order, normalize_labels, top_level_map_entries
from tactics.records import MoveStatus
from tactics.session import Session
from tactics.stages.canonicalize import FUSE_STAGE, Targets, canonicalize_stages, stage_labels_checked
from tactics.stages.kernel import KernelSource, KernelVerdict, full_probe, measure_kernel
from tactics.stages.moves import legal_moves, plan_move
from tactics.stages.performance import Reference, time_program
from tactics.stages.rewrite import Rewrite
from tactics.stages.scopes import is_parallel_nest, kernel_names, replace_nsdfg_with_external

#: NumPy dtype name -> ctypes scalar; DaCe lowers a comparison transient to C bool.
CTYPE = {
    "float64": ctypes.c_double,
    "float32": ctypes.c_float,
    "int64": ctypes.c_int64,
    "int32": ctypes.c_int32,
    "bool": ctypes.c_bool,
}


def corpus_kernel(name: str) -> CorpusKernel:
    """The corpus kernel ``name`` (registry key or manifest stem) names."""
    kernel = bench.corpus_kernel(name)
    assert kernel is not None, f"{name} is no corpus kernel with a DaCe program; the corpus this test pins changed"
    return kernel


def run(sdfg: SDFG, inputs: dict[str, np.ndarray], n: int) -> dict[str, np.ndarray]:
    """Run ``sdfg`` on copies of ``inputs`` with ``N=n``; returns the buffers after the call."""
    bufs = {k: v.copy() for k, v in inputs.items()}
    sdfg(**bufs, N=n)
    return bufs


#: Entries per array of :func:`random_vectors`.
RANDOM_VECTOR_LENGTH = 48


def random_vectors(
    n: int = RANDOM_VECTOR_LENGTH, names: tuple[str, ...] = ("a", "b", "c"), seed: int = 0
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    return {k: rng.random(n) for k in names}


def signature_order(text: str, symbol: str, lang: str = "c") -> list[str]:
    """Parameter names of a translated kernel's entry, in declaration order: the emitted C order (sorted arrays,
    then symbols) is not the manifest's ``input_args`` order, so arguments bind to this."""
    if lang == "fortran":
        m = re.search(rf"subroutine\s+{re.escape(symbol)}\s*\((.*?)\)", text, re.DOTALL | re.IGNORECASE)
        if not m:
            raise LookupError(f"subroutine {symbol} not found")
        return [a.strip() for a in m.group(1).replace("&", " ").split(",") if a.strip()]
    params = raw_signature(text, symbol)
    return [p.strip().split()[-1].lstrip("*") for p in params.split(",") if p.strip() and p.strip() != "void"]


#: ctype of a by-value float symbol argument (a C ``double``).
FLOAT_SYMBOL_CTYPE: type[ctypes._SimpleCData[Any]] = ctypes.c_double
#: ctype of a by-value integer symbol argument (an ``int64_t`` whatever its SDFG width).
INT_SYMBOL_CTYPE: type[ctypes._SimpleCData[Any]] = ctypes.c_int64


def scalar_ctype(sdfg: dace.SDFG, name: str) -> type[ctypes._SimpleCData[Any]]:
    """ctype of a by-value argument: a float is ``c_double``, any integer ``int64_t`` whatever its SDFG width,
    since a narrower c_int leaves the upper register half undefined."""
    if name in sdfg.symbols and np.dtype(sdfg.symbols[name].type).kind == "f":
        return FLOAT_SYMBOL_CTYPE
    return INT_SYMBOL_CTYPE


def c_argtypes(order: list[str], boundary: Boundary) -> list[CType]:
    """ctypes type per C parameter: an array is a pointer to its dtype, a float symbol a double, any other int64."""
    sdfg = boundary.standalone_sdfg
    return [
        ctypes.POINTER(CTYPE[np.dtype(sdfg.arrays[a].dtype.type).name]) if a in sdfg.arrays else scalar_ctype(sdfg, a)
        for a in order
    ]


def sdfg_to_python(sdfg: dace.SDFG, fn_name: str = "kernel") -> tuple[str, dace.SDFG]:
    """Standalone Python source for a whole SDFG, whose non-array arguments are its symbols, and the lowered copy it
    was emitted from (its descriptors size the scratch buffers the caller allocates). The symbols are every free
    symbol: ``arglist`` alone drops one only a library node's memlet step reads, which its expansion then indexes by."""
    arglist = sdfg.arglist(free_symbols=sdfg.free_symbols)
    symbols = [a for a in arglist if a not in sdfg.arrays]
    lowered = copy.deepcopy(sdfg)
    lower(lowered)
    widen_scratch(lowered, symbols)
    data_args = [a for a in arglist if a in sdfg.arrays]
    args = data_args + [s for s in scratch_arrays(lowered) if s not in data_args] + symbols
    return render(fn_name, args, lowered), lowered


def run_emitted(
    source: str, fn_name: str, lowered: dace.SDFG, inputs: Mapping[str, np.ndarray | float], sizes: dict[str, int]
) -> dict[str, Any]:
    """Call an emitted kernel C-style: every buffer its signature names is allocated here, from ``inputs`` (cast and
    reshaped to the descriptor; a scalar is a 1-element buffer) or zeroed; returns the buffers after the call."""
    kernel = vars(load_emitted(source, fn_name))[fn_name]
    env = {symbolic.symbol(k): v for k, v in sizes.items()}
    call: dict[str, Any] = {}
    for name in inspect.signature(kernel).parameters:
        if name in sizes or name not in lowered.arrays:  # a symbol, by value
            call[name] = sizes[name] if name in sizes else inputs[name]
            continue
        desc = lowered.arrays[name]
        shape = tuple(int(symbolic.evaluate(d, env)) for d in desc.shape)
        dtype = np.dtype(desc.dtype.type)
        given = inputs.get(name)
        call[name] = np.zeros(shape, dtype) if given is None else np.array(given, dtype).reshape(shape)
    kernel(**call)
    return call


def fusion_moves(sdfg: dace.SDFG) -> list[tuple[str, tuple[str, ...]]]:
    """Every legal loop or map fusion of ``sdfg`` as ``(kind, labels)``, after making its tree labels unique."""
    normalize_labels(sdfg)
    return legal_moves(sdfg, "for-fusion") + legal_moves(sdfg, "doall-fusion")


def apply_move(sdfg: dace.SDFG, move: tuple[str, tuple[str, ...]]) -> str:
    """Apply one listed ``(kind, labels)`` move; returns the transformation that ran."""
    kind, labels = move
    rows = tree_rows(sdfg)
    plan = plan_move(Move(kind=kind, labels=()), [rows[label] for label in labels])
    assert isinstance(plan, Rewrite), plan
    plan.commit()
    return plan.name


#: Most fission passes :func:`fission_to_fixpoint` applies: each fission strictly adds a nest.
MAX_FISSION_STEPS = 200


def fission_to_fixpoint(sdfg: dace.SDFG) -> int:
    """Apply the first legal loop or map fission until none remains; returns how many applied."""
    for applied in range(MAX_FISSION_STEPS):
        normalize_labels(sdfg)
        moves = legal_moves(sdfg, "for-fission") + legal_moves(sdfg, "doall-fission")
        if not moves:
            return applied
        apply_move(sdfg, moves[0])
    raise AssertionError("fission did not converge")


def extern_declaration_and_call(ext: ExternalCall, state: dace.SDFGState) -> tuple[str, str]:
    """The forward declaration and the call DaCe's ``ExternCall`` expansion emits for ``ext``."""
    tasklet = ExpandExternCall.expansion(ext, state, state.sdfg)
    return tasklet.code_global.as_string, tasklet.code.as_string


def compile_frame(frame: Path, folder: Path, name: str, opts: BuildOptions) -> Path:
    """Compile the generated frame into ``lib<name>.so``."""
    so = folder / f"lib{name}.so"
    cmds = build_commands(folder, opts)
    obj = folder / f"{name}.o"
    toolchain.run([cmds.compiler, *cmds.cflags, "-c", *cmds.compile_extra, str(frame), "-o", str(obj)])
    toolchain.run(
        [cmds.compiler, "-shared", toolchain.AS_NEEDED, *cmds.cflags, str(obj), *cmds.link_libs, "-o", str(so)]
    )
    return so


def build_sdfg(sdfg: dace.SDFG, out_dir: Path, opts: BuildOptions | None = None) -> BuiltSDFG:
    """Generate, compile and link ``sdfg``; an OpenMP runtime is linked unless none is usable."""
    gen = generate_program(sdfg, out_dir)
    init_params = parse_params(signature(gen.source, f"__dace_init_{gen.name}"))
    prog_params = parse_params(signature(gen.source, f"__program_{gen.name}"))
    so = compile_frame(gen.frame, gen.folder, gen.name, opts or BuildOptions())
    return BuiltSDFG(
        name=gen.name,
        so_path=so,
        lib=ctypes.CDLL(str(so)),
        init_params=init_params,
        prog_params=prog_params,
    )


def run_built(built: BuiltSDFG, buffers: dict[str, np.ndarray], sizes: Mapping[str, SymbolValue]) -> None:
    """Init, one program call, exit."""
    built.init(sizes)
    try:
        built.program(buffers, sizes)
    finally:
        built.close()


def compile_linked_program(sdfg: dace.SDFG, build_folder: Path) -> Any:
    """:func:`~tactics.build.sdfg.build_linked_program`, then the program loaded into this process."""
    build_linked_program(sdfg, build_folder)
    return dace_compiler.load_precompiled_sdfg(sdfg.build_folder, sdfg)


def emit_sources(prep: BenchKernel, out_dir: str | Path, target: str = "c") -> list[Path]:
    """Translate the kernel's Python source to ``target`` in-process with HPCAgent-Bench's translators.

    :returns: the generated source files, C then C++ then Fortran.
    """
    from hpcagent_bench import emit_bridge

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    if emit_bridge.emit_kernel(prep.spec, prep.numpy_path, out, target=target, precision="float64") != 0:
        raise RuntimeError(f"numpyto refused {prep.name} (target={target}); the reason is on stderr")
    name = prep.name
    return sorted(out.glob(f"{name}_*.c")) + sorted(out.glob(f"{name}_*.cpp")) + sorted(out.glob(f"{name}_*.f90"))


def nest_to_python(boundary: Boundary, fn_name: str = "kernel") -> str:
    """Standalone Python source ``def <fn_name>(<args>): ...`` of an extracted nest."""
    sdfg = oracle_sdfg(boundary)
    return render(fn_name, kernel_args(boundary, kernel_arrays(boundary, sdfg)), sdfg)


def extract_nest_to_sdfg(parent_sdfg: dace.SDFG, node: nodes.MapEntry | CfgNest, name: str | None = None) -> Boundary:
    """Outline a map nest or a control-flow nest; see :func:`extract_map_nest` and :func:`extract_blocks`."""
    if isinstance(node, nodes.MapEntry):
        return extract_map_nest(parent_sdfg, node, name=name)
    if isinstance(node, CfgNest):
        return extract_blocks(parent_sdfg, [node], name)
    raise TypeError(
        f"cannot extract node of type {type(node).__name__}; expected MapEntry, LoopRegion, or ConditionalBlock"
    )


def kernel_body(state: SDFGState, sdfg: dace.SDFG, entry: nodes.MapEntry, children: ScopeChildren) -> list[str]:
    """The Python statements a leaf kernel computes. ``children`` is the state's ``scope_children()``."""
    if any(isinstance(node, nodes.MapEntry) for node in children[entry]):
        return []
    return body_lines(lowered_twin(sdfg), state, entry)


#: Size of an integer symbol the caller gave no value for.
DEFAULT_SIZE = 1 << 16


@dataclass(frozen=True, slots=True)
class BenchKernel:
    """An extracted kernel written as the files HPCAgent-Bench's translator reads, with its ``BenchSpec``."""

    name: str
    numpy_path: Path
    yaml_path: Path
    numpy_source: str
    manifest: dict[str, Any]
    spec: Any


def bench_manifest(boundary: Boundary, name: str, sizes: dict[str, int] | None = None) -> dict[str, Any]:
    """The bench manifest of one extracted kernel, its signature the oracle's."""
    sdfg = oracle_sdfg(boundary)
    arrays = kernel_arrays(boundary, sdfg)
    shapes: dict[str, dict[str, str]] = {}
    for a in arrays:
        dims = [symbolic.symstr(d, cpp_mode=False) for d in sdfg.arrays[a].shape]
        shape = "(" + ", ".join(dims) + ("," if len(dims) == 1 else "") + ")"
        shapes[a] = {"shape": shape, "dtype": np.dtype(sdfg.arrays[a].dtype.type).name}
    int_params: dict[str, int] = {}
    float_scalars: dict[str, float] = {}
    for s in boundary.symbols:
        # a float symbol is a staged value; the translator declares it double, not int64
        if s in sdfg.symbols and np.dtype(sdfg.symbols[s].type).kind == "f":
            float_scalars[s] = 0.0
        else:
            int_params[s] = int((sizes or {}).get(s, DEFAULT_SIZE))
    init: dict[str, Any] = {"arrays": shapes} | ({"scalars": float_scalars} if float_scalars else {})
    return {
        "name": name,
        "func_name": name,
        "relative_path": "extended",
        "level": 1,
        "parameters": {"S": int_params},
        "input_args": kernel_args(boundary, arrays),
        "array_args": arrays,
        "output_args": list(boundary.outputs),
        "init": init,
    }


def bench_kernel(boundary: Boundary, name: str, out_dir: Path, sizes: dict[str, int] | None = None) -> BenchKernel:
    """Write ``<name>_numpy.py`` + ``<name>.yaml`` for one extracted kernel and build its ``BenchSpec``."""
    from hpcagent_bench.spec import BenchSpec, KernelSite

    out_dir.mkdir(parents=True, exist_ok=True)
    source = prepare(boundary, name).numpy_source
    manifest = bench_manifest(boundary, name, sizes)
    numpy_path = out_dir / f"{name}_numpy.py"
    numpy_path.write_text(source)
    yaml_path = out_dir / f"{name}.yaml"
    outputs, arrays = set(manifest["output_args"]), manifest["init"]["arrays"]
    args = {a: arrays[a] | ({"out": True} if a in outputs else {}) for a in manifest["array_args"]}
    args |= {s: {"value": v} for s, v in manifest["init"].get("scalars", {}).items()}
    raw = {"name": name, "level": manifest["level"], "parameters": manifest["parameters"], "args": args}
    signature = tuple(manifest["input_args"])
    site = KernelSite(short_name=name, relative_path=name, module_name=name, func_name=name, signature=signature)
    yaml_path.write_text(yaml.safe_dump(raw, sort_keys=False))
    spec = BenchSpec.from_dict(raw, site, source=str(yaml_path))
    return BenchKernel(name, numpy_path, yaml_path, source, manifest, spec)


#: Big-program checks compare values, not speed: a Debug build of cloudsc_monolith takes about 20 s, Release 37 s.
CHECK_BUILD_TYPE = "Debug"


def program_mismatch(session: Session, inputs: dict[str, np.ndarray], reference: Reference) -> str:
    """Why the session's whole program misses the bench ``reference``, or ``""`` when it matches."""
    with dace.config.set_temporary("compiler", "build_type", value=CHECK_BUILD_TYPE):
        out = Path(tempfile.mkdtemp(dir=session.work_dir)) / "program"
        report = time_program(session.sdfg, out, inputs, reference, session.sizes, 1, False)
    if report.error:
        return report.error
    return "" if report.correct else f"mismatched {report.mismatched}"


@contextmanager
def dace_gpu_backend(api: str) -> Iterator[None]:
    """DaCe's GPU code generation on backend ``api`` (``cuda`` or ``hip``), chosen rather than probed from the machine;
    one chiplet, so a HIP rendering asks no ``amdsmi`` for the GPU's."""
    with (
        dace.config.set_temporary("compiler", "cuda", "backend", value=api),
        dace.config.set_temporary("compiler", "cuda", "chiplet_number", value=1),
    ):
        yield


def make_session(program: DaceProgram, tmp_path: Path, sizes: Mapping[str, SymbolValue] | None = None) -> Session:
    """A session of ``program`` with its work directory under ``tmp_path`` and ``sizes`` as its symbol values."""
    return Session(program.to_sdfg(simplify=True), work_dir=str(tmp_path), sizes=sizes)


def canonical_session_of(
    program: DaceProgram,
    tmp_path: Path | None = None,
    sizes: Mapping[str, SymbolValue] | None = None,
    targets: Targets | None = None,
) -> Session:
    """A canonicalized session of ``program``. Without ``tmp_path`` its work directory is a fresh one."""
    work_dir = str(tmp_path) if tmp_path is not None else None
    session = Session(program.to_sdfg(simplify=True), targets, work_dir=work_dir, sizes=sizes)
    session.canonicalize()
    return session


def canonical_session(name: str, preset: str, gpu: bool = False) -> Session:
    """A canonicalized session of corpus kernel ``name`` at ``preset``, with the bench's sizes loaded."""
    kernel = corpus_kernel(name)
    session = Session(kernel.to_sdfg(), Targets(gpu=gpu), sizes=preset_sizes(kernel, preset))
    session.canonicalize()
    return session


def s231_session(gpu: bool = False) -> Session:
    """A canonicalized session of the ``tsvc_2_s231`` corpus kernel at preset ``S``."""
    return canonical_session("tsvc_2_s231", "S", gpu)


def canonicalize_unfused(session: Session) -> str:
    """``session.canonicalize()`` with DaCe's fusion stage left out: the doalls a test's moves work on stay apart."""
    labels = stage_labels_checked(session.targets.canon_target)
    canonicalize_stages(session.sdfg, session.targets, labels[: labels.index(FUSE_STAGE)])
    session.bump()
    return session.describe()


def unfused_session_of(
    program: DaceProgram,
    tmp_path: Path | None = None,
    sizes: Mapping[str, SymbolValue] | None = None,
    targets: Targets | None = None,
) -> Session:
    """:func:`canonical_session_of` with DaCe's fusion stage left out (:func:`canonicalize_unfused`)."""
    work_dir = str(tmp_path) if tmp_path is not None else None
    session = Session(program.to_sdfg(simplify=True), targets, work_dir=work_dir, sizes=sizes)
    canonicalize_unfused(session)
    return session


def labels_of(session: Session, kind: type) -> list[str]:
    """The labels of the tree rows that are a ``kind``."""
    return [label for label, (obj, _) in session.row_index().items() if isinstance(obj, kind)]


def doall_labels(session: Session) -> list[str]:
    """The labels of every doall row of the program, nested ones included, in tree order."""
    return [label for label, (obj, _) in session.row_index().items() if isinstance(obj, nodes.MapEntry)]


def doall_count(session: Session) -> int:
    """How many doalls the program holds, nested ones included."""
    return sum(isinstance(node, nodes.MapEntry) for node, _ in session.sdfg.all_nodes_recursive())


def only_move(session: Session, kind: str, scope: str) -> tuple[str, ...]:
    """Labels of the one listed move of ``kind`` in kernel ``scope``; fails when there is not exactly one."""
    (move,) = session.list_moves(kind, scope=scope)
    assert move.scope == scope
    return move.labels


def listed_move(session: Session, kind: str) -> Move:
    """The one listed move of ``kind`` on the program; fails when there is not exactly one."""
    (move,) = session.list_moves(kind)
    return move


#: Fields of a listed move that are notes for the agent, not arguments of ``apply_move``.
NOT_MOVE_ARGUMENTS = frozenset({"kind", "labels", "current"})


def apply_listed(session: Session, kind: str) -> MoveResult:
    """Apply the one listed move of ``kind`` on the program, with the arguments the listing carries."""
    move = listed_move(session, kind)
    return session.apply_move(
        kind, move.labels, **{k: v for k, v in move.model_dump().items() if k not in NOT_MOVE_ARGUMENTS}
    )


def session_and_reference(
    program: DaceProgram, simplify: bool = True, targets: Targets | None = None
) -> tuple[Session, dace.SDFG]:
    """A session of ``program`` and a copy of its SDFG as the reference to check against; the program's name carries
    the worker's pid, so two xdist workers never share a build folder."""
    sdfg = program.to_sdfg(simplify=simplify)
    sdfg.name = f"{sdfg.name}_{os.getpid()}"
    reference = copy.deepcopy(sdfg)
    reference.name = f"{sdfg.name}_reference"
    return Session(sdfg, targets), reference


def blocks_of(sdfg: dace.SDFG, kind: type) -> int:
    """How many control-flow blocks of ``sdfg`` are of ``kind``."""
    return sum(isinstance(block, kind) for block in sdfg.all_control_flow_blocks())


def assert_same_values(
    reference: dace.SDFG,
    moved: dace.SDFG,
    arrays: Mapping[str, np.ndarray],
    rtol: float = 1e-13,
    context: str = "",
    **symbols: int,
) -> None:
    """Run ``reference`` and ``moved`` on copies of ``arrays`` at ``symbols``; every array matches. ``context`` heads
    the message of a mismatch."""
    expected = {name: value.copy() for name, value in arrays.items()}
    actual = {name: value.copy() for name, value in arrays.items()}
    reference(**expected, **symbols)
    moved(**actual, **symbols)
    for name in arrays:
        np.testing.assert_allclose(actual[name], expected[name], rtol=rtol, err_msg=f"{context}{name}")


def without_guids(value: object) -> object:
    """``value`` (an SDFG's JSON) without its ``guid`` fields: a node's identity, which every copy draws anew."""
    if isinstance(value, dict):
        return {key: without_guids(item) for key, item in value.items() if key != "guid"}
    if isinstance(value, list):
        return [without_guids(item) for item in value]
    return value


def content_of(sdfg: dace.SDFG) -> str:
    """A digest of ``sdfg``'s content, node GUIDs aside."""
    content = json.dumps(without_guids(json.loads(json.dumps(sdfg.to_json(), default=str))), sort_keys=True)
    return hashlib.sha256(content.encode()).hexdigest()


def state_of(session: Session) -> tuple[str, list[str], str, list[tuple[str, str, list[tuple[str, ...]]]]]:
    """The program as the agent sees it: the SDFG (its content), the row labels, the tree text, and each kernel's
    body as placed with the schedules its scope's moves report."""
    kernels = [
        (
            info.name,
            content_of(session.kernel(info.name).standalone_sdfg),
            sorted((move.kind, *move.labels, str(move.current)) for move in session.list_moves(scope=info.name)),
        )
        for info in session.list_kernels()
    ]
    return content_of(session.sdfg), sorted(session.row_index()), session.describe(), kernels


def random_block_run(session: Session, rng: np.random.Generator) -> list[str]:
    """Labels of a random straight run of one to three top-level blocks, following single unconditional edges."""
    session.describe()
    labels = {id(obj): label for label, (obj, parent) in session.row_index().items()}
    blocks = [block for block in in_order(session.sdfg) if id(block) in labels]
    run = [blocks[int(rng.integers(len(blocks)))]]
    for step in range(int(rng.integers(3))):
        out = session.sdfg.out_edges(run[-1])
        if len(out) != 1 or not out[0].data.is_unconditional() or session.sdfg.in_degree(out[0].dst) != 1:
            break
        run.append(out[0].dst)
    return [labels[id(block)] for block in run]


def load_script(name: str) -> ModuleType:
    """The script ``scripts/<name>.py`` as a module (``scripts/`` is no package)."""
    from tactics.paths import REPO_ROOT

    spec = importlib.util.spec_from_file_location(name, REPO_ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def run_script(script: str, *args: str | Path, check: bool = True) -> subprocess.CompletedProcess[str]:
    """Run ``scripts/<script>.py`` with ``args`` in a subprocess at the repository root; returns what it did."""
    from tactics.paths import REPO_ROOT

    return subprocess.run(
        [sys.executable, str(REPO_ROOT / "scripts" / f"{script}.py"), *(str(a) for a in args)],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=check,
    )


N = dace.symbol("N", dtype=dace.int64)


@dace.program
def chain(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]) -> None:
    t = np.empty_like(a)
    for i in dace.map[1 : N - 1]:
        t[i] = a[i - 1] + a[i] + a[i + 1] + b[i]
    for i in dace.map[2 : N - 2]:
        c[i] = (t[i - 1] + t[i + 1]) * 2.0


def two_kernels(tmp_path: Path, gpu: bool) -> tuple[Session, str, str]:
    """A session of the ``chain`` stencil with its two maps as the default scopes, and their kernel names."""
    session = Session(chain.to_sdfg(simplify=True), targets=Targets(gpu=gpu), work_dir=str(tmp_path))
    first, second = (kernel.name for kernel in session.default_scopes())
    return session, first, second


@dace.program
def three_stages(A: dace.float64[N], C: dace.float64[N]) -> None:
    T = np.empty_like(A)
    U = np.empty_like(A)
    for i in dace.map[0:N]:
        T[i] = A[i] + 1.0
    for i in dace.map[0:N]:
        U[i] = T[i] * 2.0
    for i in dace.map[0:N]:
        C[i] = U[i] - 3.0


@dace.program
def doubled(a: dace.float64[N], b: dace.float64[N]) -> None:
    for i in dace.map[0:N]:
        b[i] = 2.0 * a[i] + 1.0


@dace.program
def scaled_sum(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]) -> None:
    for i in dace.map[0:N]:
        c[i] = 2.0 * a[i] + b[i]


def one_kernel_session(tmp_path: Path, n: int = 256) -> tuple[Session, str]:
    """A session of ``scaled_sum`` at ``N=n`` with its one doall as a kernel, and the kernel's name."""
    session = make_session(scaled_sum, tmp_path, {"N": n})
    (kernel,) = session.default_scopes()
    return session, kernel.name


@dace.program
def vertical_pair(A: dace.float64[N], B: dace.float64[N], C: dace.float64[N]) -> None:
    tmp = np.empty_like(A)
    for i in dace.map[0:N]:
        tmp[i] = A[i] + B[i]
    for i in dace.map[0:N]:
        C[i] = tmp[i] * 2.0


@dace.program
def add_then_double(a: dace.float64[N], b: dace.float64[N], c: dace.float64[N]) -> None:
    t = np.empty_like(a)
    for i in dace.map[0:N]:
        t[i] = a[i] + b[i]
    for i in dace.map[0:N]:
        c[i] = t[i] * 2.0


#: More steps than canonicalization's unroll limit (10), so each time loop of ``two_time_loops`` stays a loop a
#: persistent kernel can run.
STEPS = 12


@dace.program
def two_time_loops(A: dace.float64[N], B: dace.float64[N]) -> None:
    for _t in range(STEPS):
        for i in dace.map[0:N]:
            A[i] = A[i] * 0.5 + 1.0
    for _t in range(STEPS):
        for i in dace.map[0:N]:
            B[i] = B[i] * 0.5 + A[i]


#: The size of the programs below: a 32-bit ``N``, DaCe's default for a symbol without a dtype.
N32 = dace.symbol("N")


@dace.program
def vertical_pair_int32(A: dace.float64[N32], B: dace.float64[N32], C: dace.float64[N32]) -> None:
    T = np.empty_like(A)  # transient -> the two maps fuse vertically
    for i in dace.map[0:N32]:
        T[i] = A[i] + B[i]
    for i in dace.map[0:N32]:
        C[i] = T[i] * 2.0


@dace.program
def live_and_transient(
    A: dace.float64[N32], B: dace.float64[N32], live_out: dace.float64[N32], C: dace.float64[N32]
) -> None:
    T = np.empty_like(A)  # transient producer output
    for i in dace.map[0:N32]:
        T[i] = A[i] + B[i]
        live_out[i] = A[i] * 3.0  # a second, non-transient producer output
    for i in dace.map[0:N32]:
        C[i] = T[i] * 2.0 + live_out[i]  # consumer reads both


@dace.program
def producer_consumer_maps(a: dace.float64[N32], b: dace.float64[N32]) -> None:
    tmp = np.empty_like(a)
    for i in dace.map[0:N32]:
        tmp[i] = a[i] * 2.0
    for i in dace.map[0:N32]:
        b[i] = tmp[i] + 1.0


@dace.program
def sibling_maps(a: dace.float64[N32], b: dace.float64[N32], c: dace.float64[N32]) -> None:
    for i in dace.map[0:N32]:
        b[i] = a[i] * 2.0
    for i in dace.map[0:N32]:
        c[i] = a[i] + 1.0


def scaled(body: str) -> str:
    """A small program of an agent's request: ``b[i] = <body>`` over a doall."""
    return (
        "N = dace.symbol('N')\n\n"
        "@dace.program\n"
        "def scaled(a: dace.float64[N], b: dace.float64[N]):\n"
        "    for i in dace.map[0:N]:\n"
        f"        b[i] = {body}\n"
    )


def parallel_top_level_maps(sdfg: dace.SDFG) -> list[tuple[dace.SDFG, nodes.MapEntry]]:
    """Every parallel top-level map, wherever it sits in the control flow."""
    return [
        (sdfg, entry) for state in sdfg.states() for entry in top_level_map_entries(state) if is_parallel_nest(entry)
    ]


def lower_nests_to_external_call(sdfg: dace.SDFG) -> list[tuple[ExternalCall, Boundary]]:
    """Replace every parallel top-level map with an ``ExternalCall``."""
    refs = parallel_top_level_maps(sdfg)
    out: list[tuple[ExternalCall, Boundary]] = []
    for (parent, entry), name in zip(refs, kernel_names(sdfg, len(refs))):
        boundary = extract_map_nest(parent, entry, name=name)
        out.append((replace_nsdfg_with_external(boundary, name), boundary))
    return out


def validate_kernel(
    archive: Path, src: KernelSource, prep: Prepared, sizes: Mapping[str, SymbolValue], reps: int
) -> KernelVerdict:
    """The kernel on seeded inputs at the strict rung, against its NumPy oracle."""
    return measure_kernel(archive, src, full_probe(prep, src.boundary, sizes), reps, FpMode.STRICT_IEEE)


@dace.program
def wide(a: dace.float64[N], b: dace.float64[N]) -> None:
    for i in dace.map[0:N]:
        b[i] = a[i] * 2.0


def summing_doall(state: dace.SDFGState, name: str, reads: dict[str, nodes.AccessNode], written: str) -> nodes.MapEntry:
    """A doall over eight elements storing the sum of ``reads`` (connector -> access) into ``written``."""
    entry, exit_node = state.add_map(name, {"i": "0:8"})
    body = state.add_tasklet(name, set(reads), {"out"}, f"out = {' + '.join(reads)}")
    for conn, access in reads.items():
        state.add_memlet_path(access, entry, body, dst_conn=conn, memlet=dace.Memlet(f"{access.data}[i]"))
    target = next((n for n in state.data_nodes() if n.data == written), None) or state.add_access(written)
    state.add_memlet_path(body, exit_node, target, src_conn="out", memlet=dace.Memlet(f"{written}[i]"))
    return entry


def one_map(size: int = 8) -> tuple[dace.SDFG, SDFGState, nodes.MapEntry]:
    """One state with one map over ``size`` elements reading ``A`` and writing ``B``."""
    sdfg = dace.SDFG("one_map")
    sdfg.add_array("A", [size], dace.float64)
    sdfg.add_array("B", [size], dace.float64)
    state = sdfg.add_state("s")
    entry, exit = state.add_map("m", {"i": f"0:{size}"})
    entry.add_in_connector("IN_A")
    entry.add_out_connector("OUT_A")
    exit.add_in_connector("IN_B")
    exit.add_out_connector("OUT_B")
    task = state.add_tasklet("t", {"a"}, {"b"}, "b = a + 1.0")
    state.add_edge(state.add_read("A"), None, entry, "IN_A", dace.Memlet(f"A[0:{size}]"))
    state.add_edge(entry, "OUT_A", task, "a", dace.Memlet("A[i]"))
    state.add_edge(task, "b", exit, "IN_B", dace.Memlet("B[i]"))
    state.add_edge(exit, "OUT_B", state.add_write("B"), None, dace.Memlet(f"B[0:{size}]"))
    return sdfg, state, entry


def structure(sdfg: dace.SDFG) -> list[tuple[str, str, str]]:
    """Every node of ``sdfg`` by state, kind and label: the shape a commit must leave unchanged on refusal."""
    return sorted((s.label, type(n).__name__, str(n.label)) for s in sdfg.states() for n in s.nodes())


def applied_move() -> MoveResult:
    """The answer of an applied fusion."""
    return MoveResult(status=MoveStatus.APPLIED, kind="doall-fusion", labels=("doall0", "doall1"), reason="MapFission")


@dace.program
def scatter(perm: dace.int64[N], x: dace.float64[N], out: dace.float64[N]) -> None:
    for i in range(N):
        out[perm[i]] = x[i] * 2.0
