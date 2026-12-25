# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The compilers on PATH, the one OpenMP runtime every build links (LLVM libomp), the CUDA and HIP runtimes, and the C
signature parsing that binds a kernel entry through ctypes. Imports no DaCe. Subprocess probes are cached."""

from __future__ import annotations

import contextlib
import ctypes
import functools
import hashlib
import logging
import os
import re
import shutil
import signal
import subprocess
import tempfile
import threading
import warnings
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from ordered_set import OrderedSet
from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

logger = logging.getLogger(__name__)

C_SCALAR: dict[str, type[ctypes._SimpleCData[Any]]] = {
    "int8_t": ctypes.c_int8,
    "uint8_t": ctypes.c_uint8,
    "int16_t": ctypes.c_int16,
    "uint16_t": ctypes.c_uint16,
    "int32_t": ctypes.c_int32,
    "uint32_t": ctypes.c_uint32,
    "int64_t": ctypes.c_int64,
    "uint64_t": ctypes.c_uint64,
    "int": ctypes.c_int,
    "float": ctypes.c_float,
    "double": ctypes.c_double,
    "bool": ctypes.c_bool,
}

#: Pointer element types. A complex buffer binds as a pointer to its component type.
C_PTR: dict[str, type[ctypes._SimpleCData[Any]]] = {
    **C_SCALAR,
    # ctypes has no half type: a half buffer is passed by its bits
    "_Float16": ctypes.c_uint16,
    "dace::float16": ctypes.c_uint16,
    "dace::complex64": ctypes.c_float,
    "dace::complex128": ctypes.c_double,
    "std::complex<float>": ctypes.c_float,
    "std::complex<double>": ctypes.c_double,
}


#: The build tools and the compile ceiling, from the environment as this module is imported.
# Here and not in tactics.settings: importing this module must not load the tactics package, which loads DaCe.
class ToolchainSettings(BaseSettings):
    """``TOOLCHAIN_*``: the build tools when not the ones on PATH, and ``NF_COMPILE_TIMEOUT``, the wall-clock
    ceiling in seconds of one compile, link or archive command."""

    model_config = SettingsConfigDict(env_prefix="TOOLCHAIN_", env_ignore_empty=True, extra="ignore", frozen=True)

    cxx: str = "g++"
    ar: str = "ar"
    readelf: str = "readelf"
    llvm_config: str = "llvm-config"
    compile_timeout: float = Field(default=900.0, validation_alias="NF_COMPILE_TIMEOUT", gt=0)


TOOLCHAIN = ToolchainSettings()

DEFAULT_COMPILER = TOOLCHAIN.cxx

#: Records a shared library in DT_NEEDED only when something references it. Every link passes it explicitly.
AS_NEEDED = "-Wl,--as-needed"

CXX_STD = "c++20"

#: GCC's predictive commoning loses writes of correct OpenMP loops in rare runs (GCC 12 to 16): it keeps elements the loop
#: stores later in registers and writes them back behind the loop, another thread's among them.
NO_LOST_WRITES_FLAG = "-fno-predictive-commoning"

DEFAULT_FLAGS = ["-O3", "-march=native", f"-std={CXX_STD}", "-fPIC", "-shared"]

#: The archiver. No build uses -flto, so no plugin-aware gcc-ar is needed. ``TOOLCHAIN_AR`` names another one.
AR = TOOLCHAIN.ar

#: Wall-clock ceiling for one compile, link or archive command.
COMPILE_TIMEOUT_S: float = TOOLCHAIN.compile_timeout

#: Ceiling on asking a driver something. An unbounded probe hangs the sweep.
PROBE_TIMEOUT_S: float = 15.0

#: Characters of a tool's error output an exception or warning quotes.
ERROR_TAIL = 2000

#: Words of a failed command an error names: the tool and its first argument.
COMMAND_WORDS = 2

#: The OpenMP runtime every kernel and the program link, so gcc- and clang-built code share one thread pool:
#: libomp carries a GOMP compatibility layer for gcc's calls.
LIBOMP = "omp"

#: ``readelf``, which names the runtimes a kernel library links. ``TOOLCHAIN_READELF`` names another reader.
READELF = TOOLCHAIN.readelf

#: ``llvm-config``, which locates an LLVM runtime off the default search path. ``TOOLCHAIN_LLVM_CONFIG`` names another.
LLVM_CONFIG = TOOLCHAIN.llvm_config


class ToolchainMissing(RuntimeError):
    """A build tool neither on PATH nor under its ``TOOLCHAIN_*`` override. The message names the override to set."""


def tool_path(name: str, env_var: str) -> str:
    """``name`` under ``env_var`` when set, else on PATH. :class:`ToolchainMissing` when neither names it."""
    configured = os.environ.get(env_var)
    if configured:
        return configured
    found = shutil.which(name)
    if found is None:
        raise ToolchainMissing(f"no {name} on PATH (set {env_var} to its path)")
    return found


@functools.lru_cache(maxsize=None, typed=True)
def compiler_family(compiler: str) -> str:
    """``llvm`` (clang, flang, icx, icpx, ifx, and ROCm's clang-based hipcc, amdclang) or ``gnu`` (gcc, g++, gfortran,
    default)."""
    base = Path(compiler).name.lower()
    return "llvm" if "clang" in base or "flang" in base or base.startswith(("icx", "icpx", "ifx", "hipcc")) else "gnu"


def tool_stdout(cmd: list[str], timeout: float = PROBE_TIMEOUT_S) -> str | None:
    """stdout of ``cmd`` under the seal (:func:`sealed_probe`), or ``None`` when it cannot run, times out or fails.
    The full command is logged at debug, since the short ``None`` hides which probe failed."""
    done = sealed_probe(cmd, timeout=timeout)
    if done is None:
        logger.debug("probe failed to run: %r", cmd)
        return None
    if done.returncode != 0:
        logger.debug("probe failed (exit %s): %r\n%s", done.returncode, cmd, (done.stdout + done.stderr)[-ERROR_TAIL:])
        return None
    return done.stdout


def sealed_probe(
    cmd: list[str], *, input_text: str | None = None, timeout: float | None = PROBE_TIMEOUT_S
) -> subprocess.CompletedProcess[str] | None:
    """``cmd`` under the seal (:func:`tactics.build.isolation.sealed_argv`), capturing its output. ``None`` when the
    tool cannot run, times out or dies, which the caller maps to its own fallback (a probe must never hang a sweep)."""
    from tactics.build.isolation import sealed_argv  # the package loads DaCe, and this module must not

    try:
        return captured(sealed_argv(cmd), input_text=input_text, timeout=timeout)
    except (OSError, subprocess.SubprocessError):
        return None


@functools.lru_cache(maxsize=None, typed=True)
def driver_lib_path(soname: str, compiler: str) -> Path | None:
    """Where ``compiler`` itself resolves ``lib<soname>.so``, or ``None``."""
    out = (tool_stdout([compiler, f"-print-file-name=lib{soname}.so"]) or "").strip()
    if not out or out == f"lib{soname}.so":
        return None
    # lexically, never resolve(): libomp.so is often a symlink into another directory
    path = Path(os.path.normpath(out))
    return path if path.exists() else None


def shared_object_in(directory: str, soname: str) -> Path | None:
    """``lib<soname>.so`` in ``directory``, else its highest-versioned ``lib<soname>.so.N``."""
    unversioned = Path(directory) / f"lib{soname}.so"
    if unversioned.exists():
        return unversioned
    versioned = sorted(Path(directory).glob(f"lib{soname}.so.*"))
    return versioned[-1] if versioned else None


def search_dirs() -> list[str]:
    """``llvm-config --libdir``, then ``LD_LIBRARY_PATH`` and ``LIBRARY_PATH``: where a runtime sits that no
    driver names (an LLVM install off the default path, a spack or module runtime)."""
    dirs = [(tool_stdout([LLVM_CONFIG, "--libdir"]) or "").strip()] if shutil.which(LLVM_CONFIG) else []
    for var in ("LD_LIBRARY_PATH", "LIBRARY_PATH"):
        dirs += os.environ.get(var, "").split(os.pathsep)
    return [d for d in dirs if d]


@functools.lru_cache(maxsize=None, typed=True)
def runtime_library(soname: str, compiler: str) -> Path | None:
    """The shared object ``lib<soname>`` links from for ``compiler``: its own driver first, then an LLVM driver on
    PATH, then :func:`search_dirs`. ``None`` if nothing provides it."""
    for driver in dict.fromkeys((compiler, "clang++", "clang")):
        found = driver_lib_path(soname, driver) if shutil.which(driver) else None
        if found is not None:
            return found
    return next((path for d in search_dirs() if (path := shared_object_in(d, soname)) is not None), None)


def lib_linkable(soname: str, compiler: str = DEFAULT_COMPILER) -> bool:
    """Whether ``-l<soname>`` resolves at link time for ``compiler``, with the flags :func:`library_flags` adds."""
    return runtime_library(soname, compiler) is not None


#: Every rpath written as DT_RUNPATH: a DT_RPATH is searched before ``LD_LIBRARY_PATH``, so the build's OpenMP runtime
#: would load beside the one the process runs on (two runtimes, the second pinned to one core).
NEW_DTAGS = "-Wl,--enable-new-dtags"


def library_flags(soname: str, compiler: str) -> list[str]:
    """Link ``lib<soname>`` and find it again at load time: always ``-L``, since the flags travel to links another
    driver runs (a kernel's runtime into the program nvcc's host compiler links). ``-rpath`` only when ``compiler``
    does not find it unaided. ``-l:<file>`` when only a versioned shared object provides it."""
    found = runtime_library(soname, compiler)
    if found is None:
        return [f"-l{soname}"]
    library = f"-l{soname}" if found.name == f"lib{soname}.so" else f"-l:{found.name}"
    if driver_lib_path(soname, compiler) is not None:
        return [f"-L{found.parent}", library]
    return [f"-L{found.parent}", f"-Wl,-rpath,{found.parent}", NEW_DTAGS, library]


def openmp_compile_flags(compiler: str) -> list[str]:
    """Compile with OpenMP against libomp: an LLVM compiler selects it by name, gcc fixes it at link time."""
    return ["-fopenmp=libomp"] if compiler_family(compiler) == "llvm" else ["-fopenmp"]


def openmp_link_flags(compiler: str) -> list[str]:
    """Link libomp and no other runtime. A bare ``-fopenmp`` would pull in gcc's libgomp."""
    flags = library_flags(LIBOMP, compiler)
    if compiler_family(compiler) == "llvm":
        return ["-fopenmp=libomp", *[f for f in flags if not f.startswith("-l")]]
    return flags


@functools.lru_cache(maxsize=None, typed=True)
def support_rpath_flags(compiler: str) -> tuple[str, ...]:
    """``-rpath`` for the support libraries icx links from off the loader path (svml, imf, irng, intlc)."""
    found = driver_lib_path("svml", compiler)
    return (f"-Wl,-rpath,{found.parent}", NEW_DTAGS) if found else ()


#: The two ctypes shapes a kernel parameter can take: a scalar type, or a pointer to one. Quoted: ctypes' classes are
#: generic only in the stubs, so evaluating the alias (as Sphinx does) must not subscript them.
type CType = type["ctypes._SimpleCData[Any] | ctypes._Pointer[Any]"]

#: ctypes' metaclass of every ``POINTER(T)``: tells a by-pointer parameter from a by-value one.
POINTER_TYPE = type(ctypes.POINTER(ctypes.c_double))


@dataclass(slots=True)
class Param:
    name: str
    ctype: CType


#: The value of a program symbol: a size, or a scalar input canonicalization promoted to a symbol (a float too).
SymbolValue = int | float
#: Symbol ctypes that take a float: every other symbol ctype is an integer.
FLOAT_CTYPES: tuple[CType, ...] = (ctypes.c_float, ctypes.c_double)


def symbol_argument(ctype: CType, value: SymbolValue) -> object:
    """A symbol by value, in its own C type: a float symbol keeps its fraction, an integer one is exact."""
    return ctype(float(value)) if ctype in FLOAT_CTYPES else ctype(int(value))


def bind_argument(arg: str, ctype: CType, buffers: dict[str, np.ndarray], sizes: Mapping[str, SymbolValue]) -> object:
    """One ctypes argument: a buffer by pointer, a Scalar's one-element buffer by value, else a symbol by value."""
    if arg not in buffers:
        return symbol_argument(ctype, sizes[arg])
    if isinstance(ctype, POINTER_TYPE):
        return buffers[arg].ctypes.data_as(ctype)
    return ctype(buffers[arg].item())


def cdll_key(so: str | Path) -> tuple[str, int]:
    """``so`` resolved with its modification time: a rebuild at the same path is a new mapping, never stale code."""
    resolved = Path(so).resolve()
    return (str(resolved), resolved.stat().st_mtime_ns)


#: The library paths this process has opened: ``dlopen`` answers a path it has open with the old code, also after a
#: rebuild replaced the file.
OPENED: OrderedSet[str] = OrderedSet([])


@functools.lru_cache(maxsize=128)
def cached_cdll(key: tuple[str, int]) -> ctypes.CDLL:
    """One ``CDLL`` per library file, so repeated measurements stop paying a ``dlopen`` per call. A file rebuilt at a
    path opened before is opened under a name of its own."""
    path, built = key
    if path not in OPENED:
        OPENED.add(path)
        return ctypes.CDLL(path)
    alias = Path(f"{path}.{built}.{os.getpid()}")
    alias.symlink_to(path)
    try:
        return ctypes.CDLL(str(alias))
    finally:
        alias.unlink()


def entry(so: str | Path, symbol: str, argtypes: list[CType]) -> Any:
    """The C function ``symbol`` of library ``so``, typed with ``argtypes`` and returning nothing. One ``CDLL``
    per library file, so repeated measurements stop paying a ``dlopen`` per call.

    :raises FileNotFoundError: There is no file ``so``."""
    fn = cached_cdll(cdll_key(so))[symbol]  # CDLL indexing, not getattr: any symbol name binds
    fn.argtypes = argtypes
    fn.restype = None
    return fn


def parse_params(param_str: str) -> list[Param]:
    """Parse a C parameter list into typed params. Skips the leading ``N_state_t *__state`` handle."""
    params: list[Param] = []
    for raw in split_params(param_str):
        # strip qualifiers as whole words: a substring strip would corrupt names like `const_term`
        tok = re.sub(r"\b(?:const|__restrict__)\b", "", raw).strip()
        if not tok or tok.endswith("_state_t *__state") or tok.endswith("_state_t* __state"):
            continue
        is_ptr = "*" in tok
        name = re.split(r"[\s*]+", tok)[-1]
        base = tok[: tok.rfind(name)].replace("*", "").strip()
        table, table_name = (C_PTR, "C_PTR") if is_ptr else (C_SCALAR, "C_SCALAR")
        # an unmapped base type would guess a width silently, an ABI bug ctypes can't catch
        ctype = table.get(base)
        if ctype is None:
            raise ValueError(
                f"parameter {name!r} of entry point has {'pointer to ' if is_ptr else ''}C type {base!r}, which has "
                f"no ctypes mapping (known: {sorted(table)}); add it to {table_name}"
            )
        params.append(Param(name, ctypes.POINTER(ctype) if is_ptr else ctype))
    return params


def split_params(param_str: str) -> list[str]:
    out, depth, cur = [], 0, ""
    for ch in param_str:
        if ch in "(<":
            depth += 1
        elif ch in ")>":
            depth -= 1
        if ch == "," and depth == 0:
            out.append(cur)
            cur = ""
        else:
            cur += ch
    if cur.strip():
        out.append(cur)
    return out


def capture_params(text: str, pattern: str, missing: str) -> str:
    """The parameter text ``pattern`` captures in ``text``. :class:`LookupError` with
    ``missing`` when it matches nothing. ``[^)]*`` (not ``.*?``): non-greedy backtracks across a preceding
    prototype, capturing a bogus span."""
    m = re.search(pattern, text, re.DOTALL)
    if m is None:
        raise LookupError(missing)
    return m.group(1)


def raw_signature(text: str, symbol: str) -> str:
    """The parameter text of the kernel entry's definition. :class:`LookupError` if it is absent. Anchored on
    ``void`` and the opening brace, since the bare name also matches a comment naming it."""
    return capture_params(
        text,
        rf"void\s+{re.escape(symbol)}\s*\(([^)]*)\)\s*\{{",
        f"entry {symbol} not found in the emitted source",
    )


def signature(code: str, symbol: str) -> str:
    """The parameter list of symbol(...) in code. Unlike raw_signature, matches a non-void DaCe declaration.

    The first occurrence is the match, which is safe here: DaCe emits the declaration
    before the definition with the same parameters."""
    return capture_params(
        code, rf"{re.escape(symbol)}\s*\(([^)]*)\)", f"entry point {symbol} not found in generated code"
    )


@dataclass(slots=True)
class Toolchain:
    """A C++ compiler on PATH and the family name reports use."""

    name: str
    cxx: str

    @property
    def fp_family(self) -> str:
        """Flag-matrix FP family: Intel is its own (defaults to -fp-model=fast) despite being clang-based."""
        return "intel" if self.name == "intel" else compiler_family(self.cxx)


#: family name -> its C++ compiler.
FAMILY_EXES = {"gcc": "g++", "clang": "clang++", "intel": "icpx"}


def discover_toolchains() -> list[Toolchain]:
    """Every family whose C++ compiler is on PATH."""
    return [Toolchain(fam, cxx) for fam, exe in FAMILY_EXES.items() if (cxx := shutil.which(exe)) is not None]


@dataclass(frozen=True, slots=True)
class CudaToolchain:
    """One nvcc found on PATH, with its CUDA release and the directory its ``libcudart`` lives in."""

    nvcc: str
    release: str
    cudart_dir: str

    @property
    def name(self) -> str:
        return f"nvcc-{self.release}"


def path_executables(exe: str) -> list[str]:
    """Every distinct ``exe`` on PATH, resolved through symlinks, in PATH order."""
    found: dict[str, None] = {}  # an ordered set as a dict: this module must import without dace
    for directory in os.environ.get("PATH", "").split(os.pathsep):
        candidate = Path(directory) / exe
        if candidate.is_file() and os.access(candidate, os.X_OK):
            found[str(candidate.resolve())] = None
    return list(found)


@functools.lru_cache(maxsize=None, typed=True)
def nvcc_release(nvcc: str) -> str:
    """``major.minor`` of the CUDA toolkit ``nvcc`` belongs to."""
    done = sealed_probe([nvcc, "--version"])
    out = "" if done is None else done.stdout
    match = re.search(r"release (\d+\.\d+)", out)
    if match is None:
        raise LookupError(f"{nvcc} --version names no CUDA release: {out[:ERROR_TAIL]!r}")
    return match.group(1)


def nvcc_linker_flag(flag: str) -> str:
    """A ``-Wl,`` linker flag spelled for nvcc, which rejects ``-Wl,`` and forwards ``-Xlinker=`` instead."""
    return "-Xlinker=" + flag.removeprefix("-Wl,")


def linked_library_dir(compiler: str, flags: list[str], source_name: str, library: str) -> str:
    """The first ``-L`` directory holding ``lib<library>.so`` on ``compiler``'s own verbose link of a probe library
    against ``-l<library>``: the file ``-l<library>`` resolves, so a directory with only a versioned soname is not
    it."""
    with tempfile.TemporaryDirectory(prefix=f"nf_{library}_") as scratch:
        source = Path(scratch) / source_name
        source.write_text("int nf_link_probe() { return 0; }\n")
        link = [compiler, "-v", "-shared", *flags, str(source), "-o", str(Path(scratch) / "probe.so"), f"-l{library}"]
        done = sealed_probe(link, timeout=COMPILE_TIMEOUT_S)
    if done is None:
        raise LookupError(f"{compiler} probe link for -l{library} failed to run (missing tool or timeout)")
    output = done.stdout + done.stderr
    if done.returncode != 0:
        raise LookupError(f"{compiler} cannot link -l{library}:\n{output[-ERROR_TAIL:]}")
    for directory in re.findall(r"(?<=-L)\S+", output):
        candidate = Path(directory.strip('"'))
        if (candidate / f"lib{library}.so").exists():
            return str(candidate.resolve())
    raise LookupError(f"{compiler} names no directory holding lib{library}.so in its link line")


@functools.lru_cache(maxsize=None, typed=True)
def cudart_dir(nvcc: str) -> str:
    """The directory ``nvcc`` links ``libcudart`` from, read off its own verbose link of a probe library."""
    return linked_library_dir(nvcc, ["-Xcompiler=-fPIC", nvcc_linker_flag(AS_NEEDED)], "probe.cu", "cudart")


def discover_toolchains_of[T](exe: str, make: Callable[[str], T]) -> list[T]:
    """``make(path)`` of every ``exe`` on PATH. One whose release or runtime cannot be found is skipped, warned."""
    found: list[T] = []
    for path in path_executables(exe):
        try:
            found.append(make(path))
        except (LookupError, OSError, subprocess.SubprocessError) as e:
            warnings.warn(f"skipping {path}: {e}")
    return found


def discover_cuda_toolchains() -> list[CudaToolchain]:
    """Every working nvcc on PATH, one toolchain per distinct compiler."""
    return list(cuda_toolchains_on(os.environ.get("PATH", "")))


# keyed on PATH, so an nvcc that fails its probe is probed once per process, not once per kernel build
@functools.lru_cache(maxsize=None, typed=True)
def cuda_toolchains_on(search_path: str) -> tuple[CudaToolchain, ...]:
    make = lambda nvcc: CudaToolchain(nvcc, nvcc_release(nvcc), cudart_dir(nvcc))  # noqa: E731
    return tuple(discover_toolchains_of("nvcc", make))


def cudart_link_flags(directory: str) -> list[str]:
    """Link ``libcudart`` from ``directory`` and find it there again at load time."""
    return [f"-L{directory}", "-lcudart", f"-Wl,-rpath,{directory}", NEW_DTAGS]


@dataclass(frozen=True, slots=True)
class HipToolchain:
    """One hipcc found on PATH, with its HIP release and the directory its ``libamdhip64`` lives in."""

    hipcc: str
    release: str
    runtime_dir: str

    @property
    def name(self) -> str:
        return f"hipcc-{self.release}"


@functools.lru_cache(maxsize=None, typed=True)
def hipcc_release(hipcc: str) -> str:
    """``major.minor`` of the HIP release ``hipcc`` belongs to."""
    done = sealed_probe([hipcc, "--version"])
    out = "" if done is None else done.stdout
    match = re.search(r"HIP version: (\d+\.\d+)", out)
    if match is None:
        raise LookupError(f"{hipcc} --version names no HIP release: {out[:ERROR_TAIL]!r}")
    return match.group(1)


@functools.lru_cache(maxsize=None, typed=True)
def hip_runtime_dir(hipcc: str) -> str:
    """The directory ``hipcc`` links ``libamdhip64`` from, read off its own verbose link of a host-only probe."""
    return linked_library_dir(hipcc, ["-fPIC", AS_NEEDED, "-x", "c++"], "probe.cpp", "amdhip64")


def discover_hip_toolchains() -> list[HipToolchain]:
    """Every working hipcc on PATH, one toolchain per distinct compiler."""
    return list(hip_toolchains_on(os.environ.get("PATH", "")))


# keyed on PATH, as cuda_toolchains_on
@functools.lru_cache(maxsize=None, typed=True)
def hip_toolchains_on(search_path: str) -> tuple[HipToolchain, ...]:
    make = lambda hipcc: HipToolchain(hipcc, hipcc_release(hipcc), hip_runtime_dir(hipcc))  # noqa: E731
    return tuple(discover_toolchains_of("hipcc", make))


def hip_link_flags(directory: str) -> list[str]:
    """Link ``libamdhip64`` from ``directory`` and find it there again at load time."""
    return [f"-L{directory}", "-lamdhip64", f"-Wl,-rpath,{directory}", NEW_DTAGS]


def needed_libraries(shared: Path) -> list[str]:
    """The ``NEEDED`` sonames of a shared object, in ``readelf -d`` order."""
    done = sealed_probe([tool_path(READELF, "TOOLCHAIN_READELF"), "-d", str(shared)])
    if done is None or done.returncode != 0:
        detail = "" if done is None else (done.stdout + done.stderr)[-ERROR_TAIL:]
        raise LookupError(f"{READELF} -d {shared} failed: {detail!r}")
    return re.findall(r"\(NEEDED\)\s+Shared library: \[([^\]]+)\]", done.stdout)


#: Distinct warning kinds reported per tool before the rest are only counted.
WARN_BUDGET: int = 5


class WarningLedger:
    """The warning kinds reported per tool, in order. Compiles run on several threads, so every access holds
    ``lock``."""

    __slots__ = ("kinds", "lock")

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.kinds: dict[str, dict[str, None]] = {}  # ordered sets, dace-free as above

    def first_report(self, tool: str, kinds: str) -> bool:
        """Record ``kinds`` for ``tool``. Whether it is new and within :data:`WARN_BUDGET`."""
        with self.lock:
            seen = self.kinds.setdefault(tool, {})
            if kinds in seen or len(seen) >= WARN_BUDGET:
                return False
            seen[kinds] = None
            return True

    def clear(self) -> None:
        with self.lock:
            self.kinds.clear()


#: The process's ledger: a sweep of any session in this process reports a warning kind once.
WARNED = WarningLedger()


def warning_kinds(stderr: str) -> str:
    """The distinct [-Wflag] kinds in stderr, or its first line. Keyed on kind to dedup across cells."""
    kinds = sorted(dict.fromkeys(m.group(1) for m in re.finditer(r"\[-W([a-z0-9-]+)\]", stderr)))
    return ", ".join(kinds) if kinds else stderr.strip().splitlines()[0][:ERROR_TAIL]


def warn_once(tool: str, stderr: str) -> None:
    """Report a succeeding command's warnings, each kind once and at most :data:`WARN_BUDGET` kinds per tool, since
    a sweep compiles hundreds of cells."""
    kinds = warning_kinds(stderr)
    if not WARNED.first_report(tool, kinds):
        return
    warnings.warn(f"{tool} warnings [{kinds}]:\n{stderr[-ERROR_TAIL:]}")


#: Hex characters of the unit-path digest in a sidecar file name: two same-stem sources compiled side by side
#: in one sweep never share an object (parallel sweeps of ``<stem>.cpp`` in different directories did).
OBJECT_DIGEST_LENGTH = 8


def sidecar_path(out_dir: Path, unit: Path, suffix: str) -> Path:
    """``unit``'s ``suffix`` sidecar in ``out_dir``: its stem plus a digest of its full path, so same-stem units
    from different directories never collide."""
    digest = hashlib.sha256(str(unit).encode()).hexdigest()[:OBJECT_DIGEST_LENGTH]
    return out_dir / f"{unit.stem}_{digest}{suffix}"


def object_path(out_dir: Path, unit: Path) -> Path:
    """``unit``'s object file in ``out_dir`` (:func:`sidecar_path` with ``.o``)."""
    return sidecar_path(out_dir, unit, ".o")


def object_paths(out_dir: Path, units: Sequence[Path]) -> list[Path]:
    """One object file per unit in ``out_dir``: ``<stem>.o``, except that units sharing a stem (parallel sweeps of
    same-named sources) each get their :func:`object_path` digest, so they never share a file."""
    counts: dict[str, int] = {}
    for unit in units:
        counts[unit.stem] = counts.get(unit.stem, 0) + 1
    return [object_path(out_dir, unit) if counts[unit.stem] > 1 else out_dir / f"{unit.stem}.o" for unit in units]


def ensure_dir(path: Path) -> None:
    """``mkdir -p`` of ``path``, refusing a symlink or a non-directory: a sweep building through a planted link
    would write outside its folder."""
    path.mkdir(parents=True, exist_ok=True)
    if path.is_symlink() or not path.is_dir():
        raise RuntimeError(f"refusing to build through {path}: not a real directory")


def archive_commands(
    archive: Path, objects: Sequence[Path], shared: Path, linker: str, link_libs: Sequence[str]
) -> tuple[list[str], list[str]]:
    """The ``ar`` command archiving ``objects`` into ``archive`` and the link command for ``shared`` from the whole
    archive: every builder chain issues these two through its own runner (``run`` or ``run_step``), so the archive
    and link lines exist exactly once."""
    whole = ["-Wl,--export-dynamic", "-Wl,--whole-archive", str(archive), "-Wl,--no-whole-archive"]
    return (
        [AR, "rcs", str(archive), *[str(obj) for obj in objects]],
        [linker, "-shared", AS_NEEDED, *whole, *link_libs, "-o", str(shared)],
    )


def resolve_command(cmd: list[str]) -> list[str]:
    """``cmd`` with its tool resolved on PATH. A bare name nothing provides raises :class:`ToolchainMissing`.
    An explicit path is used as is, so discovered toolchains (absolute fake drivers in tests) keep working."""
    if not cmd:
        raise ToolchainMissing("no command to run")
    if os.path.dirname(cmd[0]):
        return cmd
    return [tool_path(cmd[0], f"TOOLCHAIN_{cmd[0].upper()}"), *cmd[1:]]


def run(cmd: list[str], timeout: float | None = COMPILE_TIMEOUT_S) -> None:
    """Run a build command, reporting its warnings through :func:`warn_once`. A failure or timeout raises
    :class:`RuntimeError`, so a sweep moves on to its next cell. The full command is logged at debug, since the
    short ``COMMAND_WORDS`` prefix hides which flags failed."""
    from tactics.build.isolation import sealed_argv  # the package loads DaCe, and this module must not

    cmd = resolve_command(cmd)
    # its own process group: a timeout or an interrupt kills the compiler's children (cc1plus, ld) too
    with subprocess.Popen(
        sealed_argv(cmd), stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, start_new_session=True
    ) as p:
        try:
            unused_stdout, stderr = p.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            kill_group(p)
            logger.debug("command timed out: %r", cmd)
            raise RuntimeError(
                f"command timed out after {timeout:.0f}s: {' '.join(cmd[:COMMAND_WORDS])} ... (the ceiling is NF_COMPILE_TIMEOUT)"
            ) from None
        except BaseException:
            kill_group(p)
            logger.debug("command interrupted: %r", cmd)
            raise
    if p.returncode != 0:
        logger.debug("command failed: %r\n%s", cmd, stderr[-ERROR_TAIL:])
        raise RuntimeError(f"command failed: {' '.join(cmd[:COMMAND_WORDS])} ...\n{stderr[-ERROR_TAIL:]}")
    if stderr.strip():
        warn_once(Path(cmd[0]).name, stderr)


def captured(
    cmd: list[str], *, input_text: str | None = None, timeout: float | None
) -> subprocess.CompletedProcess[str]:
    """``cmd``'s exit code and output, as :func:`subprocess.run` gives them, but in a process group of its own: a
    timeout or an interrupt kills the tool's children too (a compiler driver's cc1, ld), where ``subprocess.run``
    kills the driver only and leaves them running.

    :raises subprocess.TimeoutExpired: ``cmd`` ran past ``timeout``."""
    stdin = subprocess.DEVNULL if input_text is None else subprocess.PIPE
    with subprocess.Popen(
        cmd, stdin=stdin, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True
    ) as p:
        try:
            out, err = p.communicate(input_text, timeout=timeout)
        except BaseException:
            kill_group(p)
            raise
    return subprocess.CompletedProcess(cmd, p.returncode, out, err)


def kill_group(p: subprocess.Popen[str]) -> None:
    """Kill ``p``'s whole process group and reap ``p``."""
    with contextlib.suppress(ProcessLookupError):
        os.killpg(p.pid, signal.SIGKILL)
    p.communicate()
