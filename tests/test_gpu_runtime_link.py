# Copyright 2021 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Where a GPU kernel finds its device runtime, as strings and with a stand-in nvcc, so without a GPU toolkit: the
``-L`` directory holding the unversioned ``lib<runtime>.so``, found again at load time through a DT_RUNPATH."""

from pathlib import Path

import pytest
from helpers import dace_gpu_backend
from test_kernel_stage import gpu_lowered_kernel, vadd

from tactics.build import toolchain
from tactics.stages import kernel as kernel_stage

RUNTIME_DIR = "/opt/device-runtime/lib64"
#: Per backend: the kernel compiler and the device runtime's link flag.
RUNTIMES = {"cuda": ("nvcc", "-lcudart"), "hip": ("hipcc", "-lamdhip64")}
#: A stand-in nvcc: it refuses ``-Wl,`` as nvcc does, else prints the link line ``ld`` would run.
NVCC = """for arg in "$@"; do case "$arg" in -Wl,*) echo "nvcc fatal   : Unknown option '$arg'" >&2; exit 1;; esac; done
echo "ld -L{versioned} -L{runtime} -lcudart" >&2"""


def test_cudart_is_found_past_a_versioned_soname_by_a_probe_spelled_for_nvcc(tmp_path: Path) -> None:
    versioned = tmp_path / "usr" / "lib"  # first on the link line, but -lcudart cannot resolve libcudart.so.12
    runtime = tmp_path / "cuda" / "lib64"
    for directory, name in ((versioned, "libcudart.so.12"), (runtime, "libcudart.so")):
        directory.mkdir(parents=True)
        (directory / name).touch()
    nvcc = fake_tool(tmp_path / "bin", "nvcc", NVCC.format(versioned=versioned, runtime=runtime))

    assert toolchain.device_runtime_dir(toolchain.Backend.CUDA, nvcc) == str(runtime.resolve())


@pytest.mark.parametrize("api", sorted(RUNTIMES))
def test_a_gpu_kernel_links_its_device_runtime_from_one_directory_it_finds_again_as_a_runpath(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, api: str
) -> None:
    monkeypatch.setattr(toolchain, "device_runtime_dir", lambda backend, compiler: RUNTIME_DIR)
    compiler, runtime = RUNTIMES[api]
    with dace_gpu_backend(api):
        _, ext, boundary = gpu_lowered_kernel(vadd)
        src = kernel_stage.schedule_kernel(ext, boundary, tmp_path)
        libraries = kernel_stage.kernel_runtime_libraries(src, compiler)

    at = libraries.index(runtime)
    assert libraries[at - 1 : at + 3] == [f"-L{RUNTIME_DIR}", runtime, f"-Wl,-rpath,{RUNTIME_DIR}", toolchain.NEW_DTAGS]
    other = next(flag for other_api, (_, flag) in RUNTIMES.items() if other_api != api)
    assert other not in libraries
    rpaths = [i for i, flag in enumerate(libraries) if flag.startswith("-Wl,-rpath,")]
    assert all(libraries[i + 1] == toolchain.NEW_DTAGS for i in rpaths), "every rpath is a DT_RUNPATH"


def fake_tool(directory: Path, name: str, body: str) -> str:
    directory.mkdir(parents=True, exist_ok=True)
    tool = directory / name
    tool.write_text(f"#!/bin/sh\n{body}\n")
    tool.chmod(0o755)
    return str(tool)


def test_hip_runtime_found_off_the_link_line_past_a_directory_with_only_a_versioned_soname(tmp_path: Path) -> None:
    versioned = tmp_path / "usr" / "lib"  # first on the link line, but -lamdhip64 cannot resolve libamdhip64.so.7
    runtime = tmp_path / "rocm" / "lib64"  # not <hipcc>/../lib
    for directory, name in ((versioned, "libamdhip64.so.7"), (runtime, "libamdhip64.so")):
        directory.mkdir(parents=True)
        (directory / name).touch()
    hipcc = fake_tool(tmp_path / "bin", "hipcc", f'echo "ld -L{versioned} -L{runtime} -lamdhip64" >&2')
    assert toolchain.device_runtime_dir(toolchain.Backend.HIP, hipcc) == str(runtime.resolve())


def test_discovery_skips_an_nvcc_that_cannot_link_cudart(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake_tool(
        tmp_path,
        "nvcc",
        'case "$1" in --version) echo "Cuda compilation tools, release 13.0";; '
        '*) echo "ld: cannot find -lcudart" >&2; exit 1;; esac',
    )
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.warns(UserWarning, match="cannot find -lcudart"):
        assert toolchain.discover_device_toolchains(toolchain.Backend.CUDA) == []


# Reproducer (never remove): a failed probe raised past the lru_cache, so a GH200 judge image whose pip nvcc cannot link
# cudart re-ran the probe link for each of 56 kernel builds (M6, 0.2.5)
def test_an_nvcc_that_fails_its_probe_is_probed_once_per_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    log = tmp_path / "calls"
    fake_tool(
        tmp_path,
        "nvcc",
        f'case "$1" in --version) echo "Cuda compilation tools, release 13.0";; '
        f'*) echo link >> {log}; echo "ld: cannot find -lcudart" >&2; exit 1;; esac',
    )
    monkeypatch.setenv("PATH", str(tmp_path))
    with pytest.warns(UserWarning, match="cannot find -lcudart"):
        toolchain.discover_device_toolchains(toolchain.Backend.CUDA)

    assert toolchain.discover_device_toolchains(toolchain.Backend.CUDA) == []
    assert log.read_text().splitlines() == ["link"]
