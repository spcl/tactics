# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Assembly: build the ``.so`` of a library submission (``source_mode any``) in the bench C ABI. Kernels link from their
own archives and keep their compiler and flags."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Annotated

import dace
import pydantic
from dace import dtypes
from dace.libraries.standard.helper import GPU_RESIDENT_STORAGES
from dace.libraries.standard.nodes.external_call import ExternalCall
from dace.sdfg import nodes
from dace.sdfg.graph import MultiConnectorEdge
from dace.sdfg.state import ControlFlowBlock, ReturnBlock, SDFGState
from dace.subsets import Range
from dace.transformation.passes.analysis import StateReachability
from relayout.ops import Requests, Unzip
from relayout.requests import requests_json

from tactics.records import Record
from tactics.stages.canonicalize import carrying_edges
from tactics.stages.expand import gpu_backend

if TYPE_CHECKING:
    from hpcagent_bench.spec import BenchSpec
    from hpcagent_bench.support.bindings.contract import Binding

__all__ = ["BenchTarget", "Final", "assemble"]


@dataclass(frozen=True, slots=True)
class BenchTarget:
    """The bench task a program is assembled for: its kernel, the graded datatype and the device."""

    kernel: str
    datatype: str
    gpu: bool
    #: Program argument name -> the bench's, for each argument the bench's generator renamed.
    names: Mapping[str, str]


#: relayout's request, written as the JSON relayout reads.
SubmittedRequests = Annotated[
    pydantic.InstanceOf[Requests], pydantic.PlainSerializer(requests_json, return_type=dict[str, object])
]


class Final(Record):
    """An assembled program: the library, its scratch bytes (``"0"``: none), the entry source with any device unit, and
    what it links."""

    library: Path
    workspace_bytes: str
    source: str
    #: The HIP device unit on a GPU target with device code. Empty otherwise.
    device_source: str = ""
    link: tuple[str, ...]
    kernels: dict[str, str]
    #: The submission's ``requests``: the argument layouts and casts the program works on (``{}``: none).
    requests: SubmittedRequests = Requests()


def host_touched(sdfg: dace.SDFG, name: str) -> bool:
    """Whether code on the host reads or writes argument ``name``. A copy to or from device memory does not count."""
    if any(name in edge.data.free_symbols for edge in sdfg.all_interstate_edges()):
        return True
    if any(
        name in code.get_free_symbols()
        for block in sdfg.all_control_flow_blocks()
        for code in block.get_meta_codeblocks()
    ):
        return True
    for state in sdfg.states():
        for node in state.data_nodes():
            if node.data != name:
                continue
            for edge in carrying_edges(state, node):
                other = edge.dst if edge.src is node else edge.src
                if not (
                    isinstance(other, nodes.AccessNode) and other.desc(state.sdfg).storage in GPU_RESIDENT_STORAGES
                ):
                    return True
    return False


def host_twin(sdfg: dace.SDFG, name: str, first: SDFGState, lasts: list[SDFGState]) -> None:
    """Make argument ``name`` device memory that the host reads through a transient twin: copied in at ``first``, and
    back at each of ``lasts`` when written."""
    desc = sdfg.arrays[name]
    twin = sdfg.find_new_symbol(f"{name}_host")
    sdfg.replace(name, twin)
    sdfg.arrays[twin].transient = True
    written = any(
        state.in_degree(node) > 0 for state in sdfg.states() for node in state.data_nodes() if node.data == twin
    )
    device = desc.clone()
    device.transient, device.storage = False, dtypes.StorageType.GPU_Global
    sdfg.add_datadesc(name, device)
    first.add_nedge(first.add_read(name), first.add_write(twin), dace.Memlet.from_array(name, device))
    for last in lasts if written else ():
        last.add_nedge(last.add_read(twin), last.add_write(name), dace.Memlet.from_array(twin, sdfg.arrays[twin]))


def exit_states(sdfg: dace.SDFG, label: str) -> list[SDFGState]:
    """A new state at every exit of ``sdfg``: before each return, at any depth, and after each last block."""
    returns = [block for block in sdfg.all_control_flow_blocks() if isinstance(block, ReturnBlock)]
    ends = [sink for sink in sdfg.sink_nodes() if not isinstance(sink, ReturnBlock)]
    before = [
        block.parent_graph.add_state_before(block, label, is_start_block=block.parent_graph.start_block is block)
        for block in returns
    ]
    return before + [sdfg.add_state_after(sink, label) for sink in ends]


def whole_copies(sdfg: dace.SDFG, name: str) -> list[tuple[SDFGState, MultiConnectorEdge[dace.Memlet]]] | None:
    """Every edge at argument ``name`` as a whole-array copy to or from one other container. ``None`` when ``name`` has
    another use."""
    found: list[tuple[SDFGState, MultiConnectorEdge[dace.Memlet]]] = []
    for state in sdfg.states():
        for node in state.data_nodes():
            if node.data != name:
                continue
            for edge in state.all_edges(node):
                other = edge.dst if edge.src is node else edge.src
                if not isinstance(other, nodes.AccessNode) or edge.data.is_empty() or edge.data.wcr is not None:
                    return None
                whole = Range.from_array(sdfg.arrays[name])
                if any(subset is not None and subset != whole for subset in (edge.data.subset, edge.data.other_subset)):
                    return None
                found.append((state, edge))
    return found


def always_followed_by(block: ControlFlowBlock, ends: list[SDFGState]) -> bool:
    """Whether one of the top-level states ``ends`` runs after ``block`` on every way on."""
    here: ControlFlowBlock = block
    while not isinstance(here.parent_graph, dace.SDFG):
        here = here.parent_graph
    while len(following := here.parent_graph.out_edges(here)) == 1 and following[0].data.is_unconditional():
        here = following[0].dst
        if here in ends:
            return True
    return False


def use_arguments_in_place(sdfg: dace.SDFG) -> None:
    """Placement copies each argument into a device buffer. When the argument is already device memory, the kernels use
    it directly. That needs no copy in after a buffer write and a copy out after every write."""
    returns = any(isinstance(block, ReturnBlock) for block in sdfg.all_control_flow_blocks())
    later = StateReachability().apply_pass(sdfg, {})[sdfg.cfg_id]
    for name in [name for name, desc in sdfg.arrays.items() if not desc.transient]:
        copies = whole_copies(sdfg, name)
        if not copies:
            continue
        buffers = {end.data for _, edge in copies for end in (edge.src, edge.dst)} - {name}
        (buffer, *others) = sorted(buffers)
        argument, held = sdfg.arrays[name], sdfg.arrays[buffer]
        if others or not held.transient or held.storage != argument.storage or held.dtype != argument.dtype:
            continue
        if (held.shape, held.strides, held.offset) != (argument.shape, argument.strides, argument.offset):
            continue
        copied_in = [state for state, edge in copies if edge.src.data == name]
        copied_out = [state for state, edge in copies if edge.dst.data == name]
        written = [
            (state, node)
            for state in sdfg.states()
            for node in state.data_nodes()
            if node.data == buffer
            and any(not isinstance(e.src, nodes.AccessNode) or e.src.data != name for e in state.in_edges(node))
        ]
        if any(state is write or state in later[write] for write, _ in written for state in copied_in):
            continue
        ends = [state for state in copied_out if state.parent_graph is sdfg]
        if any(
            all(edge.src is not node for _, edge in copies) and (returns or not always_followed_by(state, ends))
            for state, node in written
        ):
            continue
        for state, edge in copies:
            state.remove_edge(edge)
            state.remove_nodes_from(
                [end for end in (edge.src, edge.dst) if end in state.nodes() and state.degree(end) == 0]
            )
        del sdfg.arrays[name]
        sdfg.replace(buffer, name)
        sdfg.arrays[name].transient = False
        sdfg.arrays[name].lifetime = argument.lifetime


def device_arguments(sdfg: dace.SDFG) -> None:
    """The judge passes every argument of a GPU task in device memory. Make each array argument device memory. The host
    reads one through a copy."""
    names = [
        name
        for name, desc in sdfg.arrays.items()
        if not desc.transient and isinstance(desc, dace.data.Array) and desc.storage not in GPU_RESIDENT_STORAGES
    ]
    host = [name for name in names if host_touched(sdfg, name)]
    for name in names:
        if name not in host:
            sdfg.arrays[name].storage = dtypes.StorageType.GPU_Global
    order = list(sdfg.arg_names)
    # abi_order names the nest's own data, which a rename of the outer data must not touch
    calls = [node for node, _ in sdfg.all_nodes_recursive() if isinstance(node, ExternalCall)]
    abi = [list(call.abi_order) for call in calls]
    use_arguments_in_place(sdfg)
    if host:
        first = sdfg.add_state_before(sdfg.start_block, "device_arguments_in", is_start_block=True)
        lasts = exit_states(sdfg, "device_arguments_out")
        for name in host:
            host_twin(sdfg, name, first, lasts)
    sdfg.arg_names = order
    for call, names in zip(calls, abi, strict=True):
        call.abi_order = names


def called_binding(spec: BenchSpec, bench: BenchTarget, requests: Requests) -> Binding | None:
    """The binding the judge calls the submission through when ``requests`` unzip an argument, or ``None``."""
    from hpcagent_bench.harness import native_marshal
    from hpcagent_bench.harness.requests_api import Requests as BenchRequests
    from hpcagent_bench.harness.requests_api import kernel_arrays, kernel_dtypes
    from hpcagent_bench.support.bindings.contract import binding_from_spec

    if not any(isinstance(op, Unzip) for op in requests.operations):
        return None
    own = binding_from_spec(spec)
    held = kernel_arrays(own, kernel_dtypes(spec, own, bench.datatype))
    regroups = BenchRequests.validate(requests).single_node(held).regroups
    return native_marshal.kernel_binding(own, regroups)


def cast_spec(spec: BenchSpec, requests: Requests) -> BenchSpec:
    """``spec`` with every array that ``requests`` cast declared at its element type, so the bench renders matching
    pointer types."""
    casts = {name: precision.element for name, precision in requests.precisions().items()}
    if not casts:
        return spec
    assert spec.init is not None, "a kernel with a floating array declares how its arrays are drawn"
    return spec.model_copy(update={"init": replace(spec.init, dtypes={**spec.init.dtypes, **casts})})


def assemble(
    sdfg: dace.SDFG,
    bench: BenchTarget,
    kernels: dict[str, str],
    out_dir: Path,
    requests: Requests | None = None,
) -> Final:
    """Render ``sdfg``, with its kernels bound to archives, by CPF in the bench C ABI and build it into ``out_dir``.

    GPU code gives a C++ host unit and a CUDA or HIP device unit in one library. ``kernels`` maps each kernel to its
    variant, for the answer only. ``requests`` lays out and casts the arguments."""
    from hpcagent_bench import languages_build as languages
    from hpcagent_bench.categories import Language
    from hpcagent_bench.cpf.bridge import render_canonical
    from hpcagent_bench.cpf.cache import DEFAULT_HINTS, Target
    from hpcagent_bench.spec import BenchSpec

    requests = requests or Requests()
    spec = cast_spec(BenchSpec.load(bench.kernel), requests)
    if bench.gpu:
        device_arguments(sdfg)
    # a GPU form is asked for in DaCe's backend, the kernels' one; the bench would pick its own
    dialect = Language[gpu_backend().name] if bench.gpu else Language.CPP
    form = render_canonical(
        spec,
        spec.short_name,
        sdfg,
        dialect.text,
        bench.datatype,
        Target.GPU if bench.gpu else Target.CPU,
        DEFAULT_HINTS,
        binding=called_binding(spec, bench, requests),
    )
    out_dir.mkdir(parents=True, exist_ok=True)
    host = out_dir / f"{spec.module_name}.{languages.LANG_EXT[Language.CPP]}"
    host.write_text(form.code)
    lib = out_dir / f"lib{spec.module_name}.so"
    if bench.gpu:
        # a program with every kernel on the CPU has no device unit, but copies its arguments with the GPU runtime
        device = out_dir / f"{spec.module_name}_device.{languages.LANG_EXT[dialect]}"
        device.write_text(form.device_code)
        # nvcc rejects -Wl, and takes the same comma list as -Xlinker=; hipcc is clang and takes -Wl,
        nvcc = dialect is Language.CUDA
        link = [f"-Xlinker={f.removeprefix('-Wl,')}" if nvcc and f.startswith("-Wl,") else f for f in form.link]
        commands = languages.build_shared_lib_commands(dialect, device, lib, extra_link=link, extra_sources=[host])
    else:
        commands = languages.build_shared_lib_commands(Language.CPP, host, lib, extra_link=list(form.link))
    failed, log = languages.run_build_commands(commands, out_dir)
    if failed or not lib.exists():
        raise RuntimeError(f"the assembled program did not build:\n{log}")
    return Final(
        library=lib,
        workspace_bytes=form.workspace_bytes,
        source=form.code,
        device_source=form.device_code,
        link=tuple(form.link),
        kernels=kernels,
        requests=requests,
    )
