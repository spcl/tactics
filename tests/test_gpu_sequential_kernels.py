# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A sequential kernel the agent runs on the GPU stays a valid program and renders its CUDA source (#93), without a
GPU: a scalar the kernel reads on the host and the device writes, and a column scan whose level loop stays sequential.

cloudsc_cover_carry was the second fixture until dace-extended 1.0.3, whose canonical form runs its carried level loop
inside a parallel map over the columns (verified against the numpy kernel): it has no sequential kernel left."""

from pathlib import Path

import pytest
from dace.sdfg.state import LoopRegion
from helpers import canonicalize_unfused, dace_gpu_backend

from tactics.corpus.bench import corpus_kernel, preset_sizes
from tactics.records import MoveStatus
from tactics.session import Session
from tactics.stages.canonicalize import Targets
from tactics.wire import Stage

pytestmark = pytest.mark.integration


@pytest.mark.parametrize("name", ["poisson_cg_3d", "column_scan_nproma_nlev"])
def test_a_sequential_kernel_on_the_gpu_validates_and_renders(tmp_path: Path, name: str) -> None:
    kernel = corpus_kernel(name)
    assert kernel is not None, f"{name} is in the corpus"
    session = Session(kernel.to_sdfg(), Targets(gpu=True), sizes=preset_sizes(kernel, "S"), work_dir=str(tmp_path))
    canonicalize_unfused(session)  # fusion moves a time loop into the doalls it holds
    session.run_defaults(Stage.FINISH)
    # the default scopes make each parallel map a kernel, so the agent scopes the first loop whole
    loop = next((label for label, row in session.row_index().items() if isinstance(row[0], LoopRegion)), None)
    assert loop is not None, "the fixture must have a loop, else it tests nothing"
    assert session.set_scope([loop]).status is MoveStatus.APPLIED
    session.run_defaults(Stage.SCOPES)
    sequential = [k.name for k in session.list_kernels() if not k.parallel]
    assert sequential, "the scoped loop is a sequential kernel"

    assert session.apply_move("run-on-gpu", sequential).status is MoveStatus.APPLIED
    session.finalize_scope()

    with dace_gpu_backend("cuda"):
        for placed in sequential:
            body = session.kernel(placed).standalone_sdfg
            assert body is not None
            body.validate()
            assert session.default_kernel(placed).device_unit is not None
