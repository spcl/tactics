# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A rebuilt session repeats a written kernel as the journal records it: the source is built and linked again,
nothing is checked or timed, so a check near its tolerance cannot end the episode."""

from pathlib import Path

import numpy as np
import pytest
from helpers import one_kernel_session

from tactics import session as session_module
from tactics.build.flags import FpMode
from tactics.records import KernelStatus
from tactics.server import answer, applied
from tactics.session import REPEATED
from tactics.stages.kernel import failed_verdict

SIZE = 64
NO_DATA: tuple[dict[str, np.ndarray], None] = ({}, None)

pytestmark = pytest.mark.e2e


def test_a_journaled_kernel_source_is_linked_again_even_where_its_check_would_now_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sut, name = one_kernel_session(tmp_path, SIZE)
    sut.focus_kernel(name)
    source = "// edited by hand\n" + sut.kernel_source(name)
    monkeypatch.setattr(session_module, "measure_kernel", lambda *args: failed_verdict(FpMode.STRICT_IEEE, "flaky"))
    repeat = {"files": {f"{name}.cpp": source}, "checked": False}

    reply = answer(sut, "write_kernel", repeat, NO_DATA, timed=False)

    assert applied("write_kernel", reply), reply
    assert (reply.result.status, reply.result.reason) == (KernelStatus.UNCHECKED, REPEATED)
    assert sut.kernel_source(name) == source
    assert [move.kind for move in sut.applied] == ["write-kernel"]
