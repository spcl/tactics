# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""What a forked child sends back survives the trip as JSON."""

import math

from tactics.build.isolation import parse_result
from tactics.stages.kernel import KernelNumbers


# Reproducer: an infinite maxdiff (a scratch output of edge_laplacian's scatter conflict check) went over the pipe as
# null, failed KernelNumbers' float field, and the correct kernel read as "child produced malformed result (crashed
# mid-write)" (tactics/build/isolation.py Result, spcl/tactics#136).
def test_an_infinite_or_nan_number_comes_back_as_sent() -> None:
    for maxdiff in (math.inf, -math.inf):
        sent = KernelNumbers(maxdiff=maxdiff, md_rel=0.0, within=True, time_us=20.9)
        assert parse_result(sent.model_dump_json().encode(), KernelNumbers) == sent
    sent = KernelNumbers(maxdiff=math.nan, md_rel=0.0, within=True, time_us=20.9)
    back = parse_result(sent.model_dump_json().encode(), KernelNumbers)
    assert isinstance(back, KernelNumbers) and math.isnan(back.maxdiff) and back.within


if __name__ == "__main__":
    test_an_infinite_or_nan_number_comes_back_as_sent()
