# Copyright 2021 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Communication rows in the structure tree (``docs/design/comm-nodes.rst``, section 2): a row prints ``COMM``, the
buffers it sends and receives, the request a start writes, the starts a wait completes, the peer and tag of a
point-to-point row, and the operator of a reduction. A collapsed state counts its communication rows apart from its
doalls. An agent reads the exchange from these fields; without them a halo exchange is five opaque library calls."""

import dace
from comm_programs import halo_exchange, residual_in_time_loop, ring
from dace.frontend.python.parser import DaceProgram
from helpers import canonical_session_of

from tactics.ir import comm
from tactics.ir.introspect import describe_graph


def rows(program: DaceProgram) -> dict[str, str]:
    """The communication rows of ``program``'s canonical tree, by label, the tree drawing stripped."""
    session = canonical_session_of(program)
    tree = describe_graph(session.sdfg)
    found: dict[str, str] = {}
    for line in tree.splitlines():
        text = line.lstrip("|`- ")
        if "  COMM " in text:
            found[text.split()[0]] = text
    return found


def test_the_halo_rows_name_their_buffers_requests_peers_and_tags() -> None:
    found = rows(halo_exchange)
    assert found == {
        "lib_comm0": "lib_comm0  COMM Isend [auto]  reads=['a']  request=req  to=left  tag=0",
        "lib_comm1": "lib_comm1  COMM Isend [auto]  reads=['a']  request=req  to=right  tag=1",
        "lib_comm2": "lib_comm2  COMM Irecv [auto]  writes=['ghost']  request=req  from=left  tag=1",
        "lib_comm3": "lib_comm3  COMM Irecv [auto]  writes=['ghost']  request=req  from=right  tag=0",
        "lib_comm4": "lib_comm4  COMM Waitall [auto]  completes=[lib_comm0, lib_comm1, lib_comm2, lib_comm3]",
    }, "\n".join(found.values())


def test_a_reduction_prints_its_operator_and_blocking_rows_their_peers() -> None:
    assert rows(residual_in_time_loop) == {
        "lib_comm0": "lib_comm0  COMM Allreduce [auto]  reads=['r']  writes=['r']  op=MPI_SUM"
    }
    assert rows(ring) == {
        "lib_comm0": "lib_comm0  COMM Send [auto]  reads=['a']  to=right  tag=0",
        "lib_comm1": "lib_comm1  COMM Recv [auto]  writes=['b']  from=left  tag=0",
    }


def test_a_collapsed_state_counts_communication_rows_apart_from_doalls() -> None:
    session = canonical_session_of(halo_exchange)
    tree = describe_graph(session.sdfg, expanded=())
    assert "comm=1" in tree and "doalls=" not in tree, tree
    assert "COMM" not in tree, "a collapsed state shows no rows"


# Reproducer: the operand size test looked up the unresolved memlet (tactics/ir/comm.py)
def test_operand_sizes_the_viewed_container_not_the_view() -> None:
    sdfg = dace.SDFG("view_operand")
    sdfg.add_array("big", [1024], dace.float64)
    sdfg.add_view("v", [1], dace.float64)
    state = sdfg.add_state(is_start_block=True)
    state.add_edge(state.add_read("big"), None, state.add_access("v"), None, dace.Memlet("big[7]"))
    view = next(node for node in state.data_nodes() if node.data == "v")
    task = state.add_tasklet("t", {"x"}, set(), "print(x)")
    state.add_edge(view, None, task, "x", dace.Memlet("v[0]"))
    (edge,) = list(state.out_edges(view))

    shown = comm.operand(state, edge)

    assert shown.startswith("big[") and shown.endswith("]"), shown
