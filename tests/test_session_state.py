# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""What a session keeps besides its program: the tuning of each kernel, the changes ``rollback`` reaches, the labels an
agent read and the fastest version. Each goes, comes back or stays with the program it belongs to."""

import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import dace
import numpy as np
import pytest
from comm_programs import residual_in_time_loop
from dace.libraries.comm.nodes.node import CommNode
from dace.libraries.standard.nodes.copy import CopyLibraryNode
from dace.libraries.standard.nodes.external_call import ExternalCall
from dace.sdfg import nodes, utils
from dace.sdfg.state import ControlFlowRegion, SDFGState
from dace.transformation import transformation as xf
from helpers import only_move, two_kernels, two_time_loops
from test_apply_moves import session as fusable_session
from test_authored_moves import session as authored_session
from test_run_on import scoped
from test_scope_moves import placed_on_gpu, shared_tiles

from tactics import session as session_module
from tactics.answer_models import Performance, ProgramReport
from tactics.build import isolation
from tactics.build.flags import FpMode
from tactics.ir.introspect import C, tree_rows
from tactics.records import MoveStatus, Refusal
from tactics.session import Session, arrays_equal, references_equal
from tactics.stages.authored import AuthoredMove
from tactics.stages.kernel import failed_verdict
from tactics.stages.performance import Reference
from tactics.stages.phases import PhaseName


def time_loop(sut: Session, kernel: str) -> str:
    (loop,) = [label for label in tree_rows(sut.kernel(kernel).standalone_sdfg) if label.startswith("for")]
    return loop


def map_ranges(sut: Session) -> list[str]:
    return [str(node.map.range) for node, _ in sut.sdfg.all_nodes_recursive() if isinstance(node, nodes.MapEntry)]


def test_a_kernel_scoped_again_under_a_removed_kernels_name_starts_untuned(tmp_path: Path) -> None:
    """Reproducer (never remove): unset_scope kept the persistent run and the FP mode, so the next kernel of that name
    ran persistent and fast-math with no move saying so."""
    sut, (first, _) = scoped(two_time_loops, tmp_path)
    loop = time_loop(sut, first)
    assert sut.apply_move("persistent-kernel", [loop], scope=first).status is MoveStatus.APPLIED
    done = sut.apply_move("set-fp-mode", [], fp_mode="fast-math", scope=first, because="rounding is fine")
    assert done.status is MoveStatus.APPLIED

    sut.unset_scope(first)
    again = str(sut.set_scope([next(label for label in sut.row_index() if label.startswith("for"))]).reason)

    assert again == first, "the kernel takes the name again"
    assert (sut.persistent_of(again), sut.mode_of(again)) == (frozenset(), None)
    done = sut.apply_move("persistent-kernel", [time_loop(sut, again)], scope=again)
    assert done.status is MoveStatus.APPLIED, done.reason


def test_a_persistent_kernel_merges_with_the_next_one(tmp_path: Path) -> None:
    """Reproducer (never remove): the merged kernel took the name of a persistent one, found its stale run and was
    refused as persistent already, though list_scope_moves offered the merge."""
    sut, names = scoped(two_time_loops, tmp_path)
    sut.apply_move("persistent-kernel", [time_loop(sut, names[0])], scope=names[0])

    done = sut.apply_move("run-on-cpu-persistent", names)

    assert done.status is MoveStatus.APPLIED, done.reason
    (merged,) = sut.kernels()
    assert len(sut.persistent_of(merged)) == 2


@pytest.mark.parametrize("change", ["run-on-cpu-persistent", "set_scope", "unset_scope"])
def test_a_change_that_removes_a_tuned_kernel_says_what_it_dropped(tmp_path: Path, change: str) -> None:
    """Reproducer (never remove): the merged kernel built in another FP mode and no answer said so. A scope around a
    kernel kept the tuning under the name of the kernel it took in."""
    sut, names = scoped(two_time_loops, tmp_path)
    sut.apply_move("set-fp-mode", [], fp_mode="fast-math", scope=names[0], because="rounding is fine")
    homes = [str(state.label) for node, state in sut.sdfg.all_nodes_recursive() if isinstance(node, ExternalCall)]

    if change == "set_scope":
        done = sut.set_scope(homes)
    elif change == "unset_scope":
        done = sut.unset_scope(names[0])
    else:
        done = sut.apply_move(change, names)

    assert done.status is MoveStatus.APPLIED, done.reason
    assert done.warning == f"dropped with the kernel: set-fp-mode fast-math of {names[0]}"
    assert all(sut.mode_of(name) is None for name in [*names, *sut.kernels()])


def test_a_merge_of_untuned_kernels_warns_of_nothing(tmp_path: Path) -> None:
    sut, names = scoped(two_time_loops, tmp_path)

    assert sut.apply_move("run-on-cpu-persistent", names).warning is None


def test_rollback_past_a_merge_on_a_full_history_reaches_the_program_before(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reproducer (never remove): a full history drops its oldest entry for each new one, so cutting it to its length
    before the move kept states from inside the move, and the second rollback landed in one."""
    monkeypatch.setattr(session_module, "UNDO_DEPTH", 2)
    sut, names = scoped(two_time_loops, tmp_path)
    assert len(sut.history) == 2

    sut.apply_move("run-on-cpu-persistent", names)
    sut.undo()
    assert list(sut.kernels()) == names
    sut.undo()

    assert [move.kind for move in sut.applied] == ["define-scope"] and list(sut.kernels()) == names[:1]


def test_a_failed_block_on_a_full_history_leaves_the_history_as_it_was(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reproducer (never remove): a crash after a recorded change left that change in a full history."""
    monkeypatch.setattr(session_module, "UNDO_DEPTH", 2)
    sut, names = scoped(two_time_loops, tmp_path)
    history = list(sut.history)

    with pytest.raises(KeyError), sut.atomic():
        sut.unset_scope(names[0])
        raise KeyError("injected")

    assert [id(kept) for kept in sut.history] == [id(kept) for kept in history]


def test_leaving_the_scopes_phase_scopes_what_no_kernel_covers_after_a_placement(tmp_path: Path) -> None:
    """Reproducer (never remove): once a run-on move had placed one kernel, the work outside it got no scope."""
    sut, names = scoped(two_time_loops, tmp_path, gpu=True)
    sut.unset_scope(names[1])
    sut.apply_move("run-on-gpu", [names[0]])
    assert list(sut.kernels()) == [names[0]]

    sut.close_phase(PhaseName.SCOPES)

    assert len(sut.kernels()) >= 2 and sut.devices()[names[0]] == "gpu", "the placed kernel keeps its device"
    outside = [label for label, (obj, _) in sut.row_index().items() if isinstance(obj, nodes.MapEntry)]
    assert outside == [], "every doall is in a kernel"
    sut.sdfg.validate()


def test_finalize_scope_names_the_default_scopes_it_made_and_rollback_takes_them_back(tmp_path: Path) -> None:
    sut, names = scoped(two_time_loops, tmp_path)
    sut.unset_scope(names[1])
    sut.apply_move("run-on-cpu", [names[0]])

    done = sut.finalize_scope()

    made = [name for name in sut.kernels() if name != names[0]]
    assert made and all(name in done.reason and name in done.devices for name in made)
    sut.apply_move("rollback", [])
    assert list(sut.kernels()) == [names[0]] and sut.unplaced is not None


def test_an_abandoned_phase_leaves_its_labels_unused(tmp_path: Path) -> None:
    """Reproducer (never remove): undo_phase put the label counters back, so labels read in the abandoned phase named
    rows of another loop nest."""
    sut = authored_session(tmp_path)
    sut.enter_first_phase()
    doall = next(label for label, (obj, _) in sut.row_index().items() if isinstance(obj, nodes.MapEntry))
    before = sut.describe()
    sut.next_phase()
    sut.next_phase()
    kernel = next(iter(sut.kernels()))
    old = set(tree_rows(sut.move_programs(kernel)[0]))
    move = sut.list_moves("tile-doall", scope=kernel)[0]
    sut.apply_move("tile-doall", move.labels, scope=kernel, tile_sizes=[4] * len(move.tile_sizes))
    read = set(tree_rows(sut.move_programs(kernel)[0])) - old

    sut.prev_phase()
    sut.prev_phase()
    assert sut.describe() == before
    rows = set(sut.row_index())
    sizes = next(m for m in sut.list_moves("tile-doall") if m.labels == (doall,)).tile_sizes
    sut.apply_move("tile-doall", [doall], tile_sizes=[8] * len(sizes))

    assert read and not read & (set(sut.row_index()) - rows)


def test_an_authored_move_names_the_rows_it_makes_in_a_kernel_and_retires_the_ones_it_took(tmp_path: Path) -> None:
    """Reproducer (never remove): the new rows of a kernel body kept DaCe's own map labels."""
    sut = authored_session(tmp_path)
    (doall,) = sut.list_moves("expand-doall")
    kernel = str(sut.set_scope(list(doall.labels)).reason)
    (move,) = sut.list_moves("expand-doall", scope=kernel)

    done = sut.apply_move("expand-doall", move.labels, scope=kernel)

    rows = tree_rows(sut.move_programs(kernel)[0])
    doalls = [label for label, (obj, _) in rows.items() if isinstance(obj, nodes.MapEntry)]
    assert done.status is MoveStatus.APPLIED and done.scope == kernel
    assert len(doalls) == 2 and all(label.removeprefix("doall").isdigit() for label in doalls), doalls
    assert not set(move.labels) & set(doalls)


class DropCommunication(xf.MultiStateTransformation):  # type: ignore[misc]  # DaCe is untyped
    """Unsound on purpose: empties a state that communicates."""

    state = xf.PatternNode(SDFGState)

    @classmethod
    def expressions(cls) -> list[object]:
        return [utils.node_path_graph(cls.state)]

    def can_be_applied(
        self, graph: ControlFlowRegion, expr_index: int, sdfg: dace.SDFG, permissive: bool = False
    ) -> bool:
        return any(isinstance(node, CommNode) for node in self.state.nodes())

    def apply(self, graph: ControlFlowRegion, sdfg: dace.SDFG) -> None:
        self.state.remove_nodes_from(list(self.state.nodes()))


def test_an_authored_move_that_drops_communication_is_refused_and_undone(tmp_path: Path) -> None:
    """Reproducer (never remove): only built-in moves were checked against the invariants of communication."""
    move = AuthoredMove("drop-comm", DropCommunication, ("state",), "drops communication")
    sut = Session(residual_in_time_loop.to_sdfg(simplify=True), work_dir=str(tmp_path), catalogue={"drop-comm": move})
    sut.canonicalize()
    tree = sut.describe()
    (state,) = {str(s.label) for node, s in sut.sdfg.all_nodes_recursive() if isinstance(node, CommNode)}

    done = sut.apply_move("drop-comm", [state])

    assert (done.status, done.refusal) == (MoveStatus.ILLEGAL, Refusal.EFFECTS), done
    assert sut.describe() == tree and sut.applied == [] and sut.history == []


def copy_implementations(sut: Session, kernel: str) -> list[str | None]:
    body = sut.kernel(kernel).standalone_sdfg
    return [node.implementation for node, _ in body.all_nodes_recursive() if isinstance(node, CopyLibraryNode)]


def doalls_and_calls(sut: Session, kernel: str) -> list[str]:
    return [label for label in tree_rows(sut.kernel(kernel).standalone_sdfg) if label.startswith(("doall", "lib"))]


def staged_with_tma(tmp_path: Path) -> tuple[Session, str, str]:
    sut, first, second = placed_on_gpu(tmp_path)
    labels = only_move(sut, "stage-loads-shared", first)
    assert sut.apply_move("stage-loads-shared", labels, block=(64,), scope=first).status is MoveStatus.APPLIED
    done = sut.apply_move("copy-to-tma", only_move(sut, "copy-to-tma", first), scope=first)
    assert done.status is MoveStatus.APPLIED, done.reason
    return sut, first, second


@pytest.mark.parametrize("through_cpu", [False, True])
def test_a_device_move_on_a_row_another_one_made_survives_every_placement(tmp_path: Path, through_cpu: bool) -> None:
    """Reproducer (never remove): each placement staged the loads again under fresh labels, did not find the row of
    copy-to-tma and dropped the move without a word. A kernel back from the CPU had lost both."""
    with dace.config.set_temporary("compiler", "cuda", "cuda_arch", value="90"):
        sut, first, second = staged_with_tma(tmp_path)
        labels = doalls_and_calls(sut, first)

        if through_cpu:
            assert sut.apply_move("run-on-cpu", [first]).status is MoveStatus.APPLIED
            assert shared_tiles(sut, first) == []
            assert sut.apply_move("run-on-gpu", [first]).status is MoveStatus.APPLIED
        else:
            sut.place({first: "gpu", second: "gpu"})
        sut.insert_copies()

        assert copy_implementations(sut, first) == ["MemoryEngineBulk"]
        assert doalls_and_calls(sut, first) == labels, "the rows keep the labels the agent read"
        sut.sdfg.validate()


def test_a_change_that_takes_the_row_of_a_device_move_is_refused_by_name(tmp_path: Path) -> None:
    """Reproducer (never remove): tiling a staged doall dropped the staging, and applied still listed it."""
    sut, first, _ = placed_on_gpu(tmp_path)
    labels = only_move(sut, "stage-loads-shared", first)
    sut.apply_move("stage-loads-shared", labels, block=(64,), scope=first)
    (tile,) = [move for move in sut.list_moves("tile-doall", scope=first) if move.labels == labels]

    with pytest.raises(ValueError, match="stage-loads-shared on .* does not apply after this change"):
        sut.apply_move("tile-doall", tile.labels, tile_sizes=[32], scope=first)

    assert len(shared_tiles(sut, first)) == 1
    assert [move.kind for move in sut.applied] == ["stage-loads-shared"]


def test_the_fastest_version_is_told_from_one_with_another_tile_size(tmp_path: Path) -> None:
    """Reproducer (never remove): the records of two tile sizes compare equal, so a slow measure restored the program
    of the other size and named it the fastest."""
    sut = authored_session(tmp_path)
    move = sut.list_moves("tile-doall")[0]
    ranks = len(move.tile_sizes)
    sut.apply_move("tile-doall", move.labels, tile_sizes=[8] * ranks)
    sut.keep_fastest(ProgramReport(time_us=100.0, correct=True))
    sut.undo()
    sut.apply_move("tile-doall", move.labels, tile_sizes=[4] * ranks)
    kept = map_ranges(sut)
    again = sut.list_moves("tile-doall")[0]
    sut.apply_move("tile-doall", again.labels, tile_sizes=[2] * len(again.tile_sizes))
    now = map_ranges(sut)

    restored = sut.keep_fastest(ProgramReport(time_us=500.0, correct=True))

    assert restored is None and map_ranges(sut) == now != kept


def test_each_child_of_a_tuned_size_gets_the_whole_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reproducer (never remove): the children of one size shared its limit, so the second was cut as too slow."""
    clock = [0.0]
    monkeypatch.setattr(time, "monotonic", lambda: clock[0])

    with isolation.run_limit(600.0), isolation.child_limit(130.0):
        clock[0] = 100.0
        assert isolation.child_timeout(None) == 130.0
        clock[0] = 550.0
        assert isolation.child_timeout(None) == 50.0, "the call's own deadline still binds"


@pytest.mark.parametrize("listing", [Session.list_moves, Session.list_scope_moves])
def test_listing_inside_an_unknown_kernel_names_it_and_the_kernels(
    tmp_path: Path, listing: Callable[..., object]
) -> None:
    """Reproducer (never remove): an unknown scope listed nothing, which reads as no legal move."""
    sut, first, second = two_kernels(tmp_path, gpu=False)

    with pytest.raises(ValueError, match=f"no kernel is named nope; kernels are {first}, {second}"):
        listing(sut, scope="nope")
    with pytest.raises(ValueError, match="no kernel is named nope; the program has no kernel yet"):
        listing(fusable_session(tmp_path / "bare"), scope="nope")


#: Why the assumed precision moves of these tests keep results correct.
ROUNDING = "the outputs stay within the check tolerance"
SIZE = 16


# Reproducer: an unknown kernel scope raised KeyError instead of answering not-found (structured/device path)
def test_moves_with_an_unknown_scope_are_not_found(tmp_path: Path) -> None:
    sut = fusable_session(tmp_path)
    tree = sut.describe()

    structured = sut.apply_move("tile-doall", ["doall0"], scope="no_such_kernel")
    persistent = sut.apply_move("persistent-kernel", ["doall0"], scope="no_such_kernel")
    mode = sut.apply_move("set-fp-mode", [], fp_mode="fast-math", scope="no_such_kernel", because=ROUNDING)

    assert structured.status is MoveStatus.NOT_FOUND and "no_such_kernel" in structured.reason
    assert persistent.status is MoveStatus.NOT_FOUND and "no_such_kernel" in persistent.reason
    assert mode.status is MoveStatus.NOT_FOUND and "no_such_kernel" in mode.reason
    with pytest.raises(ValueError, match="no_such_kernel"):
        sut.list_moves(scope="no_such_kernel")
    assert sut.describe() == tree and sut.applied == []


# Reproducer: a missing scope stayed an argument refusal while an unknown one answers not-found
def test_moves_without_a_scope_stay_argument_refusals(tmp_path: Path) -> None:
    sut = fusable_session(tmp_path)

    persistent = sut.apply_move("persistent-kernel", ["doall0"])
    mode = sut.apply_move("set-fp-mode", [], fp_mode="fast-math", because=ROUNDING)

    assert (persistent.status, persistent.refusal) == (MoveStatus.ILLEGAL, Refusal.ARGUMENT)
    assert (mode.status, mode.refusal) == (MoveStatus.ILLEGAL, Refusal.ARGUMENT)


# Reproducer: set_scope bypassed recorded() so rollback could not take it back (undo misbehaved)
def test_a_defined_scope_is_undone_by_rollback(tmp_path: Path) -> None:
    sut = fusable_session(tmp_path)
    tree = sut.describe()
    label = sut.list_moves("tile-doall")[0].labels[0]

    done = sut.set_scope([label])

    assert done.status is MoveStatus.APPLIED and len(sut.applied) == 1
    assert sut.undo().status is MoveStatus.APPLIED
    assert sut.describe() == tree and sut.applied == []


# Reproducer: saved() shared KernelBuild objects so restore could not bring verdicts back
def test_a_saved_checkpoint_keeps_its_own_build_verdicts(tmp_path: Path) -> None:
    sut = fusable_session(tmp_path)
    cut = SimpleNamespace(verdict=failed_verdict(FpMode.STRICT_IEEE, "timeout after 10s (runaway kernel)", 10.0))
    sut.builds.update({"a": cut})  # type: ignore[dict-item]

    saved = sut.saved()

    assert saved.builds["a"] is not cast(Any, cut)
    cut.verdict = None
    assert saved.builds["a"].verdict is not None


# Reproducer: trial() shared the build and oracle caches so a check touched the session
def test_a_trial_leaves_the_session_caches_alone(tmp_path: Path) -> None:
    sut = fusable_session(tmp_path)
    sut.oracles_out_of_time.add("kernel_source")

    trial = sut.trial()

    assert trial.oracles_out_of_time == {"kernel_source"}
    assert trial.oracles_out_of_time is not sut.oracles_out_of_time
    assert trial.swept == sut.swept and trial.swept is not sut.swept
    assert trial.first_builds == sut.first_builds and trial.first_builds is not sut.first_builds
    assert trial.builds == sut.builds and trial.builds is not sut.builds
    trial.oracles_out_of_time.clear()
    assert sut.oracles_out_of_time == {"kernel_source"}


# Reproducer: a subset of the rows a move made undid the whole multi-row move
def test_only_an_exact_inverse_match_undoes_the_last_move(tmp_path: Path) -> None:
    sut = fusable_session(tmp_path)
    tree = sut.describe()
    move = sut.list_moves("tile-doall")[0]

    applied = sut.apply_move(move.kind, list(move.labels), tile_sizes=[4])

    assert applied.status is MoveStatus.APPLIED
    _, made = sut.made_by_last
    assert len(made) > 1
    assert sut.inverse_of_last("untile-doall", tuple(sorted(made)[:1]), None, False) is None
    undone = sut.inverse_of_last("untile-doall", tuple(sorted(made)), None, False)
    assert undone is not None and undone.status is MoveStatus.APPLIED
    assert sut.describe() == tree and sut.applied == []


# Reproducer: an append outside committed() kept the rows-made-by-last-move marker
def test_a_change_after_a_tile_clears_made_by_last(tmp_path: Path) -> None:
    sut = fusable_session(tmp_path)
    tile, other = sut.list_moves("tile-doall")[:2]
    assert tile.labels[0] != other.labels[0]
    assert sut.apply_move(tile.kind, list(tile.labels), tile_sizes=[4]).status is MoveStatus.APPLIED
    assert len(sut.made_by_last[1]) > 0

    scoped = sut.set_scope([other.labels[0]])

    assert scoped.status is MoveStatus.APPLIED
    assert sut.made_by_last == (-1, frozenset())


# Reproducer: run_on double-checkpointed and left journal skew plus a stale made_by_last
def test_run_on_records_one_change_and_clears_made_by_last(tmp_path: Path) -> None:
    sut = fusable_session(tmp_path)
    name = sut.set_scope([sut.list_moves("tile-doall")[0].labels[0]]).reason
    tile = sut.list_moves("tile-doall")[0]
    assert sut.apply_move(tile.kind, list(tile.labels), tile_sizes=[4]).status is MoveStatus.APPLIED
    before = len(sut.applied)

    done = sut.run_on("run-on-cpu", (name,))

    assert done.status is MoveStatus.APPLIED
    assert len(sut.applied) == before + 1 and sut.applied[-1].kind == "run-on-cpu"
    assert sut.made_by_last == (-1, frozenset())


# Reproducer: unknown-kernel answers disagreed in wording and list formatting
def test_unknown_kernel_answers_agree(tmp_path: Path) -> None:
    sut = fusable_session(tmp_path)
    missing = "no_such_kernel"

    scoped = sut.apply_move("tile-doall", ["doall0"], scope=missing)
    persistent = sut.apply_move("persistent-kernel", ["doall0"], scope=missing)
    mode = sut.apply_move("set-fp-mode", [], fp_mode="fast-math", scope=missing, because=ROUNDING)
    placed = sut.apply_move("run-on-cpu", [missing])
    unset = sut.unset_scope(missing)

    for done in (scoped, persistent, mode, placed, unset):
        assert done.status is MoveStatus.NOT_FOUND and missing in done.reason
    assert scoped.reason == persistent.reason == mode.reason == unset.reason
    assert "no kernel yet" in scoped.reason and "no kernel yet" in placed.reason


# Reproducer: restore() dropped the agent's view, so reopening after a rollback showed a closed tree
def test_restore_keeps_view_entries_made_after_the_checkpoint(tmp_path: Path) -> None:
    sut = fusable_session(tmp_path)
    first, second, *_ = sut.row_index()
    sut.expanded[first] = True
    sut.languages[first] = C

    saved = sut.saved()

    sut.expanded[second] = True
    sut.languages[second] = C
    sut.restore(saved)

    assert sut.expanded == {first: True, second: True} and sut.languages == {first: C, second: C}


# Reproducer: performance() keyed its cache on dict identity so equal inputs remeasured
def test_performance_reuses_equal_inputs(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sut = fusable_session(tmp_path)
    sentinel = Performance.model_construct()
    calls: list[int] = []

    def fake(self: Session, *args: Any, **kwargs: Any) -> Performance:
        calls.append(1)
        return sentinel

    monkeypatch.setattr(Session, "measure", fake)
    inputs = {"A": np.zeros(SIZE), "C": np.zeros(SIZE)}
    reference = Reference({"C": np.zeros(SIZE)}, 1e-12, 1e-12)

    first = sut.performance(dict(inputs), reference)
    same = sut.performance(
        {name: values.copy() for name, values in inputs.items()},
        Reference({"C": np.zeros(SIZE)}, 1e-12, 1e-12),
    )

    assert first is sentinel and same is sentinel and calls == [1]
    assert arrays_equal(inputs, {name: values.copy() for name, values in inputs.items()})
    assert references_equal(reference, Reference({"C": np.zeros(SIZE)}, 1e-12, 1e-12))
