# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""The ``schedule`` phase of ``TACTICS_SYNC_MODE=manual``: its gate, its moves, the static happens-before check and
the stress check, on hand-built GPU states (no device needed) and on a persistent CPU jacobi2d time loop."""

import copy
from collections.abc import Callable, Mapping
from pathlib import Path

import dace
import numpy as np
import pytest
from dace import dtypes
from dace.libraries.standard.nodes.sync import Sync, SyncScope
from dace.sdfg import nodes
from dace.sdfg.state import LoopRegion
from dace.transformation.passes.megakernel.grid_sync import add_grid_sync
from helpers import canonicalize_unfused

from tactics import schedule_phase
from tactics.build.toolchain import SymbolValue
from tactics.records import MoveStatus, Refusal
from tactics.run_settings import RunSettings
from tactics.schedule_phase import (
    Runs,
    apply_schedule_move,
    list_schedule_moves,
    scheduled_body,
    serial_key,
    stress_check,
)
from tactics.server import TOOL_PHASES, answer, phase_refusal
from tactics.session import CheckData, Session
from tactics.stages.canonicalize import Targets
from tactics.stages.categories import MoveName
from tactics.stages.performance import Reference, program_buffers
from tactics.stages.phases import PhaseName
from tactics.stages.schedule import (
    ASSUMED_KINDS,
    Doall,
    ScheduleEdit,
    SyncMode,
    apply_edit,
    check_happens_before,
    item_text,
    schedule_items,
)
from tactics.stages.stress import digest, keep_run
from tactics.wire import StressMode

N = dace.symbol("N", dtype=dace.int64)
T = dace.symbol("T", dtype=dace.int64)
SIZE, STEPS = 24, 4
#: What the agent asserts for an assumed schedule move.
BECAUSE = "a barrier more orders more; it cannot break an order"


@dace.program
def jacobi2d(A: dace.float64[N, N], B: dace.float64[N, N]) -> None:
    for _ in range(T):
        for i, j in dace.map[1 : N - 1, 1 : N - 1]:
            B[i, j] = 0.2 * (A[i, j] + A[i, j - 1] + A[i, j + 1] + A[i + 1, j] + A[i - 1, j])
        for i, j in dace.map[1 : N - 1, 1 : N - 1]:
            A[i, j] = 0.2 * (B[i, j] + B[i, j - 1] + B[i, j + 1] + B[i + 1, j] + B[i - 1, j])


def jacobi_data() -> CheckData:
    rng = np.random.default_rng(7)
    a, b = rng.random((SIZE, SIZE)), np.zeros((SIZE, SIZE))
    want_a, want_b = a.copy(), b.copy()
    for _ in range(STEPS):
        want_b[1:-1, 1:-1] = 0.2 * (
            want_a[1:-1, 1:-1] + want_a[1:-1, :-2] + want_a[1:-1, 2:] + want_a[2:, 1:-1] + want_a[:-2, 1:-1]
        )
        want_a[1:-1, 1:-1] = 0.2 * (
            want_b[1:-1, 1:-1] + want_b[1:-1, :-2] + want_b[1:-1, 2:] + want_b[2:, 1:-1] + want_b[:-2, 1:-1]
        )
    reference = Reference({"A": want_a, "B": want_b}, 1e-12, 1e-12)
    return CheckData({"A": a, "B": b}, reference, {"N": SIZE, "T": STEPS})


def persistent_jacobi(tmp_path: Path, gpu: bool = False) -> tuple[Session, str]:
    """jacobi2d in the manual mode, its time loop one kernel that runs persistent, in the schedule phase."""
    sut = Session(
        jacobi2d.to_sdfg(simplify=True),
        targets=Targets(gpu=gpu),
        work_dir=str(tmp_path),
        sizes={"N": SIZE, "T": STEPS},
        settings=RunSettings(sync_mode=SyncMode.MANUAL),
    )
    canonicalize_unfused(sut)
    sut.enter_first_phase()
    assert sut.next_phase().phase == PhaseName.SCOPES
    (loop,) = [label for label in sut.row_index() if label.startswith("for")]
    kernel = sut.set_scope([loop]).reason
    if gpu:
        assert sut.apply_move("run-on-gpu-persistent", [kernel]).status is MoveStatus.APPLIED
    else:
        assert sut.apply_move("persistent-kernel", [loop], scope=kernel).status is MoveStatus.APPLIED
    assert sut.next_phase().phase == PhaseName.SCHEDULE
    return sut, kernel


def timestep_syncs(body: dace.SDFG) -> int:
    """The barriers of the time loop of the persistent body (the loop whose own states hold them): Sync library nodes
    per timestep."""
    counts = [
        sum(isinstance(n, Sync) for state in r.nodes() if isinstance(state, dace.SDFGState) for n in state.nodes())
        for r in body.all_control_flow_regions(recursive=True)
        if isinstance(r, LoopRegion)
    ]
    (count,) = [c for c in counts if c]
    return count


def tasklets(sdfg: dace.SDFG) -> list[nodes.Tasklet]:
    return [n for n, _ in sdfg.all_nodes_recursive() if isinstance(n, nodes.Tasklet)]


def added_tasklets_are_python(before: dace.SDFG, after: dace.SDFG) -> bool:
    """Every tasklet ``after`` holds beyond ``before``'s is a Python tasklet (house rule: C++ only for libraries)."""
    known = {t.label for t in tasklets(before)}
    return all(t.language == dtypes.Language.Python for t in tasklets(after) if t.label not in known)


def two_gpu_kernels(host_reads: bool = False) -> dace.SDFG:
    """The state ``launch`` runs a GPU doall writing ``B``, and the state ``use`` after it a GPU doall reading it;
    with ``host_reads``, ``launch`` copies ``B`` back to the host and a host tasklet reads it instead."""
    sdfg = dace.SDFG("two_gpu_kernels")
    for name in ("A", "B", "C"):
        sdfg.add_array(name, [N], dace.float64, storage=dtypes.StorageType.GPU_Global)
    sdfg.add_array("hostB", [N], dace.float64)
    sdfg.add_array("hostC", [N], dace.float64)
    state = sdfg.add_state("launch")
    b = state.add_access("B")
    state.add_mapped_tasklet(
        "producer",
        {"i": "0:N"},
        {"a": dace.Memlet("A[i]")},
        "b = a + 1.0",
        {"b": dace.Memlet("B[i]")},
        schedule=dtypes.ScheduleType.GPU_Device,
        external_edges=True,
        output_nodes={"B": b},
    )
    if host_reads:
        host_b = state.add_access("hostB")
        state.add_nedge(b, host_b, dace.Memlet("B[0:N]"))
        state.add_mapped_tasklet(
            "reader",
            {"i": "0:N"},
            {"x": dace.Memlet("hostB[i]")},
            "y = x * 2.0",
            {"y": dace.Memlet("hostC[i]")},
            schedule=dtypes.ScheduleType.Sequential,
            external_edges=True,
            input_nodes={"hostB": host_b},
        )
    else:
        use = sdfg.add_state_after(state, "use")
        use.add_mapped_tasklet(
            "consumer",
            {"i": "0:N"},
            {"x": dace.Memlet("B[i]")},
            "y = x * 2.0",
            {"y": dace.Memlet("C[i]")},
            schedule=dtypes.ScheduleType.GPU_Device,
            external_edges=True,
        )
    sdfg.validate()
    return sdfg


def edit(kind: MoveName, label: str, stream: int | None = None, sync: SyncScope | None = None) -> ScheduleEdit:
    return ScheduleEdit("k", kind, label, "", stream, sync)


def label_of(sdfg: dace.SDFG, text: str) -> str:
    """The listing label of the one item of ``sdfg`` whose text holds ``text``."""
    (label,) = [label for label, item in schedule_items(sdfg).items() if text in item_text(item)]
    return label


# The gate


def test_schedule_phase_closed_in_auto_mode(tmp_path: Path) -> None:
    sut = Session(jacobi2d.to_sdfg(simplify=True), work_dir=str(tmp_path))

    refused = apply_schedule_move(sut, "insert-sync", ["edge0"], scope="k", sync="grid", because=BECAUSE)

    assert PhaseName.SCHEDULE not in sut.agent_phases
    assert (refused.status, refused.refusal) == (MoveStatus.ILLEGAL, Refusal.ARGUMENT)
    assert "TACTICS_SYNC_MODE=manual" in refused.reason
    with pytest.raises(ValueError, match="TACTICS_SYNC_MODE=manual"):
        RunSettings.model_validate({"phases": ["schedule"]})


def test_wire_tables_list_schedule_moves_only_in_phase(tmp_path: Path) -> None:
    sut, _ = persistent_jacobi(tmp_path)

    in_schedule = phase_refusal(sut, "apply_schedule_move", {"kind": "insert-sync"})
    sut.next_phase()
    in_scoped = phase_refusal(sut, "list_schedule_moves", {})

    assert TOOL_PHASES["list_schedule_moves"] == TOOL_PHASES["apply_schedule_move"] == frozenset({PhaseName.SCHEDULE})
    assert all(PhaseName.SCHEDULE not in phases for tool, phases in TOOL_PHASES.items() if "schedule" not in tool)
    assert in_schedule is None
    assert in_scoped is not None and "phase schedule" in in_scoped


def test_skipped_schedule_phase_runs_auto_defaults(tmp_path: Path) -> None:
    sut = Session(
        jacobi2d.to_sdfg(simplify=True),
        work_dir=str(tmp_path),
        settings=RunSettings.model_validate(
            {"sync_mode": SyncMode.MANUAL, "phases": ("structured", "scopes", "scoped")}
        ),
    )
    canonicalize_unfused(sut)
    sut.enter_first_phase()
    sut.next_phase()

    step = sut.next_phase()

    assert step.phase == PhaseName.SCOPED
    assert "schedule: DaCe's streams and syncs" in step.ran
    assert sut.schedule == ()


def test_schedule_move_without_because_is_refused(tmp_path: Path) -> None:
    sut, kernel = persistent_jacobi(tmp_path)
    (edge,) = [m for m in list_schedule_moves(sut, "insert-sync", scope=kernel) if "team_size" in m.current]

    unsaid = apply_schedule_move(
        sut, "insert-sync", list(edge.labels), scope=kernel, sync="grid", verify=StressMode.NONE
    )
    said = apply_schedule_move(
        sut, "insert-sync", list(edge.labels), scope=kernel, sync="grid", verify=StressMode.NONE, because=BECAUSE
    )

    assert (unsaid.status, unsaid.refusal) == (MoveStatus.ILLEGAL, Refusal.ARGUMENT)
    assert "because" in unsaid.reason
    assert said.status is MoveStatus.APPLIED and said.warning == f"assumes: {BECAUSE}"
    assert ASSUMED_KINDS == frozenset({"assign-stream", "insert-sync", "remove-sync"})


# The static check on GPU streams (hand-built, no device)


def test_happens_before_flags_cross_stream_raw() -> None:
    sdfg = two_gpu_kernels()
    consumer = label_of(sdfg, "doall consumer")

    applied = apply_edit(sdfg, edit(MoveName.ASSIGN_STREAM, consumer, stream=1))
    found = check_happens_before(sdfg)

    assert applied is None
    assert [v.where for v in found] == ["producer_map (stream 0) in launch -> consumer_map in use (B)"]
    assert "stream 0" in found[0].reason


def test_assign_stream_refused_on_race() -> None:
    sdfg = two_gpu_kernels()
    before = check_happens_before(sdfg)

    apply_edit(sdfg, edit(MoveName.ASSIGN_STREAM, label_of(sdfg, "doall producer"), stream=2))

    assert before == [], "every doall on stream 0, DaCe's default, races nothing"
    assert any("(B)" in v.where for v in check_happens_before(sdfg))


def test_happens_before_accepts_synced_streams() -> None:
    sdfg = two_gpu_kernels()
    pristine = copy.deepcopy(sdfg)
    apply_edit(sdfg, edit(MoveName.ASSIGN_STREAM, label_of(sdfg, "doall consumer"), stream=1))

    synced = apply_edit(
        sdfg, edit(MoveName.INSERT_SYNC, label_of(sdfg, "edge producer_map -> B"), sync=SyncScope.STREAM)
    )

    (wait,) = [n for n in sdfg.start_block.nodes() if isinstance(n, Sync)]
    assert synced is None
    assert check_happens_before(sdfg) == []
    assert (wait.scope, wait.gpu_stream_id) == (SyncScope.STREAM, 0), "it waits for the producer's stream"
    assert added_tasklets_are_python(pristine, sdfg)


def test_happens_before_host_read_without_wait() -> None:
    sdfg = two_gpu_kernels(host_reads=True)
    apply_edit(sdfg, edit(MoveName.ASSIGN_STREAM, label_of(sdfg, "doall producer"), stream=1))

    found = check_happens_before(sdfg)
    apply_edit(sdfg, edit(MoveName.INSERT_SYNC, label_of(sdfg, "edge producer_map -> B"), sync=SyncScope.DEVICE))

    assert [v.where for v in found] == ["producer_map -> copy B -> hostB in launch (B)"]
    assert check_happens_before(sdfg) == [], "a device wait orders the copy back after the producer"


def looping_gpu_state() -> dace.SDFG:
    """A time loop whose one state reads ``B`` on stream 0 (consumer), waits for stream 0, then writes ``B`` on
    stream 1 (producer): ordered inside one iteration, and nothing drains stream 1 before the next iteration reads."""
    sdfg = dace.SDFG("looping_gpu_state")
    for name in ("A", "B", "C"):
        sdfg.add_array(name, [N], dace.float64, storage=dtypes.StorageType.GPU_Global)
    loop = LoopRegion("time", "t < 4", "t", "t = 0", "t = t + 1")
    sdfg.add_node(loop, is_start_block=True)
    state = loop.add_state("body", is_start_block=True)
    consumer_exit = state.add_mapped_tasklet(
        "consumer",
        {"i": "0:N"},
        {"x": dace.Memlet("B[i]")},
        "y = x * 2.0",
        {"y": dace.Memlet("C[i]")},
        schedule=dtypes.ScheduleType.GPU_Device,
        external_edges=True,
    )[2]
    producer_entry = state.add_mapped_tasklet(
        "producer",
        {"i": "0:N"},
        {"a": dace.Memlet("A[i]")},
        "b = a + 1.0",
        {"b": dace.Memlet("B[i]")},
        schedule=dtypes.ScheduleType.GPU_Device,
        external_edges=True,
    )[1]
    wait = Sync("wait_consumer", scope=SyncScope.STREAM)
    wait.gpu_stream_id = 0
    state.add_node(wait)
    state.add_nedge(consumer_exit, wait, dace.Memlet())
    state.add_nedge(wait, producer_entry, dace.Memlet())
    for node in state.nodes():
        if isinstance(node, (nodes.MapEntry, nodes.MapExit)):
            node.gpu_stream_id = 1 if node.map.label == "producer_map" else 0
    sdfg.validate()
    return sdfg


def test_happens_before_flags_loop_carried_race_in_one_state() -> None:
    # Reproducer (never remove): stream work no sync drains was only compared with other states, so the producer
    # on stream 1 racing the next iteration's consumer in the same looping state passed the check.
    sdfg = looping_gpu_state()

    found = check_happens_before(sdfg)

    assert [v.where for v in found] == ["producer_map (stream 1) in body -> consumer_map in body (B)"]


def test_insert_sync_then_remove_sync_roundtrip() -> None:
    sdfg = two_gpu_kernels()
    apply_edit(sdfg, edit(MoveName.ASSIGN_STREAM, label_of(sdfg, "doall consumer"), stream=1))
    racing = copy.deepcopy(sdfg)
    apply_edit(sdfg, edit(MoveName.INSERT_SYNC, label_of(sdfg, "edge producer_map -> B"), sync=SyncScope.STREAM))

    removed = apply_edit(sdfg, edit(MoveName.REMOVE_SYNC, label_of(sdfg, "stream 0 sync")))

    assert removed is None
    assert not any(isinstance(n, Sync) for n in sdfg.start_block.nodes())
    assert [v.where for v in check_happens_before(sdfg)] == [v.where for v in check_happens_before(racing)]
    assert added_tasklets_are_python(racing, sdfg)


# The static check on a persistent CPU kernel's barriers and nowait doalls


def persistent_body(second_in: str, second_out: str = "C[i]", barriers: bool = True) -> dace.SDFG:
    """A ``CPU_Persistent`` team whose one stage runs two worksharing doalls: the first writes ``B[i]`` from ``A[i]``,
    the second reads ``second_in`` and writes ``second_out``. With ``barriers`` a grid sync after the stage makes the
    team place every barrier itself, so both doalls end without their implicit one."""
    body = dace.SDFG("team_body")
    for name in ("A", "B", "C"):
        body.add_array(name, [N], dace.float64)
    stage = body.add_state("stage")
    b = stage.add_access("B")
    stage.add_mapped_tasklet(
        "first",
        {"i": "1:N-2"},
        {"a": dace.Memlet("A[i]")},
        "b = a + 1.0",
        {"b": dace.Memlet("B[i]")},
        schedule=dtypes.ScheduleType.CPU_Multicore,
        external_edges=True,
        output_nodes={"B": b},
    )[1]
    read = second_in.split("[")[0]
    stage.add_mapped_tasklet(
        "second",
        {"i": "1:N-2"},
        {"x": dace.Memlet(second_in)},
        "y = x * 2.0",
        {"y": dace.Memlet(second_out)},
        schedule=dtypes.ScheduleType.CPU_Multicore,
        external_edges=True,
        input_nodes={"B": b} if read == "B" else None,
    )
    for entry in [n for n in stage.nodes() if isinstance(n, nodes.MapEntry)]:
        entry.map.omp_schedule = dtypes.OMPScheduleType.Static
    if barriers:
        add_grid_sync(body, stage, None)
    written = {"B", "C", second_out.split("[")[0]}
    outer = dace.SDFG("team")
    for name in ("A", "B", "C"):
        outer.add_array(name, [N], dace.float64)
    state = outer.add_state("launch")
    nested = state.add_nested_sdfg(body, {"A"}, written)
    entry, exit_ = state.add_map("team", {"t": "0:1"}, schedule=dtypes.ScheduleType.CPU_Persistent)
    state.add_memlet_path(state.add_read("A"), entry, nested, dst_conn="A", memlet=dace.Memlet("A[0:N]"))
    for name in sorted(written):
        state.add_memlet_path(nested, exit_, state.add_write(name), src_conn=name, memlet=dace.Memlet(f"{name}[0:N]"))
    return outer


def test_nowait_doall_refused_on_loop_carried_boundary() -> None:
    sdfg = persistent_body("B[i + 1]")

    found = check_happens_before(sdfg)

    assert "nowait" in item_text(schedule_items(sdfg)[label_of(sdfg, "doall first")])
    assert check_happens_before(persistent_body("B[i + 1]", barriers=False)) == [], "the implicit barrier orders it"
    assert [v.where for v in found] == ["edge first_map -> second_map in stage (B)"]
    assert "not distance zero" in found[0].reason


def test_nowait_doall_accepted_at_distance_zero() -> None:
    sdfg = persistent_body("B[i]")

    assert check_happens_before(sdfg) == []


def test_nowait_doall_refused_on_write_after_read() -> None:
    # Reproducer (never remove): the nowait check followed only what the nowait doall writes, so a later doall
    # overwriting A[i + 1], which a slower thread of the nowait doall still reads as A[i], went through.
    sdfg = persistent_body("B[i]", "A[i + 1]")

    found = check_happens_before(sdfg)

    assert [v.where for v in found] == ["edge first_map -> second_map in stage (A)"]
    assert "not distance zero" in found[0].reason


def test_nowait_doall_refused_on_write_after_write() -> None:
    # Reproducer (never remove): the nowait check missed a later doall writing B[i + 1] while the nowait doall still
    # writes B[i] on another thread: the last writer of an element depended on the threads' timing.
    sdfg = persistent_body("A[i]", "B[i + 1]")

    found = check_happens_before(sdfg)

    # both doalls end without a barrier and nothing orders them, so each races with the other
    assert [v.where for v in found] == [
        "edge first_map -> second_map in stage (B)",
        "edge second_map -> first_map in stage (B)",
    ]
    assert all("not distance zero" in v.reason for v in found)


# The persistent jacobi2d timestep (acceptance)


def test_persistent_jacobi2d_needs_two_syncs_per_timestep_cpu(tmp_path: Path) -> None:
    sut, kernel = persistent_jacobi(tmp_path)
    labels = [m.labels[0] for m in list_schedule_moves(sut, "remove-sync", scope=kernel)]

    refusals = [
        apply_schedule_move(sut, "remove-sync", [label], scope=kernel, verify=StressMode.NONE, because=BECAUSE)
        for label in labels
    ]

    assert timestep_syncs(scheduled_body(sut, kernel)) == 2
    assert len(refusals) == 2
    assert all((r.status, r.refusal) == (MoveStatus.ILLEGAL, Refusal.DEPENDENCE) for r in refusals)
    assert "edge stage_doall2 -> " in refusals[0].reason and "(A, B)" in refusals[0].reason
    assert "-> next iteration" in refusals[1].reason
    assert sut.check_numerics(jacobi_data()) == ""


def test_manual_cpu_persistent_schedule_builds_and_matches_bitwise(tmp_path: Path) -> None:
    """Owner acceptance: insert a barrier, remove it again, a nowait refused; built, run five times and bit for bit the
    serial schedule's outputs, and correct against the reference."""
    sut, kernel = persistent_jacobi(tmp_path)
    check = jacobi_data()
    before = scheduled_body(sut, kernel)
    required = {m.current for m in list_schedule_moves(sut, "remove-sync", scope=kernel)}
    (extra,) = [m for m in list_schedule_moves(sut, "insert-sync", scope=kernel) if "team_size" in m.current]
    inserted = apply_schedule_move(
        sut, "insert-sync", list(extra.labels), scope=kernel, sync="grid", check=check, because=BECAUSE
    )
    (added,) = [m for m in list_schedule_moves(sut, "remove-sync", scope=kernel) if m.current not in required]
    removed = apply_schedule_move(sut, "remove-sync", list(added.labels), scope=kernel, check=check, because=BECAUSE)
    inserted_again = apply_schedule_move(
        sut, "insert-sync", list(extra.labels), scope=kernel, sync="grid", check=check, because=BECAUSE
    )

    assert inserted.status is removed.status is inserted_again.status is MoveStatus.APPLIED, removed.reason
    assert "(stress: bit for bit against the serial schedule)" in inserted.reason
    assert added_tasklets_are_python(before, scheduled_body(sut, kernel))
    body = scheduled_body(sut, kernel)
    assert all(
        "nowait" in item_text(i) for i in schedule_items(body).values() if isinstance(i, Doall) and i.persistent
    ), "the team places every barrier itself, so no doall keeps its implicit one"
    assert stress_check(sut, sut.schedule, check).refusal == ""
    assert sut.check_numerics(check) == ""


def test_stress_builds_both_schedules_afresh(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    # Reproducer (never remove): the stress trials copied the session's built kernels, and default_builds skips a
    # kernel with a build, so after a measurement the serial and the manual trial linked the same library and a racy
    # schedule passed verify stress.
    sut, kernel = persistent_jacobi(tmp_path)
    check = jacobi_data()
    sut.default_builds([kernel])
    built = sut.builds[kernel]
    trials: list[Session] = []
    trial = Session.trial

    def kept_trial(session: Session) -> Session:
        trials.append(trial(session))
        return trials[-1]

    monkeypatch.setattr(Session, "trial", kept_trial)
    (edge,) = [m for m in list_schedule_moves(sut, "insert-sync", scope=kernel) if "team_size" in m.current]
    edits = (ScheduleEdit(kernel, MoveName.INSERT_SYNC, edge.labels[0], edge.current, None, SyncScope.GRID),)

    stress = stress_check(sut, edits, check)

    assert (stress.refusal, stress.oracle) == ("", "bitwise")
    assert len(trials) == 2, "one serial and one manual trial"
    assert trials[1].builds[kernel] is not built, "the manual trial builds its own schedule"


def test_move_that_breaks_a_schedule_edit_is_refused_on_that_move(tmp_path: Path) -> None:
    # Reproducer (never remove): a later move that changed a scheduled kernel went through, and the stale schedule
    # edit failed only at the next build, far from the call that broke it.
    sut, kernel = persistent_jacobi(tmp_path)
    (edge,) = [m for m in list_schedule_moves(sut, "insert-sync", scope=kernel) if "team_size" in m.current]
    apply_schedule_move(
        sut, "insert-sync", list(edge.labels), scope=kernel, sync="grid", verify=StressMode.NONE, because=BECAUSE
    )
    schedule = sut.schedule

    with pytest.raises(ValueError, match=r"insert-sync edge0"):
        sut.unset_scope(kernel)

    assert sut.schedule == schedule and kernel in sut.kernels(), "the refused move changed nothing"


def test_serial_digest_is_built_once_per_program(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sut, kernel = persistent_jacobi(tmp_path)
    check = jacobi_data()
    (edge,) = [m for m in list_schedule_moves(sut, "insert-sync", scope=kernel) if "team_size" in m.current]
    edits = (ScheduleEdit(kernel, MoveName.INSERT_SYNC, edge.labels[0], edge.current, None, SyncScope.GRID),)
    stress_check(sut, edits, check)
    runs: list[int] = []
    program_runs = schedule_phase.program_runs

    def counted(
        session: Session, made: tuple[ScheduleEdit, ...], data: CheckData, count: int, keep: bool
    ) -> Runs | str:
        runs.append(len(made))
        return program_runs(session, made, data, count, keep)

    monkeypatch.setattr(schedule_phase, "program_runs", counted)

    assert stress_check(sut, edits, check).refusal == ""
    assert runs == [1], "only the manual schedule builds again; the serial digest is kept"

    # Reproducer (never remove): an applied schedule move counted as a new program and dropped the serial digest.
    applied = apply_schedule_move(
        sut, "insert-sync", list(edge.labels), scope=kernel, sync="grid", because=BECAUSE, check=check
    )
    assert applied.status is MoveStatus.APPLIED, applied.reason
    assert stress_check(sut, edits, check).refusal == ""
    assert runs == [1, 1, 1], "a schedule move leaves the serial schedule as it was"


def noisy_digests(offsets: list[float]) -> Callable[..., list[str] | str]:
    """A stand-in for program_digests whose every call adds the next of ``offsets`` (and 1e-15 per run) to the float
    buffers: two calls of the serial schedule differ bit for bit, as a non-associative reduction makes them."""

    def run(
        sdfg: dace.SDFG,
        out_dir: Path,
        inputs: dict[str, np.ndarray],
        sizes: Mapping[str, SymbolValue],
        runs: int,
        gpu: bool,
        keep: Path | None = None,
    ) -> list[str] | str:
        offset = offsets.pop(0)
        digests = []
        for index in range(runs):
            buffers = {name: buf + offset + 1e-15 * index for name, buf in program_buffers(sdfg, inputs, sizes).items()}
            digests.append(digest(buffers))
            if keep is not None:
                keep_run(keep, index, buffers)
        return digests

    return run


def racy_edits(sut: Session, kernel: str) -> tuple[ScheduleEdit, ...]:
    (edge,) = [m for m in list_schedule_moves(sut, "insert-sync", scope=kernel) if "team_size" in m.current]
    return (ScheduleEdit(kernel, MoveName.INSERT_SYNC, edge.labels[0], edge.current, None, SyncScope.GRID),)


# Reproducer (never remove): stress compared the scheduled runs with one serial run bit for bit, so a program whose
# serial runs differ in the last bits (a non-associative reduction, an atomic) looked racy whatever its schedule.
def test_stress_compares_within_tolerance_when_the_serial_runs_differ(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sut, kernel = persistent_jacobi(tmp_path)
    monkeypatch.setattr(schedule_phase, "program_digests", noisy_digests([0.0, 1e-15, 1.0]))

    close = stress_check(sut, racy_edits(sut, kernel), jacobi_data())
    off = stress_check(sut, racy_edits(sut, kernel), jacobi_data())

    assert (close.refusal, close.oracle) == ("", "tolerance")
    assert off.oracle == "tolerance" and "beyond the oracle tolerance (rtol 1e-12, atol 1e-12)" in off.refusal
    assert sut.serial_runs is not None and sut.serial_runs.oracle == "tolerance"


def test_stress_without_a_tolerance_refuses_differing_serial_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sut, kernel = persistent_jacobi(tmp_path)
    monkeypatch.setattr(schedule_phase, "program_digests", noisy_digests([0.0]))
    data = jacobi_data()

    stress = stress_check(sut, racy_edits(sut, kernel), CheckData(data.inputs, None, data.sizes))

    assert stress.oracle is None and "no oracle tolerance" in stress.refusal


# Reproducer (never remove): the serial runs were kept per program version, persistent kernels and sizes only, so new
# check inputs or a source the agent wrote reused a serial digest of other inputs or another kernel.
def test_serial_key_follows_the_check_inputs_and_the_written_sources(tmp_path: Path) -> None:
    sut, kernel = persistent_jacobi(tmp_path)
    check = jacobi_data()
    sut.default_builds([kernel])
    first = serial_key(sut, check)
    other_inputs = serial_key(sut, CheckData({**check.inputs, "A": check.inputs["A"] + 1.0}, None, check.sizes))
    build = sut.builds[kernel]
    build.written = True
    written = serial_key(sut, check)
    build.source.unit.write_text(build.source.unit.read_text() + "\n// edited\n")

    assert len({first, other_inputs, written, serial_key(sut, check)}) == 4


def test_undo_phase_restores_streams_and_syncs(tmp_path: Path) -> None:
    sut, kernel = persistent_jacobi(tmp_path)
    (edge,) = [m for m in list_schedule_moves(sut, "insert-sync", scope=kernel) if "team_size" in m.current]
    applied = apply_schedule_move(
        sut, "insert-sync", list(edge.labels), scope=kernel, sync="grid", verify=StressMode.NONE, because=BECAUSE
    )
    barriers = sum(isinstance(n, Sync) for n, _ in scheduled_body(sut, kernel).all_nodes_recursive())

    step = sut.prev_phase()

    assert applied.status is MoveStatus.APPLIED
    assert barriers == 3
    assert step.phase == PhaseName.SCOPES and sut.schedule == ()
    assert sum(isinstance(n, Sync) for n, _ in scheduled_body(sut, kernel).all_nodes_recursive()) == 2


def test_rollback_of_schedule_moves(tmp_path: Path) -> None:
    sut, kernel = persistent_jacobi(tmp_path)
    (edge,) = [m for m in list_schedule_moves(sut, "insert-sync", scope=kernel) if "team_size" in m.current]
    apply_schedule_move(
        sut, "insert-sync", list(edge.labels), scope=kernel, sync="grid", verify=StressMode.NONE, because=BECAUSE
    )

    undone = apply_schedule_move(sut, "rollback", [])

    assert (undone.status, undone.reason) == (MoveStatus.APPLIED, "undid insert-sync")
    assert sut.schedule == ()
    assert sum(isinstance(n, Sync) for n, _ in scheduled_body(sut, kernel).all_nodes_recursive()) == 2


def test_journaled_schedule_move_replays_to_the_same_sdfg(tmp_path: Path) -> None:
    sut, kernel = persistent_jacobi(tmp_path / "live")
    (edge,) = [m for m in list_schedule_moves(sut, "insert-sync", scope=kernel) if "team_size" in m.current]
    call = {
        "kind": "insert-sync",
        "labels": list(edge.labels),
        "scope": kernel,
        "sync": "grid",
        "verify": "none",
        "because": BECAUSE,
    }
    live = answer(sut, "apply_schedule_move", call, None)
    replayed, _ = persistent_jacobi(tmp_path / "replay")

    repeat = answer(replayed, "apply_schedule_move", call, None, timed=False)

    assert live.error == "" and repeat.error == ""
    assert replayed.schedule == sut.schedule
    assert scheduled_body(replayed, kernel).hash_sdfg() == scheduled_body(sut, kernel).hash_sdfg()


# GPU (ault): the persistent jacobi2d's grid barriers, and the stress check catching a race


@pytest.mark.gpu
def test_persistent_jacobi2d_needs_two_syncs_per_timestep_gpu(tmp_path: Path) -> None:
    sut, kernel = persistent_jacobi(tmp_path, gpu=True)
    labels = [m.labels[0] for m in list_schedule_moves(sut, "remove-sync", scope=kernel)]

    refusals = [
        apply_schedule_move(sut, "remove-sync", [label], scope=kernel, verify=StressMode.NONE, because=BECAUSE)
        for label in labels
    ]

    assert timestep_syncs(scheduled_body(sut, kernel)) == 2
    assert all((r.status, r.refusal) == (MoveStatus.ILLEGAL, Refusal.DEPENDENCE) for r in refusals)
    assert any("-> next iteration" in r.reason for r in refusals)
    assert sut.check_numerics(jacobi_data()) == ""


# The static check (check_happens_before) gates every build of the manual mode: a schedule that drops a barrier never
# reaches a stress run. stress_check lets that refusal raise, as a schedule the moves already checked must pass it.
@pytest.mark.gpu
def test_a_schedule_without_a_needed_barrier_is_refused_before_it_is_built(tmp_path: Path) -> None:
    sut, kernel = persistent_jacobi(tmp_path, gpu=True)
    (between,) = [m.labels[0] for m in list_schedule_moves(sut, "remove-sync", scope=kernel)][:1]
    racy = (*sut.schedule, ScheduleEdit(kernel, MoveName.REMOVE_SYNC, between, ""))

    with pytest.raises(
        ValueError, match=f"kernel {kernel} is not built: its schedule races.*no grid barrier separates"
    ):
        stress_check(sut, racy, jacobi_data())
