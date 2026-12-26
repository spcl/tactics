# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The ICON velocity_tendencies recipe as session moves: layout permutation, config propagation, the default moves,
perfect nests on a GPU or tiling on a CPU, lifted and persistent temporaries, then scopes and placement. No array changes
its element type: index-set compression and integer narrowing are not part of it."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Literal

from dace import SDFG, dtypes
from dace.sdfg import nodes
from dace.sdfg.state import SDFGState
from ordered_set import OrderedSet

from tactics.answer_models import Move
from tactics.ir.introspect import tree_rows
from tactics.records import MoveStatus, Name
from tactics.session import Session
from tactics.stages.categories import MoveName
from tactics.stages.moves import PROPAGATE_CONFIG, config_names
from tactics.stages.storage import LIFT_TRANSIENT, SET_LIFETIME
from tactics.wire import Stage

__all__ = [
    "ICON_VT_FIXED_CONFIG",
    "IconVtConfig",
    "RecipeReport",
    "RecipeStep",
    "apply_icon_vt_recipe",
    "run_storage_moves",
]

#: The moves that turn a doall around doalls into one doall, the one that keeps the most together first.
PERFECT_NEST_KINDS = ("flatten-doalls", "interchange-doall-for", "doall-fission", "hoist-invariant-guard")

#: The ICON velocity_tendencies namelist flag the tuned version is built for. lextra_diffu is left out: ICON runs with it
#: on and the bench with it off.
ICON_VT_FIXED_CONFIG: dict[str, int] = {"ldeepatmo": 0}


class IconTarget(Name):
    """The device the recipe optimizes for."""

    CPU = "cpu"
    GPU = "gpu"


@dataclass(frozen=True)
class IconVtConfig:
    """Parameters governing the ICON velocity_tendencies optimization recipe."""

    target: IconTarget = IconTarget.GPU
    config_values: Mapping[str, int | float] = field(default_factory=lambda: dict(ICON_VT_FIXED_CONFIG))
    tile_sizes: tuple[int, ...] = (64,)
    layout_permutations: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    persistent_transients: bool = True


@dataclass(frozen=True)
class RecipeStep:
    """Outcome of one stage in :class:`RecipeReport`."""

    name: str
    status: Literal["applied", "skipped"]
    detail: str


@dataclass(frozen=True)
class RecipeReport:
    """Ordered record of every stage executed by the ICON VT recipe."""

    steps: tuple[RecipeStep, ...]

    def applied(self) -> list[str]:
        """Names of the stages that modified the program."""
        return [step.name for step in self.steps if step.status == "applied"]


def program_lifetime_arrays(sdfg: SDFG) -> list[str]:
    """The temporaries the GPU recipe keeps across calls: those of ``sdfg`` itself, and those of its nests allocated
    once per call, registers left out."""
    names = OrderedSet(
        name
        for graph in sdfg.all_sdfgs_recursive()
        for name, desc in graph.arrays.items()
        if desc.transient
        and (desc.lifetime == dtypes.AllocationLifetime.SDFG or (graph is sdfg and desc.lifetime.is_automatic))
        and desc.storage != dtypes.StorageType.Register
    )
    return sorted(names)


def run_storage_moves(session: Session, persistent: bool) -> list[RecipeStep]:
    """Lift every temporary ``lift-transient`` lists, then, when ``persistent``, keep every temporary allocated once
    per call across calls with ``set-lifetime``: the moves' own checks decide what is legal."""
    steps: list[RecipeStep] = []
    lifted: list[str] = []
    while listed := session.list_moves(LIFT_TRANSIENT):
        move = listed[0]
        res = session.apply_move(LIFT_TRANSIENT, move.labels, container=move.container)
        if res.status is not MoveStatus.APPLIED:
            raise RuntimeError(f"listed {LIFT_TRANSIENT} {move.labels} {move.container} did not apply: {res.reason}")
        lifted.append(f"{move.container}@{move.labels[0]}")
    steps.append(
        RecipeStep("lift-transients", "applied" if lifted else "skipped", f"lifted {lifted}" if lifted else "none")
    )
    if not persistent:
        return steps
    wanted = program_lifetime_arrays(session.sdfg)
    kept: list[str] = []
    for move in session.list_moves(SET_LIFETIME):
        if move.lifetime == "persistent" and move.container in wanted:
            res = session.apply_move(SET_LIFETIME, (), container=move.container, lifetime="persistent")
            if res.status is not MoveStatus.APPLIED:
                raise RuntimeError(f"listed {SET_LIFETIME} {move.container} persistent did not apply: {res.reason}")
            kept.append(str(move.container))
    steps.append(RecipeStep("set-lifetime", "applied" if kept else "skipped", f"persistent: {sorted(kept)}"))
    return steps


def holds_a_doall(state: SDFGState, entry: nodes.MapEntry) -> bool:
    """Whether the body of ``entry`` holds a doall, in its nests too."""
    return any(
        isinstance(inner, nodes.MapEntry)
        for node in state.scope_children()[entry]
        for inner in ([n for n, _ in node.sdfg.all_nodes_recursive()] if isinstance(node, nodes.NestedSDFG) else [node])
    )


def next_perfect_nest_move(session: Session, depth: int) -> Move | None:
    """The next move that takes a top-level doall of fewer than ``depth`` dimensions around other doalls towards one
    doall over all of them, or ``None`` when no such doall takes one."""
    for label, (row, state) in session.row_index().items():
        if not isinstance(row, nodes.MapEntry) or state is None or state.entry_node(row) is not None:
            continue
        if len(row.map.params) >= depth or not holds_a_doall(state, row):
            continue
        for kind in PERFECT_NEST_KINDS:
            for move in session.list_moves(kind, labels=[label]):
                if move.labels[0] == label:
                    return move
        # a condition per level around the doalls over cells moves into them, and the nest is perfect
        bodies = [node.sdfg for node in state.scope_children()[row] if isinstance(node, nodes.NestedSDFG)]
        inside = {id(block) for body in bodies for block in body.all_control_flow_blocks(recursive=True)}
        guards = [name for name, (block, _) in session.row_index().items() if id(block) in inside]
        for guard in guards:
            for move in session.list_moves(MoveName.SINK_INVARIANT_GUARD, labels=[guard]):
                return move
    return None


def run_perfect_nests(session: Session, depth: int = 3) -> RecipeStep:
    """Make each top-level doall around other doalls one doall over up to ``depth`` dimensions (levels, blocks and
    cells, as OpenACC collapses them): a GPU kernel over the levels alone has a hundred threads."""
    done: list[str] = []
    while (move := next_perfect_nest_move(session, depth)) is not None:
        res = session.apply_move(move.kind, move.labels)
        if res.status is not MoveStatus.APPLIED:
            raise RuntimeError(f"listed {move.kind} {move.labels} did not apply: {res.reason}")
        done.append(f"{move.kind} {','.join(move.labels)}")
    return RecipeStep("perfect-nests", "applied" if done else "skipped", "; ".join(done) or "none")


def apply_icon_vt_recipe(session: Session, config: IconVtConfig | None = None) -> RecipeReport:
    """Drive the ICON velocity_tendencies recipe through ``session``'s legal moves and scopes."""
    cfg = config or IconVtConfig(target=IconTarget.GPU if session.targets.gpu else IconTarget.CPU)
    steps: list[RecipeStep] = []

    if cfg.layout_permutations:
        applied_layouts: list[str] = []
        refused: list[str] = []
        for name, order in cfg.layout_permutations.items():
            if name in session.sdfg.arrays:
                res = session.apply_move(
                    "relayout", (), operation={"action": "permute", "array": name, "order": list(order)}
                )
                if res.status.name == "APPLIED":
                    applied_layouts.append(name)
                else:
                    refused.append(f"{name}: {res.reason}")
        steps.append(
            RecipeStep(
                "relayout",
                "applied" if applied_layouts else "skipped",
                "; ".join([f"permuted {applied_layouts}"] * bool(applied_layouts) + refused)
                or "no matching layout arrays",
            )
        )

    present_cfg = {name: val for name, val in cfg.config_values.items() if name in config_names(session.sdfg)}
    if present_cfg:
        res = session.apply_move(PROPAGATE_CONFIG, (), config_values={name: [val] for name, val in present_cfg.items()})
        steps.append(
            RecipeStep(
                "config-prop",
                "applied" if res.status.name == "APPLIED" else "skipped",
                f"{res.status.name.lower()}: {res.reason}",
            )
        )
    else:
        steps.append(RecipeStep("config-prop", "skipped", "no configured symbols present in session"))

    session.run_defaults(Stage.MOVES)
    steps.append(RecipeStep("default-moves", "applied", "ran Tactics default fusion and structured moves"))

    if cfg.target == IconTarget.GPU:
        steps.append(run_perfect_nests(session))

    if cfg.target == IconTarget.CPU and cfg.tile_sizes:
        tiled_labels: list[str] = []
        for label, (obj, state) in list(tree_rows(session.sdfg).items()):
            if isinstance(obj, nodes.MapEntry) and state is not None and state.entry_node(obj) is None:
                ndim = len(obj.map.params)
                if ndim >= len(cfg.tile_sizes):
                    sizes = list((1,) * (ndim - len(cfg.tile_sizes)) + cfg.tile_sizes)
                    res = session.apply_move("tile-doall", (label,), tile_sizes=sizes)
                    if res.status.name == "APPLIED":
                        tiled_labels.append(label)
        steps.append(
            RecipeStep(
                "tile",
                "applied" if tiled_labels else "skipped",
                f"tiled {len(tiled_labels)} doall(s) by {cfg.tile_sizes}",
            )
        )

    steps += run_storage_moves(session, cfg.target == IconTarget.GPU and cfg.persistent_transients)

    session.default_scopes()
    placed = session.place()
    steps.append(
        RecipeStep(
            "scopes-and-placement",
            "applied" if placed.status.name == "APPLIED" else "skipped",
            f"{placed.status.name.lower()}: {placed.reason}",
        )
    )
    return RecipeReport(tuple(steps))
