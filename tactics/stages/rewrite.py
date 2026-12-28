# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The rewrite a move planner returns, and the helpers the planners of every family share."""

from __future__ import annotations

import copy
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, cast

import dace
from dace.sdfg import nodes
from dace.sdfg.state import SDFGState
from dace.sdfg.utils import set_nested_sdfg_parent_references
from dace.transformation.transformation import PatternTransformation
from ordered_set import OrderedSet

from tactics.answer_models import Legality
from tactics.ir.extract import state_twin
from tactics.records import Refused


@dataclass(frozen=True, slots=True)
class Rewrite:
    """A legal move. ``commit`` applies it and ``name`` is the transformation that runs. For a kind that is checked or
    assumed by its arguments, ``legality`` is what this one is, and ``unproven`` says why it is assumed."""

    name: str
    commit: Callable[[], object]
    legality: Legality | None = None
    unproven: str = ""


#: The smallest tile size: 1 leaves a dimension untiled.
MIN_TILE_SIZE = 1
#: The smallest size that tiles a dimension, stages a pipeline, or expands a doall: below it nothing is tiled.
MIN_TILING_SIZE = 2


def pattern(
    xform: type[PatternTransformation], sdfg: dace.SDFG, where: dict[str, Any], **options: Any
) -> Rewrite | None:
    """The move ``xform`` makes at ``where`` when its own check accepts it."""
    if not xform.can_be_applied_to(sdfg, **options, **where):
        return None
    return Rewrite(xform.__name__, lambda: xform.apply_to(sdfg, annotate=False, save=False, **options, **where))


def relink(sdfg: dace.SDFG) -> None:
    """Restore the parent links and region ids a rewrite of ``sdfg`` leaves stale, from its root down."""
    root = sdfg.root_sdfg
    set_nested_sdfg_parent_references(root)
    root.reset_cfg_list()


def region_rewrite(name: str, sdfg: dace.SDFG, rewrite: Callable[[], object]) -> Rewrite:
    """A control-flow rewrite, followed by restoring the parent links and region ids it leaves stale. A ``Refused`` it
    returns is the answer. ``False`` or a plain reason is a rewrite that did not do what planning showed it does. A DaCe
    pass may return ``None`` or 0 for a change it made."""

    def commit() -> Refused | None:
        done = rewrite()
        if isinstance(done, Refused):
            return done
        if done is False or isinstance(done, str):
            raise RuntimeError(f"{name} changed nothing, though planning accepted it: {done}")
        relink(sdfg)
        return None

    return Rewrite(name, commit)


def map_body(state: SDFGState, entry: nodes.MapEntry) -> nodes.NestedSDFG | None:
    """The nested SDFG that is the whole body of the map at ``entry``, if it is one."""
    targets = OrderedSet(edge.dst for edge in state.out_edges(entry))
    body = next(iter(targets))
    return body if len(targets) == 1 and isinstance(body, nodes.NestedSDFG) else None


def state_of_map(sdfg: dace.SDFG, label: str) -> tuple[SDFGState, nodes.MapEntry]:
    """The map labeled ``label``, anywhere in ``sdfg``, and the state holding it.

    :raises KeyError: no map has that label, or two of one state do, as after a split."""
    for state in (state for owner in sdfg.all_sdfgs_recursive() for state in owner.states()):
        found = [n for n in state.nodes() if isinstance(n, nodes.MapEntry) and n.map.label == label]
        if len(found) == 1:
            return state, found[0]
        if found:
            break
    raise KeyError(label)


def map_if_trial(entry: nodes.MapEntry, state: SDFGState) -> tuple[SDFGState, nodes.MapEntry]:
    """The state and map to try a rewrite of ``entry`` on: a copy of the state alone when it is a state of the program
    itself, else a copy of the whole program, since an enclosing scope can decide it."""
    if state.sdfg is state.sdfg.root_sdfg:
        twin_state, copies = state_twin(state)
        return twin_state, cast(nodes.MapEntry, copies[entry])
    return state_of_map(copy.deepcopy(state.sdfg.root_sdfg), entry.map.label)
