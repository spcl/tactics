# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Where a temporary lives: ``lift-transient`` moves a doall body's temporary out to the program the doall is in (one
slab per iteration), ``privatize-transient`` moves it back, and ``set-lifetime`` sets when a temporary is allocated.
Each wraps a dace-extended pass (``lift_transients``, ``privatize_transients``, ``set_lifetime``) and runs its
legality check first. All three are checked moves."""

from collections.abc import Iterator
from dataclasses import dataclass
from typing import cast

import dace
from dace import symbolic
from dace.sdfg import nodes
from dace.sdfg.state import SDFGState
from dace.transformation.passes import lift_transients
from dace.transformation.passes.lift_transients import LiftRefused, lift_one, should_lift, symbols_defined_inside
from dace.transformation.passes.privatize_transients import privatize_refusal
from dace.transformation.passes.set_lifetime import (
    LIFETIMES,
    LifetimeName,
    refusal_reason,
    set_lifetime,
    shape_symbol_reasons,
)
from ordered_set import OrderedSet

from tactics.ir.introspect import Row
from tactics.records import Refusal, Refused
from tactics.stages.categories import MoveName

#: The move, on a doall, that lifts one temporary its body declares (``container``) to the program around the doall.
LIFT_TRANSIENT = MoveName.LIFT_TRANSIENT
#: The move, on no row, that moves the program's temporary ``container`` into the one doall body that uses it.
PRIVATIZE_TRANSIENT = MoveName.PRIVATIZE_TRANSIENT
#: The move, on no row, that sets when temporary ``container`` is allocated. It takes ``lifetime``.
SET_LIFETIME = MoveName.SET_LIFETIME


def body_nests(state: SDFGState, entry: nodes.MapEntry) -> list[nodes.NestedSDFG]:
    """The nested SDFGs directly inside the doall at ``entry``."""
    return [node for node in state.scope_children()[entry] if isinstance(node, nodes.NestedSDFG)]


@dataclass(frozen=True, slots=True)
class LiftFacts:
    """What a lift is judged against, computed once per program."""

    #: :func:`shape_symbol_reasons` of the root program.
    reasons: dict[str, str]
    #: :func:`symbols_defined_inside` of the root program.
    inside: OrderedSet[str]


def lift_facts(root: dace.SDFG) -> LiftFacts:
    return LiftFacts(shape_symbol_reasons(root), symbols_defined_inside(root))


def liftable(state: SDFGState, entry: nodes.MapEntry, facts: LiftFacts) -> list[str]:
    """The temporaries a nest directly inside the doall at ``entry`` declares that ``lift-transient`` takes, sorted."""
    names = OrderedSet(
        name for nest in body_nests(state, entry) for name, desc in nest.sdfg.arrays.items() if should_lift(desc)
    )
    return sorted(name for name in names if lift_refusal(state, entry, name, facts) is None)


def lift_refusal(state: SDFGState, entry: nodes.MapEntry, container: str, facts: LiftFacts) -> str | None:
    """Why ``container`` of a nest inside the doall at ``entry`` cannot be lifted out of it, or ``None``: the doall is
    the outermost of its state, so each iteration's slab is its own, one nest declares it, LiftTransients can size
    it, and the lifted shape uses only symbols constant for the whole program, since the lifted array is allocated
    when the program starts."""
    if state.entry_node(entry) is not None:
        return (
            f"{entry.map.label} sits inside another doall, whose iterations would share the lifted slabs; lift from "
            "the outermost doall (flatten-doalls first)."
        )
    owners = [nest for nest in body_nests(state, entry) if container in nest.sdfg.arrays]
    if len(owners) != 1 or not should_lift(owners[0].sdfg.arrays[container]):
        return f"no nest directly inside {entry.map.label} declares the temporary array {container!r}."
    try:
        plan = lift_transients.plan_lift(owners[0], state, container, {}, facts.inside)
    except LiftRefused as refused:
        return f"{refused}."
    lifted = [] if plan is None else plan.shape
    for dim in lifted:
        for sym in map(str, symbolic.symlist(dim)):
            if sym in facts.reasons:
                return f"the lifted shape {tuple(lifted)} of {container!r} uses {sym!r}, which {facts.reasons[sym]}."
    return None


def plan_lift(row: Row, container: str | None) -> Refused | None:
    """Why ``lift-transient`` refuses ``container`` on the doall ``row``, or ``None``."""
    if container is None:
        return Refused(
            f"{LIFT_TRANSIENT} takes container=, the temporary of the doall's body; list_moves names them.",
            Refusal.ARGUMENT,
        )
    entry, state = cast(nodes.MapEntry, row[0]), row[1]
    assert state is not None, "a doall row has its state"
    reason = lift_refusal(state, entry, container, lift_facts(state.sdfg.root_sdfg))
    return None if reason is None else Refused(reason, Refusal.ARGUMENT)


def lift(state: SDFGState, entry: nodes.MapEntry, container: str) -> None:
    """Lift ``container`` out of the one nest inside the doall at ``entry`` that declares it."""
    (nest,) = [nest for nest in body_nests(state, entry) if container in nest.sdfg.arrays]
    lift_one(
        nest,
        state,
        container,
        lift_transients.plan_lift(nest, state, container, {}, lift_facts(state.sdfg.root_sdfg).inside),
    )


def lift_rows(sdfg: dace.SDFG) -> Iterator[tuple[Row, ...]]:
    """The doalls ``lift-transient`` is listed on: those with a temporary to lift."""
    facts = lift_facts(sdfg)
    for owner in sdfg.all_sdfgs_recursive():
        for state in owner.states():
            for node in state.nodes():
                if isinstance(node, nodes.MapEntry) and liftable(state, node, facts):
                    yield ((node, state),)


def privatize_candidates(sdfg: dace.SDFG) -> list[str]:
    """The temporaries of ``sdfg`` that ``privatize-transient`` takes, for ``list_moves``."""
    return [name for name, desc in sdfg.arrays.items() if desc.transient and privatize_refusal(sdfg, name) is None]


def privatization_refusal(sdfg: dace.SDFG, container: str | None) -> Refused | None:
    """Why ``privatize-transient`` refuses ``container``, or ``None``."""
    if container is None:
        return Refused(f"{PRIVATIZE_TRANSIENT} takes container=, a temporary of the program.", Refusal.ARGUMENT)
    reason = privatize_refusal(sdfg, container)
    return None if reason is None else Refused(f"{reason}.", Refusal.DEPENDENCE)


def lifetime_refusals(sdfg: dace.SDFG, container: str, lifetime: str, reasons: dict[str, str] | None) -> list[str]:
    """Why each temporary named ``container`` in ``sdfg`` or its nests cannot take ``lifetime``. Empty when all can.
    A nest's argument of that name is the temporary passed in, which its caller allocates. ``reasons``:
    :func:`shape_symbol_reasons` of ``sdfg``, ``None`` for ``scope``, which checks no shape."""
    target = LIFETIMES[lifetime]
    found = [
        refusal_reason(desc, target, reasons)
        for owner in sdfg.all_sdfgs_recursive()
        for name, desc in owner.arrays.items()
        if name == container and desc.transient
    ]
    if not found:
        return [f"the program has no temporary {container!r}"]
    return [reason for reason in found if reason is not None]


def lifetime_refusal(sdfg: dace.SDFG, container: str | None, lifetime: str | None) -> Refused | None:
    """Why ``set-lifetime`` refuses ``container`` at ``lifetime``, or ``None``."""
    if container is None or lifetime is None or lifetime not in LIFETIMES:
        return Refused(f"{SET_LIFETIME} takes container and lifetime, one of {list(LIFETIMES)}.", Refusal.ARGUMENT)
    reasons = None if lifetime == "scope" else shape_symbol_reasons(sdfg)
    refused = lifetime_refusals(sdfg, container, lifetime, reasons)
    return Refused(f"{container}: {'; '.join(refused)}.", Refusal.ARGUMENT) if refused else None


def change_lifetime(sdfg: dace.SDFG, container: str, lifetime: str) -> None:
    """Set the lifetime of every temporary named ``container``. :func:`lifetime_refusal` has accepted it. The pass
    refuses the nests' arguments of that name, which are the temporary passed in."""
    report = set_lifetime(sdfg, cast(LifetimeName, lifetime), [container])
    arguments = OrderedSet(
        (owner.label, container)
        for owner in sdfg.all_sdfgs_recursive()
        if container in owner.arrays and not owner.arrays[container].transient
    )
    if not report.changed or not OrderedSet(report.refused) <= arguments:
        raise ValueError(f"set_lifetime refused what its check accepted: {report.refused}")


def lifetime_options(sdfg: dace.SDFG) -> list[tuple[str, str]]:
    """``(container, lifetime)`` for every temporary and lifetime ``set-lifetime`` would change it to."""
    reasons = shape_symbol_reasons(sdfg)
    names = OrderedSet(
        name for owner in sdfg.all_sdfgs_recursive() for name, desc in owner.arrays.items() if desc.transient
    )
    return [
        (name, lifetime)
        for name in names
        for lifetime in LIFETIMES
        if not lifetime_refusals(sdfg, name, lifetime, None if lifetime == "scope" else reasons)
    ]
