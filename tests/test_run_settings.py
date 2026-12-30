# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""A run's settings: what a call's fields parse into, and the names they refuse."""

from pathlib import Path

import pytest

from tactics.run_settings import RunSettings
from tactics.stages.categories import GROUPS, Category, Group, MoveName
from tactics.stages.phases import AUTO_PHASE_ORDER, PHASE_ORDER, PhaseName, checked_phases
from tactics.stages.schedule import SyncMode

FIELDS: dict[str, object] = {
    "disabled_moves": ["numerics", "tile-doall", "authored"],
    "agent_phases": ["schedule", "scopes"],
    "sync_mode": ["manual"],
    "catalogue": ["/packet/moves"],
    "requests_at": ["schedule"],
}


def test_a_calls_fields_round_trip_through_the_settings() -> None:
    sut = RunSettings.parse(FIELDS)

    assert sut == RunSettings(
        disabled=frozenset({Category.NUMERICS, MoveName.TILE_DOALL, Group.AUTHORED}),
        sync_mode=SyncMode.MANUAL,
        phases=(PhaseName.SCOPES, PhaseName.SCHEDULE),
        requests_at=PhaseName.SCHEDULE,
        catalogue=Path("/packet/moves"),
    )
    assert RunSettings.model_validate(sut.model_dump(mode="json")) == sut


def test_a_call_without_fields_fixes_the_defaults() -> None:
    sut = RunSettings.parse({})

    assert sut == RunSettings()
    assert (sut.disabled, sut.phases, sut.requests_at, sut.catalogue) == (frozenset(), AUTO_PHASE_ORDER, None, None)
    assert RunSettings(sync_mode=SyncMode.MANUAL).phases == PHASE_ORDER
    assert RunSettings.parse({"disabled_moves": ["all", "tile-doall"]}).disabled == frozenset(GROUPS)


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"disabled_moves": ["fusions"]}, r"^no move category or kind to switch off \['fusions'\]; the names are \['"),
        ({"disabled_moves": "numerics"}, "^a packet setting is a list of names, got 'numerics'$"),
        ({"sync_mode": ["both"]}, "^TACTICS_SYNC_MODE is 'both'; it takes auto, manual$"),
        ({"sync_mode": ["auto", "manual"]}, "^TACTICS_SYNC_MODE names one mode, not"),
        ({"agent_phases": ["schedule"]}, "^the phase schedule needs TACTICS_SYNC_MODE=manual"),
        ({"requests_at": ["nowhere"]}, r"^no phase \['nowhere'\]; the phases are \['structured'"),
        ({"catalogue": ["a", "b"]}, r"^catalogue takes one value, got \['a', 'b'\]$"),
    ],
)
def test_a_field_that_names_nothing_is_refused_with_the_valid_names(fields: dict[str, object], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        RunSettings.parse(fields)


def test_a_requests_gate_the_agent_never_enters_is_refused() -> None:
    """Reproducer (never remove): requests_at naming a phase the agent does not run was accepted, never asked, and
    switched off the judge's other question for missed moves."""
    with pytest.raises(ValueError, match="requests_at is scoped, which advance_phase never enters"):
        RunSettings.parse({"requests_at": ["scoped"], "agent_phases": ["structured"]})
    with pytest.raises(ValueError, match="requests_at is structured"):
        RunSettings.parse({"requests_at": ["structured"]})


# Reproducer: checked-name validation was duplicated (stages review, categories.py and phases.py).
def test_checked_names_refuse_unknown_names() -> None:
    with pytest.raises(ValueError, match="no move category"):
        RunSettings.model_validate({"disabled": ["nope"]})
    with pytest.raises(ValueError, match="no phase"):
        checked_phases(["nope"])
    assert RunSettings.model_validate({"disabled": [Group.ALL]}).disabled == frozenset(GROUPS)
    assert checked_phases([]) == AUTO_PHASE_ORDER
    assert checked_phases([], manual=True) == PHASE_ORDER
    assert [p.value for p in checked_phases(["scopes", "structured"])] == ["structured", "scopes"]
