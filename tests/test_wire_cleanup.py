# Copyright 2021 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""tactics.wire: the agent contract pins the session's probe defaults; excluded fields stay out of MOVE_DEFAULTS."""

import tactics.wire as wire
from tactics.answer_models import DEFAULT_ISA, PROBE_PIPELINE_DEPTH, PROBE_UNROLL
from tactics.mcp_server import checked_call
from tactics.session import MAX_TUNED_VALUES
from tactics.wire import TOOLS, ApplyMove, TuneMove


def test_wire_defaults_match_the_session_probes() -> None:
    assert ApplyMove.model_fields["depth"].default == PROBE_PIPELINE_DEPTH == wire.DEFAULT_PIPELINE_DEPTH
    assert ApplyMove.model_fields["max_iterations"].default == PROBE_UNROLL == wire.DEFAULT_UNROLL_CAP
    assert ApplyMove.model_fields["isa"].default == DEFAULT_ISA
    assert TuneMove.model_json_schema()["properties"]["values"]["maxItems"] == MAX_TUNED_VALUES


def test_move_defaults_skip_excluded_fields() -> None:
    assert ApplyMove.model_fields["current"].exclude is True
    assert "current" not in wire.MOVE_DEFAULTS
    assert set(wire.MOVE_DEFAULTS) == {
        name for name, field in ApplyMove.model_fields.items() if not field.is_required() and not field.exclude
    }


def test_run_defaults_has_no_round_stage() -> None:
    assert wire.RunDefaults.model_json_schema()["properties"]["stage"]["enum"] == [
        "moves",
        "finish",
        "scopes",
        "placement",
    ]
    refused = checked_call("run_defaults", {"stage": "round"})
    assert isinstance(refused, str) and refused.startswith("run_defaults:")
    assert isinstance(checked_call("run_defaults", {"stage": "moves"}), tuple)


def test_agent_phases_env_is_exported() -> None:
    assert "AGENT_PHASES_ENV" in wire.__all__


# Reproducer (never remove): tune_move said it measured "as get_performance measures", whose default times nothing
def test_tune_move_says_it_times_each_size_at_full_size() -> None:
    text = TOOLS["tune_move"].description

    assert "measure full" in text and "full sizes" in text
    assert "as get_performance measures" not in text
