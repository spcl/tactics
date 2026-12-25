# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The tactics packet's prompt overlays reshape both of the bench's prompts: the agent writes no code, delivers
finalize's library, reads what Tactics does right after the intro, and the agent's prompt carries the guide of its
first phase, the one ``TACTICS_AGENT_PHASES`` names first."""

import re

import pytest
import yaml
from helpers import load_script
from hpcagent_agent.plugins import Plugin
from hpcagent_bench import config, packets, prompt_build
from hpcagent_bench.categories import Language, SourceMode
from hpcagent_bench.harness.prompts import build_prompt
from hpcagent_bench.harness.task import Task

from tactics.paths import REPO_ROOT
from tactics.run_settings import RunSettings
from tactics.server import kinds_offered
from tactics.stages.categories import Category, Group
from tactics.stages.moves import MOVE_SHAPES
from tactics.stages.phases import PhaseName, checked_phases
from tactics.wire import TOOLS

PLUGIN = REPO_ROOT / "plugin" / "tactics"
ABOUT = (PLUGIN / "prompt" / "about.md").read_text(encoding="utf-8")
MANIFEST = yaml.safe_load((PLUGIN / "plugin.yaml").read_text(encoding="utf-8"))["packets"]


def manifest_env(name: str) -> dict[str, str]:
    """The ``env`` table of packet ``name``, laid over the one it ``extends``."""
    packet = MANIFEST[name]
    own: dict[str, str] = packet.get("env", {})
    return manifest_env(packet["extends"]) | own if "extends" in packet else own


#: The plugin's packets whose prompt carries a skill page: every packet that leaves a move on.
SKILLED = [name for name in MANIFEST if manifest_env(name).get("TACTICS_DISABLED_MOVES") != "all"]
TASK = Task("jacobi_1d", SourceMode.ANY, Language.CPP)


@pytest.fixture(scope="module")
def registered(tactics_plugin: tuple[Plugin, ...]) -> None:
    pass


def test_the_overlay_switches_the_coding_blocks_off_and_inserts_what_tactics_does_after_the_intro(
    registered: None,
) -> None:
    """The agent half is rendered by the bench's user-plugins CI (the bench checkout holds agent/prompt.md); here
    the overlay reads every text and inserts what Tactics does after the intro."""
    sut = prompt_build.load_overlay("tactics:prompt/overlay.yaml").agent

    edits = dict(sut.set)
    assert {"build", "syntax_check", "index_buffers"} <= {k for k, e in edits.items() if e.enabled is False}
    assert [(i.after, i.block.text) for i in sut.insert] == [("intro", ABOUT)]


def test_the_task_prompt_delivers_finalizes_library_and_drops_the_coding_guides(registered: None) -> None:
    plain = build_prompt(TASK)

    with config.overridden("record.packet", "tactics"):
        sut = build_prompt(TASK)

    assert ABOUT.splitlines()[0] not in plain
    assert sut.index(ABOUT.splitlines()[0]) < sut.index("## Benchmark")
    assert "## Sending code" in sut
    assert "## How to optimize" in plain
    assert "## How to optimize" not in sut
    assert "### Build flags per compiler family" not in sut


@pytest.mark.parametrize(
    "packet",
    [
        "tactics",
        "tactics-cpu-structured",
        "tactics-gpu",
        "tactics-full",
        "tactics-full-no-moves",
        "tactics-full-manual-sync",
        "tactics-subagents",
    ],
)
def test_a_packets_prompt_carries_the_guide_of_the_first_phase_its_agent_runs(registered: None, packet: str) -> None:
    resolved = packets.resolve(packet, "cpp")
    names = [n for n in dict(resolved.env).get("TACTICS_AGENT_PHASES", "").split(",") if n]
    first = checked_phases(names)[0]

    guides = [
        i.block.text
        for overlay in prompt_build.overlays_for((), packet)
        for i in overlay.agent.insert
        if i.block.id == "tactics_phase"
    ]

    assert guides == [(PLUGIN / "prompt" / "phases" / f"{first}.md").read_text(encoding="utf-8")]


#: The sentence every packet with kernel tools and moves includes in its agent prompt.
PREFER_MOVES = (
    "Prefer a move whenever one does what you want: moves are checked, undoable and replayable. Edit kernel code "
    "only for what no move offers."
)


def inserted_texts(packet: str) -> list[str]:
    """The texts ``packet``'s overlays insert into the agent's prompt."""
    return [i.block.text for overlay in prompt_build.overlays_for((), packet) for i in overlay.agent.insert]


def disabled_moves(packet: str) -> frozenset[str]:
    """What a session of ``packet`` on a one-node bench switches off: its own setting and communication."""
    spelled = dict(packets.resolve(packet, "cpp").env).get("TACTICS_DISABLED_MOVES", "")
    own = {"disabled": [name for name in spelled.split(",") if name]}
    return RunSettings.model_validate(own).disabled | {Category.COMMUNICATION}


def test_packets_with_kernel_tools_and_moves_prefer_moves(registered: None) -> None:
    own = yaml.safe_load((PLUGIN / "plugin.yaml").read_text(encoding="utf-8"))["packets"]
    with_kernels = [name for name in own if "write_kernel" in packets.resolve(name, "cpp").tools]
    with_moves = [
        name
        for name in with_kernels
        if disabled_moves(name) != RunSettings.model_validate({"disabled": [Group.ALL]}).disabled
    ]

    told = {name: PREFER_MOVES in inserted_texts(name) for name in with_kernels}

    assert {"tactics-full", "tactics-full-no-moves", "tactics-subagents"} <= set(with_kernels)
    assert told == {name: name in with_moves for name in with_kernels}


@pytest.mark.parametrize("packet", SKILLED)
def test_every_packet_with_moves_carries_the_page_of_its_moves_in_both_prompts_and_no_skill_file(
    registered: None, packet: str
) -> None:
    """The overlay inserts the generated page of what the packet switches off, without frontmatter, so the agent
    cannot skip it, and no skill file offers an untailored copy."""
    pages = load_script("gen_moves_doc")
    names = [name for name, (disabled, _, _) in pages.PAGES.items() if disabled == disabled_moves(packet)]
    texts = [pages.page_path(name).read_text(encoding="utf-8") for name in names]
    (page,) = [text for text in inserted_texts(packet) if text in texts]

    with config.overridden("record.packet", packet):
        sut = build_prompt(TASK)

    assert not packets.resolve(packet, "cpp").skills
    assert next(line for line in page.splitlines() if line.startswith("## ")) in sut
    assert not page.startswith("---")


# Reproducer (never remove): every tactics packet was also offered the source skill page, the same for every phase set,
# so a structured-only CPU agent could read GPU text and scopes-phase kinds its session never offers.
def test_no_setup_is_offered_the_untailored_tactics_skill_page(registered: None) -> None:
    offered = {name: packets.resolve(name, "cpp").skills for name in MANIFEST}

    assert not {name: skills for name, skills in offered.items() if skills}
    assert not (PLUGIN / "skills").exists()


def test_a_packet_without_moves_carries_no_moves_page(registered: None) -> None:
    resolved = packets.resolve("tactics-full-no-moves", "cpp")

    assert "tactics" not in resolved.skills
    assert not [text for text in inserted_texts("tactics-full-no-moves") if "## The tree" in text]


def phases_of(packet: str) -> list[PhaseName]:
    """The phases ``packet``'s agent runs (``TACTICS_AGENT_PHASES``, unset or empty: every phase)."""
    env = dict(packets.resolve(packet, "cpp").env)
    manual = env.get("TACTICS_SYNC_MODE") == "manual"
    return list(checked_phases([name for name in env.get("TACTICS_AGENT_PHASES", "").split(",") if name], manual))


#: The targets each packet with a skill page runs on (False: CPU, True: GPU): the launch's language picks it, so it is
#: listed here, never read off the packet's name. A packet that runs on both must name the same kinds for both.
PACKET_TARGETS: dict[str, tuple[bool, ...]] = {
    "tactics": (False, True),
    "tactics-requests": (False, True),
    "tactics-cpu-structured": (False,),
    "tactics-cpu-offload": (False,),
    "tactics-gpu": (True,),
    "tactics-full": (True,),
    "tactics-full-manual-sync": (True,),
    "tactics-subagents": (True,),
    "tactics-phases-structured": (False,),
    "tactics-phases-cpu-offload": (False,),
    "tactics-phases-gpu": (True,),
    "tactics-phases-full-gpu": (True,),
}


def test_every_packet_with_a_skill_page_has_its_targets_listed(registered: None) -> None:
    assert set(SKILLED) <= set(PACKET_TARGETS), sorted(set(SKILLED) - set(PACKET_TARGETS))


# Reproducer (never remove): the base tactics packet and tactics-requests run the structured phase only but took the
# page built for every phase (run-on-cpu, set-schedule-cpu, persistent-kernel, set-fp-mode), and the CPU offload packet
# took one with the scoped kinds it never runs.
@pytest.mark.parametrize("packet", SKILLED)
def test_the_skill_page_of_every_packet_names_the_kinds_its_session_offers_and_no_other(
    registered: None, packet: str
) -> None:
    pages = load_script("gen_moves_doc")
    by_text = {pages.page_path(name).read_text(encoding="utf-8"): name for name in pages.PAGES}
    (page,) = [text for text in inserted_texts(packet) if text in by_text]
    named = {kind for kind in MOVE_SHAPES if f"`{kind}`" in page or f"\n{kind}(" in page}

    for gpu in PACKET_TARGETS[packet]:
        offered = {
            kind.kind for kind in kinds_offered(disabled_moves(packet), gpu, phases_of(packet), pages.PAGE_BACKEND)
        }
        assert named == offered, f"{packet} on {'GPU' if gpu else 'CPU'}"


# Reproducer (never remove): the prefer-moves sentence told every packet to "Edit kernel code only for what no move
# offers", also the arms without a kernels phase that sending_code_no_kernels.md forbids to edit code.
def test_no_packet_without_write_kernel_is_told_to_edit_kernel_code(registered: None) -> None:
    own = yaml.safe_load((PLUGIN / "plugin.yaml").read_text(encoding="utf-8"))["packets"]
    without = [name for name in own if "write_kernel" not in packets.resolve(name, "cpp").tools]

    told = [name for name in without if any("Edit kernel code" in text for text in inserted_texts(name))]

    assert {"tactics-cpu-structured", "tactics-gpu", "tactics-cpu-offload"} <= set(without)
    assert told == []
    assert any("Prefer a move" in text for text in inserted_texts("tactics-gpu"))


@pytest.mark.parametrize("packet", MANIFEST)
def test_a_packets_agent_blocks_name_only_tools_it_serves(registered: None, packet: str) -> None:
    """Reproducer (never remove): the pass baselines were told to use ``list_moves`` and the ``rollback`` move."""
    blocks: dict[str, str] = {}
    for overlay in prompt_build.overlays_for((), packet):
        for name, edit in dict(overlay.agent.set).items():
            blocks[name] = "" if edit.enabled is False else edit.text or blocks.get(name, "")
        blocks |= {insert.block.id: insert.block.text for insert in overlay.agent.insert}
    served = packets.resolve(packet, "cpp").tools
    named = {word for text in blocks.values() for word in re.findall(r"`(\w+)", text)}

    assert not named & set(TOOLS) - set(served)
    assert "rollback" not in named or "apply_move" in served
