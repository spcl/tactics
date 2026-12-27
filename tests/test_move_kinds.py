# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The move catalog the agent reads: every kind with the tree rows it takes and the transformation it runs, and the
prompt's skill pages naming every kind a packet offers."""

import inspect
import re

from helpers import load_script
from ordered_set import OrderedSet

from tactics.paths import REPO_ROOT
from tactics.session import Session
from tactics.stages.categories import MOVES
from tactics.stages.moves import MOVE_ARGS, MOVE_SHAPES, move_kinds

#: The skill pages the packets' prompts carry (``scripts/gen_moves_doc.py``).
PAGES = REPO_ROOT / "plugin" / "tactics" / "prompt" / "skill"
#: A backticked kebab-case token with one of these parts reads as a move name (``kernel-optimizer`` does not).
MOVE_WORDS = frozenset(
    {
        "for",
        "while",
        "doall",
        "doalls",
        "if",
        "fusion",
        "fission",
        "interchange",
        "tile",
        "untile",
        "peel",
        "expand",
        "copy",
        "flatten",
        "unflatten",
        "inline",
    }
)


def test_every_move_kind_is_listed_with_the_tree_rows_it_takes_in_order() -> None:
    sut = {kind.kind: kind for kind in move_kinds()}

    assert list(sut) == list(MOVE_SHAPES)
    assert sut["subgraph-fission"].rows == ("doall", "state")
    assert sut["interchange-for-doall"].rows == ("for", "doall")
    assert sut["doall-fission"].runs == "MapFission" and "doall-fusion" in sut["doall-fission"].does


def test_the_skill_pages_name_every_move_kind_a_packet_offers() -> None:
    pages = "".join(page.read_text() for page in sorted(PAGES.glob("*.md")))
    # no packet offers numerics, the pages describe a one-node bench, which offers no communication, and HIP, which
    # offers no CUDA-only kind
    offered = [
        kind.kind
        for kind in move_kinds()
        if kind.category not in ("numerics", "communication") and MOVES[kind.kind].backend is None
    ]

    # the prose names a kind in backticks, the generated table at the start of a line
    unnamed = [kind for kind in offered if f"`{kind}`" not in pages and f"\n{kind}(" not in pages]

    assert offered and not unnamed


# Reproducer (never remove): the skill pages listed copy-to-tma, which a HIP session never offers
# (plugin/tactics/prompt/skill/no-precision.md, roadmap A5).
def test_no_skill_page_names_a_cuda_only_kind() -> None:
    pages = "".join(page.read_text() for page in sorted(PAGES.glob("*.md")))

    assert [kind for kind, row in MOVES.items() if row.backend == "cuda" and kind in pages] == []


def test_the_plugin_pages_name_only_move_kinds_that_exist() -> None:
    named = {
        (page.relative_to(REPO_ROOT).as_posix(), token)
        for page in sorted((REPO_ROOT / "plugin").rglob("*.md"))
        for token in re.findall(r"`([a-z]+(?:-[a-z0-9]+)+)`", page.read_text())
        if MOVE_WORDS & set(token.split("-"))
    }

    assert named, "no move named on any plugin page"
    assert sorted(entry for entry in named if entry[1] not in MOVE_SHAPES) == []


def test_every_move_kind_lists_its_arguments_and_category() -> None:
    sut = {kind.kind: kind for kind in move_kinds()}
    taken = inspect.signature(Session.apply_move).parameters

    assert sorted(MOVE_ARGS) == sorted(MOVE_SHAPES)
    assert sorted({name.rstrip("?") for kind in sut.values() for name in kind.args} - taken.keys()) == []
    assert (sut["vectorize-doall"].args, sut["vectorize-doall"].category) == (("lanes", "isa?"), "isa")
    assert (sut["set-schedule-gpu"].args[0], sut["tile-doall"].inverse) == ("scope", "untile-doall")
    assert sut["rollback"].category is None


# Reproducer (never remove): the kinds listing and the skill pages named tile_sizes as required.
def test_the_wavefront_skew_lists_its_tile_sizes_as_optional() -> None:
    assert MOVE_ARGS["skew-wavefront"] == ("tile_sizes?",)


def test_moves_doc_matches_the_registry() -> None:
    """``docs/moves.rst`` and the prompts' skill pages are generated: run ``python scripts/gen_moves_doc.py`` after a
    change to the move kinds or the skill page."""
    sut = load_script("gen_moves_doc")

    assert sut.DOC.read_text(encoding="utf-8") == sut.moves_page()
    assert {name: sut.page_path(name).read_text(encoding="utf-8") for name in sut.PAGES} == {
        name: sut.prompt_page(disabled, gpu, phases) for name, (disabled, gpu, phases) in sut.PAGES.items()
    }


# Reproducer (never remove): prompt_page dropped a table row when any kind it names was not offered, which lost the
# advice for the offered kinds of the row, and the CPU pages still said kernels run on the GPU or in a device library.
def test_a_table_row_keeps_the_kinds_offered_and_goes_when_none_is() -> None:
    sut = load_script("gen_moves_doc")
    unoffered = OrderedSet(["lib-after"])

    assert sut.drop_unoffered("| a call in a loop | `lib-before`, `lib-after`, `lib-into` |", unoffered) == (
        "| a call in a loop | `lib-before`, `lib-into` |"
    )
    assert sut.drop_unoffered("| a call | `lib-after` |", unoffered) is None
    assert sut.drop_unoffered("| you see | try |", unoffered) == "| you see | try |"


def test_the_cpu_pages_name_no_gpu_and_the_gpu_pages_keep_the_gpu_text() -> None:
    sut = load_script("gen_moves_doc")
    pages = {name: sut.page_path(name).read_text(encoding="utf-8") for name in sut.PAGES}

    cpu = [name for name, (_, gpu, _) in sut.PAGES.items() if not gpu]

    assert cpu
    assert [name for name in cpu if "GPU" in pages[name] or "device library" in pages[name]] == []
    assert all(
        "a device library" in pages[name] and "gpu-only" not in pages[name] for name in sut.PAGES if name not in cpu
    )
