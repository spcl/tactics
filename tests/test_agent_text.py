# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""What the agent can read names no experiment and keeps the house style. The bench binds ``plugin/tactics`` into
the agent's container, and the agent has ``Read``, so every file there counts, comments included. The prose the agent
is shown (pages, prompt texts, tool and argument descriptions, what each move kind does) holds no semicolon and no
"X, not Y"."""

import re
import tomllib
from collections.abc import Iterator
from typing import Any

import pytest
import yaml

from tactics import wire
from tactics.paths import REPO_ROOT
from tactics.stages.moves import move_kinds

PLUGIN = REPO_ROOT / "plugin" / "tactics"
#: Words that name the experiment around the agent.
EXPERIMENT_WORDS = re.compile(r"\b(?:arms?|papers?|reference_solutions)\b", re.IGNORECASE)
#: A sentence that says what something is by what it is not ("X, not Y").
CONTRAST = re.compile(r",\s+(?:not|never)\s")
#: Code in Markdown, which is no prose: fenced blocks, then inline spans.
CODE = re.compile(r"```.*?```|`[^`\n]*`", re.DOTALL)


def readable_files() -> list[str]:
    """Every text file under the plugin folder but its Python, relative to it."""
    return sorted(
        path.relative_to(PLUGIN).as_posix()
        for path in PLUGIN.rglob("*")
        if path.is_file() and path.suffix in {".md", ".toml", ".yaml"}
    )


def yaml_texts(node: Any) -> Iterator[str]:
    """Every inline ``text`` value of a prompt overlay (a ``file:`` value is a page, checked as one)."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "text" and isinstance(value, str) and not value.startswith("file:"):
                yield value
            else:
                yield from yaml_texts(value)
    elif isinstance(node, list):
        for item in node:
            yield from yaml_texts(item)


def strings(node: Any) -> Iterator[str]:
    """Every string in a tool-text table: each description, of a tool or of an argument."""
    if isinstance(node, str):
        yield node
    elif isinstance(node, dict):
        for value in node.values():
            yield from strings(value)


def schema_texts(node: Any) -> Iterator[str]:
    """Every description of a tool's input schema."""
    if isinstance(node, dict):
        for key, value in node.items():
            if key == "description" and isinstance(value, str):
                yield value
            else:
                yield from schema_texts(value)
    elif isinstance(node, list):
        for item in node:
            yield from schema_texts(item)


def prose() -> Iterator[tuple[str, str]]:
    """``(where, text)`` for every piece of prose the agent is shown."""
    for name in readable_files():
        text = (PLUGIN / name).read_text(encoding="utf-8")
        if name.endswith(".md"):
            yield name, CODE.sub("", text)
        elif name.endswith(".yaml"):
            yield from ((name, value) for value in yaml_texts(yaml.safe_load(text)))
        elif name.endswith("tools.toml"):
            yield from ((name, value) for value in strings(tomllib.loads(text)))
    for tool in wire.mcp_tools(wire.TOOLS):
        yield tool["name"], tool["description"]
        yield from ((tool["name"], text) for text in schema_texts(tool["inputSchema"]))
    yield from ((kind.kind, kind.does) for kind in move_kinds())


@pytest.mark.parametrize("name", readable_files())
def test_no_readable_plugin_file_names_the_experiment(name: str) -> None:
    text = (PLUGIN / name).read_text(encoding="utf-8")

    assert EXPERIMENT_WORDS.findall(text) == []


def test_no_prose_the_agent_reads_holds_a_semicolon_a_contrast_or_names_the_experiment() -> None:
    shown = list(prose())

    assert [where for where, text in shown if ";" in text] == []
    assert [where for where, text in shown if CONTRAST.search(text)] == []
    assert [where for where, text in shown if EXPERIMENT_WORDS.search(text)] == []
