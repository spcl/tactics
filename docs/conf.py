# Copyright 2026-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Sphinx configuration: the reST pages under ``docs/``, Markdown samples through MyST, and the API from the
docstrings. Build with ``sphinx-build -W -b html docs docs/_build``."""

import importlib.metadata

project = "Tactics"
author = "ETH Zurich and the Tactics authors"
copyright = "2021-2026, ETH Zurich and the Tactics authors"
release = importlib.metadata.version("dace-tactics")

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
]
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
exclude_patterns = ["_build", "api/generated/*.md"]
templates_path = ["_templates"]

autosummary_generate = True
autosummary_imported_members = False
autodoc_typehints = "description"
autodoc_member_order = "bysource"
autodoc_default_options = {"members": True, "undoc-members": False, "show-inheritance": True}

myst_heading_anchors = 3
intersphinx_mapping = {"python": ("https://docs.python.org/3", None)}

html_theme = "furo"
html_title = f"Tactics {release}"
