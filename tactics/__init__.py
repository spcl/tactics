# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Tactics: staged whole-program optimization over DaCe SDFGs, used through one :class:`~tactics.session.Session`."""

from importlib.util import find_spec

INSTALL = "Tactics needs DaCe extended: pip install 'dace-tactics[dace-extended]' (without the package `dace`)"
try:
    extended = find_spec("dace.transformation.passes.finalize")
except ModuleNotFoundError as missing:
    raise ImportError(INSTALL) from missing
if extended is None:  # spcl's `dace`, which has the same import name
    raise ImportError(INSTALL)

# Must precede any ``dace.transformation.interstate`` import: extended's canonicalize -> vectorization ->
# interstate import cycle only resolves when ``passes`` loads first.
import dace.transformation.passes  # noqa: F401

# Public re-exports use the ``as`` form, so Sphinx documents each name once, where it is defined.
from tactics.recipes import IconTarget as IconTarget
from tactics.recipes import IconVtConfig as IconVtConfig
from tactics.recipes import RecipeReport as RecipeReport
from tactics.recipes import apply_icon_vt_recipe as apply_icon_vt_recipe
from tactics.recipes import optimize_icon_vt_sdfg as optimize_icon_vt_sdfg
from tactics.session import Session as Session
