# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Named transformation recipes composed from Tactics moves and DaCe passes."""

# Public re-exports use the ``as`` form, so Sphinx documents each name once, where it is defined.
from tactics.recipes.icon_vt import ICON_VT_FIXED_CONFIG as ICON_VT_FIXED_CONFIG
from tactics.recipes.icon_vt import IconTarget as IconTarget
from tactics.recipes.icon_vt import IconVtConfig as IconVtConfig
from tactics.recipes.icon_vt import RecipeReport as RecipeReport
from tactics.recipes.icon_vt import RecipeStep as RecipeStep
from tactics.recipes.icon_vt import apply_icon_vt_recipe as apply_icon_vt_recipe
from tactics.recipes.icon_vt import optimize_icon_vt_sdfg as optimize_icon_vt_sdfg
