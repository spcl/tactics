# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""Named transformation recipes composed from Tactics moves and DaCe passes."""

from tactics.recipes.icon_vt import (
    ICON_VT_BLK_MULTI,
    ICON_VT_BLK_SINGLE,
    ICON_VT_FIXED_CONFIG,
    ICON_VT_IDX_ARRAYS,
    IconVtConfig,
    RecipeReport,
    RecipeStep,
    apply_icon_vt_recipe,
    optimize_icon_vt_sdfg,
)

__all__ = [
    "ICON_VT_BLK_MULTI",
    "ICON_VT_BLK_SINGLE",
    "ICON_VT_FIXED_CONFIG",
    "ICON_VT_IDX_ARRAYS",
    "IconVtConfig",
    "RecipeReport",
    "RecipeStep",
    "apply_icon_vt_recipe",
    "optimize_icon_vt_sdfg",
]
