# Copyright 2021 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
"""The stages, one module each: authored, canonicalize, categories, expand, feedback, finalize, gate, kernel, layout,
lib_motion, moves, performance, phases, placement, precision, requests, scopes, sinking, snapshot, variants,
vectorize. ``fp_arena`` holds the FP-Arena-backed SDFG cast adapter Tactics injects into relayout's ``apply_requests``."""
