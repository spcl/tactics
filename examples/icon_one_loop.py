# Copyright 2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# From dace-relayout (corpus/icon_one_loop.py, Copyright 2019-2026 ETH Zurich and the DaCe authors, 2026 the relayout
# authors), whose wheel ships no corpus since 0.5.0.
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""ICON velocity one-loop vertical block stencil over ``[NB, NLEV, NPROMA]``: computes a vertical backward difference
of ``vn`` and a level difference of ``vt - wgtfac_e`` for ``jk in [1, NLEV)``."""

from collections.abc import Callable, Mapping

import dace
import numpy
import numpy.typing as npt

#: Named input arrays, as relayout's corpus types them.
type Arrays = Mapping[str, npt.NDArray[numpy.generic]]


NB, NLEV, NPROMA = dace.symbol("NB"), dace.symbol("NLEV"), dace.symbol("NPROMA")


@dace.program
def one_loop(
    vn: dace.float64[NB, NLEV, NPROMA],
    wgtfac_e: dace.float64[NB, NLEV, NPROMA],
    vt: dace.float64[NB, NLEV, NPROMA],
    vn_ie: dace.float64[NB, NLEV, NPROMA],
    zkh: dace.float64[NB, NLEV, NPROMA],
) -> None:
    """One velocity one-loop sweep over interior levels ``jk in [1, NLEV)``: difference ``vn`` against
    the level below it into ``vn_ie`` and difference ``vt``/``wgtfac_e`` into ``zkh``. Pure
    elementwise per ``(jb, jk, je)`` (no reduction); ``jk = 0`` is never written and stays 0."""
    for jb, jk, je in dace.map[0:NB, 1:NLEV, 0:NPROMA] @ dace.ScheduleType.Sequential:
        vn_ie[jb, jk, je] = vn[jb, jk, je] - vn[jb, jk - 1, je]
        zkh[jb, jk, je] = vt[jb, jk, je] - wgtfac_e[jb, jk, je]


def oracle(
    vn: npt.NDArray[numpy.float64], wgtfac_e: npt.NDArray[numpy.float64], vt: npt.NDArray[numpy.float64]
) -> dict[str, npt.NDArray[numpy.float64]]:
    """Pure-numpy reference: both outputs start at zero (level 0 never written), the interior levels
    are the vertical backward difference of ``vn`` and the level difference of ``vt``/``wgtfac_e``."""
    vn_ie = numpy.zeros_like(vn)
    zkh = numpy.zeros_like(vt)
    vn_ie[:, 1:, :] = vn[:, 1:, :] - vn[:, :-1, :]
    zkh[:, 1:, :] = vt[:, 1:, :] - wgtfac_e[:, 1:, :]
    return {"vn_ie": vn_ie, "zkh": zkh}


def make_inputs(nb: int = 2, nlev: int = 16, nproma: int = 8, seed: int = 0) -> dict[str, npt.NDArray[numpy.float64]]:
    """Small synthetic ICON-shaped fields: ``vn``, ``wgtfac_e``, ``vt`` random ``[NB, NLEV, NPROMA]``."""
    rng = numpy.random.default_rng(seed)
    return {
        "vn": rng.random((nb, nlev, nproma)),
        "wgtfac_e": rng.random((nb, nlev, nproma)),
        "vt": rng.random((nb, nlev, nproma)),
    }


def run_closure(
    inputs: Arrays, nb: int = 2, nlev: int = 16, nproma: int = 8
) -> Callable[[dace.SDFG], dict[str, npt.NDArray[numpy.generic]]]:
    """A ``run(sdfg) -> outputs`` closure for the sweep: binds copies of the inputs and fresh outputs each call."""

    def run(sdfg: dace.SDFG) -> dict[str, npt.NDArray[numpy.generic]]:
        args = {name: arr.copy() for name, arr in inputs.items()}
        vn_ie = numpy.zeros((nb, nlev, nproma))
        zkh = numpy.zeros((nb, nlev, nproma))
        sdfg(NB=nb, NLEV=nlev, NPROMA=nproma, vn_ie=vn_ie, zkh=zkh, **args)
        return {"vn_ie": vn_ie, "zkh": zkh}

    return run
