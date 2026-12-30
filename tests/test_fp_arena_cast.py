# Copyright 2021-2026 ETH Zurich and the Tactics authors.
# SPDX-License-Identifier: GPL-3.0-or-later
# DaCe annotations name symbols (dace.float64[N]): valid DaCe, not a type expression.
# pyright: reportInvalidTypeForm=false
"""Tactics' FP-Arena cast adapter (``tactics/stages/fp_arena.py``): the element type a ``cast`` asks for, the working
name a cast argument lands on, and the three SDFG cast sequences moved from relayout's own tests now that the
callback is Tactics' to inject."""

import subprocess
import sys
from pathlib import Path

import dace
import numpy as np
import pytest
from relayout.ops import Precision
from relayout.passes.sdfg.apply_requests import apply_requests
from relayout.passes.sdfg.common import LayoutError
from relayout.requests import parse_requests

from tactics.paths import REPO_ROOT
from tactics.stages.fp_arena import cast_array

N, M = (dace.symbol(s) for s in "NM")
NCLV = 3  # the species of the ``species_sum`` program, one column each


@dace.program
def madd(A: dace.float64[N, N], B: dace.float64[N, N], C: dace.float64[N, N]) -> None:
    for i, j in dace.map[0:N, 0:N]:
        C[i, j] = 0.5 * (A[i, j] + B[i, j])


@dace.program
def species_sum(q: dace.float64[NCLV, N], out: dace.float64[N]) -> None:
    for i in dace.map[0:N]:
        out[i] = q[0, i] + 2.0 * q[1, i] + 3.0 * q[2, i]


@dace.program
def stencil(A: dace.float64[N, M], B: dace.float64[N, M]) -> None:
    tmp = dace.define_local([N, M], dace.float64)
    for i, j in dace.map[0:N, 0:M]:
        tmp[i, j] = A[i, j] * 2.0
    for i, j in dace.map[0:N, 0:M]:
        B[i, j] = tmp[i, j] + A[i, (j + 1) % M]


def variant(sdfg: dace.SDFG, suffix: str) -> None:
    """Name ``sdfg`` and every SDFG nested in it after one variant: dace keeps one library per build path in a
    process, so a second variant of a program under the same name would run the first's library."""
    for inner in sdfg.all_sdfgs_recursive():
        inner.name = f"{inner.name}_{suffix}"


def reference(a: np.ndarray) -> np.ndarray:
    """What ``stencil`` computes: each cell doubled, plus its cyclic right neighbour."""
    result: np.ndarray = a * 2.0 + np.roll(a, -1, axis=1)
    return result


def transient_of(sdfg: dace.SDFG) -> str:
    """The one array ``sdfg`` makes itself (the ``stencil`` program's ``tmp``)."""
    transients: list[str] = sorted(n for n, d in sdfg.arrays.items() if d.transient and isinstance(d, dace.data.Array))
    (name,) = transients
    return name


def access_count(sdfg: dace.SDFG, name: str) -> int:
    """How many access nodes ``sdfg`` holds for the array ``name``: its uses."""
    count = 0
    for node, _ in sdfg.all_nodes_recursive():
        if isinstance(node, dace.nodes.AccessNode) and node.data == name:
            count += 1
    return count


def test_a_cast_argument_works_through_a_transient_of_the_target_type() -> None:
    """``cast`` A to fp32: the interface stays fp64, the program works on a fp32 transient it converts in and out."""
    sdfg = stencil.to_sdfg(simplify=True)
    variant(sdfg, "argument_cast")

    working = cast_array(sdfg, "A", Precision.FP32)

    assert working == "A_float32"
    assert sdfg.arrays["A_float32"].dtype == dace.float32 and sdfg.arrays["A_float32"].transient
    assert sdfg.arrays["A"].dtype == dace.float64, "the interface keeps its declared type"
    a = np.random.default_rng(6).standard_normal((3, 8))
    b = np.zeros((3, 8))
    sdfg(A=a, B=b, N=3, M=8)
    np.testing.assert_allclose(b, reference(a.astype(np.float32).astype(np.float64)), rtol=1e-6)


def test_a_cast_argument_without_conversion_keeps_its_original_name() -> None:
    """Without ``convert`` the caller passes the argument in its new type: no working copy, no rename."""
    sdfg = stencil.to_sdfg(simplify=True)
    variant(sdfg, "unconverted")

    working = cast_array(sdfg, "A", Precision.FP32, convert=False)

    assert working == "A" and "A_float32" not in sdfg.arrays


def test_a_transient_is_cast_in_place_under_its_own_name() -> None:
    """A transient is cast in place: the program keeps working on the array under the name it had."""
    sdfg = stencil.to_sdfg(simplify=True)
    variant(sdfg, "transient_cast")
    name = transient_of(sdfg)

    working = cast_array(sdfg, name, Precision.FP32)

    assert working == name
    assert sdfg.arrays[name].dtype == dace.float32
    a = np.random.default_rng(7).standard_normal((3, 8))
    b = np.zeros((3, 8))
    sdfg(A=a, B=b, N=3, M=8)
    np.testing.assert_allclose(b, reference(a), rtol=1e-6)


# Reproducer: cast_array assumed A_float32 was fresh, so a program that already had that transient
# had it overwritten by the cast working copy and computed wrong values (fp_arena cast port).
def test_a_cast_argument_whose_working_name_is_taken_gets_a_fresh_name() -> None:
    """An existing A_float32 transient keeps its descriptor and uses; the working copy gets a fresh name."""
    sdfg = stencil.to_sdfg(simplify=True)
    variant(sdfg, "working_name_taken")
    sdfg.replace(transient_of(sdfg), "A_float32")
    existing = sdfg.arrays["A_float32"]
    accesses = access_count(sdfg, "A_float32")

    working = cast_array(sdfg, "A", Precision.FP32)

    assert working == "A_float32_0" and working != "A_float32"
    assert sdfg.arrays["A_float32"] is existing, "the existing transient keeps its descriptor"
    assert existing.dtype == dace.float32 and existing.transient, "the cast reaches it, so its type changes with it"
    assert access_count(sdfg, "A_float32") == accesses, "the existing transient keeps its uses"
    assert sdfg.arrays[working].dtype == dace.float32 and sdfg.arrays[working].transient
    assert sdfg.arrays["A"].dtype == dace.float64, "the interface keeps its declared type"
    sdfg.validate()
    a = np.random.default_rng(8).standard_normal((3, 8))
    b = np.zeros((3, 8))
    sdfg(A=a, B=b, N=3, M=8)
    np.testing.assert_allclose(b, reference(a.astype(np.float32).astype(np.float64)), rtol=1e-6)


def test_a_cast_argument_working_name_counts_past_every_taken_name() -> None:
    """The working name is the first free numbered variant, so a second collision still gets a distinct name."""
    sdfg = stencil.to_sdfg(simplify=True)
    variant(sdfg, "working_name_taken_twice")
    sdfg.replace(transient_of(sdfg), "A_float32")
    sdfg.add_array("A_float32_0", sdfg.arrays["A"].shape, dace.float32, transient=True)
    existing = sdfg.arrays["A_float32"]

    working = cast_array(sdfg, "A", Precision.FP32)

    assert working == "A_float32_1"
    assert sdfg.arrays["A_float32"] is existing


def test_casting_an_array_already_of_the_target_type_returns_its_name_unchanged() -> None:
    """An array the program already works on in the target type needs no working copy."""
    sdfg = stencil.to_sdfg(simplify=True)
    variant(sdfg, "already_fp64")
    before = sorted(sdfg.arrays)

    working = cast_array(sdfg, "A", Precision.FP64)

    assert working == "A" and sorted(sdfg.arrays) == before


def test_casting_an_array_or_element_type_the_program_does_not_have_is_refused() -> None:
    """A cast of an array the program holds none of, or to an element type dace has none of, names what it cannot
    cast instead of inventing a target."""
    sdfg = stencil.to_sdfg(simplify=True)
    variant(sdfg, "refused")

    with pytest.raises(LayoutError, match=r"cast of 'A' to bf16: no such array, or no such element type in dace"):
        cast_array(sdfg, "A", Precision.BF16)
    with pytest.raises(LayoutError, match=r"cast of 'no_such_array' to fp32: no such array"):
        cast_array(sdfg, "no_such_array", Precision.FP32)


def test_a_cast_before_a_zip_makes_a_struct_of_the_cast_types() -> None:
    """A cast before a zip makes a struct whose members are the cast and the kept types (from relayout's own tests)."""
    request = parse_requests(
        {
            "operations": [
                {"action": "cast", "array": "A", "to": "fp32"},
                {"action": "zip", "arrays": ["A", "B"], "into": "Z"},
            ]
        }
    )
    sdfg = madd.to_sdfg(simplify=True)
    variant(sdfg, "cast_zip")
    apply_requests(sdfg, request, cast=cast_array)
    members = dict(sdfg.arrays["Z"].dtype.fields)
    assert list(members.values()) == [dace.float32, dace.float64]
    a, b = np.random.default_rng(10).random((2, 4, 4))
    c = np.zeros((4, 4))
    sdfg(A=a.copy(), B=b.copy(), C=c, N=4)
    np.testing.assert_allclose(c, 0.5 * (a.astype(np.float32) + b), rtol=1e-6)


def test_a_cast_before_an_unzip_splits_the_cast_working_array() -> None:
    """A cast argument's working copy, not its original input buffer, is the array an unzip splits."""
    request = parse_requests(
        {
            "operations": [
                {"action": "cast", "array": "q", "to": "fp32"},
                {"action": "unzip", "array": "q", "into": ["q_rain", "q_ice", "q_snow"], "dim": 0},
            ]
        }
    )
    sdfg = species_sum.to_sdfg(simplify=True)
    variant(sdfg, "cast_unzip")
    assert apply_requests(sdfg, request, cast=cast_array) == {}
    assert all(sdfg.arrays[name].dtype == dace.float32 for name in ("q_rain", "q_ice", "q_snow"))
    q = np.random.default_rng(22).random((NCLV, 5))
    out = np.zeros(5)
    sdfg(q=q.copy(), out=out, N=5)
    cast = q.astype(np.float32)
    np.testing.assert_allclose(out, cast[0] + 2 * cast[1] + 3 * cast[2], rtol=1e-6)


def test_a_cast_changes_the_element_type_before_the_layout() -> None:
    """``cast`` A to fp32 (FP-Arena, the interface stays fp64) and permute the fp32 copy."""
    request = parse_requests(
        {
            "operations": [
                {"action": "cast", "array": "A", "to": "fp32"},
                {"action": "permute", "array": "A", "order": ["i1", "i0"]},
            ]
        }
    )
    sdfg = stencil.to_sdfg(simplify=True)
    variant(sdfg, "cast")
    working = apply_requests(sdfg, request, cast=cast_array)
    assert working == {"A": "A_float32"} and sdfg.arrays["A_float32"].dtype == dace.float32
    assert [str(s) for s in sdfg.arrays["A_float32"].shape] == ["M", "N"]
    a = np.random.default_rng(6).standard_normal((3, 8))
    b = np.zeros((3, 8))
    sdfg(A=a, B=b, N=3, M=8)
    np.testing.assert_allclose(b, reference(a.astype(np.float32).astype(np.float64)), rtol=1e-6)


def test_a_non_cast_layout_applies_without_fp_arena(tmp_path: Path) -> None:
    """A plain import and a non-cast layout need no FP-Arena: the adapter's import waits at the cast itself."""
    script = (
        "import sys\n"
        "sys.modules['fp_arena'] = None\n"
        "import dace\n"
        "\n"
        "@dace.program\n"
        "def scaled(A: dace.float64[20, 10], B: dace.float64[20, 10]) -> None:\n"
        "    for i, j in dace.map[0:20, 0:10]:\n"
        "        B[i, j] = 2.0 * A[i, j]\n"
        "\n"
        "from relayout.requests import parse_requests\n"
        "from tactics.stages.layout import laid_out\n"
        "request = parse_requests({'operations': [{'action': 'permute', 'array': 'A', 'order': ['i1', 'i0']}]})\n"
        "laid = laid_out(scaled.to_sdfg(simplify=True), request.operations)\n"
        "sys.stdout.write('ok' if any(d.shape == (10, 20) for d in laid.arrays.values()) else 'not laid out')\n"
    )
    # a file, not ``-c``: dace.program needs retrievable source
    script_file = tmp_path / "scaled_layout.py"
    script_file.write_text(script)
    result = subprocess.run([sys.executable, str(script_file)], capture_output=True, text=True, cwd=REPO_ROOT)
    assert result.returncode == 0, result.stderr
    assert result.stdout == "ok", (result.stdout, result.stderr)
