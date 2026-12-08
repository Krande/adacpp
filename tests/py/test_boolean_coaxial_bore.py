"""A bent tube meshed as its swept outline minus its swept bore comes out watertight and as modelled.

This is how a hollow section is swept (adapy's NGEOM writer): the outline swept over the path's
stations, minus the bore swept over the same stations plus one more past each end, so the bore's
wall has a ring of vertices exactly in each of the tube's end planes. Nothing of the bore meets the
tube only to the micrometre -- its wall is concentric with the tube's, 20 mm off -- so
mesh_boolean must not grow it by the sliver tolerance: grown, the bore was wider than modelled and
the rings left the tube's ends with degenerate triangles and over-shared edges (not watertight).
"""

import math
import struct
from collections import Counter

import numpy as np
import pytest

cad = pytest.importorskip("adacpp.cad")
from test_exact_meshes import OFFSETS, Ngeom

RO, RI, R = 0.203, 0.183, 5.0  # outer and bore radius, bend radius
N = 19  # stations over the quarter bend
FIXED_REF_SWEPT_SOLID = 54


def _stations(extend):
    """A quarter bend in local XZ from the origin (heading +X) to (R, 0, R) (heading +Z); the
    profile's u along +Y, v = tangent x u. `extend` adds a station that far past each end."""
    st = []
    for k in range(N):
        a = 0.5 * math.pi * k / (N - 1)
        st.append(((R * math.sin(a), 0.0, R * (1 - math.cos(a))), (0.0, 1.0, 0.0), (-math.sin(a), 0.0, math.cos(a))))
    if extend:
        st.insert(0, ((-extend, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)))
        st.append(((R, 0.0, R + extend), (0.0, 1.0, 0.0), (-1.0, 0.0, 0.0)))
    return st


def _sweep(g, profile, placement, stations):
    flat = lambda i: b"".join(struct.pack("<3d", *s[i]) for s in stations)
    body = struct.pack("<iii", profile, placement, len(stations)) + flat(0) + flat(1) + flat(2)
    return g.add(FIXED_REF_SWEPT_SOLID, body)


def _tube(off, tilt_deg):
    g = Ngeom()
    c, s = math.cos(math.radians(tilt_deg)), math.sin(math.radians(tilt_deg))
    outer = _sweep(g, g.profile([g.circle_bound(RO)]), g.placement3(off, (0, 0, 1), (c, s, 0)), _stations(0))
    ext = 0.05 * math.sqrt(math.pi * RO**2)
    bore = _sweep(g, g.profile([g.circle_bound(RI)]), g.placement3(off, (0, 0, 1), (c, s, 0)), _stations(ext))
    m = cad.tessellate_stream(g.blob(g.difference(outer, bore)), deflection=0.002, angular_deg=10.0)
    p = np.asarray(m.positions, np.float64).reshape(-1, 3) - np.asarray(off)
    rot = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])  # back into the tube's own frame
    return p @ rot.T, np.asarray(m.indices, np.int64).reshape(-1, 3)


@pytest.mark.parametrize("where", ["near", "500m"])
@pytest.mark.parametrize(
    "tilt",
    [
        0.0,
        # Tilted, the bore's rings lie in the tube's end planes only to float rounding, and even the
        # exact (ungrown) difference leaves a few degenerate triangles there -- as in 0.54.1.
        pytest.param(37.0, marks=pytest.mark.xfail(reason="rings in a tilted end plane: float noise")),
    ],
)
def test_a_bent_tube_minus_its_bore_is_watertight(where, tilt):
    p, t = _tube(OFFSETS[where], tilt)
    assert len(t)
    # weld by exact position: no degenerate triangle, every directed edge once and its reverse once
    _, inv = np.unique(p, axis=0, return_inverse=True)
    w = inv.ravel()[t]
    assert not np.any((w[:, 0] == w[:, 1]) | (w[:, 1] == w[:, 2]) | (w[:, 2] == w[:, 0])), "degenerate triangles"
    edges = Counter()
    for a, b, c in w:
        edges.update(((a, b), (b, c), (c, a)))
    assert max(edges.values()) == 1, "an edge shared by more than two triangles"
    assert all(edges.get((v, u), 0) == 1 for u, v in edges), "an open edge"

    noise = 1e-6 if where == "near" else 1e-4  # float32 storage at 500 m
    # nothing behind the start face (x = 0) or past the end face (z = R)
    assert p[:, 0].min() == pytest.approx(0.0, abs=noise)
    assert p[:, 2].max() == pytest.approx(R, abs=noise)
    # the start face is the annulus as modelled: the bore is open and not widened
    start = p[np.abs(p[:, 0]) < max(noise, 1e-9)]
    radii = np.linalg.norm(start[:, 1:], axis=1)
    assert radii.min() == pytest.approx(RI, abs=noise) and radii.max() == pytest.approx(RO, abs=noise)
