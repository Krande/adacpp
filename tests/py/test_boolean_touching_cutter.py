"""A cutter that meets its host's faces only to the micrometre removes what it covers, without a sliver.

A snipe is modelled to meet its plate exactly: one face on the plate's end face, its apex the
plate's corner, one corner on the plate's side. Tessellated from their own frames the two meet
only to a few micrometres, and the exact mesh Boolean then kept a sliver micrometres thick that
still ran out to the corner the snipe removes -- the plate's box stayed the uncut one (2 to 19 mm
off). mesh_boolean now cuts with the cutter grown by a modelling tolerance (5e-6 of the host).
"""

import math

import numpy as np
import pytest

cad = pytest.importorskip("adacpp.cad")
from test_exact_meshes import OFFSETS, Ngeom

L, T, D = 0.78, 0.016, 0.42  # strip length, thickness, extrusion depth
SKEW = 2e-6  # the end edge is off square by 2 um over the strip's thickness: export noise
CHAMFER = 0.005  # the snipe takes 5 mm off the top of the end


def _strip_minus_snipe(off, tilt_deg):
    """A strip (local x along its length, y its thickness, z its depth) minus a snipe at its end;
    the frame tilted about z and placed at `off`."""
    g = Ngeom()
    c, s = math.cos(math.radians(tilt_deg)), math.sin(math.radians(tilt_deg))
    ref = (c, s, 0.0)
    host = g.extrusion(g.profile([g.poly_bound([(0, 0), (L, 0), (L + SKEW, T), (0, T)])]), off, (0, 0, 1), ref, D)
    tri = [(L, 0.0), (L, T), (L - CHAMFER, T)]  # its apex (L, T) is the strip's corner, to within SKEW
    lift = tuple(np.asarray(off) - 0.04 * np.array([0, 0, 1]))
    cut = g.extrusion(g.profile([g.poly_bound(tri)]), lift, (0, 0, 1), ref, D + 0.08)
    m = cad.tessellate_stream(g.blob(g.difference(host, cut)), deflection=2.0, angular_deg=10.0)
    p = np.asarray(m.positions, np.float64).reshape(-1, 3) - np.asarray(off)
    # back into the strip's own frame
    R = np.array([[c, s, 0], [-s, c, 0], [0, 0, 1.0]])
    return p @ R.T, np.asarray(m.indices, np.int64).reshape(-1, 3)


def _volume(p, t):
    tri = p[t]
    c = p.mean(axis=0)
    return float(np.einsum("ij,ij->i", tri[:, 0] - c, np.cross(tri[:, 1] - c, tri[:, 2] - c)).sum() / 6.0)


@pytest.mark.parametrize("where", ["near", "500m"])
@pytest.mark.parametrize("tilt", [0.0, 37.0])
def test_a_snipe_meeting_the_corner_leaves_no_sliver(where, tilt):
    p, t = _strip_minus_snipe(OFFSETS[where], tilt)
    assert len(t)
    # nothing of the strip is left beyond the snipe's sloping face: x + (L - CHAMFER... ) line
    # through (L, 0) and (L - CHAMFER, T); a point's excess over it, measured along x
    excess = p[:, 0] - (L - CHAMFER * p[:, 1] / T)
    noise = 1e-5 if where == "near" else 1e-4  # float32 storage at 500 m
    assert excess.max() <= 4 * SKEW + noise, f"a sliver reaches {excess.max() * 1000:.4f} mm past the snipe"
    assert p[:, 0].max() <= L + SKEW + noise
    exact = L * T * D - 0.5 * CHAMFER * T * D
    # float32 vertex storage 500 m out costs ~1e-4 of so thin a strip's volume
    assert _volume(p, t) == pytest.approx(exact, rel=1e-4 if where == "near" else 5e-4)
