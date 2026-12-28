"""A swept or revolved solid with a hole in its profile is meshed with a wall round the hole.

The side walls were built from the profile's first loop only while the end caps left the holes open:
an annulus swept along a path had no inner wall, and a profile with a hole turned all the way round
(no end caps) came out solid.
"""

import math

import numpy as np
import pytest
from ngeom_blob import Ngeom
from test_ifc_sweep_emit import IFC_SHELL, glb_meshes, rect, volume

cad = pytest.importorskip("adacpp.cad")


def open_edges(p, t, tol=1e-5) -> int:
    """Edges not used equally often in both directions, vertices within about `tol` taken as one."""
    ids = np.full(len(p), -1)
    pts = np.empty((0, 3))
    for k, q in enumerate(p):
        near = np.flatnonzero(np.linalg.norm(pts - q, axis=1) < tol)
        if len(near):
            ids[k] = near[0]
        else:
            ids[k] = len(pts)
            pts = np.vstack([pts, q])
    count = {}
    for a, b, c in ids[t]:
        for u, v in ((a, b), (b, c), (c, a)):
            if u != v:
                key = (min(u, v), max(u, v))
                count[key] = count.get(key, 0) + (1 if u < v else -1)
    return sum(abs(n) for n in count.values())


def test_ifc_swept_disk_with_an_inner_radius_is_a_tube(tmp_path):
    ro, ri, length = 0.1, 0.06, 2.1
    ifc = tmp_path / "tube.ifc"
    ifc.write_text(
        IFC_SHELL + f"#20=IFCCARTESIANPOINT((0.,0.,{length}));\n"
        "#21=IFCPOLYLINE((#1,#20));\n"
        f"#22=IFCSWEPTDISKSOLID(#21,{ro},{ri},0.,1.);\n"
        "#23=IFCSHAPEREPRESENTATION(#6,'Body','AdvancedSweptSolid',(#22));\n"
        "#24=IFCPRODUCTDEFINITIONSHAPE($,$,(#23));\n"
        "#25=IFCMEMBER('1aaaaaaaaaaaaaaaaaaaaa',$,'tube',$,$,#11,#24,$,$);\n"
        "ENDSEC;\nEND-ISO-10303-21;\n"
    )
    glb = tmp_path / "tube.glb"
    assert cad.stream_ifc_to_glb(str(ifc), str(glb), meshopt=False) == 1
    ((p, t),) = glb_meshes(glb)
    # a chorded circle is a few percent smaller than the round one
    assert volume(p, t) == pytest.approx(math.pi * (ro**2 - ri**2) * length, rel=0.03)
    assert open_edges(p, t) == 0
    # both walls are there: the inner one faces the axis, the outer one away from it
    a, b, c = (p[t[:, k]] for k in range(3))
    n = np.cross(b - a, c - a)
    # GLB may carry the solid turned y-up: the tube's axis is its longest extent
    ax = int(np.argmax(np.ptp(p, axis=0)))
    side = np.abs(n[:, ax]) < 1e-6 * np.linalg.norm(n, axis=1)
    radial = [k for k in range(3) if k != ax]
    r = np.linalg.norm(a[:, radial], axis=1)
    facing = np.einsum("ij,ij->i", n[:, radial], a[:, radial])
    hole = r < 0.5 * (ro + ri)
    assert (side & hole).any() and (side & ~hole).any()
    assert (facing[side & hole] < 0).all() and (facing[side & ~hole] > 0).all()


@pytest.mark.parametrize("outline_ccw", [True, False])
@pytest.mark.parametrize("hole_ccw", [True, False])
@pytest.mark.parametrize("angle", [math.pi, 2 * math.pi])
def test_revolved_square_with_a_square_hole(angle, hole_ccw, outline_ccw):
    radius = 1.5
    ring = lambda w, ccw: [(x + radius, y) for x, y in rect(w, w)][:: 1 if ccw else -1]
    g = Ngeom()
    prof = g.profile([g.poly_bound(ring(1.0, outline_ccw)), g.poly_bound(ring(0.5, hole_ccw))])
    m = cad.tessellate_stream(g.blob(g.revolve(prof, angle)), deflection=0.001)
    p = np.asarray(m.positions, dtype=np.float64).reshape(-1, 3)
    t = np.asarray(m.indices, dtype=np.int64).reshape(-1, 3)
    assert volume(p, t) == pytest.approx(0.75 * radius * angle, rel=5e-3)
    assert open_edges(p, t) == 0
