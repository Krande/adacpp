"""Vertex normals and vertex counts of welded meshes whose triangles arrive with shared vertices.

The faces of a B-rep, the result of a boolean and a triangle mesh are indexed before they are welded. The
weld took vertex v for a corner of triangle v // 3, which holds only where every triangle has three
vertices of its own: creases were tested, and normals averaged, over unrelated triangles.
"""

import struct

import numpy as np
import pytest
from ngeom_blob import BOOLEAN_RESULT, EXTRUDED_SOLID, Ngeom

cad = pytest.importorskip("adacpp.cad")

TRI_MESH = 68


def corners(mesh):
    """Per triangle corner: its position, its vertex normal and its triangle's own normal, as (t, 3, 3)."""
    idx = np.asarray(mesh.indices, np.int64).reshape(-1, 3)
    pos = np.asarray(mesh.positions, np.float64).reshape(-1, 3)[idx]
    nrm = np.asarray(mesh.normals, np.float64).reshape(-1, 3)[idx]
    own = np.cross(pos[:, 1] - pos[:, 0], pos[:, 2] - pos[:, 0])
    own /= np.linalg.norm(own, axis=1, keepdims=True)
    return pos, nrm, np.repeat(own[:, None, :], 3, axis=1)


def vertex_count(mesh):
    return len(np.asarray(mesh.positions)) // 3


def through_step(shape, tmp_path, angular_deg):
    path = tmp_path / "solid.stp"
    cad.write_step([shape], ["solid"], [(0.5, 0.5, 0.5)], str(path))
    ((blob, _),) = cad.StepNgeomStream(str(path))
    return cad.tessellate_stream(bytes(blob), angular_deg=angular_deg)


def test_brep_box(tmp_path):
    mesh = through_step(cad.make_box(2.0, 3.0, 4.0), tmp_path, 20.0)
    _, nrm, own = corners(mesh)
    assert len(nrm) == 12
    np.testing.assert_allclose(nrm, own, atol=1e-6)
    assert vertex_count(mesh) == 24  # 8 corners, each in 3 faces


def test_brep_cylinder(tmp_path):
    """The wall is smooth, across its seam too; the rims are sharp."""
    mesh = through_step(cad.make_cylinder(1.0, 5.0), tmp_path, 10.0)
    pos, nrm, own = corners(mesh)
    cap = np.abs(own[..., 2]) > 0.5
    np.testing.assert_allclose(nrm[cap], own[cap], atol=1e-6)
    radial = pos[~cap] * [1, 1, 0]
    radial /= np.linalg.norm(radial, axis=1, keepdims=True)
    assert np.einsum("ij,ij->i", nrm[~cap], radial).min() > np.cos(np.radians(10.0))
    # one vertex per position on the wall and one per position on a cap: two where they meet on a rim
    places = np.column_stack([np.round(pos.reshape(-1, 3), 5) + 0.0, cap.reshape(-1)])
    assert vertex_count(mesh) == len(np.unique(places, axis=0))


def test_boolean():
    """A box less a box along one of its edges: 12 positions, each in 3 planes."""
    g = Ngeom()

    def box(x0, y0, x1, y1, z0, depth):
        section = g.profile([g.poly_bound([(x0, y0), (x1, y0), (x1, y1), (x0, y1)])])
        return g.add(EXTRUDED_SOLID, struct.pack("<ii4d", section, g.placement3((0.0, 0.0, z0)), 0.0, 0.0, 1.0, depth))

    host, cutter = box(0, 0, 2, 2, 0.0, 3.0), box(1, 1, 3, 3, -1.0, 5.0)
    mesh = cad.tessellate_stream(g.blob(g.add(BOOLEAN_RESULT, struct.pack("<iii", 0, host, cutter))))
    if not len(np.asarray(mesh.indices)):
        pytest.skip("built without a mesh boolean")
    pos, nrm, own = corners(mesh)
    np.testing.assert_allclose(nrm, own, atol=1e-5)
    volume = np.einsum("ij,ij->i", pos[:, 0], np.cross(pos[:, 1], pos[:, 2])).sum() / 6
    assert volume == pytest.approx(9.0, rel=1e-4)
    assert vertex_count(mesh) == 36


def test_triangle_mesh_with_unused_vertices():
    """They are dropped, and one far off does not change what counts as the same position."""
    tet = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)]
    points = [(1e7, 0.0, 0.0), *tet, *((0.0, 0.0, 2.0 + k) for k in range(20))]
    triangles = np.array([(0, 2, 1), (0, 1, 3), (1, 2, 3), (0, 3, 2)]) + 1
    g = Ngeom()
    payload = struct.pack("<i", len(points)) + b"".join(struct.pack("<3d", *p) for p in points)
    root = g.add(TRI_MESH, payload + struct.pack(f"<i{triangles.size}i", triangles.size, *triangles.ravel()))
    mesh = cad.tessellate_stream(g.blob(root))
    pos, nrm, own = corners(mesh)
    np.testing.assert_allclose(pos, np.array(points)[triangles], atol=1e-6)
    np.testing.assert_allclose(nrm, own, atol=1e-6)
    assert vertex_count(mesh) == 12
