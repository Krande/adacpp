"""The triangles of a box made from numbers, as a mesh and in a GLB: 12 in all, closed, looking outwards, and the same
ones cad.tessellate gives for a box of that size."""

import base64
import json
import struct
import subprocess
import sys

import numpy as np
import pytest

from adacpp import cad, cadit, visit

# Origin and size, all exact in 32 bits. One lies across zero, one far away, one is thin, one is long.
BOXES = [
    ((0, 0, 0), (1, 1, 1)),
    ((-1, -2, -0.5), (2, 3, 4)),
    ((1000, -2000, 512), (0.5, 0.25, 8)),
    ((3, 4, 5), (10, 20, 0.0078125)),
    ((0, 0, 0), (4096, 1, 1)),
]


def corners(positions, indices):
    """[triangle, corner, axis] in 64 bits; every index has to name a point."""
    positions = np.asarray(positions, dtype=np.float64).reshape(-1, 3)
    indices = np.asarray(indices).reshape(-1, 3)
    assert indices.max() < len(positions)
    return positions[indices]


def triangles(tris):
    """Each triangle as its corners in their order, from the smallest on: a turned list of corners is the same one."""
    out = []
    for tri in tris:
        points = [tuple(p) for p in tri]
        first = points.index(min(points))
        out.append(tuple(points[first:] + points[:first]))
    return sorted(out)


def check_box(tris, origin, size):
    origin, size = np.array(origin, dtype=float), np.array(size, dtype=float)
    assert len(tris) == 12
    points = {tuple(p) for p in tris.reshape(-1, 3)}
    assert points == {tuple(origin + size * [n & 1, n >> 1 & 1, n >> 2 & 1]) for n in range(8)}

    edges = [(tuple(tri[i]), tuple(tri[(i + 1) % 3])) for tri in tris for i in range(3)]
    assert len(set(edges)) == 36, "an edge runs twice in one direction"
    assert {(b, a) for a, b in edges} == set(edges), "an edge has no triangle on its other side"

    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0]) / 2
    outwards = tris.mean(axis=1) - (origin + size / 2)
    assert (np.einsum("ij,ij->i", normals, outwards) > 0).all(), "a triangle looks inwards"
    local = tris - origin
    volume = np.einsum("ij,ij->i", local[:, 0], np.cross(local[:, 1], local[:, 2])).sum() / 6
    assert volume == pytest.approx(size.prod(), rel=1e-9)


def read_glb(path):
    """[(positions, indices)] of the nodes of the scene, and the glTF itself"""
    data = path.read_bytes()
    magic, version, length = struct.unpack_from("<4sII", data)
    assert (magic, version, length) == (b"glTF", 2, len(data))
    size, kind = struct.unpack_from("<I4s", data, 12)
    assert kind == b"JSON"
    gltf = json.loads(data[20 : 20 + size])
    binary = data[28 + size :]

    def values(number, dtype, width):
        accessor = gltf["accessors"][number]
        view = gltf["bufferViews"][accessor["bufferView"]]
        source = gltf["buffers"][view["buffer"]]
        if "uri" in source:
            raw = base64.b64decode(source["uri"].split(",", 1)[1])
        else:
            raw = binary
        start = view.get("byteOffset", 0) + accessor.get("byteOffset", 0)
        return np.frombuffer(raw, dtype, accessor["count"] * width, start), accessor

    out = []
    for node in gltf["scenes"][gltf["scene"]]["nodes"]:
        (primitive,) = gltf["meshes"][gltf["nodes"][node]["mesh"]]["primitives"]
        positions, accessor = values(primitive["attributes"]["POSITION"], "<f4", 3)
        assert accessor["min"] == positions.reshape(-1, 3).min(axis=0).tolist()
        assert accessor["max"] == positions.reshape(-1, 3).max(axis=0).tolist()
        out.append((positions, values(primitive["indices"], "<u4", 1)[0]))
    return out, gltf


@pytest.mark.parametrize("origin, size", BOXES)
def test_a_box_mesh_is_closed_and_looks_outwards(origin, size):
    mesh = visit.get_box_mesh(origin, size)
    check_box(corners(mesh.positions, mesh.indices), origin, size)


@pytest.mark.parametrize("size", [size for _, size in BOXES])
def test_a_box_mesh_has_the_triangles_of_tessellate(size):
    # make_box puts the centre at zero.
    mesh = visit.get_box_mesh([-s / 2 for s in size], size)
    other = cad.tessellate(cad.make_box(*size))
    assert triangles(corners(mesh.positions, mesh.indices)) == triangles(corners(other.positions, other.indices))


def test_boxes_in_a_glb_are_closed_and_look_outwards(tmp_path):
    path = tmp_path / "boxes.glb"
    assert cadit.write_boxes_to_gltf(str(path), [origin for origin, _ in BOXES], [size for _, size in BOXES]) == 0
    meshes, gltf = read_glb(path)
    assert len(meshes) == len(BOXES)
    assert len(gltf["materials"]) == len(BOXES)
    for (positions, indices), (origin, size) in zip(meshes, BOXES):
        check_box(corners(positions, indices), origin, size)


@pytest.mark.parametrize("size", ["nan, 1, 1", "1, nan, 1", "inf, 1, 1"])
def test_a_size_that_is_no_number_comes_to_an_end(size):
    # A process of its own: a call that never returns can't be stopped from within.
    call = f"len(visit.get_box_mesh((0, 0, 0), ({size})).indices)"
    code = f"from math import inf, nan; from adacpp import visit; assert {call} == 0"
    subprocess.run([sys.executable, "-c", code], timeout=60, check=True)
