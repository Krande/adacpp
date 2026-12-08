"""ada.topo@1 natively: locator resolution and the topology GLB, on two unit cubes sharing a face.

The contract (adapy's ada.cadit.topo_glb is the reference, the viewer's topo/ref.ts the other
implementation): a cell locator is a point strictly inside, a face locator a point on the face and
optionally its normal (either sign), an edge locator its mid, a vertex locator its point. More than
one match is AMBIGUOUS and is never resolved to the nearest.
"""

import itertools
import json
import struct

import numpy as np
import pytest

cad = pytest.importorskip("adacpp.cad")

# cube 0 = [0,1]^3, cube 1 = [1,2]x[0,1]^2: they share the face x = 1


def _box_topology():
    boxes = [((0, 0, 0), (1, 1, 1)), ((1, 0, 0), (2, 1, 1))]
    verts, faces, edges = {}, {}, {}

    def vid(p):
        return verts.setdefault(tuple(float(x) for x in p), len(verts))

    cells = []
    for ci, (lo, hi) in enumerate(boxes):
        lo, hi = np.asarray(lo, float), np.asarray(hi, float)
        cell_faces = []
        for axis, side in itertools.product(range(3), (0, 1)):
            u, v = [a for a in range(3) if a != axis]
            c = [lo.copy(), lo.copy(), lo.copy(), lo.copy()]
            for k, (du, dv) in enumerate(((0, 0), (1, 0), (1, 1), (0, 1))):
                c[k][axis] = hi[axis] if side else lo[axis]
                c[k][u] = hi[u] if du else lo[u]
                c[k][v] = hi[v] if dv else lo[v]
            key = frozenset(vid(p) for p in c)
            fid = faces.setdefault(key, {"id": len(faces), "cells": [], "corners": c, "axis": axis})["id"]
            faces[key]["cells"].append(ci)
            tris = np.array([[c[0], c[1], c[2]], [c[0], c[2], c[3]]])
            n = np.zeros(3)
            n[axis] = 1.0 if side else -1.0
            if np.dot(np.cross(tris[0, 1] - tris[0, 0], tris[0, 2] - tris[0, 0]), n) < 0:
                tris = tris[:, ::-1]
            cell_faces.append((fid, tris.reshape(-1).tolist()))
            for a, b in zip(c, c[1:] + c[:1]):
                ek = frozenset((vid(a), vid(b)))
                e = edges.setdefault(ek, {"id": len(edges), "faces": [], "polyline": [list(a), list(b)]})
                if fid not in e["faces"]:
                    e["faces"].append(fid)
        cells.append(
            {"point": list((lo + hi) / 2), "centroid": list((lo + hi) / 2), "volume": 1.0, "faces": cell_faces}
        )
    face_list = []
    for f in sorted(faces.values(), key=lambda f: f["id"]):
        n = [0.0, 0.0, 0.0]
        n[f["axis"]] = 1.0
        c = np.mean(f["corners"], axis=0)
        face_list.append(
            {
                "id": f["id"],
                "cells": sorted(f["cells"]),
                "point": list(c),
                "normal": n,
                "edges": sorted(e["id"] for k, e in edges.items() if f["id"] in e["faces"]),
            }
        )
    edge_list = [
        {
            "id": e["id"],
            "faces": sorted(e["faces"]),
            "mid": list(np.mean(e["polyline"], axis=0)),
            "polyline": e["polyline"],
        }
        for e in sorted(edges.values(), key=lambda e: e["id"])
    ]
    vert_list = [{"id": i, "p": list(p)} for p, i in sorted(verts.items(), key=lambda kv: kv[1])]
    return {"cells": cells, "faces": face_list, "edges": edge_list, "vertices": vert_list}


TOPO = _box_topology()
SHARED = next(f["id"] for f in TOPO["faces"] if len(f["cells"]) == 2)


@pytest.fixture(scope="module")
def ix():
    return cad.TopoIndex(TOPO)


def test_topology_shape():
    assert len(TOPO["cells"]) == 2 and len(TOPO["faces"]) == 11 and len(TOPO["edges"]) == 20
    assert len(TOPO["vertices"]) == 12


def test_default_tolerance_is_1e4_of_the_extent(ix):
    assert ix.tolerance == pytest.approx(1e-4 * float(np.linalg.norm([2, 1, 1])))


@pytest.mark.parametrize("p, cell", [((0.5, 0.5, 0.5), 0), ((1.5, 0.2, 0.7), 1), ((0.01, 0.99, 0.5), 0)])
def test_a_point_inside_locates_its_cell(ix, p, cell):
    assert ix.locate("cell", p) == {"status": "ok", "id": cell, "candidates": [cell]}


def test_a_point_outside_every_cell_is_none(ix):
    assert ix.locate("cell", (3.0, 0.5, 0.5)) == {"status": "none", "id": None, "candidates": []}


def test_the_shared_face_is_one_face_from_either_side(ix):
    for normal in ((1, 0, 0), (-1, 0, 0), None):
        assert ix.locate("face", (1.0, 0.3, 0.6), normal=normal) == {
            "status": "ok",
            "id": SHARED,
            "candidates": [SHARED],
        }


def test_a_face_point_on_an_edge_is_ambiguous_never_the_nearest(ix):
    r = ix.locate("face", (1.0, 0.0, 0.5))  # the edge between the shared face and the floors
    assert r["status"] == "ambiguous" and r["id"] is None and len(r["candidates"]) == 3


def test_a_normal_filters_the_faces_at_an_edge(ix):
    r = ix.locate("face", (0.5, 0.0, 1.0), normal=(0, 0, 1))  # cube 0's top/front edge, asking for the top
    assert r["status"] == "ok"
    assert TOPO["faces"][r["id"]]["normal"] == [0.0, 0.0, 1.0]


def test_edges_by_mid_and_ambiguous_at_a_vertex(ix):
    for e in TOPO["edges"]:
        assert ix.locate("edge", e["mid"]) == {"status": "ok", "id": e["id"], "candidates": [e["id"]]}
    r = ix.locate("edge", (1.0, 0.0, 0.0))
    assert r["status"] == "ambiguous" and len(r["candidates"]) == 4


def test_vertices_and_a_missing_point(ix):
    for v in TOPO["vertices"]:
        assert ix.locate("vertex", v["p"])["id"] == v["id"]
    assert ix.locate("vertex", None) == {"status": "none", "id": None, "candidates": []}
    assert ix.locate("vertex", (0.5, 0.5, 0.5))["status"] == "none"


def test_an_unknown_kind_raises(ix):
    with pytest.raises(ValueError):
        ix.locate("solid", (0.5, 0.5, 0.5))


def _glb(path):
    b = path.read_bytes()
    n = struct.unpack("<I", b[12:16])[0]
    j = json.loads(b[20 : 20 + n])
    binc = b[20 + n + 8 :]

    def acc(i):
        a = j["accessors"][i]
        v = j["bufferViews"][a["bufferView"]]
        k = {"SCALAR": 1, "VEC3": 3}[a["type"]]
        dt = np.uint32 if a["componentType"] == 5125 else np.float32
        arr = np.frombuffer(binc, dt, a["count"] * k, v["byteOffset"])
        return arr.reshape(-1, k) if k > 1 else arr

    return j, acc


def test_topology_glb(tmp_path):
    table = {"schema": "ada.topo@1", "build": "x", "units": "m", "cells": [], "faces": [], "edges": [], "vertices": []}
    out = tmp_path / "topo.glb"
    st = cad.write_topo_glb(TOPO, str(out), json.dumps(table))
    assert st == {"cells": 2, "triangles": 24, "face_ranges": 12, "edges": 20, "line_segments": 20}
    j, acc = _glb(out)
    ex = j["scenes"][0]["extras"]
    assert ex["ADA_topology"] == table
    assert ex["id_hierarchy"] == {"0": ["partition", "*"], "1": ["cell:0", "0"], "2": ["cell:1", "0"]}
    assert ex["draw_ranges_node0"] == {"1": [0, 36], "2": [36, 36]}
    # the shared face is drawn under both cells, with ONE face id, each wound outward for its cell
    fr = ex["face_ranges_node0"]
    assert [r[2] for r in fr["1"]].count(SHARED) == 1 and [r[2] for r in fr["2"]].count(SHARED) == 1
    assert [r[3] for r in fr["1"] + fr["2"]] == list(range(12))
    # every edge once, under the lowest cell of its faces; ranges are absolute LINES index units
    er = ex["edge_ranges"]
    assert sorted(r[2] for rs in er.values() for r in rs) == list(range(20))
    assert all(r[1] == 2 for rs in er.values() for r in rs)
    names = [n["name"] for n in j["nodes"]]
    assert names == ["partition", "node0", "edges"]
    modes = [m["primitives"][0]["mode"] for m in j["meshes"]]
    assert modes == [4, 1]
    pos = acc(j["meshes"][0]["primitives"][0]["attributes"]["POSITION"])
    idx = acc(j["meshes"][0]["primitives"][0]["indices"])
    tris = pos[idx].reshape(-1, 3, 3).astype(float)
    vol = np.einsum("ij,ij->i", tris[:, 0], np.cross(tris[:, 1], tris[:, 2])).sum() / 6
    assert vol == pytest.approx(2.0)  # both cells closed and outward: 1 + 1
