"""adacpp.clash on a viewer GLB: members read from the GLB's element tables, hulled and measured.

Two kinds of input:

* a SYNTHETIC GLB written here, so every rule is checked against a known answer -- members keyed by
  element id across material nodes, node transforms applied, the Y-up convention converted, and the
  contacts identical to ``find_convex_contacts`` on the same vertices;
* a REAL viewer GLB (tests/fixtures/clash/glb_case.glb: files/my_test.ifc through the native IFC ->
  GLB stream, meshopt-compressed) and the contacts recorded for it. tools/test_clash_wasm.mjs runs
  the wasm module on the same bytes against the same record, so the browser and the worker are held
  to one answer.
"""

import json
import pathlib
import struct

import numpy as np
import pytest

clash = pytest.importorskip("adacpp.clash")

FIXTURES = pathlib.Path(__file__).parent.parent / "fixtures" / "clash"
CASE = json.loads((FIXTURES / "glb_case.json").read_text(encoding="utf-8"))


# ── a minimal viewer GLB ─────────────────────────────────────────────────────────────────────


def _box(lo, hi):
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    v = [[x, y, z] for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)]
    t = [(0, 2, 1), (1, 2, 3), (4, 5, 6), (5, 7, 6), (0, 1, 4), (1, 5, 4)]
    t += [(2, 6, 3), (3, 6, 7), (0, 4, 2), (2, 4, 6), (1, 3, 5), (3, 7, 5)]
    return np.asarray(v, dtype=np.float32), np.asarray(t, dtype=np.uint32)


def _write_glb(nodes, hierarchy, scene_roots=None) -> bytes:
    """``nodes``: [(node name, {element id: (vertices, triangles)}, node extras like matrix/translation)].
    One mesh per node; each element is a draw range of that node's index buffer."""
    gltf = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "nodes": [],
        "meshes": [],
        "accessors": [],
        "bufferViews": [],
        "buffers": [],
    }
    extras = {"id_hierarchy": {k: [v, "*"] for k, v in hierarchy.items()}}
    blob = bytearray()

    def view(data: bytes) -> int:
        while len(blob) % 4:
            blob.append(0)
        gltf["bufferViews"].append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)})
        blob.extend(data)
        return len(gltf["bufferViews"]) - 1

    for name, elements, node_extra in nodes:
        positions, indices, ranges = [], [], {}
        for eid, (v, t) in elements.items():
            base = sum(len(p) for p in positions)
            ranges[eid] = [len(indices) * 3, len(t) * 3]
            positions.append(v)
            indices.extend((t + base).tolist())
        pos = np.concatenate(positions).astype(np.float32)
        idx = np.asarray(indices, dtype=np.uint32).reshape(-1)
        gltf["accessors"].append(
            {"bufferView": view(pos.tobytes()), "componentType": 5126, "count": len(pos), "type": "VEC3"}
        )
        gltf["accessors"].append(
            {"bufferView": view(idx.tobytes()), "componentType": 5125, "count": len(idx), "type": "SCALAR"}
        )
        gltf["meshes"].append(
            {
                "primitives": [
                    {"attributes": {"POSITION": len(gltf["accessors"]) - 2}, "indices": len(gltf["accessors"]) - 1}
                ]
            }
        )
        gltf["nodes"].append({"name": name, "mesh": len(gltf["meshes"]) - 1, **node_extra})
        extras[f"draw_ranges_{name}"] = ranges
    gltf["scenes"] = [{"nodes": scene_roots or list(range(len(gltf["nodes"]))), "extras": extras}]
    gltf["buffers"] = [{"byteLength": len(blob)}]

    js = json.dumps(gltf).encode()
    js += b" " * (-len(js) % 4)
    blob += b"\0" * (-len(blob) % 4)
    total = 12 + 8 + len(js) + 8 + len(blob)
    return (
        struct.pack("<4sII", b"glTF", 2, total)
        + struct.pack("<I4s", len(js), b"JSON")
        + js
        + struct.pack("<I4s", len(blob), b"BIN\0")
        + bytes(blob)
    )


def _frame_glb():
    """A column (element 1) split over two material nodes, a beam (2) landing on it, and a second
    beam (3) sharing the name "beam" -- in a node translated by +x 2 mm into the first beam."""
    col_bottom = _box((0, 0, 0), (0.2, 0.2, 1.5))
    col_top = _box((0, 0, 1.5), (0.2, 0.2, 3.0))
    beam = _box((0.198, 0.05, 2.5), (2.0, 0.15, 2.7))  # 2 mm into the column
    beam2 = _box((-0.002, 0.05, 2.5), (1.0, 0.15, 2.7))  # moved by the node: x + 2.0 -> 1.998 .. 3.0
    nodes = [
        ("node0", {"1": col_bottom, "2": beam}, {}),
        ("node1", {"1": col_top, "3": beam2}, {"translation": [2.0, 0.0, 0.0]}),
    ]
    return _write_glb(nodes, {"1": "col", "2": "beam", "3": "beam"})


# ── synthetic ────────────────────────────────────────────────────────────────────────────────


def test_members_are_elements_merged_across_material_nodes():
    members = clash.glb_members(_frame_glb())
    assert [(i, n) for i, n, _ in members] == [("1", "col"), ("2", "beam"), ("3", "beam")]
    col = members[0][2]
    # Both halves of the column, but the node-1 half moved by its node's translation.
    assert col.shape == (16, 3)
    assert col[:, 2].min() == 0.0 and col[:, 2].max() == pytest.approx(3.0)
    assert sorted(set(np.round(col[:, 0], 6))) == [0.0, 0.2, 2.0, 2.2]
    beam2 = members[2][2]
    assert beam2[:, 0].min() == pytest.approx(1.998) and beam2[:, 0].max() == pytest.approx(3.0)


def test_glb_contacts_equal_the_same_check_on_the_same_vertices():
    glb = _frame_glb()
    r = clash.find_glb_contacts(glb)
    assert r["members"] == [("1", "col"), ("2", "beam"), ("3", "beam")]
    ref = clash.find_convex_contacts([v for _, _, v in clash.glb_members(glb)])
    assert r["pairs"].tolist() == ref["pairs"].tolist()
    for key in ("near1", "near2", "normal", "penetration_depth", "contact_area"):
        assert np.array_equal(r[key], ref[key]), key
    # The column (its hull spans both halves, x 0 .. 2.2) meets both beams; the beams overlap 2 mm.
    assert r["pairs"].tolist() == [[0, 1], [0, 2], [1, 2]]


def test_a_y_up_glb_comes_back_in_the_z_up_model_frame():
    glb = _frame_glb()
    z = clash.glb_members(glb)
    y = clash.glb_members(glb, up_axis="y")
    for (_, _, vz), (_, _, vy) in zip(z, y):
        # The inverse of the Z-up -> Y-up export rotation: (x, y, z) -> (x, -z, y).
        assert np.allclose(vy, np.column_stack([vz[:, 0], -vz[:, 2], vz[:, 1]]))


def test_a_node_matrix_is_applied_like_trs():
    trs = clash.glb_members(
        _write_glb([("n", {"1": _box((0, 0, 0), (1, 1, 1))}, {"translation": [5, 6, 7]})], {"1": "a"})
    )
    mat = clash.glb_members(
        _write_glb(
            [("n", {"1": _box((0, 0, 0), (1, 1, 1))}, {"matrix": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 5, 6, 7, 1]})],
            {"1": "a"},
        )
    )
    assert np.array_equal(trs[0][2], mat[0][2])
    assert trs[0][2].min(axis=0).tolist() == [5, 6, 7]


@pytest.mark.parametrize(
    "bad, match",
    [(b"not a glb at all", "not a GLB"), (b"glTF" + b"\x02\0\0\0" + b"\0" * 12, "")],
)
def test_bytes_that_are_not_a_glb_raise(bad, match):
    with pytest.raises(ValueError, match=match):
        clash.find_glb_contacts(bad)


def _set_json(data: bytes, fn) -> bytes:
    """A GLB with its JSON chunk edited by ``fn`` (re-padded, lengths fixed up)."""
    (jlen,) = struct.unpack_from("<I", data, 12)
    doc = json.loads(data[20 : 20 + jlen])
    fn(doc)
    js = json.dumps(doc).encode()
    js += b" " * (-len(js) % 4)
    rest = data[20 + jlen :]
    return (
        struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(js) + len(rest))
        + struct.pack("<I4s", len(js), b"JSON")
        + js
        + rest
    )


def _prim(j):
    return j["meshes"][0]["primitives"][0]


def _first_ranges(j):
    return j["scenes"][0]["extras"]["draw_ranges_node0"]


@pytest.mark.parametrize(
    "make, reason",
    [
        (lambda d: b"XXXX" + d[4:], "bad magic"),
        (lambda d: d[:10], "too short"),
        (lambda d: d[:30], "JSON chunk"),
        (lambda d: d[:-10], "BIN chunk"),
        (lambda d: d[:20] + b"{not json" + d[29:], "does not parse"),
        (lambda d: _set_json(d, lambda j: _prim(j).update(indices=99)), "index accessor index 99"),
        (lambda d: _set_json(d, lambda j: j["accessors"][0].update(bufferView=99)), "bufferView index 99"),
        (lambda d: _set_json(d, lambda j: j["bufferViews"][1].update(byteLength=10**6)), "past the end of the BIN"),
        (lambda d: _set_json(d, lambda j: j["accessors"][1].update(count=10**6)), "past its bufferView"),
        (lambda d: _set_json(d, lambda j: j["accessors"][0].update(count=4)), "past the position count"),
        (lambda d: _set_json(d, lambda j: j["accessors"][1].update(componentType=5126)), "componentType"),
        (lambda d: _set_json(d, lambda j: _prim(j).update(mode=6)), "primitive mode 6"),
        (lambda d: _set_json(d, lambda j: _first_ranges(j).update({"1": [0, 10**6]})), "draw range of element 1"),
        (lambda d: _set_json(d, lambda j: j["scenes"][0].pop("extras")), "not a viewer GLB"),
        (lambda d: _set_json(d, lambda j: j["nodes"][0].update(children=[0])), "reached twice"),
        (lambda d: _set_json(d, lambda j: j["nodes"][1].update(translation=[1.0])), "expected structure"),
    ],
    ids=[
        "magic",
        "header",
        "json_cut",
        "bin_cut",
        "bad_json",
        "accessor_oob",
        "view_oob",
        "view_past_bin",
        "accessor_past_view",
        "index_past_positions",
        "float_indices",
        "triangle_fan",
        "range_past_indices",
        "no_element_table",
        "node_cycle",
        "short_translation",
    ],
)
def test_a_malformed_glb_is_an_error_with_a_reason(make, reason):
    """Never a crash and never an empty member list: the same reader, and so the same reasons, as
    ``adacpp.cad.glb_diff``."""
    bad = make(_frame_glb())
    with pytest.raises(ValueError, match=reason):
        clash.glb_members(bad)
    with pytest.raises(ValueError, match=reason):
        clash.find_glb_contacts(bad)


@pytest.mark.parametrize("value", [np.nan, np.inf])
def test_a_vertex_that_is_not_finite_names_its_member(value):
    v, t = _box((1, 0, 0), (2, 1, 1))
    v[4, 1] = value
    glb = _write_glb([("n", {"7": _box((0, 0, 0), (1, 1, 1)), "9": (v, t)}, {})], {"7": "a", "9": "b"})
    with pytest.raises(ValueError, match=r"member 9 \(b\): vertex \d+ is .*expected finite numbers"):
        clash.find_glb_contacts(glb)


def test_a_glb_that_draws_nothing_has_no_members():
    js = b'{"asset":{"version":"2.0"}}'
    js += b" " * (-len(js) % 4)
    empty = struct.pack("<4sII", b"glTF", 2, 20 + len(js)) + struct.pack("<I4s", len(js), b"JSON") + js
    assert clash.glb_members(empty) == []
    assert clash.find_glb_contacts(empty)["members"] == []


@pytest.mark.parametrize("code, component", [("B", 5121), ("H", 5123)])
def test_one_and_two_byte_indices_read_as_the_same_members(code, component):
    """A 1-byte index read as 2 bytes would pair up neighbours into vertices that are not there."""
    box = {"1": _box((0, 0, 0), (1, 1, 1)), "2": _box((0.999, 0, 0), (2, 1, 1))}
    wide = _write_glb([("n", box, {})], {"1": "a", "2": "b"})

    def narrow(j):
        acc = j["accessors"][1]
        view = j["bufferViews"][acc["bufferView"]]
        acc["componentType"] = component
        view["byteLength"] = acc["count"] * struct.calcsize(code)
        return view["byteOffset"], acc["count"]

    (jlen,) = struct.unpack_from("<I", wide, 12)
    doc = json.loads(wide[20 : 20 + jlen])
    off, count = narrow(doc)
    bin_start = 20 + jlen + 8
    idx = struct.unpack_from(f"<{count}I", wide, bin_start + off)
    packed = struct.pack(f"<{count}{code}", *idx)
    data = bytearray(wide)
    data[bin_start + off : bin_start + off + len(packed)] = packed
    small = _set_json(bytes(data), narrow)

    for (i1, n1, v1), (i2, n2, v2) in zip(clash.glb_members(wide), clash.glb_members(small), strict=True):
        assert (i1, n1) == (i2, n2)
        assert np.array_equal(v1, v2)
    assert clash.find_glb_contacts(small)["pairs"].tolist() == [[0, 1]]


def test_a_lines_node_gives_members_their_vertices():
    """Lines are not triangles, but their vertices are still where the element is."""
    glb = _write_glb([("n", {"1": _box((0, 0, 0), (1, 1, 1))}, {})], {"1": "a"})
    lines = _set_json(glb, lambda j: _prim(j).update(mode=1))
    assert np.array_equal(clash.glb_members(lines)[0][2], clash.glb_members(glb)[0][2])


def test_up_axis_is_checked():
    with pytest.raises(ValueError, match="up_axis"):
        clash.glb_members(_frame_glb(), up_axis="x")


# ── the real viewer GLB ──────────────────────────────────────────────────────────────────────


@pytest.mark.parametrize("as_path", [True, False])
def test_real_viewer_glb_matches_its_record(as_path):
    glb = FIXTURES / CASE["glb"]
    r = clash.find_glb_contacts(
        glb if as_path else glb.read_bytes(),
        security_margin=CASE["security_margin"],
        min_contact_area=CASE["min_contact_area"],
        line_contact_thickness=CASE["line_contact_thickness"],
    )
    assert [list(m) for m in r["members"]] == CASE["members"]
    assert r["pairs"].tolist() == [c["pair"] for c in CASE["contacts"]]
    assert r["below_min_area"] == CASE["below_min_area"]
    for q, c in enumerate(CASE["contacts"]):
        for key in ("near1", "near2", "normal"):
            np.testing.assert_allclose(r[key][q], c[key], rtol=0, atol=1e-9)
        assert r["penetration_depth"][q] == pytest.approx(c["penetration_depth"], abs=1e-9)
        assert r["contact_area"][q] == pytest.approx(c["contact_area"], rel=1e-7)
        assert len(r["patches"][q]) == len(c["patches"])
        for got, want in zip(r["patches"][q], c["patches"]):
            np.testing.assert_allclose(got["points1"], np.asarray(want["points1"]).reshape(-1, 3), rtol=0, atol=1e-9)
