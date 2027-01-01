"""glb_diff: identical inputs, one element added, one removed, elements of several materials, nodes with a
placement, and an unknown match mode."""

from __future__ import annotations

import json
import struct

import pytest

from adacpp import cad

glb_diff = getattr(cad, "glb_diff", None)
pytestmark = pytest.mark.skipif(glb_diff is None, reason="glb_diff is native-only")

BASE = [("1", "a", 0.0), ("2", "b", 10.0), ("3", "c", 20.0)]


_INDEX_TYPES = {"B": 5121, "H": 5123, "I": 5125}


def _glb_bytes(elems, *, pos_count_delta=0, idx_slot=1, idx_view_extra=0, index_type="I", meshopt=None, corrupt=False):
    """One mesh node whose draw ranges hold one triangle per (node_id, name, x) element.

    ``index_type``: the struct code of the index component (B 1-byte, H 2-byte, I 4-byte).
    ``meshopt``: an extension name to compress both bufferViews under (positions as ATTRIBUTES,
    indices as an INDICES sequence), ``corrupt`` to overwrite the compressed bytes with junk."""
    pos, idx = [], []
    for _, _, x in elems:
        pos += [x, 0, 0, x + 1, 0, 0, x, 1, 0]
        idx += [len(idx) + k for k in range(3)]
    pos_b = struct.pack(f"<{len(pos)}f", *pos)
    idx_b = struct.pack(f"<{len(idx)}{index_type}", *idx)
    idx_b += b"\0" * (-len(idx_b) % 4)
    views = [
        {"buffer": 0, "byteOffset": 0, "byteLength": len(pos_b)},
        {"buffer": 0, "byteOffset": len(pos_b), "byteLength": len(idx_b) + idx_view_extra},
    ]
    if meshopt:
        enc_p = bytes(cad.meshopt_encode_vertex_buffer(pos_b, len(pos) // 3, 12))
        enc_i = bytes(cad.meshopt_encode_index_sequence(struct.pack(f"<{len(idx)}I", *idx), len(idx), len(pos) // 3))
        if corrupt:
            enc_p, enc_i = b"\xff" * len(enc_p), b"\xff" * len(enc_i)
        i_off = len(enc_p) + (-len(enc_p) % 4)
        for view, enc, off, stride, mode, count in (
            (views[0], enc_p, 0, 12, "ATTRIBUTES", len(pos) // 3),
            (views[1], enc_i, i_off, 4, "INDICES", len(idx)),
        ):
            view["extensions"] = {
                meshopt: {
                    "buffer": 0,
                    "byteOffset": off,
                    "byteLength": len(enc),
                    "byteStride": stride,
                    "mode": mode,
                    "count": count,
                }
            }
        pos_b, idx_b = enc_p + b"\0" * (i_off - len(enc_p)), enc_i
    doc = {
        "asset": {"version": "2.0"},
        "scene": 0,
        "scenes": [
            {
                "nodes": [0],
                "extras": {
                    "id_hierarchy": {i: [n, None] for i, n, _ in elems},
                    "draw_ranges_n0": {i: [3 * k, 3] for k, (i, _, _) in enumerate(elems)},
                },
            }
        ],
        "nodes": [{"name": "n0", "mesh": 0}],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": idx_slot}]}],
        "accessors": [
            {"bufferView": 0, "componentType": 5126, "count": len(pos) // 3 - pos_count_delta, "type": "VEC3"},
            {"bufferView": 1, "componentType": _INDEX_TYPES[index_type], "count": len(idx), "type": "SCALAR"},
        ],
        "bufferViews": views,
        "buffers": [{"byteLength": len(pos_b) + len(idx_b)}],
    }
    js = json.dumps(doc).encode()
    js += b" " * (-len(js) % 4)
    binary = pos_b + idx_b
    binary += b"\0" * (-len(binary) % 4)
    total = 12 + 8 + len(js) + 8 + len(binary)
    return (
        struct.pack("<4sII", b"glTF", 2, total)
        + struct.pack("<I4s", len(js), b"JSON")
        + js
        + struct.pack("<I4s", len(binary), b"BIN\0")
        + binary
    )


def _glb(elems, path, **kw):
    path.write_bytes(_glb_bytes(elems, **kw))
    return str(path)


def _diff(tmp_path, scene, ref, mode="byName"):
    return glb_diff(_glb(scene, tmp_path / "scene.glb"), _glb(ref, tmp_path / "ref.glb"), mode)


def test_identical(tmp_path):
    r = _diff(tmp_path, BASE, BASE)
    assert r["counts"] == {"added": 0, "removed": 0, "modified": 0, "unchanged": 3}
    assert r["added"] == [] and r["removed"] == []


def test_one_added(tmp_path):
    r = _diff(tmp_path, [*BASE, ("4", "d", 30.0)], BASE)
    assert r["counts"] == {"added": 1, "removed": 0, "modified": 0, "unchanged": 3}
    assert r["added"] == ["4"]


def test_one_removed(tmp_path):
    r = _diff(tmp_path, BASE[:2], BASE)
    assert r["counts"] == {"added": 0, "removed": 1, "modified": 0, "unchanged": 2}
    assert r["removed"] == ["3"]
    assert r["overlay"][:4] == b"glTF"


@pytest.mark.parametrize("mode", ["byName", "byGuid", "byCentroid", "byProperty", "nameThenCentroid"])
def test_valid_modes(tmp_path, mode):
    assert _diff(tmp_path, BASE, BASE, mode)["counts"]["added"] == 0


@pytest.mark.parametrize("mode", ["bad", "byname", ""])
def test_unknown_mode_raises(tmp_path, mode):
    with pytest.raises(ValueError, match="byName"):
        _diff(tmp_path, BASE, BASE, mode)


@pytest.mark.parametrize("mode", ["byCentroid", "nameThenCentroid"])
def test_centres_match_by_their_distance(tmp_path, mode):
    """Two centres 2e-6 apart are the same place wherever they lie, and the nearest element is taken.

    The centre of an element here is its x plus a third."""
    third = 1 / 3
    near = glb_diff(
        _glb([("1", "a", 0.005001 - third)], tmp_path / "scene.glb"),
        _glb([("1", "b", 0.004999 - third)], tmp_path / "ref.glb"),
        mode,
        0.01,
    )
    assert near["counts"] == {"added": 0, "removed": 0, "modified": 0, "unchanged": 1}
    nearest = glb_diff(
        _glb([("1", "a", 0.0)], tmp_path / "scene.glb"),
        _glb([("1", "b", 0.3), ("2", "c", 0.1)], tmp_path / "ref.glb"),
        mode,
        1.0,
    )
    assert nearest["removed"] == ["1"]


@pytest.mark.parametrize("mode", ["byName", "byCentroid", "nameThenCentroid"])
@pytest.mark.parametrize("tol", [float("nan"), float("inf"), float("-inf")])
def test_a_tolerance_that_is_not_finite_raises(tmp_path, mode, tol):
    scene, ref = _glb([("1", "a", 0.0)], tmp_path / "scene.glb"), _glb([("1", "b", 70.0)], tmp_path / "ref.glb")
    with pytest.raises(ValueError, match="tolerance"):
        glb_diff(scene, ref, mode, tol)


def test_centres_that_are_not_finite_match_nothing(tmp_path):
    scene = _glb([("1", "a", float("nan")), ("2", "b", 0.0)], tmp_path / "scene.glb")
    ref = _glb([("1", "c", float("nan")), ("2", "d", 0.0)], tmp_path / "ref.glb")
    r = glb_diff(scene, ref, "byCentroid")
    assert r["counts"] == {"added": 1, "removed": 1, "modified": 0, "unchanged": 1}
    assert r["added"] == ["1"] and r["removed"] == ["1"]


def test_elements_that_draw_nothing_match_nothing_by_centre(tmp_path):
    """Two indices are no triangle: such an element has no centre, and isn't taken to be at the origin."""
    glb = _glb(BASE[:1], tmp_path / "nothing.glb")
    data = _set_json(
        (tmp_path / "nothing.glb").read_bytes(),
        lambda j: j["scenes"][0]["extras"]["draw_ranges_n0"].update({"1": [0, 2]}) or j,
    )
    (tmp_path / "nothing.glb").write_bytes(data)
    assert glb_diff(glb, glb, "byCentroid")["counts"] == {"added": 1, "removed": 1, "modified": 0, "unchanged": 0}
    assert glb_diff(glb, glb, "byName")["counts"]["unchanged"] == 1


def _bad(tmp_path, data):
    (tmp_path / "bad.glb").write_bytes(data)
    return str(tmp_path / "bad.glb")


def _good(tmp_path):
    return _glb(BASE, tmp_path / "good.glb")


def _set_json(data: bytes, fn) -> bytes:
    """Rewrite a GLB's JSON chunk (re-padded, chunk and total lengths fixed up)."""
    (jlen,) = struct.unpack_from("<I", data, 12)
    doc = json.loads(data[20 : 20 + jlen])
    js = json.dumps(fn(doc)).encode()
    js += b" " * (-len(js) % 4)
    rest = data[20 + jlen :]
    return (
        struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(js) + len(rest))
        + struct.pack("<I4s", len(js), b"JSON")
        + js
        + rest
    )


def _raw(tmp_path):
    return (tmp_path / "good.glb").read_bytes()


@pytest.mark.parametrize(
    "name, make, reason",
    [
        ("magic", lambda d: b"XXXX" + d[4:], "bad magic"),
        ("header", lambda d: d[:10], "too short"),
        ("json", lambda d: d[:30], "JSON chunk"),
        ("bin", lambda d: d[:-10], "BIN chunk"),
        ("not_object", lambda d: _set_json(d, lambda j: [1, 2]), "not an object"),
        (
            "accessor_oob",
            lambda d: _set_json(d, lambda j: j["meshes"][0]["primitives"][0].update(indices=9) or j),
            "accessor index 9",
        ),
        (
            "view_oob",
            lambda d: _set_json(d, lambda j: j["accessors"][0].update(bufferView=9) or j),
            "bufferView index 9",
        ),
        (
            "view_past_bin",
            lambda d: _set_json(d, lambda j: j["bufferViews"][1].update(byteLength=10**6) or j),
            "past the end of the BIN",
        ),
        (
            "acc_past_view",
            lambda d: _set_json(d, lambda j: j["accessors"][1].update(count=10**6) or j),
            "past its bufferView",
        ),
        ("huge_count", lambda d: _set_json(d, lambda j: j["accessors"][1].update(count=2**62) or j), "overflows"),
        (
            "negative_offset",
            lambda d: _set_json(d, lambda j: j["bufferViews"][0].update(byteOffset=-4) or j),
            "non-negative",
        ),
        (
            "bad_component",
            lambda d: _set_json(d, lambda j: j["accessors"][1].update(componentType=5126) or j),
            "componentType",
        ),
    ],
)
def test_malformed_glb_is_an_error_with_a_reason(tmp_path, name, make, reason):
    good = _good(tmp_path)
    bad = _bad(tmp_path, make(_raw(tmp_path)))
    with pytest.raises((RuntimeError, ValueError), match=reason):
        glb_diff(bad, good, "byName")
    with pytest.raises((RuntimeError, ValueError), match=reason):  # as the reference too
        glb_diff(good, bad, "byName")


def _prim(j):
    return j["meshes"][0]["primitives"][0]


@pytest.mark.parametrize(
    "name, edit, reason",
    [
        ("strip", lambda j: _prim(j).update(mode=5), "primitive mode 5"),
        ("unknown_mode", lambda j: _prim(j).update(mode=11), "unknown primitive mode 11"),
        ("draco", lambda j: _prim(j).update(extensions={"KHR_draco_mesh_compression": {}}), "KHR_draco"),
        ("sparse", lambda j: j["accessors"][0].update(sparse={"count": 1}), "sparse"),
        ("quantized", lambda j: j["accessors"][0].update(componentType=5123), "not float32 VEC3"),
        (
            "range_past_indices",
            lambda j: j["scenes"][0]["extras"]["draw_ranges_n0"].update({"3": [6, 300]}),
            "draw range of element 3",
        ),
        ("no_element_table", lambda j: j["scenes"][0].pop("extras"), "not a viewer GLB"),
    ],
)
def test_what_the_reader_does_not_implement_is_named_not_misread(tmp_path, name, edit, reason):
    good = _good(tmp_path)
    bad = _bad(tmp_path, _set_json(_raw(tmp_path), lambda j: edit(j) and None or j))
    with pytest.raises(RuntimeError, match=reason):
        glb_diff(bad, good, "byName")
    with pytest.raises(RuntimeError, match=reason):
        glb_diff(good, bad, "byName")


@pytest.mark.parametrize(
    "kw",
    [
        {"index_type": "B"},
        {"index_type": "H"},
        {"meshopt": "EXT_meshopt_compression"},
        {"meshopt": "KHR_meshopt_compression"},
    ],
    ids=["u8", "u16", "meshopt_ext", "meshopt_khr"],
)
def test_other_encodings_of_the_same_mesh_diff_as_unchanged(tmp_path, kw):
    """1- and 2-byte indices and meshopt-compressed views read as the same elements: byCentroid only
    pairs them if every index width and compressed view was decoded to the right positions."""
    good = _good(tmp_path)
    other = _glb(BASE, tmp_path / "other.glb", **kw)
    for mode in ("byName", "byCentroid"):
        r = glb_diff(other, good, mode)
        assert r["counts"] == {"added": 0, "removed": 0, "modified": 0, "unchanged": 3}, mode
    moved = _glb([BASE[0], BASE[1], ("3", "c", 21.0)], tmp_path / "moved.glb", **kw)
    assert glb_diff(moved, good, "byCentroid")["counts"]["added"] == 1


@pytest.mark.parametrize("ext", ["EXT_meshopt_compression", "KHR_meshopt_compression"])
def test_corrupt_meshopt_data_is_an_error(tmp_path, ext):
    good = _good(tmp_path)
    bad = _glb(BASE, tmp_path / "bad.glb", meshopt=ext, corrupt=True)
    with pytest.raises(RuntimeError, match="failed to decode"):
        glb_diff(bad, good, "byName")
    with pytest.raises(RuntimeError, match="failed to decode"):
        glb_diff(good, bad, "byName")


def test_one_byte_index_beyond_the_vertex_count(tmp_path):
    good = _good(tmp_path)
    bad = _glb(BASE, tmp_path / "bad.glb", index_type="B", pos_count_delta=4)
    with pytest.raises(RuntimeError, match="position count"):
        glb_diff(bad, good, "byName")


def test_the_error_names_the_file(tmp_path):
    good = _good(tmp_path)
    bad = _bad(tmp_path, _raw(tmp_path)[:-10])
    with pytest.raises(RuntimeError, match=r"bad\.glb: truncated GLB"):
        glb_diff(good, bad, "byName")


def test_a_lines_node_is_elements_without_triangles(tmp_path):
    """Lines are summarised by their vertices, not read as triangle triples: the elements still match
    by name and by centroid, and the removed overlay gets no triangles from them."""
    good = _good(tmp_path)
    lines = _bad(tmp_path, _set_json(_raw(tmp_path), lambda j: _prim(j).update(mode=1) or j))
    assert glb_diff(lines, lines, "byCentroid")["counts"]["unchanged"] == 3
    fewer = tmp_path / "fewer.glb"
    fewer.write_bytes(_set_json(_glb_bytes(BASE[:2]), lambda j: _prim(j).update(mode=1) or j))
    r = glb_diff(str(fewer), lines, "byName")
    assert r["counts"]["removed"] == 1
    (jlen,) = struct.unpack_from("<I", bytes(r["overlay"]), 12)
    overlay = json.loads(bytes(r["overlay"])[20 : 20 + jlen])
    assert overlay["accessors"][0]["count"] == 0
    assert glb_diff(good, good, "byName")["counts"]["unchanged"] == 3


def test_index_beyond_the_vertex_count(tmp_path):
    good = _good(tmp_path)
    bad = _glb(BASE, tmp_path / "bad.glb", pos_count_delta=4)
    with pytest.raises((RuntimeError, ValueError), match="position count"):
        glb_diff(bad, good, "byName")


def test_missing_file(tmp_path):
    good = _good(tmp_path)
    with pytest.raises((RuntimeError, ValueError), match="cannot open"):
        glb_diff(str(tmp_path / "nope.glb"), good, "byName")


def test_empty_valid_glb_is_not_an_error(tmp_path):
    good = _good(tmp_path)
    js = b'{"asset":{"version":"2.0"}}'
    js += b" " * (-len(js) % 4)
    empty = tmp_path / "empty.glb"
    empty.write_bytes(struct.pack("<4sII", b"glTF", 2, 20 + len(js)) + struct.pack("<I4s", len(js), b"JSON") + js)
    r = glb_diff(good, str(empty), "byName")
    assert r["counts"]["added"] == 3


# ── elements of several materials, and nodes with a placement ────────────────────────────────
# tools/test_glb_reader_wasm.mjs checks the same cases, with the same answers, in the browser module.


def _box(x, y=0.0, z=0.0):
    """The 12 triangles (9 floats each) of the unit box at (x, y, z), seen from outside."""
    quads = ((0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5))
    corner = [(x + (c & 1), y + (c >> 1 & 1), z + (c >> 2)) for c in range(8)]
    return [[v for c in t for v in corner[c]] for a, b, c_, d in quads for t in ((a, b, c_), (a, c_, d))]


def _nodes_glb(path, *nodes, roots=None, more=()):
    """A node for each ``(elements {id: triangles}, placement)``, then the nodes ``more`` without a mesh."""
    extras, blob = {"id_hierarchy": {}}, b""
    doc = {"asset": {"version": "2.0"}, "scene": 0, "nodes": [], "meshes": [], "accessors": [], "bufferViews": []}
    for n, (elements, placement) in enumerate(nodes):
        ranges, floats = {}, []
        for i, tris in elements.items():
            ranges[i] = [len(floats) // 3, 3 * len(tris)]
            extras["id_hierarchy"][i] = [f"name {i}", None]
            floats += [v for t in tris for v in t]
        extras[f"draw_ranges_n{n}"] = ranges
        data = struct.pack(f"<{len(floats)}f", *floats)
        doc["nodes"].append({"name": f"n{n}", "mesh": n, **placement})
        doc["meshes"].append({"primitives": [{"attributes": {"POSITION": n}}]})
        doc["accessors"].append({"bufferView": n, "componentType": 5126, "count": len(floats) // 3, "type": "VEC3"})
        doc["bufferViews"].append({"buffer": 0, "byteOffset": len(blob), "byteLength": len(data)})
        blob += data
    doc["nodes"] += more
    doc["scenes"] = [{"nodes": list(range(len(nodes))) if roots is None else roots, "extras": extras}]
    doc["buffers"] = [{"byteLength": len(blob)}]
    js = json.dumps(doc).encode()
    js += b" " * (-len(js) % 4)
    path.write_bytes(
        struct.pack("<4sII", b"glTF", 2, 28 + len(js) + len(blob))
        + struct.pack("<I4s", len(js), b"JSON")
        + js
        + struct.pack("<I4s", len(blob), b"BIN\0")
        + blob
    )
    return str(path)


def _overlay_points(overlay):
    """The points of an overlay, three to a triangle."""
    (jlen,) = struct.unpack_from("<I", overlay, 12)
    count = json.loads(overlay[20 : 20 + jlen])["accessors"][0]["count"]
    flat = struct.unpack_from(f"<{3 * count}f", overlay, 28 + jlen)
    return [flat[i : i + 3] for i in range(0, len(flat), 3)]


def _volume(points):
    """The volume inside closed triangles: negative when they are seen from inside."""
    total = 0.0
    for a, b, c in zip(points[::3], points[1::3], points[2::3]):
        total += a[0] * (b[1] * c[2] - b[2] * c[1])
        total += a[1] * (b[2] * c[0] - b[0] * c[2])
        total += a[2] * (b[0] * c[1] - b[1] * c[0])
    return total / 6


@pytest.mark.parametrize("mode", ["byName", "byGuid", "byCentroid", "byProperty", "nameThenCentroid"])
def test_an_element_of_several_materials_is_one_element(tmp_path, mode):
    box, other = _box(0), {"2": _box(5)}
    one = _nodes_glb(tmp_path / "one.glb", ({"1": box, **other}, {}))
    two = _nodes_glb(tmp_path / "two.glb", ({"1": box[:5], **other}, {}), ({"1": box[5:]}, {}))
    for scene, ref in ((one, two), (two, one), (two, two)):
        r = glb_diff(scene, ref, mode)
        assert r["counts"] == {"added": 0, "removed": 0, "modified": 0, "unchanged": 2}
        assert [i for i, _ in r["ops"]] == ["1", "2"]
    without = _nodes_glb(tmp_path / "without.glb", (other, {}))
    r = glb_diff(without, two, mode)
    assert r["removed"] == ["1"] and r["counts"]["removed"] == 1
    points = _overlay_points(r["overlay"])
    assert len(points) == 36 and _volume(points) == pytest.approx(1)  # all parts
    assert glb_diff(two, without, mode)["added"] == ["1"]


_H = 0.5**0.5
_PLACED = {
    "translation": {"nodes": [({"1": _box(0)}, {"translation": [50, 6, 7]})]},
    "matrix": {"nodes": [({"1": _box(0)}, {"matrix": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 50, 6, 7, 1]})]},
    "turned parent": {
        "nodes": [({"1": _box(0)}, {"translation": [6, -51, 0]})],
        "roots": [1],
        "more": [{"children": [0], "rotation": [0, 0, _H, _H], "translation": [0, 0, 7]}],
    },
    "mirrored": {"nodes": [({"1": _box(0)}, {"translation": [51, 6, 7], "scale": [-1, 1, 1]})]},
    "two parts": {
        "nodes": [({"1": _box(0)[:5]}, {"translation": [50, 6, 7]}), ({"1": _box(50, 6, 7)[5:]}, {})],
    },
}


@pytest.mark.parametrize("case", _PLACED)
def test_elements_are_compared_where_their_nodes_place_them(tmp_path, case):
    kw = dict(_PLACED[case])
    placed = _nodes_glb(tmp_path / "placed.glb", *kw.pop("nodes"), **kw)
    stored = _nodes_glb(tmp_path / "stored.glb", ({"1": _box(50, 6, 7)}, {}))
    origin = _nodes_glb(tmp_path / "origin.glb", ({"1": _box(0)}, {}))
    same = {"added": 0, "removed": 0, "modified": 0, "unchanged": 1}
    assert glb_diff(placed, stored, "byCentroid")["counts"] == same
    assert glb_diff(stored, placed, "byCentroid")["counts"] == same
    r = glb_diff(origin, placed, "byCentroid")
    assert r["added"] == ["1"] and r["removed"] == ["1"]
    points = _overlay_points(r["overlay"])
    assert len(points) == 36 and _volume(points) == pytest.approx(1, abs=1e-3)  # seen from outside
    for k, (lo, hi) in enumerate(((50, 51), (6, 7), (7, 8))):
        assert min(p[k] for p in points) == pytest.approx(lo, abs=1e-4)
        assert max(p[k] for p in points) == pytest.approx(hi, abs=1e-4)


def test_nodes_outside_the_scene_are_compared_as_stored(tmp_path):
    moved = ({"2": _box(5)}, {"translation": [50, 0, 0], "children": [1]})  # a loop, which is never walked
    outside = _nodes_glb(tmp_path / "outside.glb", ({"1": _box(0)}, {}), moved, roots=[0])
    plain = _nodes_glb(tmp_path / "plain.glb", ({"1": _box(0), "2": _box(5)}, {}))
    assert glb_diff(outside, plain, "byCentroid")["counts"]["unchanged"] == 2


@pytest.mark.parametrize(
    "extra, roots, more",
    [
        ({"children": [0]}, [0], ()),
        ({}, [0, 0], ()),
        ({}, [1, 2], ({"children": [0]}, {"children": [0]})),
    ],
    ids=["its own descendant", "twice in the scene", "two parents"],
)
def test_a_node_reached_twice_is_an_error(tmp_path, extra, roots, more):
    bad = _nodes_glb(tmp_path / "bad.glb", ({"1": _box(0)}, extra), roots=roots, more=more)
    with pytest.raises(RuntimeError, match="reached twice"):
        glb_diff(bad, bad, "byName")
