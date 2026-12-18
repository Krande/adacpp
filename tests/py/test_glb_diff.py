"""glb_diff: identical inputs, one element added, one removed, and an unknown match mode."""

from __future__ import annotations

import json
import struct

import pytest

from adacpp import cad

glb_diff = getattr(cad, "glb_diff", None)
pytestmark = pytest.mark.skipif(glb_diff is None, reason="glb_diff is native-only")

BASE = [("1", "a", 0.0), ("2", "b", 10.0), ("3", "c", 20.0)]


def _glb_bytes(elems, *, pos_count_delta=0, idx_slot=1, idx_view_extra=0):
    """One mesh node whose draw ranges hold one triangle per (node_id, name, x) element."""
    pos, idx = [], []
    for _, _, x in elems:
        pos += [x, 0, 0, x + 1, 0, 0, x, 1, 0]
        idx += [len(idx) + k for k in range(3)]
    pos_b = struct.pack(f"<{len(pos)}f", *pos)
    idx_b = struct.pack(f"<{len(idx)}I", *idx)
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
            {"bufferView": 1, "componentType": 5125, "count": len(idx), "type": "SCALAR"},
        ],
        "bufferViews": [
            {"buffer": 0, "byteOffset": 0, "byteLength": len(pos_b)},
            {"buffer": 0, "byteOffset": len(pos_b), "byteLength": len(idx_b) + idx_view_extra},
        ],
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
