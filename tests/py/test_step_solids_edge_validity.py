"""write_step_solids (named products, declared unit, header) and analyze_edge_validity.

All geometry is synthetic. The edge-validity defects are built as BREP text (planar faces, line
edges) so each defect is exactly the one the test names.
"""

import math
import re

import pytest

import adacpp

cad = adacpp.cad

# â”€â”€ STEP writer â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€


def _boxes():
    a = cad.build_box([0, 0, 0], [0, 0, 1], [1, 0, 0], 1, 1, 1)  # 1 m^3
    b = cad.build_box([2, 0, 0], [0, 0, 1], [1, 0, 0], 1, 2, 3)  # 6 m^3, reaches x = 3
    return a, b


def _max_coord(text):
    vals = []
    for m in re.finditer(r"CARTESIAN_POINT\('[^']*',\(([^)]*)\)\)", text):
        vals += [abs(float(v)) for v in m.group(1).split(",")]
    return max(vals)


def _products(text):
    return re.findall(r"=\s*PRODUCT\('([^']*)'", text)


def test_write_step_solids_round_trip_names_unit_volume(tmp_path):
    out = tmp_path / "parts.stp"
    cad.write_step_solids(
        list(_boxes()),
        ["part_a", "part_b"],
        str(out),
        file_name="parts model",
        description="two synthetic parts",
        author="tester",
    )
    text = out.read_text()
    assert "FILE_SCHEMA(('AUTOMOTIVE_DESIGN" in text
    assert "FILE_NAME('parts model'" in text
    assert "FILE_DESCRIPTION(('two synthetic parts')" in text
    assert "'tester'" in text
    # One product per solid and no assembly root.
    assert sorted(_products(text)) == ["part_a", "part_b"]
    assert "NEXT_ASSEMBLY_USAGE_OCCURRENCE" not in text
    # Declared metres, metre numbers.
    assert "SI_UNIT($,.METRE.)" in text and ".MILLI." not in text
    assert _max_coord(text) == pytest.approx(3.0)

    shapes = cad.read_step_shapes(out.read_bytes(), "M")
    got = {d.name: cad.volume(d.shape) for d in shapes}
    assert got == {"part_a": pytest.approx(1.0), "part_b": pytest.approx(6.0)}


def test_write_step_solids_mm_scales_geometry(tmp_path):
    out = tmp_path / "parts_mm.stp"
    cad.write_step_solids(list(_boxes()), ["part_a", "part_b"], str(out), unit="mm")
    text = out.read_text()
    assert "SI_UNIT(.MILLI.,.METRE.)" in text
    assert _max_coord(text) == pytest.approx(3000.0)
    assert "FILE_NAME('parts_mm.stp'" in text  # default FILE_NAME is the file's name

    in_m = {d.name: cad.volume(d.shape) for d in cad.read_step_shapes(out.read_bytes(), "M")}
    assert in_m == {"part_a": pytest.approx(1.0), "part_b": pytest.approx(6.0)}
    in_mm = {d.name: cad.volume(d.shape) for d in cad.read_step_shapes(out.read_bytes(), "MM")}
    assert in_mm["part_b"] == pytest.approx(6.0e9)


def test_write_step_solids_assembly_and_colors(tmp_path):
    out = tmp_path / "asm.stp"
    cad.write_step_solids(
        list(_boxes()),
        ["part_a", "part_b"],
        str(out),
        colors=[[0.8, 0.3, 0.1], [0.2, 0.4, 0.6]],
        assembly_name="root",
    )
    text = out.read_text()
    assert sorted(_products(text)) == ["part_a", "part_b", "root"]
    assert "NEXT_ASSEMBLY_USAGE_OCCURRENCE" in text
    assert "COLOUR_RGB" in text


def test_write_step_solids_rejects_bad_input(tmp_path):
    a, b = _boxes()
    with pytest.raises(ValueError):
        cad.write_step_solids([a, b], ["only_one"], str(tmp_path / "x.stp"))
    with pytest.raises(ValueError):
        cad.write_step_solids([a], ["a"], str(tmp_path / "x.stp"), unit="inch")


# â”€â”€ edge validity analysis â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€â”€

_CUBE_V = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
# Outward-facing loops (counter-clockwise seen from outside) with their outward normals.
_CUBE_F = [
    ([0, 3, 2, 1], (0, 0, -1)),
    ([4, 5, 6, 7], (0, 0, 1)),
    ([0, 1, 5, 4], (0, -1, 0)),
    ([3, 7, 6, 2], (0, 1, 0)),
    ([0, 4, 7, 3], (-1, 0, 0)),
    ([1, 2, 6, 5], (1, 0, 0)),
]


def _sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def _unit(a):
    n = math.sqrt(sum(x * x for x in a))
    return tuple(x / n for x in a)


def _cross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0])


def _brep(verts, loops, offset=None, split=(), shell=True):
    """BREP text of planar faces bounded by line edges.

    loops: [(vertex indices, normal)]; a vertex pair met twice is one shared edge, unless the
    pair is in `split`, where its second use gets its own (coincident) edge. offset: {pair:
    vector} moves that edge's 3D line off its vertices and faces.
    """
    offset = {frozenset(k): v for k, v in (offset or {}).items()}
    split = {frozenset(k) for k in split}
    curves, surfaces, shapes = [], [], []  # shapes: (text with {ref:N} placeholders)

    def add(block):
        shapes.append(block)
        return len(shapes)  # 1-based position; BREP refers to it as n - pos + 1

    vpos = [add(f"Ve\n1e-07\n{x} {y} {z}\n0 0\n\n0101101\n*") for x, y, z in verts]
    edges = {}
    fpos = []
    for loop, normal in loops:
        refs = []
        for i, a in enumerate(loop):
            b = loop[(i + 1) % len(loop)]
            key = frozenset((a, b))
            if key in edges and key not in split:
                pos, start = edges[key]
                refs.append(("+" if start == a else "-") + f"{{{pos}}}")
                continue
            pa, pb = verts[a], verts[b]
            d = _sub(pb, pa)
            length = math.sqrt(sum(x * x for x in d))
            o = tuple(p + q for p, q in zip(pa, offset.get(key, (0, 0, 0))))
            curves.append("1 " + " ".join(map(str, o + _unit(d))))
            pos = add(
                f"Ed\n 1e-07 1 1 0\n1  {len(curves)} 0 0 {length}\n0\n\n0101000\n"
                f"+{{{vpos[a]}}} 0 -{{{vpos[b]}}} 0 *"
            )
            edges.setdefault(key, (pos, a))
            refs.append(f"+{{{pos}}}")
        wpos = add("Wi\n\n0101100\n" + " ".join(r + " 0" for r in refs) + " *")
        x = _unit(_sub(verts[loop[1]], verts[loop[0]]))
        y = _cross(normal, x)
        surfaces.append("1 " + " ".join(map(str, verts[loop[0]] + tuple(normal) + x + y)))
        fpos.append(add(f"Fa\n0  1e-07 {len(surfaces)} 0\n\n0101000\n+{{{wpos}}} 0 *"))
    if shell:
        spos = add("Sh\n\n0101100\n" + " ".join(f"+{{{p}}} 0" for p in fpos) + " *")
        add(f"So\n\n1100000\n+{{{spos}}} 0 *")
    n = len(shapes)
    body = "\n".join(re.sub(r"\{(\d+)\}", lambda m: str(n - int(m.group(1)) + 1), s) for s in shapes)
    return (
        "CASCADE Topology V2, (c) Matra-Datavision\nLocations 0\nCurve2ds 0\n"
        f"Curves {len(curves)}\n" + "\n".join(curves) + "\nPolygon3D 0\nPolygonOnTriangulations 0\n"
        f"Surfaces {len(surfaces)}\n" + "\n".join(surfaces) + "\nTriangulations 0\n\n"
        f"TShapes {n}\n{body}\n\n+1 0 \n"
    )


def _analyze(text, **kw):
    reports = cad.analyze_edge_validity(cad.shape_from_brep(text), **kw)
    assert isinstance(reports, list) and all(isinstance(r, dict) for r in reports)
    return reports


def test_edge_validity_clean_cube():
    shape = cad.shape_from_brep(_brep(_CUBE_V, _CUBE_F))
    assert cad.volume(shape) == pytest.approx(1.0)
    (r,) = _analyze(_brep(_CUBE_V, _CUBE_F))
    assert r["kind"] == "solid" and (r["n_faces"], r["n_edges"], r["n_vertices"]) == (6, 12, 8)
    assert r["valid"] and r["check_status"] == {}
    assert r["closed"] and r["odd_edges"] == []
    assert r["max_deviation"] < 1e-9 and r["deviation_over_tolerance"] == []
    assert r["duplicate_edges"] == [] and r["backtracking_loops"] == [] and r["zero_width_faces"] == []
    assert r["short_edges"] == [] and len(r["shortest_edges"]) == 5
    assert all(e["n_faces"] == 2 and e["length"] == pytest.approx(1.0) for e in r["edges"])
    assert r["min_face_width"] == pytest.approx(0.5)  # 2 * area / perimeter of a unit square


def test_edge_validity_offset_edge():
    # The 3D line of edge 0-1 (bottom/front faces) moved 1e-4 below the bottom face's plane.
    (r,) = _analyze(_brep(_CUBE_V, _CUBE_F, offset={(0, 1): (0, 0, -1e-4)}))
    (bad,) = r["deviation_over_tolerance"]
    edge = r["edges"][bad]
    assert edge["max_deviation"] == pytest.approx(1e-4, rel=1e-3)
    assert edge["tolerance"] == pytest.approx(1e-7)
    assert edge["midpoint"] == pytest.approx((0.5, 0.0, -1e-4))
    assert r["max_deviation"] == pytest.approx(1e-4, rel=1e-3)
    assert not r["valid"] and r["check_status"]
    assert r["closed"]  # the topology is still closed


def test_edge_validity_duplicate_edge():
    # Edge 0-1 exists twice: one copy for the bottom face, one for the front face.
    (r,) = _analyze(_brep(_CUBE_V, _CUBE_F, split=[(0, 1)]))
    (dup,) = r["duplicate_edges"]
    assert dup["shared_vertices"] and dup["max_distance"] < 1e-9
    assert sorted(r["odd_edges"]) == sorted(dup["edges"])
    assert not r["closed"]
    assert r["n_edges"] == 13


def test_edge_validity_open_shell():
    (r,) = _analyze(_brep(_CUBE_V, _CUBE_F[:5]))  # no right face
    assert r["kind"] == "solid" and not r["closed"]
    assert len(r["odd_edges"]) == 4 and r["duplicate_edges"] == []


def test_edge_validity_backtracking_spike_same_edge():
    # Unit square 0-1-2-3 with a spike 2 -> 4 -> 2 run along one edge, forward then back.
    verts = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (1.5, 1.5, 0)]
    (r,) = _analyze(_brep(verts, [([0, 1, 2, 4, 2, 3], (0, 0, 1))], shell=False))
    (bt,) = r["backtracking_loops"]
    assert bt["same_edge"] and bt["face"] == 0 and bt["edges"][0] == bt["edges"][1]
    assert r["zero_width_faces"] == []


def test_edge_validity_backtracking_sliver_face():
    # A two-edge loop out and back along coincident lines: zero area, back-tracking, open.
    verts = [(0, 0, 0), (1, 0, 0)]
    (r,) = _analyze(_brep(verts, [([0, 1], (0, 0, 1))], split=[(0, 1)], shell=False))
    (bt,) = r["backtracking_loops"]
    assert not bt["same_edge"] and bt["edges"][0] != bt["edges"][1]
    (zw,) = r["zero_width_faces"]
    assert zw["width"] < 1e-9 and zw["face"] == 0
    assert r["duplicate_edges"] and r["duplicate_edges"][0]["shared_vertices"]


def test_edge_validity_short_edge():
    # A 1 x 5e-7 rectangle: two edges shorter than 10x their 1e-7 tolerance, and a zero-width face.
    verts = [(0, 0, 0), (1, 0, 0), (1, 5e-7, 0), (0, 5e-7, 0)]
    (r,) = _analyze(_brep(verts, [([0, 1, 2, 3], (0, 0, 1))], shell=False), n_shortest=2)
    assert len(r["short_edges"]) == 2
    assert [r["edges"][i]["length"] for i in r["shortest_edges"]] == pytest.approx([5e-7, 5e-7])
    assert r["zero_width_faces"] and r["zero_width_faces"][0]["width"] == pytest.approx(5e-7, rel=1e-3)
