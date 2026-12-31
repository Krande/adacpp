"""The colours of single faces: an IfcIndexedColourMap on a tessellated face set.

The map wasn't read: the faces came out grey in a GLB and without a STYLED_ITEM in a STEP file, and nothing said so.
Now each face has its colour in both, each colour is there once, and a map that can't be used is counted.

The body is a block of 1 x 2 x 3 with two colours, as triangles and as polygons. Its colours are read back triangle by
triangle, by where the triangle is.
"""

import itertools
import json
import pathlib
import re
import struct
from collections import Counter

import numpy as np
import pytest
from test_ifc_to_step_forms import BLUE, GREEN, RED, Model, numbers

from adacpp import cad

SIZE = np.array([1.0, 2.0, 3.0])
CORNERS = np.array([(x, y, z) for z in (0, 3) for y in (0, 2) for x in (0, 1)], float)
QUADS = [(0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5)]
TRIANGLES = [t for a, b, c, d in QUADS for t in ((a, b, c), (a, c, d))]
KINDS = {"triangles": TRIANGLES, "polygons": QUADS}
# of the block's six sides: at the bottom, the top, the front, the back, the left and the right
SIDES = [1, 1, 1, 2, 2, 2]
MAP = "IFCINDEXEDCOLOURMAP"
every_kind = pytest.mark.parametrize("kind", KINDS)


class Coloured(Model):
    def face_set(self, kind, at=(0, 0, 0)):
        points = ",".join(f"({self.size(*p)})" for p in CORNERS + at)
        points = self.add(f"IFCCARTESIANPOINTLIST3D(({points}))")
        rows = [f"({','.join(str(i + 1) for i in f)})" for f in KINDS[kind]]
        if kind == "triangles":
            return self.add(f"IFCTRIANGULATEDFACESET({points},$,.T.,({','.join(rows)}),$)")
        faces = [self.add(f"IFCINDEXEDPOLYGONALFACE({r})") for r in rows]
        return self.add(f"IFCPOLYGONALFACESET({points},.T.,({','.join(faces)}),$)")

    def colour(self, item, index, colours=(RED, BLUE), opacity="$"):
        rgb = self.add(f"IFCCOLOURRGBLIST(({','.join(f'({numbers(c)})' for c in colours)}))")
        self.add(f"{MAP}({item},{opacity},{rgb},({','.join(str(i) for i in index)}))")
        return item

    def block(self, kind, sides=SIDES, at=(0, 0, 0), **more):
        return self.colour(self.face_set(kind, at), per_face(kind, sides), **more)


def per_face(kind, sides):
    return [s for s in sides for _ in range(len(KINDS[kind]) // 6)]


def side_of(points, lo=(0, 0, 0)):
    """Which of the six sides of a block a triangle is on."""
    points = np.asarray(points) - lo
    for side, (axis, end) in enumerate(((2, 0), (2, 1), (1, 0), (1, 1), (0, 0), (0, 1))):
        if np.allclose(points[:, axis], end * SIZE[axis], atol=1e-5):
            return side
    raise AssertionError(f"not on the block: {points}")


def srgb(c):
    return round(12.92 * c if c <= 0.0031308 else 1.055 * c ** (1 / 2.4) - 0.055, 3)


def glb(path):
    """[(colour, triangles)] of each primitive; colours as in the source."""
    data = pathlib.Path(path).read_bytes()
    n = struct.unpack_from("<I", data, 12)[0]
    doc, rest = json.loads(data[20 : 20 + n]), data[28 + n :]

    def read(i):
        a = doc["accessors"][i]
        view = doc["bufferViews"][a["bufferView"]]
        kind = {5123: np.uint16, 5125: np.uint32, 5126: np.float32}[a["componentType"]]
        width = {"SCALAR": 1, "VEC3": 3}[a["type"]]
        return np.frombuffer(rest, kind, a["count"] * width, view.get("byteOffset", 0) + a.get("byteOffset", 0))

    found = []
    for p in (p for m in doc["meshes"] for p in m["primitives"]):
        *rgb, alpha = doc["materials"][p["material"]]["pbrMetallicRoughness"]["baseColorFactor"]
        points = read(p["attributes"]["POSITION"]).reshape(-1, 3)[read(p["indices"])].reshape(-1, 3, 3)
        found.append(((*(srgb(c) for c in rgb), round(alpha, 3)), points))
    return found


def by_side(parts, lo=(0, 0, 0)):
    """{side: colours} of the triangles of one block."""
    found = {}
    for colour, triangles in parts:
        for t in triangles:
            found.setdefault(side_of(t, lo), set()).add(colour)
    return found


def expected(sides=SIDES, colours=(RED, BLUE), alpha=1.0):
    return {side: {(*colours[i - 1], alpha)} for side, i in enumerate(sides)}


def to_glb(source, out, convert=cad.stream_ifc_to_glb, **more):
    assert convert(str(source), str(out), **{"num_threads": 1, "meshopt": False, **more}) > 0
    return glb(out)


def to_step(source, out):
    stats = cad.stream_ifc_to_step(str(source), str(out))
    assert (stats["drop_reasons"], stats["shell_notes"]) == ({}, {})
    return stats


def kinds_of(path):
    return dict(re.findall(r"^#(\d+)=\s*([A-Z_0-9]+)\(", path.read_text(), re.MULTILINE))


def styled(path):
    """The kind of each item that a STYLED_ITEM names."""
    kinds = kinds_of(path)
    return [kinds[i] for i in re.findall(r"STYLED_ITEM\('color',\(#\d+\),#(\d+)\)", path.read_text())]


def number_of(path, kind):
    return list(kinds_of(path).values()).count(kind)


@every_kind
@pytest.mark.parametrize("unit", [1.0, 0.001], ids=["m", "mm"])
def test_each_face_has_its_colour(kind, unit, tmp_path):
    m = Coloured(unit)
    m.part("part", m.block(kind))
    source, step = m.write(tmp_path / "in.ifc"), tmp_path / "out.stp"
    parts = to_glb(source, tmp_path / "a.glb")
    assert len(parts) == 2  # a primitive for a colour, not for a triangle
    assert sum(len(t) for _, t in parts) == 12
    assert by_side(parts) == expected()
    assert cad.last_stream_ifc_to_glb_report()["not_kept"] == {}

    stats = to_step(source, step)
    assert (stats["solids_out"], stats["not_kept"]) == (1, {})
    faces = len(KINDS[kind])
    assert styled(step) == ["ADVANCED_FACE"] * faces
    assert [number_of(step, k) for k in ("COLOUR_RGB", "MANIFOLD_SOLID_BREP", "CLOSED_SHELL")] == [2, 1, 1]
    assert number_of(step, "EDGE_CURVE") == {"triangles": 18, "polygons": 12}[kind]  # each shared by two faces
    solid, *sides = cad.read_step_shapes(step.read_bytes())  # OCCT lists the coloured faces after the solid
    assert cad.is_valid(solid.shape)
    assert (len(cad.solids(solid.shape)), cad.volume(solid.shape)) == (1, pytest.approx(6.0))
    assert Counter(tuple(s.color) for s in sides) == {RED: faces // 2, BLUE: faces // 2}
    # our own reader has them back
    assert by_side(to_glb(step, tmp_path / "b.glb", cad.stream_step_to_glb)) == expected()
    cad.stream_step_to_glb_st(str(step), str(tmp_path / "c.glb"))  # the browser's way
    assert by_side(glb(tmp_path / "c.glb")) == expected()


@every_kind
def test_opacity_holds_for_all_faces(kind, tmp_path):
    m = Coloured()
    m.part("part", m.block(kind, opacity="0.25"))
    source, step = m.write(tmp_path / "in.ifc"), tmp_path / "out.stp"
    assert by_side(to_glb(source, tmp_path / "a.glb")) == expected(alpha=0.25)
    assert to_step(source, step)["not_kept"] == {}
    assert re.findall(r"SURFACE_STYLE_TRANSPARENT\((.*?)\)", step.read_text()) == ["0.75", "0.75"]
    assert by_side(to_glb(step, tmp_path / "b.glb", cad.stream_step_to_glb)) == expected(alpha=0.25)


@every_kind
def test_the_map_wins_over_the_colour_of_the_item(kind, tmp_path):
    m = Coloured()
    m.part("part", m.paint(m.block(kind), (*GREEN, 0.5)))
    source, step = m.write(tmp_path / "in.ifc"), tmp_path / "out.stp"
    assert by_side(to_glb(source, tmp_path / "a.glb")) == expected()
    assert to_step(source, step)["not_kept"] == {}
    assert set(styled(step)) == {"ADVANCED_FACE"}
    assert number_of(step, "COLOUR_RGB") == 2


def test_the_other_items_keep_theirs(tmp_path):
    m = Coloured()
    m.part("part", m.block("triangles"), m.paint(m.face_set("polygons", (5, 0, 0)), GREEN))
    source, step = m.write(tmp_path / "in.ifc"), tmp_path / "out.stp"
    assert to_step(source, step)["not_kept"] == {}
    for parts in (
        to_glb(source, tmp_path / "a.glb"),
        to_glb(step, tmp_path / "b.glb", cad.stream_step_to_glb),
    ):
        first = [(c, t[t[:, :, 0].max(1) < 2]) for c, t in parts]
        second = [(c, t[t[:, :, 0].max(1) > 2]) for c, t in parts]
        assert by_side(first) == expected()
        assert by_side(second, (5, 0, 0)) == expected([1] * 6, [GREEN])


@every_kind
def test_every_placement_has_them(kind, tmp_path):
    m = Coloured()
    source = m.map(m.block(kind))
    m.part("part", m.mapped(source, move=(4, 0, 0)), m.mapped(source, move=(8, 0, 0)))
    source, step = m.write(tmp_path / "in.ifc"), tmp_path / "out.stp"
    assert to_step(source, step)["not_kept"] == {}
    assert styled(step) == ["ADVANCED_FACE"] * 2 * len(KINDS[kind])
    assert number_of(step, "COLOUR_RGB") == 2
    for parts in (
        to_glb(source, tmp_path / "a.glb"),
        to_glb(step, tmp_path / "b.glb", cad.stream_step_to_glb),
    ):
        for x in (4, 8):
            here = [(c, t[(t[:, :, 0].min(1) >= x - 0.5) & (t[:, :, 0].max(1) < x + 2)]) for c, t in parts]
            assert by_side(here, (x, 0, 0)) == expected()


@every_kind
@pytest.mark.parametrize("alpha", [1.0, 0.25])
def test_one_colour_is_that_of_the_solid(kind, alpha, tmp_path):
    """A map with one colour gives the file that a styled item with it gives."""
    files = []
    for name in ("map", "item"):
        m = Coloured()
        if name == "map":
            item = m.block(kind, [2] * 6, opacity=repr(alpha))
        else:
            item = m.paint(m.face_set(kind), (*BLUE, alpha))
        m.part("part", item)
        source = m.write(tmp_path / f"{name}.ifc")
        to_glb(source, tmp_path / f"{name}.glb")
        assert to_step(source, tmp_path / f"{name}.stp")["not_kept"] == {}
        ((_, meta),) = cad.IfcNgeomStream(str(source))
        assert (meta.has_color, tuple(meta.color)) == (True, (*BLUE, alpha))
        files.append([(tmp_path / f"{name}.{end}").read_bytes() for end in ("glb", "stp")])
    assert files[0] == files[1]
    assert styled(tmp_path / "map.stp") == ["MANIFOLD_SOLID_BREP"]


# why a map can't be used: (its lines after the face set, given the number of faces)
BAD = {
    "face-count": lambda m, item, n: m.colour(item, [1, 2]),
    "index-out-of-range": lambda m, item, n: m.colour(item, [1] * (n - 1) + [3]),
    "index-out-of-range at 0": lambda m, item, n: m.colour(item, [0] + [1] * (n - 1)),
    "no-colours": lambda m, item, n: m.add(f"{MAP}({item},$,$,({','.join('1' * n)}))"),
    "no-colours in the list": lambda m, item, n: m.colour(item, [1] * n, colours=()),
    "no-colours of that number": lambda m, item, n: m.add(f"{MAP}({item},$,#999999,({','.join('1' * n)}))"),
    "not-a-colour": lambda m, item, n: m.colour(item, [1] * n, colours=[(1, 0)]),
    "not-a-number": lambda m, item, n: m.colour(item, ["$"] * n),
    "not-a-number in a colour": lambda m, item, n: m.add(
        f"{MAP}({item},$,{m.add('IFCCOLOURRGBLIST((($,0.,0.)))')},({','.join('1' * n)}))"
    ),
    "not-a-number for the opacity": lambda m, item, n: m.colour(item, [1] * n, opacity=".T."),
    "value-out-of-range": lambda m, item, n: m.colour(item, [1] * n, colours=[(255, 0, 0)]),
    "value-out-of-range of the opacity": lambda m, item, n: m.colour(item, [1] * n, opacity="-1."),
    "no-indices": lambda m, item, n: m.add(f"{MAP}({item},$,{m.add('IFCCOLOURRGBLIST(((1.,0.,0.)))')},$)"),
    "no-face-set": lambda m, item, n: m.add(f"{MAP}($,$,{m.add('IFCCOLOURRGBLIST(((1.,0.,0.)))')},(1))"),
}


@every_kind
@pytest.mark.parametrize("why", BAD)
def test_a_map_that_cannot_be_used(why, kind, tmp_path, capfd):
    """The solid is as without it, and the map is counted."""
    files = []
    counted = {f"{MAP}:{why.split(' ')[0]}": 1}
    for name in ("without", "with"):
        m = Coloured()
        item = m.paint(m.face_set(kind), GREEN)
        m.part("part", item)
        if name == "with":
            BAD[why](m, item, len(KINDS[kind]))
        source = m.write(tmp_path / f"{name}.ifc")
        capfd.readouterr()
        to_glb(source, tmp_path / f"{name}.glb")
        not_kept = counted if name == "with" else {}
        assert cad.last_stream_ifc_to_glb_report()["not_kept"] == not_kept
        assert ("[IFC-NOT-KEPT]" in capfd.readouterr().err) == bool(not_kept)
        assert to_step(source, tmp_path / f"{name}.stp")["not_kept"] == not_kept
        files.append([(tmp_path / f"{name}.{end}").read_bytes() for end in ("glb", "stp")])
    assert files[0] == files[1]


def test_a_second_map_is_counted(tmp_path):
    m = Coloured()
    m.part("part", m.colour(m.block("triangles"), [1] * 12, colours=[GREEN]))
    source = m.write(tmp_path / "in.ifc")
    assert by_side(to_glb(source, tmp_path / "a.glb")) == expected()
    assert to_step(source, tmp_path / "out.stp")["not_kept"] == {f"{MAP}:second-of-a-face-set": 1}


def test_a_cut_body(tmp_path):
    """The STEP file states the cut and keeps the faces of the body; the mesh of the cut has none, which is counted."""
    m = Coloured()
    host = m.part("part", m.paint(m.block("triangles"), GREEN))
    m.opening(host, m.box((0.25, 0.5, -1), (0.75, 1.5, 4)))
    source, step = m.write(tmp_path / "in.ifc"), tmp_path / "out.stp"
    assert {colour for colour, _ in to_glb(source, tmp_path / "a.glb")} == {(*GREEN, 1.0)}
    assert cad.last_stream_ifc_to_glb_report()["not_kept"] == {f"{MAP}:cut-solid": 1}
    assert to_step(source, step)["not_kept"] == {}
    assert styled(step) == ["ADVANCED_FACE"] * 12


def test_a_cut_body_of_one_colour(tmp_path):
    m = Coloured()
    host = m.part("part", m.block("triangles", [2] * 6))
    m.opening(host, m.box((0.25, 0.5, -1), (0.75, 1.5, 4)))
    source, step = m.write(tmp_path / "in.ifc"), tmp_path / "out.stp"
    assert {colour for colour, _ in to_glb(source, tmp_path / "a.glb")} == {(*BLUE, 1.0)}
    assert cad.last_stream_ifc_to_glb_report()["not_kept"] == {}
    assert to_step(source, step)["not_kept"] == {}
    assert len(styled(step)) == 1


def test_the_records_say_that_they_have_no_place_for_them(tmp_path, capfd):
    m = Coloured()
    m.part("part", m.block("triangles"))
    assert len(list(cad.IfcNgeomStream(str(m.write(tmp_path / "in.ifc"))))) == 1
    assert f"1 {MAP}:no-face-colours-in-ngeom" in capfd.readouterr().err


@pytest.mark.parametrize("threads", [1, 3])
def test_beside_a_shell_that_is_split_between_threads(threads, tmp_path):
    """A product of 2,500 faces is resolved in ranges of faces, one of which has the coloured ones."""
    m = Coloured()
    n = 50
    grid = [[m.point(10 + x, y, 0) for y in range(n + 1)] for x in range(n + 1)]
    faces = []
    for x, y in itertools.product(range(n), repeat=2):
        loop = m.add(f"IFCPOLYLOOP(({grid[x][y]},{grid[x + 1][y]},{grid[x + 1][y + 1]},{grid[x][y + 1]}))")
        faces.append(m.add(f"IFCFACE(({m.add(f'IFCFACEOUTERBOUND({loop},.T.)')}))"))
    shell = m.add(f"IFCOPENSHELL(({','.join(faces)}))")
    model = m.add(f"IFCSHELLBASEDSURFACEMODEL(({shell}))")
    m.part("part", m.paint(model, GREEN), m.block("polygons"))
    parts = to_glb(m.write(tmp_path / "in.ifc"), tmp_path / "a.glb", num_threads=threads)
    assert len(parts) == 3
    assert by_side([(c, t) for c, t in parts if c != (*GREEN, 1.0)]) == expected()
    assert sum(len(t) for c, t in parts if c == (*GREEN, 1.0)) == 2 * n * n


@pytest.mark.parametrize("regions", [False, True])
def test_the_regions_of_faces_are_only_there_when_asked_for(regions, tmp_path):
    m = Coloured()
    m.part("part", m.block("polygons"))
    out = tmp_path / "a.glb"
    assert by_side(to_glb(m.write(tmp_path / "in.ifc"), out, face_regions=regions)) == expected()
    assert (b"face_ranges_node" in out.read_bytes()) == regions


def test_as_many_colours_as_faces(tmp_path):
    m = Coloured()
    colours = [(i / 12, 0.5, 1 - i / 12) for i in range(12)]
    m.part("part", m.colour(m.face_set("triangles"), range(1, 13), colours=colours))
    source, step = m.write(tmp_path / "in.ifc"), tmp_path / "out.stp"
    parts = to_glb(source, tmp_path / "a.glb")
    want = {frozenset(map(tuple, CORNERS[list(t)])): c for t, c in zip(TRIANGLES, colours, strict=True)}
    assert len(parts) == 12
    for colour, (triangle,) in parts:
        assert colour[:3] == pytest.approx(want[frozenset(map(tuple, triangle.astype(float)))], abs=2e-3)
    to_step(source, step)
    assert number_of(step, "COLOUR_RGB") == 12
