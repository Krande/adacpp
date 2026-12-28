"""The form and the colour of what cad.stream_ifc_to_step writes.

A solid's colour was read and not written, and an extrusion was written as an EXTRUDED_AREA_SOLID, in which OCC finds
no solid, while the counts said that all solids were there. Now one with straight edges only is written as its faces;
what still is a definition is counted in `not_brep`, as its outline is known as a polygon only (`not_exact`).

The files are made here, and measured with OCC. The two in tests/fixtures/brep_writer are also converted by the browser's
module, which has to write the same (tools/test_brep_writer_wasm.mjs).
"""

import hashlib
import itertools
import math
import pathlib
import re

import numpy as np
import pytest
from test_ifc_scaled_items import HEAD, Ifc, convert
from test_ifc_scaled_items import volume as mesh_volume
from test_step_to_step_structure import by_occt

from adacpp import cad

FIXTURES = pathlib.Path(__file__).resolve().parents[1] / "fixtures" / "brep_writer"
RED, GREEN, BLUE = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
CLEAR = (0.2, 0.4, 0.6, 0.25)
DEPTH = 3.0


def numbers(values):
    return ",".join(repr(float(v)) for v in values)


class Model(Ifc):
    """`unit`: metres in a length unit of the file. The sizes given are in metres."""

    def __init__(self, unit=1.0):
        super().__init__()
        self.k = 1.0 / unit
        self.head = HEAD if unit == 1.0 else HEAD.replace(".LENGTHUNIT.,$", ".LENGTHUNIT.,.MILLI.")

    def size(self, *values):
        return numbers(v * self.k for v in values)

    def point(self, *p):
        return self.add(f"IFCCARTESIANPOINT(({self.size(*p)}))")

    def direction(self, *d):
        return self.add(f"IFCDIRECTION(({numbers(d)}))")

    def axis(self, at, z=(0, 0, 1), x=(1, 0, 0)):
        return self.add(f"IFCAXIS2PLACEMENT3D({self.point(*at)},{self.direction(*z)},{self.direction(*x)})")

    def profile(self, kind, *sizes, more=""):
        return self.add(f"IFC{kind}PROFILEDEF(.AREA.,$,$,{self.size(*sizes)}{more})")

    def polygon(self, points):
        p = [self.point(*q) for q in points]
        return self.add(f"IFCARBITRARYCLOSEDPROFILEDEF(.AREA.,$,{self.polyline([*p, p[0]])})")

    def polyline(self, points):
        return self.add(f"IFCPOLYLINE(({','.join(points)}))")

    def extrusion(self, profile, along="#9", depth=DEPTH):
        return self.add(f"IFCEXTRUDEDAREASOLID({profile},#2,{along},{self.size(depth)})")

    def drilled(self, side=2.0, r=0.5, height=1.0):
        """A box about the z axis with a round hole all through it, as seven exact faces."""
        h = side / 2
        corners = [(-h, -h), (h, -h), (h, h), (-h, h)]
        vertex = lambda p: self.add(f"IFCVERTEXPOINT({p})")
        at = {(i, z): self.point(*corners[i], z) for i in range(4) for z in (0, height)}
        v = {key: vertex(p) for key, p in at.items()}

        def line(a, b):
            d = np.subtract((*corners[b[0]], b[1]), (*corners[a[0]], a[1]))
            vector = self.add(f"IFCVECTOR({self.direction(*d / np.linalg.norm(d))},1.)")
            return self.add(f"IFCEDGECURVE({v[a]},{v[b]},{self.add(f'IFCLINE({at[a]},{vector})')},.T.)")

        around = {(i, z): line((i, z), ((i + 1) % 4, z)) for i in range(4) for z in (0, height)}
        up = [line((i, 0), (i, height)) for i in range(4)]
        ends = [vertex(self.point(r, 0, z)) for z in (0, height)]
        rims = []
        for end, z in zip(ends, (0, height)):
            circle = self.add(f"IFCCIRCLE({self.axis((0, 0, z))},{self.size(r)})")
            rims.append(self.add(f"IFCEDGECURVE({end},{end},{circle},.T.)"))
        straight = self.add(f"IFCLINE({self.point(r, 0, 0)},{self.add('IFCVECTOR(#9,1.)')})")
        seam = self.add(f"IFCEDGECURVE({ends[0]},{ends[1]},{straight},.T.)")

        def face(surface, *loops, sense="T"):
            bounds = []
            for loop in loops:
                edges = [self.add(f"IFCORIENTEDEDGE(*,*,{e},.{way}.)") for e, way in loop]
                bounds.append(self.add(f"IFCFACEBOUND({self.add(f'IFCEDGELOOP(({chr(44).join(edges)}))')},.T.)"))
            return self.add(f"IFCADVANCEDFACE(({','.join(bounds)}),{surface},.{sense}.)")

        plane = lambda *axis: self.add(f"IFCPLANE({self.axis(*axis)})")
        faces = [
            face(plane((0, 0, 0), (0, 0, -1)), [(around[i, 0], "F") for i in (3, 2, 1, 0)], [(rims[0], "T")]),
            face(plane((0, 0, height)), [(around[i, height], "T") for i in range(4)], [(rims[1], "F")]),
            face(
                self.add(f"IFCCYLINDRICALSURFACE({self.axis((0, 0, 0))},{self.size(r)})"),
                [(rims[0], "F"), (seam, "T"), (rims[1], "T"), (seam, "F")],
                sense="F",
            ),
        ]
        for i in range(4):
            j = (i + 1) % 4
            along = np.subtract(corners[j], corners[i]) / side
            surface = plane((*corners[i], 0), (along[1], -along[0], 0), (*along, 0))
            faces.append(face(surface, [(around[i, 0], "T"), (up[j], "T"), (around[i, height], "F"), (up[i], "F")]))
        return self.add(f"IFCADVANCEDBREP({self.add(f'IFCCLOSEDSHELL(({chr(44).join(faces)}))')})")

    def paint(self, item, colour):
        rgb = self.add(f"IFCCOLOURRGB($,{numbers(colour[:3])})")
        clear = numbers([1 - colour[3]]) if len(colour) > 3 else "$"
        shading = self.add(f"IFCSURFACESTYLESHADING({rgb},{clear})")
        self.add(f"IFCSTYLEDITEM({item},({self.add(f'IFCSURFACESTYLE($,.BOTH.,({shading}))')}),$)")
        return item

    def part(self, name, *items, at=((0, 0, 0), (0, 0, 1), (1, 0, 0))):
        self.products += 1
        place = self.add(f"IFCLOCALPLACEMENT($,{self.axis(*at)})")
        shape = self.add(f"IFCPRODUCTDEFINITIONSHAPE($,$,({self.shape(*items)}))")
        guid = f"0p{self.products:020d}"
        return self.add(f"IFCBUILDINGELEMENTPROXY('{guid}',$,'{name}',$,$,{place},{shape},$,$)")

    def assembly(self, name, *parts):
        """Under the project, by way of a building."""
        self.add(f"IFCELEMENTASSEMBLY('0a{self.n:020d}',$,'{name}',$,$,$,$,$,$,$)")
        whole = f"#{self.n}"
        self.add(f"IFCRELAGGREGATES('0r{self.n:020d}',$,$,$,{whole},({','.join(parts)}))")
        self.add(f"IFCRELAGGREGATES('0s{self.n:020d}',$,$,$,#7,({whole}))")

    def write(self, path):
        path.write_text(self.head + "".join(self.lines) + "ENDSEC;\nEND-ISO-10303-21;\n")
        return path


# -- sections: how to make one, and its corners in the order of the outline, with those of the hole --------------


def about(w, h):
    return [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]


ELL = [(0, 0), (1, 0), (1, 0.2), (0.2, 0.2), (0.2, 2), (0, 2)]
EYE = [(0.5, -1), (0.5, -0.8), (0.1, -0.8), (0.1, 0.8), (0.5, 0.8), (0.5, 1)]
EYE += [(-x, -y) for x, y in EYE]
SECTIONS = {
    "block": (lambda m: m.add(f"IFCBLOCK(#2,{m.size(1, 2, DEPTH)})"), [(0, 0), (1, 0), (1, 2), (0, 2)], []),
    "rectangle": (lambda m: m.extrusion(m.profile("RECTANGLE", 1, 2)), about(1, 2), []),
    "I": (lambda m: m.extrusion(m.profile("ISHAPE", 1, 2, 0.2, 0.2, more=",$,$,$")), EYE, []),
    "L": (lambda m: m.extrusion(m.polygon(ELL)), ELL, []),
    "L clockwise": (lambda m: m.extrusion(m.polygon(ELL[::-1])), ELL, []),
    "hollow": (
        lambda m: m.extrusion(m.profile("RECTANGLEHOLLOW", 1, 2, 0.1, more=",$,$")),
        about(1, 2),
        about(0.8, 1.8),
    ),
}


def area(points):
    return abs(sum(a[0] * b[1] - b[0] * a[1] for a, b in zip(points, points[1:] + points[:1]))) / 2


def frame(at, z, x):
    z = np.array(z, float) / np.linalg.norm(z)
    x = np.array(x, float) - np.dot(x, z) * z
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z, at])


HERE = ((0, 0, 0), (0, 0, 1), (1, 0, 0))
PLACED, TURNED = ((5, 6, 7), (0, 0, 1), (1, 0, 0)), ((5, 6, 7), (0.6, 0, 0.8), (0, 1, 0))
MOVE = np.array([4.0, 0, 0])
PLACES = {  # the product's place, and the scales and moves of its mapped items
    "placed": (PLACED, []),
    "turned": (TURNED, []),
    "mirrored": (TURNED, [((-1, 1, 1), MOVE)]),
    "mapped twice": (TURNED, [((1, 1, 1), MOVE), ((-1, 1, 1), -MOVE)]),
}


def written(m, tmp_path):
    out = tmp_path / "out.stp"
    stats = cad.stream_ifc_to_step(str(m.write(tmp_path / "in.ifc")), str(out))
    assert (stats["drop_reasons"], stats["shell_notes"]) == ({}, {})
    assert stats["solids_out"] == stats["solids_in"] == m.products
    return stats, out


def solids(path):
    """(number of solids, volume, box, colour) of each part, in metres."""
    found = []
    for s in cad.read_step_shapes(path.read_bytes()):
        assert cad.is_valid(s.shape)
        colour = tuple(round(c, 5) for c in s.color) if s.has_color else None
        found.append((len(cad.solids(s.shape)), cad.volume(s.shape), cad.bbox(s.shape), colour))
    return found


def records(path, kind):
    return len(re.findall(rf"^#\d+={kind}\(", path.read_text(), re.MULTILINE))


@pytest.mark.parametrize("unit", [1.0, 0.001], ids=["m", "mm"])
@pytest.mark.parametrize("place", PLACES)
@pytest.mark.parametrize("section", SECTIONS)
def test_straight_edges(section, place, unit, tmp_path):
    make, outline, hole = SECTIONS[section]
    at, copies = PLACES[place]
    m = Model(unit)
    solid = m.paint(make(m), RED)
    source = m.map(solid) if copies else None
    m.part("part", *([m.mapped(source, scale, move) for scale, move in copies] or [solid]), at=at)
    stats, out = written(m, tmp_path)
    found = solids(out)
    assert [(n, colour) for n, _, _, colour in found] == [(1, RED)] * (len(copies) or 1)
    points = np.array([(*p, z) for p in outline for z in (0, DEPTH)])
    boxes = []
    for scale, move in copies or [((1, 1, 1), np.zeros(3))]:
        f = frame(*at)
        world = (points * scale + move) @ f[:, :3].T + f[:, 3]
        boxes.append([*world.min(0), *world.max(0)])
    for (_, volume, box, _), want in zip(sorted(found, key=lambda s: s[2]), sorted(boxes), strict=True):
        assert volume == pytest.approx((area(outline) - (area(hole) if hole else 0)) * DEPTH, rel=1e-6)
        assert box == pytest.approx(want, abs=1e-5)
    assert (stats["not_brep"], stats["not_kept"]) == ({}, {})


@pytest.mark.parametrize("section", ["L", "hollow"])
@pytest.mark.parametrize("along", [(0, 0, 2.5), (0.6, 0, 0.8), (1.2, 0, 1.6)], ids=str)
def test_the_direction_of_an_extrusion_has_no_length(section, along, tmp_path):
    m = Model()
    _, outline, hole = SECTIONS[section]
    profile = m.polygon(ELL) if section == "L" else m.profile("RECTANGLEHOLLOW", 1, 2, 0.1, more=",$,$")
    m.part("part", m.extrusion(profile, m.direction(*along)))
    _, out = written(m, tmp_path)
    ((n, volume, _, _),) = solids(out)
    height = DEPTH * along[2] / np.linalg.norm(along)
    expected = (area(outline) - (area(hole) if hole else 0)) * height
    assert (n, volume) == (1, pytest.approx(expected, rel=1e-6))
    for fmt in ("glb", "stl"):
        assert mesh_volume(convert(str(tmp_path / "in.ifc"), tmp_path, fmt)) == pytest.approx(expected, rel=1e-5)


STRAIGHT_CURVES = {
    "lines": lambda m, p: f"IFCINDEXEDPOLYCURVE({p},(IFCLINEINDEX((1,2,3)),IFCLINEINDEX((3,4,1))),.F.)",
    "no segments": lambda m, p: f"IFCINDEXEDPOLYCURVE({p},$,.F.)",
}


@pytest.mark.parametrize("curve", STRAIGHT_CURVES)
def test_an_indexed_curve_of_lines(curve, tmp_path):
    m = Model()
    corners = about(1, 2) + ([(-0.5, -1)] if curve == "no segments" else [])
    points = m.add(f"IFCCARTESIANPOINTLIST2D(({','.join(f'({numbers(p)})' for p in corners)}))")
    line = m.add(STRAIGHT_CURVES[curve](m, points))
    m.part("part", m.extrusion(m.add(f"IFCARBITRARYCLOSEDPROFILEDEF(.AREA.,$,{line})")))
    stats, out = written(m, tmp_path)
    assert [s[:2] for s in solids(out)] == [(1, pytest.approx(2 * DEPTH))]
    assert stats["not_brep"] == {}


# -- colours -----------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("unit", [1.0, 0.001], ids=["m", "mm"])
def test_exact_faces(unit, tmp_path):
    m = Model(unit)
    m.part("red", m.paint(m.drilled(), RED))
    m.part("plain", m.drilled(), at=((5, 0, 0), *HERE[1:]))
    stats, out = written(m, tmp_path)
    found = solids(out)
    assert [(n, colour) for n, _, _, colour in found] == [(1, RED), (1, None)]
    assert (stats["not_brep"], stats["not_kept"], stats["faces_out"]) == ({}, {}, 14)
    assert [volume for _, volume, _, _ in found] == pytest.approx([4 - math.pi / 4] * 2, rel=1e-6)


def test_transparency(tmp_path):
    m = Model()
    m.part("faces", m.paint(m.drilled(), CLEAR))
    m.part("block", m.paint(SECTIONS["block"][0](m), CLEAR), at=PLACED)
    _, out = written(m, tmp_path)
    linear = tuple(round(((c + 0.055) / 1.055) ** 2.4, 3) for c in CLEAR[:3])  # as a GLB has it
    assert [c for *_, c in by_occt(out)] == [((*linear, CLEAR[3]),)] * 2
    assert records(out, "SURFACE_STYLE_TRANSPARENT") == 1


def test_a_colour_is_written_once(tmp_path):
    m = Model()
    for i, colour in enumerate((RED, BLUE, RED)):
        solid = m.map(m.paint(m.drilled(), colour))
        m.part(f"p{i}", *[m.mapped(solid, move=(3 * j, 5 * i, 0)) for j in range(2)])
    _, out = written(m, tmp_path)
    assert [s[3] for s in solids(out)] == [RED, RED, BLUE, BLUE, RED, RED]
    assert (records(out, "COLOUR_RGB"), records(out, "PRESENTATION_STYLE_ASSIGNMENT")) == (2, 2)
    assert records(out, "STYLED_ITEM") == 6
    assert records(out, "MECHANICAL_DESIGN_GEOMETRIC_PRESENTATION_REPRESENTATION") == 1


def test_no_colours_no_records(tmp_path):
    m = Model()
    m.part("plain", m.drilled())
    _, out = written(m, tmp_path)
    assert "STYLE" not in out.read_text() and "GEOMETRIC_PRESENTATION" not in out.read_text()


@pytest.mark.parametrize("mapped", [False, True])
def test_a_second_colour_in_a_product_is_counted(mapped, tmp_path):
    """The reader gives one body and one colour for a product."""
    m = Model()
    items = [m.paint(m.brep((3 * i, 0, 0), (3 * i + 1, 1, 1)), c) for i, c in enumerate((RED, GREEN, RED, BLUE))]
    m.part("part", *([m.mapped(m.map(*items))] if mapped else items))
    stats, out = written(m, tmp_path)
    assert stats["not_kept"] == {"IFCSTYLEDITEM": 2}
    assert records(out, "STYLED_ITEM") == records(out, "MANIFOLD_SOLID_BREP") == 4


# -- what stays a definition ---------------------------------------------------------------------------------------


def arc(m):
    points = m.add(f"IFCCARTESIANPOINTLIST2D((({numbers((0, 0))}),({numbers((1, 1))}),({numbers((0, 2))})))")
    line = m.add(f"IFCINDEXEDPOLYCURVE({points},(IFCARCINDEX((1,2,3)),IFCLINEINDEX((3,1))),.F.)")
    return m.add(f"IFCARBITRARYCLOSEDPROFILEDEF(.AREA.,$,{line})")


POLYGON = "extrusion:outline-is-a-polygon"
DEFINITIONS = {
    "round bar": ("EXTRUDED_AREA_SOLID", lambda m: m.extrusion(m.profile("CIRCLE", 0.5))),
    "cylinder": ("EXTRUDED_AREA_SOLID", lambda m: m.add(f"IFCRIGHTCIRCULARCYLINDER(#2,{m.size(2, 0.5)})")),
    "arc": ("EXTRUDED_AREA_SOLID", lambda m: m.extrusion(arc(m))),
    "rounded": ("EXTRUDED_AREA_SOLID", lambda m: m.extrusion(m.profile("ROUNDEDRECTANGLE", 1, 2, 0.1))),
    "fillets": (
        "EXTRUDED_AREA_SOLID",
        lambda m: m.extrusion(m.profile("ISHAPE", 1, 2, 0.2, 0.2, 0.1, more=",$,$")),
    ),
    "fillets that the reader leaves out": (
        "EXTRUDED_AREA_SOLID",
        lambda m: m.extrusion(m.profile("USHAPE", 2, 1, 0.2, 0.2, 0.1, more=",$,$")),
    ),
    "ring": ("REVOLVED_AREA_SOLID", lambda m: m.ring(1, 2, 1, 3.0)),
    "bent bar": ("SWEPT_DISK_SOLID", lambda m: m.disk([(0, 0, 0), (0, 0, 2)], 0.1)),
    "cut": (
        "BOOLEAN_RESULT",
        lambda m: m.difference(m.box((0, 0, 0), (2, 2, 2)), m.box((1, 1, -1), (3, 3, 3))),
    ),
}


@pytest.mark.parametrize("name", DEFINITIONS)
def test_a_definition_is_counted(name, tmp_path):
    kind, make = DEFINITIONS[name]
    m = Model()
    m.part("part", m.paint(make(m), RED))
    m.part("block", SECTIONS["block"][0](m), at=PLACED)
    stats, out = written(m, tmp_path)
    brep = name == "bent bar"  # the reader gives a polygon for its section, and that is written as faces
    assert stats["not_brep"] == ({} if brep else {kind: 1})
    assert stats["not_exact"] == ({POLYGON: 1} if kind == "EXTRUDED_AREA_SOLID" else {})
    assert (kind in out.read_text()) == (not brep)
    assert (records(out, "COLOUR_RGB"), records(out, "STYLED_ITEM")) == (1, 1)


def test_an_outline_that_bounds_nothing_keeps_its_definition(tmp_path):
    m = Model()
    m.part("part", m.extrusion(m.polygon([(0, 0), (1, 0), (2, 0)])))
    stats, out = written(m, tmp_path)
    assert stats["not_brep"] == {"EXTRUDED_AREA_SOLID": 1} and records(out, "EXTRUDED_AREA_SOLID") == 1
    assert stats["not_exact"] == {"extrusion:degenerate-profile": 1}


def test_a_hollow_section_with_a_polygon_for_a_circle_is_counted(tmp_path):
    m = Model()
    m.part("tube", m.extrusion(m.profile("CIRCLEHOLLOW", 0.5, 0.1)))
    m.part("box", SECTIONS["hollow"][0](m), at=PLACED)
    stats, out = written(m, tmp_path)
    assert (stats["not_brep"], stats["not_exact"]) == ({}, {POLYGON: 1})
    assert [n for n, *_ in solids(out)] == [1, 1]


@pytest.mark.parametrize("native", [False, True])
def test_native_solids(native, tmp_path):
    m = Model()
    m.part("part", SECTIONS["L"][0](m))
    out = tmp_path / "out.stp"
    stats = cad.stream_ifc_to_step(str(m.write(tmp_path / "in.ifc")), str(out), native_solids=native)
    assert (stats["not_brep"], stats["not_exact"]) == ({"EXTRUDED_AREA_SOLID": 1} if native else {}, {})
    assert records(out, "EXTRUDED_AREA_SOLID") == native


# -- names -------------------------------------------------------------------------------------------------------


def test_names_and_links(tmp_path):
    m = Model()
    parts = [m.part("frame", SECTIONS["I"][0](m)), m.part("bolt", m.paint(m.drilled(), GREEN), at=PLACED)]
    m.assembly("group", *parts)
    m.part("loose", SECTIONS["block"][0](m), at=TURNED)
    _, out = written(m, tmp_path)
    text = out.read_text()
    assert sorted(re.findall(r"=PRODUCT\('([^']*)'", text)) == ["bolt", "frame", "group", "loose", "p"]
    links = re.findall(r"NEXT_ASSEMBLY_USAGE_OCCURRENCE\('[^']*','([^']*)'", text)
    assert sorted(links) == ["bolt", "frame", "group"]
    found = {next(n for n in reversed(names) if n in ("frame", "bolt", "loose")): c for names, *_, c in by_occt(out)}
    assert found["bolt"] == ((*GREEN, 1.0),) and set(found) == {"frame", "bolt", "loose"}


# -- the same everywhere -------------------------------------------------------------------------------------------


def forms(unit=0.001):
    """One product of every kind above."""
    m = Model(unit)
    parts = []
    makers = [make for make, _, _ in SECTIONS.values()] + [Model.drilled]
    makers += [DEFINITIONS[name][1] for name in ("round bar", "cut", "ring")]
    for i, (make, colour) in enumerate(zip(makers, itertools.cycle((RED, CLEAR, None)))):
        solid = make(m)
        if colour:
            m.paint(solid, colour)
        if i % 2:
            source = m.map(solid)
            items = [m.mapped(source, (1, 1, 1), MOVE), m.mapped(source, (-1, 1, 1), -MOVE)]
        parts.append(m.part(f"p{i}", *(items if i % 2 else [solid]), at=((0, 10 * i, 0), *TURNED[1:])))
    m.assembly("group", *parts[:4])
    return m


def rounded_text(path):
    """What rounding leaves of a 0, 1E-17 or -3E-17, is up to the compiler."""
    zero = re.compile(r"^-(0\.0+)$")
    number = lambda m: zero.sub(r"\1", f"{float(m[0]):.9f}")
    return re.sub(r"-?\d+\.\d*(E[-+]?\d+)?", number, path.read_text())


def expanded(text):
    """The records without their numbers, whose order in an IFC file is up to the compiler as well."""
    own = dict(re.findall(r"^#(\d+)=(.*);$", text, re.MULTILINE))
    known = {}

    def whole(i):
        if i not in known:
            known[i] = hashlib.sha1(re.sub(r"#(\d+)", lambda m: whole(m[1]), own[i]).encode()).hexdigest()
        return known[i]

    return sorted(whole(i) for i in own)


def test_the_files_of_the_browser_test(tmp_path):
    """Written again with tests/fixtures/brep_writer/gen.py, when what is written changes on purpose."""
    source = forms().write(tmp_path / "forms.ifc")
    assert source.read_text() == (FIXTURES / "forms.ifc").read_text()
    cad.stream_ifc_to_step(str(source), str(tmp_path / "forms.step"))
    cad.stream_step_to_ifc(str(FIXTURES / "ring.step"), str(tmp_path / "ring.ifc"), num_threads=1)
    for name, parts in (("forms.step", str.splitlines), ("ring.ifc", expanded)):
        assert parts(rounded_text(tmp_path / name)) == parts(rounded_text(FIXTURES / name)), name
