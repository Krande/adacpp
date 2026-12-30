"""What cad.stream_step_to_step keeps besides the solids: products and their links, names, colours, ring-shaped
cavities. It used to write every solid as a product of its own under one made-up assembly, or in none.

The files are made here. They are read back with the stream reader and, as a second opinion, with OCCT's XDE reader
through cad.step_bytes_to_glb_bytes, whose GLB has the tree, the names, the placements and the colours.
"""

import json
import math
import re
import struct
from collections import Counter

import numpy as np
import pytest
from test_step_cavities import HEADER, Step, refs, turned

import adacpp

cad = adacpp.cad

RED, GREEN, BLUE = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
AT0 = ((0, 0, 0), (0, 0, 1), (1, 0, 0))
MOVED = ((10, 0, 0), (0, 0, 1), (1, 0, 0))
TURNED = ((0, 20, 5), (1, 0, 0), (0, 1, 0))


class Model(Step):
    """Products with bodies and with other products in them."""

    def __init__(self):
        super().__init__()
        self.origin = self.axis((0, 0, 0))
        self.products, self.styled = {}, []

    def torus(self, at, big, small, inwards):
        """A ring in four faces: cut at x = +-, and into an upper and a lower half."""
        x, y, z = at
        surface = self.add(f"TOROIDAL_SURFACE('',#{self.axis(at)},{big},{small})")
        across, along = {}, {}
        for i, s in enumerate((1, -1)):
            for j, t in enumerate((1, -1)):
                here, up = (x + s * (big + t * small), y, z), (x + s * (big - t * small), y, z)
                circle = self.add(f"CIRCLE('',#{self.axis((x + s * big, y, z), (0, -s, 0), (s, 0, 0))},{small})")
                across[i, j] = self.edge(here, up, circle)
                there = (x - s * (big + t * small), y, z)
                circle = self.add(f"CIRCLE('',#{self.axis(at)},{big + t * small})")
                along[i, j] = self.edge(here, there, circle)
        return [
            self.face(
                surface,
                True,
                [along[i, j], across[1 - i, j], *turned([along[i, 1 - j]]), *turned([across[i, j]])],
                inwards,
            )
            for i in (0, 1)
            for j in (0, 1)
        ]

    def tube(self, at, radius, half, inwards):
        """A ring with a square section: two cylinders and two planes with a hole."""
        x, y, z = at
        rings = {}
        for r in (radius - half, radius + half):
            for h in (z - half, z + half):
                p = (x + r, y, h)
                rings[r, h] = self.edge(p, p, self.add(f"CIRCLE('',#{self.axis((x, y, h))},{r})"))
        faces, (low, high) = [], (z - half, z + half)
        for r, outer in ((radius - half, False), (radius + half, True)):
            seam = self.edge((x + r, y, low), (x + r, y, high))
            loop = [rings[r, low], seam, *turned([rings[r, high]]), *turned([seam])]
            surface = self.add(f"CYLINDRICAL_SURFACE('',#{self.axis(at)},{r})")
            faces.append(self.face(surface, outer, loop if outer else turned(loop), inwards))
        for h, up in ((low, False), (high, True)):
            bounds = []
            for kind, r, along in (("OUTER_BOUND", radius + half, up), ("BOUND", radius - half, not up)):
                edge, way = rings[r, h]
                edge = self.add(f"ORIENTED_EDGE('',*,*,#{edge},.{'FT'[(way == along) != inwards]}.)")
                bounds.append(self.add(f"FACE_{kind}('',#{self.add(f'EDGE_LOOP({chr(39) * 2},(#{edge}))')},.T.)"))
            surface = self.add(f"PLANE('',#{self.axis((x, y, h))})")
            faces.append(self.add(f"ADVANCED_FACE('',{refs(bounds)},#{surface},.{'FT'[up != inwards]}.)"))
        return faces

    def body(self, name="", size=(1, 1, 1), cavities=(), colour=None, faces=()):
        """A box; `faces`: (index, colour) of single faces. Returns the solid."""
        sides = self.box((0, 0, 0), size, False)
        shell = self.add(f"CLOSED_SHELL('',{refs(sides)})")
        if cavities:
            voids = [self.oriented(self.shell(form, inwards=True), "T") for form in cavities]
            solid = self.add(f"BREP_WITH_VOIDS('{name}',#{shell},{refs(voids)})")
        else:
            solid = self.add(f"MANIFOLD_SOLID_BREP('{name}',#{shell})")
        if colour:
            self.paint(solid, colour)
        for side, own in faces:
            self.paint(sides[side], own)
        return solid

    def paint(self, item, colour, line=None):
        """`line`: the colour of the edges, in the same style."""
        rgb = self.add(f"COLOUR_RGB('',{','.join(str(float(x)) for x in colour[:3])})")
        style = self.add(f"FILL_AREA_STYLE('',(#{self.add(f'FILL_AREA_STYLE_COLOUR({chr(39) * 2},#{rgb})')}))")
        styles = [self.add(f"SURFACE_STYLE_FILL_AREA(#{style})")]
        if len(colour) > 3:
            clear = self.add(f"SURFACE_STYLE_TRANSPARENT({1 - colour[3]:.6g})")
            styles.append(self.add(f"SURFACE_STYLE_RENDERING_WITH_PROPERTIES(.NORMAL_SHADING.,#{rgb},(#{clear}))"))
        style = self.add(
            f"SURFACE_STYLE_USAGE(.BOTH.,#{self.add(f'SURFACE_SIDE_STYLE({chr(39) * 2},{refs(styles)})')})"
        )
        assigned = [style]
        if line:
            font = self.add("DRAUGHTING_PRE_DEFINED_CURVE_FONT('continuous')")
            rgb = self.add(f"COLOUR_RGB('',{','.join(str(float(x)) for x in line)})")
            assigned.append(self.add(f"CURVE_STYLE('',#{font},POSITIVE_LENGTH_MEASURE(0.1),#{rgb})"))
        style = self.add(f"PRESENTATION_STYLE_ASSIGNMENT({refs(assigned)})")
        self.styled.append(self.add(f"STYLED_ITEM('',(#{style}),#{item})"))

    def part(self, name, *bodies, uses=(), number=None, note=""):
        """A product with bodies and with uses of others: (product, placement[, name of the use]). Returns it."""
        placed = [(u[0], self.axis(*u[1]), u[2] if len(u) > 2 else "") for u in uses]
        kind = "ADVANCED_BREP_SHAPE" if bodies else "SHAPE"
        items = refs([self.origin, *bodies, *[axis for _, axis, _ in placed]])
        rep = self.add(f"{kind}_REPRESENTATION('',{items},#9)")
        product = self.add(f"PRODUCT('{name if number is None else number}','{name}','{note}',(#3))")
        pd = self.add(f"PRODUCT_DEFINITION('design','',#{self.formation(product)},#4)")
        shape = self.add(f"PRODUCT_DEFINITION_SHAPE('','',#{pd})")
        self.add(f"SHAPE_DEFINITION_REPRESENTATION(#{shape},#{rep})")
        for k, ((child, child_rep), axis, use) in enumerate(placed):
            move = self.add(f"ITEM_DEFINED_TRANSFORMATION('','',#{self.origin},#{axis})")
            relation = self.add(
                f"(REPRESENTATION_RELATIONSHIP('','',#{child_rep},#{rep})REPRESENTATION_RELATIONSHIP_WITH_"
                f"TRANSFORMATION(#{move})SHAPE_REPRESENTATION_RELATIONSHIP())"
            )
            usage = self.add(f"NEXT_ASSEMBLY_USAGE_OCCURRENCE('{k + 1}','{use}','',#{pd},#{child},$)")
            usage = self.add(f"PRODUCT_DEFINITION_SHAPE('','',#{usage})")
            self.add(f"CONTEXT_DEPENDENT_SHAPE_REPRESENTATION(#{relation},#{usage})")
        return pd, rep

    def formation(self, product):
        return self.add(f"PRODUCT_DEFINITION_FORMATION('','',#{product})")

    def write(self, path):
        lines = list(self.lines)
        if self.styled:
            self.add(f"MECHANICAL_DESIGN_GEOMETRIC_PRESENTATION_REPRESENTATION('',{refs(self.styled)},#9)")
        path.write_text(HEADER + "\n".join(self.lines) + "\nENDSEC;\nEND-ISO-10303-21;\n")
        self.lines = lines
        return path


# -- reading -------------------------------------------------------------------------------------------------


def rounded(values, digits=5):
    return tuple(round(float(v), digits) + 0.0 for v in values)


def placements(meta):
    if not meta.transforms:
        return [rounded(np.eye(4).ravel())]
    return [rounded(t) for t in meta.transforms]


def by_stream(path):
    """The occurrences of the solids as the stream reader sees them: the names of the levels, the placement, the
    colour."""
    found = []
    for _, m in cad.StepNgeomStream(str(path)):
        colour = rounded(m.color) if m.has_color else None
        paths = m.instance_paths or [[]]
        for levels, place in zip(paths, placements(m), strict=True):
            found.append((tuple(name for _, name in levels), place, colour))
    return sorted(found, key=repr)


def by_occt(path):
    """The same by OCCT's XDE reader: the names down to each mesh, and its box and colours."""
    data = bytes(cad.step_bytes_to_glb_bytes(path.read_bytes()))
    (size,) = struct.unpack_from("<I", data, 12)
    doc, start = json.loads(data[20 : 20 + size]), 28 + size
    found = []

    def corners(primitive):
        a = doc["accessors"][primitive["attributes"]["POSITION"]]
        view = doc["bufferViews"][a["bufferView"]]
        at = start + view.get("byteOffset", 0) + a.get("byteOffset", 0)
        step = view.get("byteStride", 12)
        return np.array([struct.unpack_from("<3f", data, at + step * i) for i in range(a["count"])])

    def matrix(node):
        m = np.eye(4)
        if "matrix" in node:
            return np.array(node["matrix"], float).reshape(4, 4).T
        x, y, z, w = node.get("rotation", (0, 0, 0, 1))
        m[:3, :3] = [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
        m[:3, :3] *= np.array(node.get("scale", (1, 1, 1)))
        m[:3, 3] = node.get("translation", (0, 0, 0))
        return m

    def walk(index, names, above):
        node = doc["nodes"][index]
        # a use without a name is called after its place in OCCT's own document, "=>[0:1:1:4]"
        here, names = above @ matrix(node), (*names, re.sub(r"^=>\[.*", "=>", node.get("name", "")))
        if "mesh" in node:
            points, colours = [], set()
            for p in doc["meshes"][node["mesh"]]["primitives"]:
                points.append(corners(p) @ here[:3, :3].T + here[:3, 3])
                if "material" in p:
                    pbr = doc["materials"][p["material"]].get("pbrMetallicRoughness", {})
                    colours.add(rounded(pbr.get("baseColorFactor", (1, 1, 1, 1)), 3))
            points = np.concatenate(points)
            found.append((names, rounded(points.min(0), 3), rounded(points.max(0), 3), tuple(sorted(colours))))
        for child in node.get("children", []):
            walk(child, names, here)

    for index in doc["scenes"][0]["nodes"]:
        walk(index, (), np.eye(4))
    return sorted(found, key=repr)


def text_of(path):
    return path.read_text()


def count(path, *types):
    n = Counter(re.findall(r"^#\d+\s*=\s*([A-Z_0-9]+)\(", text_of(path), re.MULTILINE))
    return tuple(n[t] for t in types)


STRUCTURE = ("PRODUCT", "NEXT_ASSEMBLY_USAGE_OCCURRENCE", "CONTEXT_DEPENDENT_SHAPE_REPRESENTATION")


def convert(src, out, **options):
    stats = cad.stream_step_to_step(str(src), str(out), num_threads=options.pop("num_threads", 2), **options)
    assert stats["drop_reasons"] == {}
    assert stats["solids_out"] == stats["solids_in"]
    return stats


def same(src, out):
    """The same tree, names, placements and colours for both readers, and as many records of the structure."""
    assert count(out, *STRUCTURE) == count(src, *STRUCTURE)
    assert by_stream(out) == by_stream(src)
    assert by_occt(out) == by_occt(src)


# -- the models ------------------------------------------------------------------------------------------------


def two_levels(m):
    part = m.part("part", m.body("body", colour=RED))
    group = m.part("group", uses=[(part, MOVED, "use of part")])
    m.part("whole", uses=[(group, TURNED, "use of group")])


def one_level(m):
    m.part("whole", uses=[(m.part("part", m.body("body", colour=(0.2, 0.4, 0.6))), MOVED)])


def shared_body(m):
    part = m.part("part", m.body("body", colour=GREEN))
    m.part("whole", uses=[(part, AT0, "a"), (part, MOVED, "b"), (part, TURNED, "c")])


def shared_in_two_assemblies(m):
    bolt = m.part("bolt", m.body("bolt", colour=BLUE))
    left = m.part("left", uses=[(bolt, MOVED), (bolt, TURNED)])
    right = m.part("right", m.body("plate", (4, 4, 1)), uses=[(bolt, ((1, 1, 1), (0, 0, 1), (1, 0, 0)))])
    m.part("whole", uses=[(left, AT0), (right, MOVED)])


def assembly_used_twice(m):
    part = m.part("part", m.body("body"))
    group = m.part("group", uses=[(part, AT0), (part, MOVED)])
    m.part("whole", uses=[(group, AT0, "first"), (group, TURNED, "second")])


def same_names(m):
    def branch(size, colour):
        return m.part("group", uses=[(m.part("part", m.body("body", size, colour=colour)), MOVED)])

    m.part("whole", uses=[(branch((1, 1, 1), RED), AT0), (branch((2, 2, 2), GREEN), TURNED)])


def several_bodies(m):
    m.part("part", m.body("one", colour=RED), m.body("two", (3, 1, 1), colour=GREEN))


def two_trees(m):
    one_level(m)
    m.part("other", m.body("alone", (2, 1, 1)))


MODELS = {
    f.__name__: f
    for f in (
        two_levels,
        one_level,
        shared_body,
        shared_in_two_assemblies,
        assembly_used_twice,
        same_names,
        several_bodies,
        two_trees,
    )
}


@pytest.fixture
def model(tmp_path):
    def make(build):
        m = Model()
        build(m)
        return m.write(tmp_path / "in.stp")

    return make


@pytest.mark.parametrize("name", MODELS)
def test_tree_names_and_colours(model, tmp_path, name):
    src, out = model(MODELS[name]), tmp_path / "out.stp"
    stats = convert(src, out)
    same(src, out)
    assert stats["not_kept"] == {}
    assert stats["instances_out"] == len(by_stream(src))
    # a body is written once, however often it is used
    assert count(out, "MANIFOLD_SOLID_BREP") == count(src, "MANIFOLD_SOLID_BREP")


@pytest.mark.parametrize("name", MODELS)
def test_three_times(model, tmp_path, name):
    src, files = model(MODELS[name]), [tmp_path / f"{i}.stp" for i in range(3)]
    for a, b in zip([src, *files], files):
        stats = convert(a, b)
        same(src, b)
        assert stats["not_kept"] == {}
    assert len(text_of(files[2])) == pytest.approx(len(text_of(files[0])), rel=0.01)


@pytest.mark.parametrize("name", ["shared_in_two_assemblies", "same_names"])
def test_threads_do_not_matter(model, tmp_path, name):
    src, files = model(MODELS[name]), []
    for threads in (1, 4):
        files.append(tmp_path / f"{threads}.stp")
        convert(src, files[-1], num_threads=threads)
    lines = [sorted(re.sub(r"#\d+", "#", text_of(f)).splitlines()) for f in files]
    assert lines[0] == lines[1]
    same(*files)


# -- colours ---------------------------------------------------------------------------------------------------


def styles(path):
    """The type of each styled item and its colour, read from the records."""
    records = dict(re.findall(r"^#(\d+)\s*=\s*(.*);$", text_of(path), re.MULTILINE))

    def under(i):
        yield records[i]
        for j in re.findall(r"#(\d+)", records[i]):
            yield from under(j)

    found = []
    for body in records.values():
        if m := re.match(r"STYLED_ITEM\('[^']*',\(#(\d+)\),#(\d+)\)", body):
            below = "\n".join(under(m[1]))
            rgb = re.search(r"COLOUR_RGB\('',([^)]*)\)", below)[1].split(",")
            clear = re.search(r"SURFACE_STYLE_TRANSPARENT\(([^)]*)\)", below)
            alpha = 1 - float(clear[1]) if clear else 1.0
            found.append((records[m[2]].split("(")[0], rounded([*map(float, rgb), alpha])))
    return sorted(found)


def test_colour_of_solid_and_faces(model, tmp_path):
    solid, faces = (0.25, 0.5, 0.75), [(0, RED), (3, (0.1, 0.2, 0.3))]
    src = model(lambda m: m.part("part", m.body("body", colour=solid, faces=faces)))
    out = tmp_path / "out.stp"
    convert(src, out)
    assert styles(out) == styles(src)
    assert [kind for kind, _ in styles(out)] == ["ADVANCED_FACE"] * 2 + ["MANIFOLD_SOLID_BREP"]
    same(src, out)


def test_transparent_colour(model, tmp_path):
    src = model(lambda m: m.part("part", m.body("body", colour=(1, 0.5, 0, 0.4), faces=[(1, (0, 0, 1, 0.75))])))
    out = tmp_path / "out.stp"
    convert(src, out)
    assert {c for _, c in styles(out)} == {(1.0, 0.5, 0.0, 0.4), (0.0, 0.0, 1.0, 0.75)}
    assert styles(out) == styles(src)
    same(src, out)
    assert {c[3] for *_, colours in by_occt(out) for c in colours} == {0.4, 0.75}


def test_colour_of_the_surface_and_not_of_the_edges(model, tmp_path):
    def build(m):
        body = m.body("body")
        m.paint(body, RED, line=(0.1, 0.1, 0.1))
        m.part("part", body)

    src, out = model(build), tmp_path / "out.stp"
    assert [colour for *_, colour in by_stream(src)] == [(*RED, 1.0)]
    convert(src, out)
    assert styles(out) == [("MANIFOLD_SOLID_BREP", (*RED, 1.0))]
    assert by_occt(out) == by_occt(src)


def test_a_colour_is_written_once(model, tmp_path):
    def build(m):
        m.part("part", *[m.body(f"b{i}", colour=(RED, GREEN)[i % 2]) for i in range(10)])

    src, out = model(build), tmp_path / "out.stp"
    convert(src, out)
    assert count(out, "STYLED_ITEM", "COLOUR_RGB") == (10, 2)
    assert styles(out) == styles(src)


# -- names -----------------------------------------------------------------------------------------------------

NAMES = {
    "accents": r"\X2\00E900D8\X0\t\X2\00E9\X0" + "\\",
    "beyond_basic_plane": r"a\X4\0001F600\X0\b",
    "backslash": r"a\\b",
    "quotes": "it''s ''it''",
    "empty": "",
    "blanks": "  a  b ",
}


def strings(path, kind, place):
    found = re.findall(rf"^#\d+\s*=\s*{kind}\(((?:'(?:[^']|'')*',?)+)", text_of(path), re.MULTILINE)
    texts = [re.findall(r"'((?:[^']|'')*)'", f)[place] for f in found]
    return sorted(t.replace("\\X0\\\\X2\\", "") for t in texts)  # letters in one run or in several


@pytest.mark.parametrize("name", NAMES.values(), ids=NAMES)
def test_names(model, tmp_path, name):
    def build(m):
        part = m.part(name, m.body(name), number="N-1", note=name)
        m.part("whole", uses=[(part, MOVED, name), (part, AT0, "other")], number="N-2")

    src, out = model(build), tmp_path / "out.stp"
    convert(src, out)
    for kind, places in (
        ("PRODUCT", (0, 1, 2)),
        ("NEXT_ASSEMBLY_USAGE_OCCURRENCE", (0, 1)),
        ("MANIFOLD_SOLID_BREP", (0,)),
    ):
        for place in places:
            assert strings(out, kind, place) == strings(src, kind, place)
    assert by_occt(out) == by_occt(src)


# -- cavities --------------------------------------------------------------------------------------------------

BLOCK = (10, 10, 10)
RING, RING_VOLUME = ("torus", (5, 5, 5), 2.5, 0.5), 2 * math.pi**2 * 2.5 * 0.5**2
TUBE, TUBE_VOLUME = ("tube", (5, 5, 8), 3, 0.5), 2 * math.pi * 3 * 1.0
SMALL, SMALL_VOLUME = ("torus", (5, 5, 5), 1.25, 0.25), 2 * math.pi**2 * 1.25 * 0.25**2
CAVITIES = {
    "ring": ([RING], RING_VOLUME),
    "tube": ([TUBE], TUBE_VOLUME),
    "several": ([RING, TUBE, SMALL], RING_VOLUME + TUBE_VOLUME + SMALL_VOLUME),
}


@pytest.mark.parametrize("place", [None, MOVED, TURNED], ids=["there", "moved", "turned"])
@pytest.mark.parametrize("name", CAVITIES)
def test_ring_shaped_cavities(model, tmp_path, name, place):
    cavities, less = CAVITIES[name]

    def build(m):
        part = m.part("part", m.body("body", BLOCK, cavities, colour=RED))
        if place:
            m.part("whole", uses=[(part, place)])

    src, first, out = model(build), tmp_path / "first.stp", tmp_path / "out.stp"
    convert(src, first)
    convert(first, out)
    shells = ("BREP_WITH_VOIDS", "ORIENTED_CLOSED_SHELL", "CLOSED_SHELL")
    assert count(out, *shells) == (1, len(cavities), 1 + len(cavities))
    (shape,) = {id(s.shape): s.shape for s in cad.read_step_shapes(out.read_bytes(), "M")}.values()
    assert cad.volume(shape) == pytest.approx(1000 - less, rel=1e-5)
    same(src, out)


# -- what is left out ------------------------------------------------------------------------------------------


def test_what_is_left_out_is_counted(model, tmp_path):
    def build(m):
        body = m.body("body", colour=RED)
        part = m.part("part", body)
        empty = m.part("empty")
        m.part("whole", uses=[(part, MOVED), (empty, AT0)])
        m.add(f"PRESENTATION_LAYER_ASSIGNMENT('layer','',(#{body}))")
        m.add(f"PROPERTY_DEFINITION('weight','',#{part[0]})")
        m.paint(m.origin, GREEN)

    src, out = model(build), tmp_path / "out.stp"
    assert convert(src, out)["not_kept"] == {
        "NEXT_ASSEMBLY_USAGE_OCCURRENCE": 1,
        "PRESENTATION_LAYER_ASSIGNMENT": 1,
        "PRODUCT": 1,
        "PROPERTY_DEFINITION": 1,
        "STYLED_ITEM": 1,
    }
    assert by_stream(out) == by_stream(src)


def test_baked_placements_leave_the_structure_out(model, tmp_path, monkeypatch):
    monkeypatch.setenv("ADACPP_STEP_BAKE_INSTANCES", "1")
    src, out = model(shared_body), tmp_path / "out.stp"
    stats = convert(src, out)
    assert stats["instances_out"] == 3
    assert styles(out) == [("MANIFOLD_SOLID_BREP", (0.0, 1.0, 0.0, 1.0))] * 3
    assert stats["not_kept"] == {"NEXT_ASSEMBLY_USAGE_OCCURRENCE": 3, "PRODUCT": 2}


def test_products_linked_in_a_circle(model, tmp_path):
    """Such a file is damaged; the solid is written and the link that closes the circle isn't."""

    def build(m):
        part = m.part("part", m.body("body"))
        a = m.part("a", uses=[(part, MOVED)])
        b = m.part("b", uses=[(a, AT0)])
        move = m.add(f"ITEM_DEFINED_TRANSFORMATION('','',#{m.origin},#{m.origin})")
        relation = m.add(
            f"(REPRESENTATION_RELATIONSHIP('','',#{b[1]},#{a[1]})REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION"
            f"(#{move})SHAPE_REPRESENTATION_RELATIONSHIP())"
        )
        usage = m.add(f"NEXT_ASSEMBLY_USAGE_OCCURRENCE('1','','',#{a[0]},#{b[0]},$)")
        usage = m.add(f"PRODUCT_DEFINITION_SHAPE('','',#{usage})")
        m.add(f"CONTEXT_DEPENDENT_SHAPE_REPRESENTATION(#{relation},#{usage})")

    src, out = model(build), tmp_path / "out.stp"
    stats = convert(src, out)
    assert count(out, *STRUCTURE) == (3, 2, 2)
    assert stats["not_kept"] == {"NEXT_ASSEMBLY_USAGE_OCCURRENCE": 1}


def test_links_between_products_only(model, tmp_path):
    """An assembly that gives no placements: its solids are where they are, and its products are kept."""

    def build(m):
        part = m.part("part", m.body("body", colour=RED))
        for name in ("group", "whole"):
            product = m.add(f"PRODUCT('{name}','{name}','',(#3))")
            pd = m.add(f"PRODUCT_DEFINITION('design','',#{m.formation(product)},#4)")
            m.add(f"NEXT_ASSEMBLY_USAGE_OCCURRENCE('1','in {name}','',#{pd},#{part[0]},$)")
            part = (pd, None)

    src, out = model(build), tmp_path / "out.stp"
    stats = convert(src, out)
    assert by_stream(out) == by_stream(src)
    assert by_stream(out)[0][0] == ("whole", "group", "part")
    assert strings(out, "NEXT_ASSEMBLY_USAGE_OCCURRENCE", 1) == ["in group", "in whole"]
    assert stats["not_kept"] == {}


def test_part_in_another_length_unit(model, tmp_path):
    """A file is written in one unit, that of its first representation: here metres, and one part in millimetres."""

    def build(m):
        m.part("first", m.body("first"))
        part = m.part("part", m.body("body", (500, 1000, 2000), colour=RED))
        m.part("whole", uses=[(part, MOVED, "a"), (part, TURNED, "b")])
        unit = m.add("(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.))")
        context = m.add(
            "(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#8))"
            f"GLOBAL_UNIT_ASSIGNED_CONTEXT((#{unit},#6,#7))REPRESENTATION_CONTEXT('',''))"
        )
        m.lines[part[1] - 10] = m.lines[part[1] - 10].replace(",#9)", f",#{context})")

    src, out = model(build), tmp_path / "out.stp"
    assert convert(src, out)["unit_scale"] == 1.0
    assert count(out, *STRUCTURE) == count(src, *STRUCTURE)
    boxes = [[(names, *box) for names, *box, _ in by_occt(path)] for path in (src, out)]
    assert boxes[0] == boxes[1]
    assert (*boxes[1][1][1:],) == ((10.0, 0.0, -1.0), (10.5, 2.0, 0.0))  # y up in a GLB


def test_placed_extrusion(model, tmp_path):
    """A solid that is no B-rep is placed by its products too. It becomes one, or keeps its form on request."""

    def build(m):
        points = [m.add(f"CARTESIAN_POINT('',({x}.,{y}.))") for x, y in ((0, 0), (2, 0), (2, 1), (0, 1), (0, 0))]
        profile = m.add(f"ARBITRARY_CLOSED_PROFILE_DEF(.AREA.,'',#{m.add(f'POLYLINE({chr(39) * 2},{refs(points)})')})")
        up = m.triple("DIRECTION", (0, 0, 1))
        solid = m.add(f"EXTRUDED_AREA_SOLID('bar',#{profile},#{m.origin},#{up},3.)")
        m.paint(solid, BLUE)
        m.part("whole", uses=[(m.part("part", solid), MOVED, "a")] * 2)

    src, out = model(build), tmp_path / "out.stp"
    for more, kind, other in (
        ({}, "MANIFOLD_SOLID_BREP", "EXTRUDED_AREA_SOLID"),
        ({"native_solids": True}, "EXTRUDED_AREA_SOLID", "MANIFOLD_SOLID_BREP"),
    ):
        convert(src, out, **more)
        assert by_stream(out) == by_stream(src)
        assert count(out, *STRUCTURE, kind, other) == (2, 2, 2, 1, 0)
        assert styles(out) == [(kind, (*BLUE, 1.0))]


def test_solids_in_no_product_stay_small(tmp_path):
    m = Model()
    for i in range(20):
        m.body("", (1, 1, 1 + i))
    src, out = m.write(tmp_path / "in.stp"), tmp_path / "out.stp"
    convert(src, out)
    assert count(out, *STRUCTURE, "STYLED_ITEM") == (20, 0, 0, 0)
    assert "MECHANICAL_DESIGN" not in text_of(out)
