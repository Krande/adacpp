"""The list of shapes that the native STEP reader tells from the records, against that of read_step_shapes.

Both are given the same Part 21 text, made here of unit cubes: the entries must agree in order, name, colour, number of
solids and faces, and place. A file that the native reader can't tell for sure must be refused with a reason.
"""

import itertools
import re
import subprocess
import sys

import pytest

cad = pytest.importorskip("adacpp.cad")
step_shape_list = pytest.importorskip("adacpp._ada_cpp_ext_impl").cad._step_shape_list  # a hook for these tests

RED, GREEN, BLUE, YELLOW = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0), (1.0, 1.0, 0.0)
SIDES = ((0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5))
ORIGIN = (0, 0, 0)


def numbers(values):
    return ",".join(repr(float(v)) for v in values)


def between(u, v):
    return [b - a for a, b in zip(u, v)]


def cross(u, v):
    return (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])


class Step:
    """The records of a STEP file; every method returns the id of what it wrote."""

    def __init__(self, unit="$"):
        self.records, self.styles = [], []
        self.context = self.make_context(unit)
        application = self.add("APPLICATION_CONTEXT('automotive_design')")
        self.product_context = self.add(f"PRODUCT_CONTEXT('',{application},'mechanical')")
        self.design = self.add(f"PRODUCT_DEFINITION_CONTEXT('part definition',{application},'design')")
        self.origin = self.placement(ORIGIN)

    def add(self, record):
        self.records.append(record)
        return f"#{len(self.records)}"

    def make_context(self, unit):
        length = self.add(f"(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT({unit},.METRE.))")
        angle = self.add("(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.))")
        solid_angle = self.add("(NAMED_UNIT(*)SI_UNIT($,.STERADIAN.)SOLID_ANGLE_UNIT())")
        return self.add(
            "(GEOMETRIC_REPRESENTATION_CONTEXT(3)"
            f"GLOBAL_UNIT_ASSIGNED_CONTEXT(({length},{angle},{solid_angle}))REPRESENTATION_CONTEXT('',''))"
        )

    def placement(self, at, z=(0, 0, 1), x=(1, 0, 0)):
        point = self.add(f"CARTESIAN_POINT('',({numbers(at)}))")
        z, x = (self.add(f"DIRECTION('',({numbers(d)}))") for d in (z, x))
        return self.add(f"AXIS2_PLACEMENT_3D('',{point},{z},{x})")

    def faces(self, x0, sides=SIDES):
        """Faces of the unit cube at x0, sharing their edges."""
        xyz = [(x0 + (i & 1), i >> 1 & 1, i >> 2 & 1) for i in range(8)]
        points = [self.add(f"CARTESIAN_POINT('',({numbers(p)}))") for p in xyz]
        vertices = [self.add(f"VERTEX_POINT('',{p})") for p in points]
        edges = {}

        def oriented_edge(i, j):
            if (j, i) in edges:
                return self.add(f"ORIENTED_EDGE('',*,*,{edges[j, i]},.F.)")
            direction = self.add(f"DIRECTION('',({numbers(between(xyz[i], xyz[j]))}))")
            line = self.add(f"LINE('',{points[i]},{self.add(f'''VECTOR('',{direction},1.)''')})")
            edges[i, j] = self.add(f"EDGE_CURVE('',{vertices[i]},{vertices[j]},{line},.T.)")
            return self.add(f"ORIENTED_EDGE('',*,*,{edges[i, j]},.T.)")

        out = []
        for side in sides:
            loop = ",".join(oriented_edge(i, j) for i, j in zip(side, side[1:] + side[:1]))
            loop = self.add(f"EDGE_LOOP('',({loop}))")
            bound = self.add(f"FACE_OUTER_BOUND('',{loop},.T.)")
            u, v = (between(xyz[side[k]], xyz[side[k + 1]]) for k in (0, 1))
            plane = self.add(f"PLANE('',{self.placement(xyz[side[0]], cross(u, v), u)})")
            out.append(self.add(f"ADVANCED_FACE('',({bound}),{plane},.T.)"))
        return out

    def cube(self, x0=0):
        """(solid, shell, faces)"""
        faces = self.faces(x0)
        shell = self.add(f"CLOSED_SHELL('',({','.join(faces)}))")
        return self.add(f"MANIFOLD_SOLID_BREP('',{shell})"), shell, faces

    def sheet(self, x0):
        shells = [self.add(f"OPEN_SHELL('',({face}))") for face in self.faces(x0, SIDES[:2])]
        return self.add(f"SHELL_BASED_SURFACE_MODEL('',({','.join(shells)}))")

    def style(self, rgb):
        colour = self.add(f"COLOUR_RGB('',{','.join(map(str, rgb))})" if len(rgb) == 3 else rgb)
        fill = self.add(f"FILL_AREA_STYLE('',({self.add(f'''FILL_AREA_STYLE_COLOUR('',{colour})''')}))")
        side = self.add(f"SURFACE_SIDE_STYLE('',({self.add(f'SURFACE_STYLE_FILL_AREA({fill})')}))")
        return self.add(f"PRESENTATION_STYLE_ASSIGNMENT(({self.add(f'SURFACE_STYLE_USAGE(.BOTH.,{side})')}))")

    def curve_style(self, rgb):
        colour = self.add(f"COLOUR_RGB('',{','.join(map(str, rgb))})")
        curve = self.add(f"CURVE_STYLE('',$,POSITIVE_LENGTH_MEASURE(0.1),{colour})")
        return self.add(f"PRESENTATION_STYLE_ASSIGNMENT(({curve}))")

    def styled(self, item, style, over=None):
        kind, last = ("OVER_RIDING_STYLED_ITEM", f",{over}") if over else ("STYLED_ITEM", "")
        self.styles.append(self.add(f"{kind}('',({style}),{item}{last})"))
        return self.styles[-1]

    def color(self, item, rgb, over=None):
        return self.styled(item, self.style(rgb), over)

    def list_styles(self):
        kind = "MECHANICAL_DESIGN_GEOMETRIC_PRESENTATION_REPRESENTATION"
        self.add(f"{kind}('',({','.join(self.styles)}),{self.context})")

    def shape(self, *items, kind="SHAPE_REPRESENTATION", context=None):
        return self.add(f"{kind}('',({','.join((self.origin, *items))}),{context or self.context})")

    def product(self, name, shape, number=None):
        """(product definition, representation)"""
        product = self.add(f"PRODUCT('{name if number is None else number}','{name}','',({self.product_context}))")
        formation = self.add(f"PRODUCT_DEFINITION_FORMATION('','',{product})")
        definition = self.add(f"PRODUCT_DEFINITION('','',{formation},{self.design})")
        of_product = self.add(f"PRODUCT_DEFINITION_SHAPE('','',{definition})")
        self.add(f"SHAPE_DEFINITION_REPRESENTATION({of_product},{shape})")
        return definition, shape

    def part(self, name, *items, **options):
        return self.product(name, self.shape(*items, **options))

    def use(self, parent, child, at, place=True):
        usage = self.add(f"NEXT_ASSEMBLY_USAGE_OCCURRENCE('7','a use','of it',{parent[0]},{child[0]},$)")
        of_usage = self.add(f"PRODUCT_DEFINITION_SHAPE('','',{usage})")
        if not place:
            return
        move = self.add(f"ITEM_DEFINED_TRANSFORMATION('','',{self.origin},{at})")
        relation = self.add(
            f"(REPRESENTATION_RELATIONSHIP('','',{child[1]},{parent[1]})"
            f"REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION({move})SHAPE_REPRESENTATION_RELATIONSHIP())"
        )
        self.add(f"CONTEXT_DEPENDENT_SHAPE_REPRESENTATION({relation},{of_usage})")

    def data(self, order=None):
        if self.styles:
            self.list_styles()
        records = [f"#{i}={record};\n" for i, record in enumerate(self.records, 1)]
        return (
            "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION((''),'2;1');\nFILE_NAME('','',(''),(''),'','','');\n"
            f"FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));\nENDSEC;\nDATA;\n{''.join(order(records) if order else records)}"
            "ENDSEC;\nEND-ISO-10303-21;\n"
        ).encode()


def one_solid(change):
    """A part of one cube, given to `change` with the solid, its shell and its faces."""
    step = Step()
    solid, shell, faces = step.cube()
    part = step.part("One", solid)
    change(step, solid, shell, faces, part)
    return step


def nested(unit="$"):
    """Two parts and an empty one, used in a product that is itself used twice, turned and far away."""
    step = Step(unit)
    solid, other = step.cube(0)[0], step.cube(3)[0]
    pair = step.part("Pair", solid, other)
    empty = step.part("Nothing")
    single = step.part("Single", step.cube(0)[0])
    step.color(other, (0.2, 0.4, 0.6))
    inner = [step.origin, step.placement((0, 10, 0)), step.placement((1.25, 20, 0), (1, 2, 3), (3, 1, 0))]
    middle = step.part("Middle", *inner[1:])
    for part, at in zip((single, empty, pair), inner):
        step.use(middle, part, at)
    outer = [step.placement((123456.789, -5, 0.1), (3, 2, 1), (0, 1, 7)), step.placement((-40, 0, 0))]
    top = step.part("Top", *outer)
    step.use(top, middle, outer[0])
    step.use(top, pair, outer[1])
    step.use(top, middle, outer[1])
    return step


def beside(first=False):
    """Products whose bodies are in a second representation, related to the one of the product."""
    step = Step()
    for name, solids in (("H1", 1), ("H2", 2)):
        cubes = [step.cube(3 * i) for i in range(solids)]
        part = step.part(name)
        bodies = step.shape(*(c[0] for c in cubes), kind="ADVANCED_BREP_SHAPE_REPRESENTATION")
        pair = (bodies, part[1]) if first else (part[1], bodies)
        step.add(f"SHAPE_REPRESENTATION_RELATIONSHIP('','',{pair[0]},{pair[1]})")
        step.color(bodies, RED)
        step.color(part[1], GREEN)  # which has nothing in it to colour
        step.color(cubes[0][2][1], BLUE)
    return step


def names():
    step = Step()
    given = [("a", r"\X2\00E5\X0\b"), ("a", r"\X\E5c"), ("a", "it''s"), ("a", "  pad "), ("", ""), ("a", r"\S\e")]
    given += [
        ("number", ""),
        ("number", " \t"),
        (r"\X\E5", ""),
        ("a", r"\X4\0001F600\X0\ "),
        ("a", r"a\\b"),
        ("a", "é"),
        ("a", "two\nlines, \r\n  and more"),
        ("a", "\\X\\E5\n\\X\\E5"),
        ("number", "\n"),
        ("a", r"\X2\D83DDE00\X0\ "),
    ]
    for i, (number, name) in enumerate(given):
        step.product(name, step.shape(step.cube(3 * i)[0]), number)
    return step


def bodies():
    step = Step()
    step.part("Mixed", step.sheet(6), step.cube(0)[0])
    sheet = step.sheet(9)
    step.part("Sheet", sheet, kind="MANIFOLD_SURFACE_SHAPE_REPRESENTATION")
    step.color(sheet, RED)
    closed = step.add(f"CLOSED_SHELL('',({','.join(step.faces(3))}))")
    step.part("Closed", step.add(f"SHELL_BASED_SURFACE_MODEL('',({closed}))"))
    step.part("Empty")
    return step


def everything_coloured(step, solid, shell, faces, part):
    for item, rgb in ((faces[4], GREEN), (faces[1], RED), (solid, BLUE), (shell, YELLOW), (faces[4], RED)):
        step.color(item, rgb)


def curves_and_surfaces(step, solid, shell, faces, part):
    step.styled(solid, step.curve_style(RED))
    step.styled(faces[0], step.style(BLUE))
    step.styled(faces[0], step.curve_style(GREEN))  # later, but a surface's colour comes first
    step.styled(faces[1], step.curve_style(GREEN))


def overridden(step, solid, shell, faces, part):
    under = step.color(solid, RED)
    middle = step.color(faces[3], GREEN, over=under)
    step.color(faces[2], BLUE, over=middle)


def early_list(step, solid, shell, faces, part):
    """The representation of styles before the styles, in another order than theirs."""
    at = len(step.records) + 1  # that record, then 8 for each style, itself the last of them
    step.styles = [f"#{at + 8 * k}" for k in (3, 1, 2)]
    step.list_styles()
    step.styles = []
    for face in faces[:3]:
        step.color(face, RED)
    assert step.styles == [f"#{at + 8 * k}" for k in (1, 2, 3)]


def part_and_one_face(step, solid, shell, faces, part):
    step.color(part[1], BLUE)
    step.color(faces[0], RED)


def odd_colours(step, solid, shell, faces, part):
    step.color(solid, (255, 128, 0))
    step.color(faces[0], (0.03, 0.04045, 0.0405))
    for face, name in zip(faces[1:], ("green", "white", "magenta")):
        step.color(face, f"DRAUGHTING_PRE_DEFINED_COLOUR('{name}')")


def mixed_units():
    step = Step(".MILLI.")
    small, metres = step.cube()[0], step.make_context("$")
    a, b = step.part("Small", small), step.part("Large", step.cube()[0], context=metres)
    places = [step.placement((5000, 0, 0)), step.placement((9000, 0, 0), (0, 1, 0))]
    top = step.part("Top", *places)
    step.use(top, a, places[0])
    step.use(top, b, places[1])
    return step


ALIKE = {
    "nested": nested().data(),
    "nested, records backwards": nested().data(lambda records: records[::-1]),
    "nested, in mm": nested(".MILLI.").data(),
    "nested, in km": nested(".KILO.").data(),
    "two units": mixed_units().data(),
    "bodies beside": beside().data(),
    "bodies beside, the other way round": beside(first=True).data(),
    "names": names().data(),
    "surface models": bodies().data(),
    "every colour": one_solid(everything_coloured).data(),
    "curves and surfaces": one_solid(curves_and_surfaces).data(),
    "overridden": one_solid(overridden).data(),
    "early list": one_solid(early_list).data(),
    "part and face": one_solid(part_and_one_face).data(),
    "odd colours": one_solid(odd_colours).data(),
    "no colour": one_solid(lambda *_: None).data(),
}


def corners(records, item):
    """The coordinates of every point that a body, shell or face is made of."""
    found, seen, todo = [], set(), [item]
    while todo:
        i = todo.pop()
        if i in seen:
            continue
        seen.add(i)
        kind, rest = records[i].split("(", 1)
        if kind == "VERTEX_POINT":
            point = records[int(re.findall(r"#(\d+)", rest)[0])]
            found.append([float(x) for x in re.search(r"\(\'\',\((.*)\)\)", point).group(1).split(",")])
        todo += [int(r) for r in re.findall(r"#(\d+)", rest)]
    return found


def native(data):
    """What `today` gives, from the native reader's list and the text."""
    records = {int(i): r for i, r in re.findall(r"^#(\d+)=(.*);$", data.decode(), re.MULTILINE)}
    metres, refused, entries = step_shape_list(data)
    assert not refused
    out = []
    for name, colour, ids, m, _ in entries:
        points = [
            [metres * sum(m[4 * k + row] * p[k] for k in range(3)) + metres * m[12 + row] for row in range(3)]
            for i in ids
            for p in corners(records, i)
        ]
        kinds = [records[i].split("(")[0] for i in ids]
        kinds_below = [records[i].split("(")[0] for i in ids for i in {i, *below(records, i)}]
        out.append(
            (
                name,
                tuple(colour) if colour else None,
                kinds.count("MANIFOLD_SOLID_BREP"),
                kinds_below.count("ADVANCED_FACE"),
                extent(points),
            )
        )
    return out


def extent(points):
    return [f(p[k] for p in points) for f in (min, max) for k in range(3)] if points else None


def below(records, i):
    out, todo = set(), [i]
    while todo:
        for r in map(int, re.findall(r"#(\d+)", records[todo.pop()])):
            if r not in out:
                out.add(r)
                todo.append(r)
    return out


def today(data):
    """(name, colour or None, number of solids, of faces, lowest and highest corner) of each entry"""
    out = []
    for e in cad.read_step_shapes(data):
        faces = cad.faces(e.shape)
        colour = tuple(e.color) if e.has_color else None
        out.append((e.name, colour, len(cad.solids(e.shape)), len(faces), extent(cad.vertex_points(e.shape))))
    return out


@pytest.mark.parametrize("what", ALIKE)
def test_the_native_list_is_the_one_of_read_step_shapes(what):
    ours, theirs = native(ALIKE[what]), today(ALIKE[what])
    assert [e[:4] for e in ours] == [e[:4] for e in theirs]
    for a, b in zip(ours, theirs):
        assert a[4] == (b[4] and pytest.approx(b[4], abs=1e-9, rel=1e-12)), a[0]


def test_the_files_hold_what_they_are_meant_to():
    assert [e[0] for e in today(ALIKE["nested"])] == [
        *("Single", "Nothing", "Pair", "", "Pair", "", "Single", "Nothing", "Pair", "")
    ]
    assert [e[1] for e in today(ALIKE["part and face"])] == [BLUE, RED]
    assert [e[1] for e in today(ALIKE["every colour"])] == [BLUE, RED, RED, YELLOW]
    assert len(today(ALIKE["early list"])) == 4
    assert [e[2:4] for e in today(ALIKE["surface models"])] == [(1, 8), (0, 2), (0, 6), (0, 0)]


def changed(find, replace):
    data = nested().data().decode()
    assert find in data
    return data.replace(find, replace).encode()


def two_parts_of_one_solid():
    step = Step()
    solid = step.cube()[0]
    step.part("A", solid)
    step.part("B", solid)
    return step.data()


def moved_by_itself():
    step = Step()
    step.origin = step.placement((10, 0, 0))
    step.part("A", step.cube()[0])
    return step.data()


def without_a_place():
    step = Step()
    part, top = step.part("A", step.cube()[0]), step.part("Top")
    step.use(top, part, step.origin, place=False)
    return step.data()


def own_shape_and_parts():
    step = Step()
    part, top = step.part("A", step.cube()[0]), step.part("Top", step.cube(5)[0])
    step.use(top, part, step.origin)
    return step.data()


def in_itself():
    step = Step()
    a, b = step.part("A"), step.part("B")
    step.use(a, b, step.origin)
    step.use(b, a, step.origin)
    step.part("C", step.cube()[0])
    return step.data()


def doubling(levels):
    """Products that each have the next one twice: 2**levels places of the last."""
    step = Step()
    above = step.part("P")
    for level in range(1, levels + 1):
        below = step.part("P", *([step.cube()[0]] if level == levels else []))
        for _ in range(2):
            step.use(above, below, step.origin)
        above = below
    return step.data()


def style_of(what):
    def change(step, solid, shell, faces, part):
        step.color(f"#{next(i for i, r in enumerate(step.records, 1) if r.startswith(what))}", RED)

    return one_solid(change).data()


def named(name):
    return one_solid(lambda *_: None).data().replace(b"'One'", b"'" + name + b"'")


REFUSED = {
    "colours of representations alone": one_solid(lambda s, solid, shell, faces, part: s.color(part[1], BLUE)).data(),
    "an uncertainty that isn't one": changed(
        "GLOBAL_UNIT_ASSIGNED_CONTEXT(", "GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#1))GLOBAL_UNIT_ASSIGNED_CONTEXT("
    ),
    "SHAPE_ASPECT": changed("ENDSEC;\nEND-ISO", "#9999=SHAPE_ASPECT('','',#1,.T.);\nENDSEC;\nEND-ISO"),
    "a unit with the prefix EXA": nested(".EXA.").data(),
    "in more than one place": two_parts_of_one_solid(),
    "a placement of its own": moved_by_itself(),
    "an occurrence without a place": without_a_place(),
    "a shape of its own and others in it": own_shape_and_parts(),
    "in itself": in_itself(),
    "more than 1000000 places": doubling(30),
    "more than 1000000 places of its products": doubling(130),  # more than 64 bits count
    "a style of EDGE_CURVE": style_of("EDGE_CURVE"),
    "a colour that isn't known": one_solid(
        lambda step, solid, *_: step.color(solid, "DRAUGHTING_PRE_DEFINED_COLOUR('mauve')")
    ).data(),
    "missing or cut short": changed("PRODUCT_DEFINITION_FORMATION('','',", "PRODUCT_DEFINITION_FORMATION('','');!("),
}
REFUSED["missing or cut short"] = re.sub(rb";!\(.*", b";", REFUSED["missing or cut short"])


UNCLEAR_NAMES = {
    "not UTF-8": b"a\xd8b",
    "cut short UTF-8": b"a\xc3",
    "a directive over two lines": b"\\X2\\00\nE5\\X0\\",
    "a page": rb"\PB\\S\e",
    "an apostrophe of a page": rb"\S\''",
    "a zero": rb"a\X\00b",
    "half a pair": rb"\X2\D83D\X0\ ",
    "no end": rb"\X2\00E5",
    "no directive": rb"a\b",
}


@pytest.mark.parametrize("what", UNCLEAR_NAMES)
def test_a_name_that_readers_dont_agree_on_is_refused(what):
    _, refused, entries = step_shape_list(named(UNCLEAR_NAMES[what]))
    assert "a name that readers don't agree on" in refused
    assert not entries


@pytest.mark.parametrize("why", REFUSED)
def test_what_the_native_list_cant_tell_is_refused(why):
    _, refused, entries = step_shape_list(REFUSED[why])
    assert why in refused
    assert not entries


COUNTED = """
import sys

if sys.platform == "linux":  # macOS refuses the limit, Windows has no resource module
    import resource

    resource.setrlimit(resource.RLIMIT_AS, (3 << 29, 3 << 29))
from adacpp._ada_cpp_ext_impl import cad

with open(sys.argv[1], "rb") as f:
    print(cad._step_shape_list(f.read())[1])
"""


def test_places_are_counted_before_they_are_made(tmp_path):
    """A billion places from 35 kB: their matrices alone would take 128 GB."""
    path = tmp_path / "in.step"
    path.write_bytes(doubling(30))
    done = subprocess.run(
        [sys.executable, "-c", COUNTED, str(path)], capture_output=True, text=True, timeout=60, check=False
    )
    assert done.stdout.strip() == "more than 1000000 places of its products", done.stderr


def test_every_way_to_a_part_is_listed():
    _, refused, entries = step_shape_list(doubling(6))
    assert not refused
    assert len(entries) == 64


def test_a_list_of_many_parts():
    """More records than the reader keeps parsed at a time."""
    step = Step()
    solids = [step.cube(3 * i)[0] for i in range(60)]
    parts = [step.part(f"P{i}", s) for i, s in enumerate(solids)]
    places = [step.placement((0, i, 0)) for i in range(600)]
    top = step.part("Top", *places)
    for part, at in zip(itertools.cycle(parts), places):
        step.use(top, part, at)
    entries = step_shape_list(step.data())[2]
    assert [e[0] for e in entries] == [f"P{i % 60}" for i in range(600)]
    assert [e[3][13] for e in entries] == list(range(600))
