"""read_step_shapes with ADACPP_STEP_SHAPES=native: the shapes of our own reader against those of OCCT's."""

import json
import os
import re
import subprocess
import sys

import numpy as np
import pytest

cad = pytest.importorskip("adacpp.cad")
if not hasattr(cad.StepShapeData, "made_by"):
    pytest.skip("a build without it", allow_module_level=True)

BOX = [(0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7)]


class File:
    def __init__(self, unit=".MILLI."):
        self.records = ["CARTESIAN_POINT('',(0.,0.,0.))", "DIRECTION('',(0.,0.,1.))", "DIRECTION('',(1.,0.,0.))"]
        self.origin = self.add("AXIS2_PLACEMENT_3D('',#1,#2,#3)")
        length = self.add(f"(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT({unit},.METRE.))")
        angle = self.add("(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.))")
        solid = self.add("(NAMED_UNIT(*)SI_UNIT($,.STERADIAN.)SOLID_ANGLE_UNIT())")
        self.context = self.add(
            "(GEOMETRIC_REPRESENTATION_CONTEXT(3)"
            f"GLOBAL_UNIT_ASSIGNED_CONTEXT(({length},{angle},{solid}))REPRESENTATION_CONTEXT('',''))"
        )
        application = self.add("APPLICATION_CONTEXT('')")
        self.mechanical = self.add(f"PRODUCT_CONTEXT('',{application},'mechanical')")
        self.design = self.add(f"PRODUCT_DEFINITION_CONTEXT('',{application},'design')")

    def add(self, record):
        self.records.append(record)
        return f"#{len(self.records)}"

    def triple(self, kind, xyz):
        return self.add(f"{kind}('',({','.join(f'{c:.12f}' for c in xyz)}))")

    def shell(self, corners, faces):
        """A closed shell; the faces' corners run counter-clockwise from outside."""
        vertices = [self.add(f"VERTEX_POINT('',{self.triple('CARTESIAN_POINT', c)})") for c in corners]
        edges, made = {}, []

        def minus(p, q):
            return [a - b for a, b in zip(p, q)]

        for face in faces:
            sides = []
            for a, b in zip(face, face[1:] + face[:1]):
                key = (min(a, b), max(a, b))
                if key not in edges:
                    way = self.triple("DIRECTION", minus(corners[key[1]], corners[key[0]]))
                    vector = self.add(f"VECTOR('',{way},1.)")
                    line = self.add(f"LINE('',{self.triple('CARTESIAN_POINT', corners[key[0]])},{vector})")
                    edges[key] = self.add(f"EDGE_CURVE('',{vertices[key[0]]},{vertices[key[1]]},{line},.T.)")
                sides.append(self.add(f"ORIENTED_EDGE('',*,*,{edges[key]},{'.T.' if a < b else '.F.'})"))
            loop = self.add(f"EDGE_LOOP('',({','.join(sides)}))")
            bound = self.add(f"FACE_OUTER_BOUND('',{loop},.T.)")
            p, q, r = (corners[i] for i in face[:3])
            (a, b, c), (d, e, f) = minus(q, p), minus(r, q)
            place = self.add(
                f"AXIS2_PLACEMENT_3D('',{self.triple('CARTESIAN_POINT', p)},"
                f"{self.triple('DIRECTION', (b * f - c * e, c * d - a * f, a * e - b * d))},"
                f"{self.triple('DIRECTION', (a, b, c))})"
            )
            made.append(self.add(f"ADVANCED_FACE('',({bound}),{self.add(f'PLANE({chr(39) * 2},{place})')},.T.)"))
        return self.add(f"CLOSED_SHELL('',({','.join(made)}))"), made

    def box(self, x=0.0, size=2.0, faces=BOX):
        corners = [(x + size * a, size * b, size * c) for c in (0, 1) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]
        return self.shell(corners, faces)

    def part(self, name, *bodies):
        shape = self.add(f"ADVANCED_BREP_SHAPE_REPRESENTATION('',({','.join((self.origin, *bodies))}),{self.context})")
        product = self.add(f"PRODUCT('{name}','{name}','',({self.mechanical}))")
        formation = self.add(f"PRODUCT_DEFINITION_FORMATION('','',{product})")
        definition = self.add(f"PRODUCT_DEFINITION('','',{formation},{self.design})")
        of = self.add(f"PRODUCT_DEFINITION_SHAPE('','',{definition})")
        self.add(f"SHAPE_DEFINITION_REPRESENTATION({of},{shape})")
        return definition, shape

    def placement(self, part, at, z, x):
        """A placement among the items of the part's representation."""
        place = self.add(
            f"AXIS2_PLACEMENT_3D('',{self.triple('CARTESIAN_POINT', at)},"
            f"{self.triple('DIRECTION', z)},{self.triple('DIRECTION', x)})"
        )
        self.records[int(part[1][1:]) - 1] = self.records[int(part[1][1:]) - 1].replace("),#", f",{place}),#")
        return place

    def use(self, parent, child, at, z, x, own=None):
        """The child so that its placement `own`, or its origin, comes to the one given."""
        place = self.placement(parent, at, z, x)
        own = self.placement(child, *own) if own else self.origin
        usage = self.add(f"NEXT_ASSEMBLY_USAGE_OCCURRENCE('','','',{parent[0]},{child[0]},$)")
        of = self.add(f"PRODUCT_DEFINITION_SHAPE('','',{usage})")
        move = self.add(f"ITEM_DEFINED_TRANSFORMATION('','',{own},{place})")
        relation = self.add(
            f"(REPRESENTATION_RELATIONSHIP('','',{child[1]},{parent[1]})"
            f"REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION({move})SHAPE_REPRESENTATION_RELATIONSHIP())"
        )
        self.add(f"CONTEXT_DEPENDENT_SHAPE_REPRESENTATION({relation},{of})")

    def colour(self, item):
        rgb = self.add("COLOUR_RGB('',1.,0.5,0.)")
        area = self.add(f"FILL_AREA_STYLE('',({self.add(f'FILL_AREA_STYLE_COLOUR({chr(39) * 2},{rgb})')}))")
        side = self.add(f"SURFACE_SIDE_STYLE('',({self.add(f'SURFACE_STYLE_FILL_AREA({area})')}))")
        style = self.add(f"PRESENTATION_STYLE_ASSIGNMENT(({self.add(f'SURFACE_STYLE_USAGE(.BOTH.,{side})')}))")
        styled = self.add(f"STYLED_ITEM('',({style}),{item})")
        self.add(f"MECHANICAL_DESIGN_GEOMETRIC_PRESENTATION_REPRESENTATION('',({styled}),{self.context})")

    def data(self):
        records = "".join(f"#{i}={record};\n" for i, record in enumerate(self.records, 1))
        return (
            "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION((''),'2;1');\nFILE_NAME('','',(''),(''),'','','');\n"
            f"FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));\nENDSEC;\nDATA;\n{records}ENDSEC;\nEND-ISO-10303-21;\n"
        ).encode()


def solid(file, shell):
    return file.add(f"MANIFOLD_SOLID_BREP('',{shell})")


def assembly(unit=".MILLI."):
    """A coloured box used twice, turned, and a hollow one."""
    file = File(unit)
    top = file.part("Top")
    box = solid(file, file.box(1.0, 20.0)[0])
    file.colour(box)
    child = file.part("Box", box)
    file.use(top, child, (100, 20, 3), (0, 0, 1), (1, 0, 0))
    file.use(top, child, (-7, 0, 900), (1, 2, 2), (2, 1, -2))
    outer = file.box(0.0, 50.0)[0]
    corners = [(10 + 9 * a, 10 + 9 * b, 10 + 9 * c) for c in (0, 1) for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]
    hollow = file.add(f"ORIENTED_CLOSED_SHELL('',*,{file.shell(corners, BOX)[0]},.F.)")
    file.part("Hollow", file.add(f"BREP_WITH_VOIDS('',{outer},({hollow}))"))
    file.part("Empty")
    return file


def described(shapes):
    return [
        (
            s.name,
            tuple(s.color),
            s.has_color,
            [len(f(s.shape)) for f in (cad.solids, cad.faces, cad.edges, cad.vertex_points)],
            cad.volume(s.shape) if cad.solids(s.shape) else 0,
            [x for p in sorted([round(c, 7) for c in p] for p in cad.vertex_points(s.shape)) for x in p],
        )
        for s in shapes
    ]


def both(monkeypatch, data, **options):
    monkeypatch.delenv("ADACPP_STEP_SHAPES", raising=False)
    theirs = cad.read_step_shapes(data, **options)
    assert {s.made_by for s in theirs} == {"occt"}
    monkeypatch.setenv("ADACPP_STEP_SHAPES", "native")
    return cad.read_step_shapes(data, **options), theirs


@pytest.mark.parametrize("unit", ["M", "MM", "CM"])
@pytest.mark.parametrize("of_file", [".MILLI.", "$"])
@pytest.mark.parametrize("matrix", [None, [0, -2, 0, 5, 2, 0, 0, 6, 0, 0, 2, 7]])
def test_shapes_are_those_of_occt(monkeypatch, unit, of_file, matrix):
    ours, theirs = both(monkeypatch, assembly(of_file).data(), unit=unit, matrix=matrix)
    assert [(s.made_by, s.reason) for s in ours] == [("native", "")] * 4
    for a, b in zip(described(ours), described(theirs), strict=True):
        assert a[:4] == b[:4]
        assert a[4] == pytest.approx(b[4], rel=1e-9)
        assert a[5] == pytest.approx(b[5], rel=1e-9, abs=1e-6)
    assert all(cad.is_valid(s.shape) for s in ours)


def moved(shape, x, y, z):
    return cad.transform(shape, [1, 0, 0, x, 0, 1, 0, y, 0, 0, 1, z])


def cut(a, b):
    return cad.boolean("DIFFERENCE", a, b)


ROUND = {
    "cylinder": lambda: cad.build_cylinder((1, 2, 3), (1, 2, 2), 0.1, 0.5),
    "pipe": lambda: cut(cad.make_cylinder(0.1, 1), moved(cad.make_cylinder(0.08, 3), 0, 0, -1)),
    "round notch": lambda: cut(cad.make_box(0.4, 0.3, 0.2), moved(cad.make_cylinder(0.05, 3), 0.2, 0.02, -1)),
    "round cavity": lambda: cut(cad.make_box(0.4, 0.3, 0.2), moved(cad.make_cylinder(0.05, 0.1), 0, 0, -0.05)),
    "cone": lambda: cut(cad.build_cone((0, 0, 0), (0, 0, 1), 0.2, 0.5), moved(cad.make_box(2, 2, 1), 0, 0, 0.75)),
    "torus": lambda: cad.build_torus((0, 0, 0), (0, 0, 1), 0.5, 0.1),
    "slanted end": lambda: cut(
        cad.make_cylinder(0.1, 1),
        cad.transform(cad.make_box(2, 2, 1), [0.8, 0, 0.6, 0, 0, 1, 0, 0, -0.6, 0, 0.8, 1.2]),
    ),
}


@pytest.mark.parametrize("kind", ROUND)
def test_round_shapes_are_those_of_occt(monkeypatch, tmp_path, kind):
    path = tmp_path / "in.step"
    cad.write_step([ROUND[kind]()], [kind], [(0.25, 0.5, 1.0)], str(path))
    (ours,), (theirs,) = both(monkeypatch, path.read_bytes())
    assert (ours.made_by, ours.reason) == ("native", "")
    (a,), (b,) = described([ours]), described([theirs])
    assert a[:4] == b[:4]
    # The curve of an ellipse on a cylinder is fitted, not exact.
    assert a[4] == pytest.approx(b[4], rel=1e-6)
    assert cad.area(ours.shape) == pytest.approx(cad.area(theirs.shape), rel=2e-6)
    assert a[5] == pytest.approx(b[5], abs=1e-6)
    kinds = [sorted(str(cad.face_surface_type(f)) for f in cad.faces(s.shape)) for s in (ours, theirs)]
    assert kinds[0] == kinds[1]
    assert cad.is_valid(ours.shape)


def test_a_ball_comes_from_occt(monkeypatch, tmp_path):
    path = tmp_path / "in.step"
    cad.write_step([cut(cad.make_sphere(0.3), cad.make_box(1, 1, 0.2))], ["Ball"], [(1.0, 0.0, 0.0)], str(path))
    ours, _ = both(monkeypatch, path.read_bytes())
    assert {s.made_by for s in ours} == {"occt"}


def turned(file):
    """A box with one face whose plane looks into it."""
    shell, faces = file.box()
    at = int(faces[0][1:]) - 1
    file.records[at] = file.records[at].replace(".T.)", ".F.)")
    return shell


def off(file):
    """A box with a corner 0.001 mm off its planes."""
    shell = file.box()[0]
    at = next(i for i, r in enumerate(file.records) if r.startswith("VERTEX_POINT"))
    point = int(file.records[at].split("#")[1][:-1]) - 1
    file.records[point] = "CARTESIAN_POINT('',(0.,0.,0.001))"
    return shell


def two_boxes(file):
    """Two boxes beside each other in one closed shell, which are two solids to OCCT's reader."""
    faces = file.box()[1] + file.box(9.0)[1]
    return file.add(f"CLOSED_SHELL('',({','.join(faces)}))")


def pinched(file):
    """A prism over an outline with a corner in the middle of its longest side."""
    outline = [(0, 0), (4, 0), (4, 4), (2, 0), (0, 4)]
    around = [(i, (i + 1) % 5, (i + 1) % 5 + 5, i + 5) for i in range(5)]
    faces = [(4, 3, 2, 1, 0), (5, 6, 7, 8, 9), *around]
    return file.shell([(x, y, z) for z in (0, 3) for x, y in outline], faces)[0]


def flat_direction(file):
    """A plane whose normal has two coordinates."""
    shell = file.box()[0]
    at = next(i for i, r in enumerate(file.records) if i > 12 and r.startswith("AXIS2_PLACEMENT_3D"))
    file.records[int(file.records[at].split("#")[2][:-1]) - 1] = "DIRECTION('',(0.,1.))"
    return shell


REFUSED = {
    "a shell in several pieces": lambda file: solid(file, two_boxes(file)),
    "a face whose outline touches itself": lambda file: solid(file, pinched(file)),
    "without a whole placement": lambda file: solid(file, flat_direction(file)),
    "a shell that isn't closed": lambda file: solid(file, file.box(faces=BOX[1:])[0]),
    "a plane face whose loops run against its normal": lambda file: solid(file, turned(file)),
    "an edge off its": lambda file: solid(file, off(file)),
    "an edge without a length": lambda file: solid(file, file.box(size=0.001)[0]),
}


@pytest.mark.parametrize("why", REFUSED)
def test_what_isnt_taken_comes_from_occt_and_says_why(monkeypatch, why):
    file = File()
    file.part("Good", solid(file, file.box()[0]))
    file.part("Other", REFUSED[why](file))
    ours, theirs = both(monkeypatch, file.data())
    assert {s.made_by for s in ours} == {"occt"}
    assert all(why in s.reason for s in ours)
    assert len(ours) == len(theirs)


def coloured():
    """A part of two solids, one with a colour of its own, and of a coloured face of the other; used twice."""
    file = File()
    top = file.part("Top")
    first, second = file.box()[0], file.box(9.0)
    one, two = solid(file, first), solid(file, second[0])
    child = file.part("Two", one, two)
    file.colour(one)
    file.colour(second[1][2])
    file.use(top, child, (100, 20, 3), (0, 0, 1), (1, 0, 0))
    file.use(top, child, (-7, 0, 900), (1, 2, 2), (2, 1, -2))
    return file


@pytest.mark.parametrize("once", [False, True])
def test_coloured_solids_and_faces_are_those_of_occt(monkeypatch, once):
    ours, theirs = both(monkeypatch, coloured().data(), unit="MM", each_solid_once=once)
    assert {(s.made_by, s.reason) for s in ours} == {("native", "")}
    assert len(ours) == (4 if once else 6)
    for a, b in zip(described(ours), described(theirs), strict=True):
        assert a[:4] == b[:4]
        assert a[4] == pytest.approx(b[4], rel=1e-9)
        assert a[5] == pytest.approx(b[5], abs=1e-6)
    for a, b in zip(ours, theirs, strict=True):
        assert cad.shape_type(a.shape) == cad.shape_type(b.shape)
        if len(cad.faces(a.shape)) == 1:
            assert normal(a.shape) == pytest.approx(normal(b.shape), abs=1e-9)


def normal(face):
    """Of a plane face, as its triangles run."""
    mesh = cad.tessellate(face)
    p = np.asarray(mesh.positions, dtype=float).reshape(-1, 3)
    a, b, c = p[np.asarray(mesh.indices).reshape(-1, 3)[0]]
    n = np.cross(b - a, c - a)
    return (n / np.linalg.norm(n)).tolist()


def test_a_record_the_native_reader_gives_up_on_comes_from_occt(monkeypatch):
    """Lists in lists, deeper than the native reader follows, in the name of a shell."""
    file = File()
    shell = file.box()[0]
    at = int(shell[1:]) - 1
    file.records[at] = file.records[at].replace("''", "(" * 70 + "0" + ")" * 70, 1)
    file.part("Deep", solid(file, shell))
    ours, theirs = both(monkeypatch, file.data())
    assert [s.made_by for s in ours] == ["occt"]
    assert "nests lists" in ours[0].reason
    assert described(ours) == described(theirs)


SHORT_OF_MEMORY = """
import os, resource, sys

os.environ["ADACPP_STEP_SHAPES"] = "native"
from adacpp import cad

with open(sys.argv[1], "rb") as f:
    data = f.read()
with open("/proc/self/statm") as f:
    now = int(f.read().split()[0]) * resource.getpagesize()
limit = now + int(sys.argv[2]) * 2**20
resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
try:
    print(cad.read_step_shapes(data)[0].made_by)
except MemoryError:
    print("MemoryError")
"""


@pytest.mark.skipif(sys.platform != "linux", reason="macOS refuses the limit, Windows has no resource module")
def test_memory_that_runs_out_is_a_memory_error(tmp_path):
    """The process must not be ended, wherever the memory is gone."""
    file = File()
    for i in range(400):
        file.part(f"B{i}", solid(file, file.box(3.0 * i)[0]))
    path = tmp_path / "in.step"
    path.write_bytes(file.data())
    found = []
    for more in (1, 3, 5, 100):  # MiB
        run = [sys.executable, "-c", SHORT_OF_MEMORY, str(path), str(more)]
        done = subprocess.run(run, capture_output=True, text=True, timeout=60, check=False)
        assert done.returncode == 0, f"{more} MiB: {done.stderr[-300:]}"
        found.append(done.stdout.strip())
    assert set(found[:2]) == {"MemoryError"} and found[-1] == "native", found


def test_the_shapes_come_from_occt_unless_asked(monkeypatch):
    monkeypatch.delenv("ADACPP_STEP_SHAPES", raising=False)
    shape, *_ = cad.read_step_shapes(assembly().data())
    assert (shape.made_by, shape.reason) == ("occt", "not asked for: ADACPP_STEP_SHAPES isn't native")


@pytest.mark.parametrize("own", [((0, 0, 0), (1, 2, 2), (2, 1, -2)), ((5, -3, 11), (1, 2, 2), (2, 1, -2))])
def test_a_child_placed_by_a_placement_of_its_own_is_where_occt_has_it(monkeypatch, own):
    file = File()
    top = file.part("Top")
    child = file.part("Box", solid(file, file.box(1.0, 20.0)[0]))
    file.use(top, child, (100, 20, 3), (0, 1, 0), (0, 0, 1), own)
    ours, theirs = both(monkeypatch, file.data(), unit="MM")
    assert [(s.made_by, s.reason) for s in ours] == [("native", "")]
    (a,), (b,) = described(ours), described(theirs)
    assert a[:4] == b[:4]
    assert a[5] == pytest.approx(b[5], abs=1e-6)


def small():
    """A coloured box used once: a record of each kind that is read, and few of each."""
    file = File()
    top = file.part("Top")
    box = solid(file, file.box(1.0, 20.0)[0])
    file.colour(box)
    file.use(top, file.part("Box", box), (100, 20, 3), (1, 2, 2), (2, 1, -2))
    return file


def damaged(file):
    """The file with one record changed, for each record: each reference in turn unset, to a record that isn't there,
    to ones of other kinds and to the record itself, and the arguments cut short after each."""
    records = file.records
    kinds = {re.match(r"\w*", r).group(): i for i, r in enumerate(records, 1)}
    for at, record in enumerate(records):
        changed = []
        for n, m in enumerate(re.finditer(r"#(\d+)", record)):
            kind = re.match(r"\w*", records[int(m.group(1)) - 1]).group()
            others = [i for k, i in kinds.items() if k != kind]
            near = kinds["DIRECTION" if kind != "DIRECTION" else "CARTESIAN_POINT"]
            for to in ("$", "#999999", f"#{others[(at + n) % len(others)]}", f"#{near}", f"#{at + 1}"):
                changed.append(record[: m.start()] + to + record[m.end() :])
        depth, quoted = 0, False
        for i, c in enumerate(record):
            quoted ^= c == "'"
            depth += 0 if quoted else (c == "(") - (c == ")")
            if c == "," and depth == 1 and not quoted:
                changed.append(record[:i] + ")")
        changed.append(record[: record.index("(")] + "()")
        for other in changed:
            file.records = [*records[:at], other, *records[at + 1 :]]
            yield other, file.data()
    file.records = records


# Names each file before it is opened: the last one named is the one that ended the process.
EACH_DAMAGED = """
import os, sys

sys.path.insert(0, sys.argv[1])
import pytest
import test_step_native_shapes as t
from adacpp._ada_cpp_ext_impl.cad import _step_shapes_native

os.environ.pop("ADACPP_STEP_SHAPES", None)
taken = refused = 0
for record, data in t.damaged(t.small()):
    print("opening", record, file=sys.stderr, flush=True)
    why, ours = _step_shapes_native(data)
    if why:
        refused += 1
        continue
    taken += 1
    ours, theirs = t.described(ours), t.described(t.cad.read_step_shapes(data))
    assert len(ours) == len(theirs), record
    for a, b in zip(ours, theirs, strict=True):
        assert a[:4] == b[:4], record
        assert a[4] == pytest.approx(b[4], rel=1e-9), record
        assert a[5] == pytest.approx(b[5], abs=1e-6), record
print("taken", taken, "refused", refused, file=sys.stderr)
"""


def test_no_damaged_record_ends_the_process_or_gives_another_shape():
    done = subprocess.run(
        [sys.executable, "-c", EACH_DAMAGED, os.path.dirname(os.path.abspath(__file__))],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        timeout=600,
    )
    assert done.returncode == 0, done.stderr[-2000:]
    taken, refused = map(int, re.search(r"taken (\d+) refused (\d+)", done.stderr).groups())
    assert taken > 10 and refused > 1000


# Only the native reader, for OCCT's may not survive them either.
WHY_NOT = """
import json, sys
from adacpp._ada_cpp_ext_impl.cad import _step_shapes_native

print("why" + json.dumps(_step_shapes_native(sys.stdin.buffer.read())[0]))
"""


def why_not(data):
    done = subprocess.run([sys.executable, "-c", WHY_NOT], input=data, capture_output=True, timeout=120, check=False)
    assert done.returncode == 0, (done.returncode, done.stderr[-1000:])
    return json.loads(done.stdout.decode(errors="replace").rsplit("why", 1)[1])


def test_a_bound_without_a_loop_comes_from_occt(monkeypatch):
    file = File()
    shell = file.box()[0]
    at = next(i for i, r in enumerate(file.records) if r.startswith("FACE_OUTER_BOUND"))
    file.records[at] = "FACE_OUTER_BOUND('',$,.T.)"
    file.part("Box", solid(file, shell))
    assert "no EDGE_LOOP where one belongs" in why_not(file.data())
    ours, theirs = both(monkeypatch, file.data())
    assert {s.made_by for s in ours} == {"occt"}
    assert described(ours) == described(theirs)


def test_a_cone_without_a_unit_of_angle_comes_from_occt(monkeypatch, tmp_path):
    path = tmp_path / "in.step"
    cad.write_step([ROUND["cone"]()], ["cone"], [(0.25, 0.5, 1.0)], str(path))
    data = re.sub(rb"(GLOBAL_UNIT_ASSIGNED_CONTEXT\s*\(\s*\(\s*#\d+),\s*#\d+", rb"\1", path.read_bytes())
    ours, theirs = both(monkeypatch, data)
    assert {s.made_by for s in ours} == {"occt"}
    assert all("without a unit of angle" in s.reason for s in ours)
    assert described(ours) == described(theirs)


@pytest.mark.parametrize("kind", ["SURFACE_CURVE", "SEAM_CURVE", "INTERSECTION_CURVE"])
def test_a_curve_that_names_itself_is_refused(kind):
    file = File()
    shell = file.box()[0]
    at = next(i for i, r in enumerate(file.records) if r.startswith("LINE"))
    file.records[at] = f"{kind}('',#{at + 1},(),.CURVE_3D.)"
    file.part("Box", solid(file, shell))
    assert "an edge on a curve of another kind" in why_not(file.data())


def result(data):
    try:
        shapes = cad.read_step_shapes(data)
    except RuntimeError as error:
        return str(error), None
    return described(shapes), {(s.made_by, s.reason) for s in shapes}


def same_as_occt(monkeypatch, data):
    """What the native way gives, which must be the result or the error of OCCT's reader; and who made it."""
    monkeypatch.delenv("ADACPP_STEP_SHAPES", raising=False)
    theirs, _ = result(data)
    monkeypatch.setenv("ADACPP_STEP_SHAPES", "native")
    ours, by = result(data)
    if isinstance(ours, str) or isinstance(theirs, str):
        assert ours == theirs
    else:
        assert [s[:4] for s in ours] == [s[:4] for s in theirs]
        for a, b in zip(ours, theirs, strict=True):
            assert a[5] == pytest.approx(b[5], abs=1e-6)
    return ours, by


def two_parts():
    file = File()
    for name in ("One", "It''s; two"):
        file.part(name, solid(file, file.box()[0]))
    return file.data().replace(b"DATA;\n", b"DATA;\n/* a comment; #1=X(); */\n")


def test_a_file_cut_off_is_never_read_as_a_whole_one(monkeypatch):
    whole = two_parts()
    assert same_as_occt(monkeypatch, whole)[1] == {("native", "")}
    last = whole.index(b"END-ISO")
    cuts = [m.end() for m in re.finditer(rb";", whole) if m.end() <= last]
    for inside in (
        b"/* a comm",
        b"PRODUCT('It''s",
        b"PRODUCT('It'",
        b"PRODUCT('It''s; two'",
        b"EDGE_LO",
        b"END-ISO-1030",
    ):
        cuts.append(whole.index(inside) + len(inside))
    cuts.append(len(whole.rstrip()) - 1)
    assert len(cuts) > 200
    for cut_at in cuts:
        _, by = same_as_occt(monkeypatch, whole[:cut_at])
        assert by is None or {made_by for made_by, _ in by} == {"occt"}, whole[:cut_at][-60:]


def framed(data, end=b"", between=b"", start=b""):
    return start + data.replace(b"DATA;\n", b"DATA;\n" + between) + end


@pytest.mark.parametrize(
    "why, change",
    {
        "goes on after its last line": lambda d: framed(d, end=b"more\n"),
        "several sections of records": lambda d: d.replace(b"ENDSEC;\nEND-", b"ENDSEC;\nDATA;\nENDSEC;\nEND-"),
        "something else among them": lambda d: framed(d, between=b"WORD;\n"),
        "two records of one number": lambda d: framed(d, between=b"#1=DIRECTION('',(0.,0.,1.));\n"),
        "whose header is cut off": lambda d: d.replace(b"HEADER;\n", b"HEADER;\n#9000=DIRECTION('',(0.,0.,1.));\n"),
    }.items(),
)
def test_a_file_with_something_else_in_it_comes_from_occt(monkeypatch, why, change):
    _, by = same_as_occt(monkeypatch, change(two_parts()))
    assert by and {made_by for made_by, _ in by} == {"occt"}
    assert all(why in reason for _, reason in by)


@pytest.mark.parametrize(
    "change",
    [
        lambda d: d.replace(b"ISO-10303-21;\n", b"", 1),
        lambda d: d.replace(b"END-ISO-10303-21;\n", b""),
        lambda d: d.replace(b"HEADER;\n", b""),
        lambda d: b"text " + d,
        lambda d: b"#1=CARTESIAN_POINT('',(0.,0.,0.));\n",
    ],
)
def test_a_file_without_its_frame_is_an_error_as_with_occt(monkeypatch, change):
    ours, by = same_as_occt(monkeypatch, change(two_parts()))
    assert isinstance(ours, str) and by is None


def test_comments_and_spaces_around_the_records_are_no_reason(monkeypatch):
    data = framed(two_parts(), start=b" \n", between=b"/* ; */ ", end=b"\n/* the end */ \n")
    assert same_as_occt(monkeypatch, data)[1] == {("native", "")}
