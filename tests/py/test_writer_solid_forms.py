"""Full turns, many-sided sections and every kind of boolean operand, written to STEP and to IFC.

A record's angle 0 is a full turn, but reached STEP as an angle of 0. A regular polygon of eight or more
straight edges about a sweep's path was written as a round bar, and a round bar read from a file went to
IFC as a polygon. A boolean lost its whole solid to a sphere operand in both formats, and to a B-rep one in STEP.

Volumes are ifcopenshell's, not this package's readers': a STEP solid is carried over to the IFC entities of
the same names first (`step_as_ifc`).
"""

import math
import re
import struct

import numpy as np
import pytest
from ngeom_blob import (
    BOOLEAN_RESULT,
    CIRCLE,
    EDGE_CURVE,
    EDGE_LOOP,
    EXTRUDED_SOLID,
    FACE_BOUND,
    FACE_SURFACE,
    ORIENTED_EDGE,
    PLANE,
    POLY_LOOP,
    Ngeom,
)

cad = pytest.importorskip("adacpp.cad")

PLACEMENT1, LINE, REVOLVED_SOLID, SPHERE_SOLID, CONNECTED_FACE_SET = 2, 10, 51, 53, 66
FORMATS = ("step", "ifc")
both = pytest.mark.parametrize("fmt", FORMATS)
PATH = [(0.0, 0.0, 0.0), (0.0, 0.0, 1.0), (0.0, 0.0, 3.0)]
HALF_BALL = 2.0 / 3.0 * math.pi * 0.5**3


# -- records ---------------------------------------------------------------------------------------------


def box(g, lo=(-1, -1, 0), size=(2, 2, 2)):
    (x, y, z), (a, b, c) = lo, size
    outline = [(x, y), (x + a, y), (x + a, y + b), (x, y + b)]
    profile = g.profile([g.poly_bound(outline)])
    return g.add(EXTRUDED_SOLID, struct.pack("<ii4d", profile, g.placement3((0, 0, z)), 0.0, 0.0, 1.0, c))


def sphere(g, centre=(0, 0, 2), r=0.5):
    return g.add(SPHERE_SOLID, struct.pack("<id", g.placement3(centre), r))


def cube_brep(g, lo=(-0.5, -0.5, 1.5)):
    """A unit cube as six planar faces, their normals outwards."""
    faces = []
    for axis in range(3):
        for side in (0, 1):
            u, v, n = np.roll(np.eye(3), axis + 1, axis=0)[[0, 1, 2]]
            n = np.cross(u, v)
            corners = [np.array(lo) + side * n + a * u + b * v for a, b in ((0, 0), (1, 0), (1, 1), (0, 1))]
            if not side:
                corners, n = corners[::-1], -n
            loop = g.add(POLY_LOOP, struct.pack("<i12d", 4, *np.ravel(corners)))
            bound = g.add(FACE_BOUND, struct.pack("<ii", loop, 1))
            plane = g.add(PLANE, struct.pack("<i", g.placement3(corners[0], n, corners[1] - corners[0])))
            faces.append(g.add(FACE_SURFACE, struct.pack("<iiii", plane, 1, 1, bound)))
    return g.add(CONNECTED_FACE_SET, struct.pack("<7i", 6, *faces))


def boolean(g, op, a, b):
    return g.add(BOOLEAN_RESULT, struct.pack("<iii", ("difference", "union", "intersection").index(op), a, b))


def revolve(g, angle):
    """A rectangle, x from 2 to 4 and y from 0 to 3, about y."""
    profile = g.profile([g.poly_bound([(2, 0), (4, 0), (4, 3), (2, 3)])])
    turn = g.add(PLACEMENT1, struct.pack("<6d", 0, 0, 0, 0, 1, 0))
    return g.add(REVOLVED_SOLID, struct.pack("<iiid", profile, g.placement3(), turn, angle))


def corners(n, r=0.5):
    return [(r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n)) for k in range(n)]


def edge_bound(g, points, curve):
    """A loop with an edge from each point to the next, on `curve(p, q)` (-1: none, a straight edge)."""
    edges = []
    for p, q in zip(points, points[1:] + points[:1]):
        edge = g.add(EDGE_CURVE, struct.pack("<6dii", *p, 0.0, *q, 0.0, curve(p, q), 1))
        edges.append(g.add(ORIENTED_EDGE, struct.pack("<iiii", edge, 1, 0, 0)))
    loop = g.add(EDGE_LOOP, struct.pack(f"<{len(edges) + 1}i", len(edges), *edges))
    return g.add(FACE_BOUND, struct.pack("<ii", loop, 1))


def polygon_bound(g, kind, n, r=0.5):
    if kind == "corners":
        return g.poly_bound(corners(n, r))
    line = lambda p, q: g.add(LINE, struct.pack("<6d", *p, 0.0, q[0] - p[0], q[1] - p[1], 0.0))
    return edge_bound(g, corners(n, r), line if kind == "lines" else lambda p, q: -1)


def arcs_bound(g, n, r=0.5, circle_radius=None):
    """`n` arcs between corners on the circle of radius `r`; of another radius, they bulge off that circle."""

    def arc(p, q):
        if circle_radius is None:
            return g.add(CIRCLE, struct.pack("<id", g.placement3(), r))
        mid, half = (np.array(p) + q) / 2, math.dist(p, q) / 2
        centre = mid * (1 - math.sqrt(circle_radius**2 - half**2) / np.linalg.norm(mid))
        return g.add(CIRCLE, struct.pack("<id", g.placement3((*centre, 0.0)), circle_radius))

    return edge_bound(g, corners(n, r), arc)


def straight_sweep(g, *bounds, path=PATH):
    n = len(path)
    return g.sweep(g.profile(bounds), path, np.tile([1.0, 0, 0], (n, 1)), np.tile([0, 1.0, 0], (n, 1)))


def polygon_area(n, r=0.5):
    return 0.5 * n * r * r * math.sin(2 * math.pi / n)


# -- files -----------------------------------------------------------------------------------------------


def write(tmp_path, fmt, *blobs):
    out = tmp_path / f"out.{fmt}"
    records = [(f"solid{i}", b) for i, b in enumerate(blobs)]
    if fmt == "step":
        return cad.stream_ngeom_to_step(records, str(out)), out
    return cad.stream_ngeom_to_ifc(records, str(out)), out


def entities(path):
    """The upper-case name and the arguments of every entity of one record, by its id."""
    found = re.findall(r"^#(\d+)=(\w+)\((.*)\);$", path.read_text(), re.MULTILINE)
    return {int(i): (name.upper(), args) for i, name, args in found}


def named(path, name):
    """The arguments of the entities called `name` in either format."""
    want = name.replace("_", "")
    return [a for n, a in entities(path).values() if n.replace("_", "").removeprefix("IFC") == want]


IFC_FRAME = """ISO-10303-21;
HEADER;
FILE_DESCRIPTION((''),'2;1');
FILE_NAME('','',(''),(''),'','','');
FILE_SCHEMA(('IFC4X3_ADD2'));
ENDSEC;
DATA;
#1=IFCCARTESIANPOINT((0.,0.,0.));
#2=IFCAXIS2PLACEMENT3D(#1,$,$);
#3=IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.);
#4=IFCSIUNIT(*,.PLANEANGLEUNIT.,$,.RADIAN.);
#5=IFCUNITASSIGNMENT((#3,#4));
#6=IFCGEOMETRICREPRESENTATIONCONTEXT($,'Model',3,1.E-5,#2,$);
#7=IFCPROJECT('0aaaaaaaaaaaaaaaaaaaaa',$,'p',$,$,$,$,(#6),#5);
#8=IFCLOCALPLACEMENT($,#2);
"""


def step_as_ifc(path, out):
    """The solids of a STEP file as IFC: the geometry entities have the same names and arguments in both, but
    for the name that starts a STEP entity, and a sphere's centre, which is a placement in IFC."""
    renamed = {"MANIFOLD_SOLID_BREP": "ADVANCED_BREP"}
    lines, last = [], 10**6
    every = entities(path)
    for i, (name, args) in every.items():
        if "PRODUCT" in name or "APPLICATION" in name or "REPRESENTATION" in name or "UNIT" in name:
            continue
        if name.startswith("ARBITRARY"):
            args = args.replace("'',", "$,", 1)
        else:
            args = re.sub(r"^'[^']*',", "", args)
        args = bump(args)
        if name == "SPHERE":
            r, centre = args.split(",")
            last += 1
            lines.append(f"#{last}=IFCAXIS2PLACEMENT3D({centre},$,$);")
            args = f"#{last},{r}"
        lines.append(f"#{i + 100}=IFC{renamed.get(name, name).replace('_', '')}({args});")
    for name, args in every.values():
        item = re.search(r"\(#\d+,#(\d+)\)", args)  # (name,(placement,solid),context); an assembly has no solid
        if name.endswith("SHAPE_REPRESENTATION") and item:
            solid = int(item[1]) + 100
            last += 4
            lines += [
                f"#{last}=IFCSHAPEREPRESENTATION(#6,'Body','SolidModel',(#{solid}));",
                f"#{last + 1}=IFCPRODUCTDEFINITIONSHAPE($,$,(#{last}));",
                f"#{last + 2}=IFCBUILDINGELEMENTPROXY('1{last:021d}',$,'s',$,$,#8,#{last + 1},$,$);",
            ]
    out.write_text(IFC_FRAME + "\n".join(lines) + "\nENDSEC;\nEND-ISO-10303-21;\n")
    return out


def bump(args):
    return re.sub(r"#(\d+)", lambda m: f"#{int(m[1]) + 100}", args)


def volumes(path):
    """The volume of every solid of a file, by ifcopenshell."""
    ifcopenshell = pytest.importorskip("ifcopenshell")
    geom = pytest.importorskip("ifcopenshell.geom")
    if path.suffix == ".step":
        path = step_as_ifc(path, path.with_suffix(".read.ifc"))
    model = ifcopenshell.open(str(path))
    settings = geom.settings()
    settings.set("mesher-linear-deflection", 1e-4)
    settings.set("mesher-angular-deflection", 0.05)
    out = []
    for product in model.by_type("IfcBuildingElementProxy"):
        shape = geom.create_shape(settings, product)  # keep it: in ifcopenshell 0.8.5 its geometry dies with it
        g = shape.geometry
        t = np.array(g.verts).reshape(-1, 3)[np.array(g.faces, int).reshape(-1, 3)]
        out.append(abs(float(np.sum(t[:, 0] * np.cross(t[:, 1], t[:, 2])))) / 6.0)
    return out


def one_solid(tmp_path, fmt, g, root, volume, rel=2e-3):
    stats, path = write(tmp_path, fmt, g.blob(root))
    assert (stats["solids_out"], stats["solids_skipped"], stats["drop_reasons"]) == (1, 0, {})
    assert volumes(path) == pytest.approx([volume], rel=rel)
    return path


# -- angles ----------------------------------------------------------------------------------------------


@both
@pytest.mark.parametrize("angle, turn", [(0.0, 2 * math.pi), (2 * math.pi, 2 * math.pi), (1.25, 1.25), (-1.25, 1.25)])
def test_angle_of_a_revolution(angle, turn, fmt, tmp_path):
    g = Ngeom()
    path = one_solid(tmp_path, fmt, g, revolve(g, angle), 18 * turn)
    (args,) = named(path, "REVOLVED_AREA_SOLID")
    assert float(args.split(",")[-1]) == pytest.approx(angle or turn)


# -- sections --------------------------------------------------------------------------------------------


@both
@pytest.mark.parametrize("edges", ["corners", "lines", "no-curve"])
@pytest.mark.parametrize("n", [6, 8, 12, 48])
def test_a_polygon_is_not_a_disk(n, edges, fmt, tmp_path):
    g = Ngeom()
    path = one_solid(tmp_path, fmt, g, straight_sweep(g, polygon_bound(g, edges, n)), 3 * polygon_area(n), 1e-6)
    assert not named(path, "SWEPT_DISK_SOLID")


@both
def test_arcs_of_other_circles_are_not_a_disk(fmt, tmp_path):
    g = Ngeom()  # the corners are on one circle, and so few points sample an arc that no other is seen
    _, path = write(tmp_path, fmt, g.blob(straight_sweep(g, arcs_bound(g, 24, circle_radius=0.2))))
    assert not named(path, "SWEPT_DISK_SOLID")


@both
def test_a_round_bar_with_a_many_sided_bore_is_not_a_pipe(fmt, tmp_path):
    g = Ngeom()
    root = straight_sweep(g, g.circle_bound(0.5), polygon_bound(g, "lines", 12, 0.4))
    _, path = write(tmp_path, fmt, g.blob(root))
    assert not named(path, "SWEPT_DISK_SOLID")


def disks(path):
    """Outer and inner radius of a file's swept disks, 0 for no bore."""
    out = []
    for args in named(path, "SWEPT_DISK_SOLID"):
        r, inner = args.split(",")[-4:-2]
        out.append((float(r), 0.0 if inner == "$" else float(inner)))
    return out


@both
@pytest.mark.parametrize("arcs", [1, 2, 5])
@pytest.mark.parametrize("inner", [0.0, 0.4])
def test_a_pipe_is_a_swept_disk(inner, arcs, fmt, tmp_path):
    g = Ngeom()
    bound = g.circle_bound if arcs == 1 else lambda r: arcs_bound(g, arcs, r)
    root = straight_sweep(g, *[bound(r) for r in (0.5, inner) if r])
    path = one_solid(tmp_path, fmt, g, root, 3 * math.pi * (0.25 - inner**2))
    assert disks(path) == [(0.5, inner)]


@pytest.mark.parametrize("inner", [0.0, 0.4])
@pytest.mark.parametrize("n", [2, 5])
def test_a_swept_disk_has_the_parameters_of_its_whole_path(n, inner, tmp_path):
    g = Ngeom()  # mandatory in STEP, where a polyline of n points runs from 0 to n - 1; optional in IFC
    path = [(0.0, 0.0, float(z)) for z in range(n)]
    blob = g.blob(straight_sweep(g, *[g.circle_bound(r) for r in (0.5, inner) if r], path=path))
    _, step = write(tmp_path, "step", blob)
    _, ifc = write(tmp_path, "ifc", blob)
    for file, want in ((step, ["0.", f"{n - 1}."]), (ifc, ["$", "$"])):
        (args,) = named(file, "SWEPT_DISK_SOLID")
        assert args.split(",")[-2:] == want
    assert volumes(step) == pytest.approx([(n - 1) * math.pi * (0.25 - inner**2)], rel=2e-3)


@pytest.mark.parametrize("inner", [0.0, 0.4])
def test_a_pipe_from_a_file_is_a_swept_disk_in_ifc_and_a_brep_in_step(inner, tmp_path):
    g = Ngeom()
    root = straight_sweep(g, *[g.circle_bound(r) for r in (0.5, inner) if r])
    _, first = write(tmp_path, "step", g.blob(root))
    assert disks(first) == [(0.5, inner)]  # its section has arcs: the record didn't come from a file
    from_step, from_ifc, again, back = (tmp_path / n for n in ("a.ifc", "b.step", "c.step", "d.ifc"))
    cad.stream_step_to_ifc(str(first), str(from_step), num_threads=1)
    cad.stream_ifc_to_step(str(from_step), str(from_ifc))
    cad.stream_step_to_step(str(first), str(again), num_threads=1)
    cad.stream_step_to_ifc(str(from_ifc), str(back), num_threads=1)
    assert disks(from_step) == [(0.5, inner)]
    assert volumes(from_step) == pytest.approx([3 * math.pi * (0.25 - inner**2)], rel=2e-3)
    # the B-rep is that of the 21-sided polygon that the readers mesh a circle with
    meshed = 3 * (polygon_area(21) - polygon_area(21, inner))
    for path, brep in ((from_ifc, "MANIFOLD_SOLID_BREP"), (again, "MANIFOLD_SOLID_BREP"), (back, "ADVANCED_BREP")):
        assert not named(path, "SWEPT_DISK_SOLID") and len(named(path, brep)) == 1
        assert volumes(path) == pytest.approx([meshed], rel=1e-6)


# -- operands --------------------------------------------------------------------------------------------


OPERANDS = {"sphere": (sphere, HALF_BALL, "SPHERE"), "brep": (cube_brep, 0.5, None)}  # half of each is in the box


@both
@pytest.mark.parametrize("place", ["first", "second"])
@pytest.mark.parametrize("op", ["difference", "union", "intersection"])
@pytest.mark.parametrize("kind", list(OPERANDS))
def test_boolean_operand(kind, op, place, fmt, tmp_path):
    make, half, entity = OPERANDS[kind]
    g = Ngeom()
    a, b = box(g), make(g)
    want = {"difference": 8 - half, "union": 8 + half, "intersection": half}[op]
    if place == "first":
        a, b = b, a
        want = half if op == "difference" else want
    path = one_solid(tmp_path, fmt, g, boolean(g, op, a, b), want, 5e-3)
    assert len(named(path, "BOOLEAN_RESULT")) == 1
    assert len(named(path, entity or {"step": "MANIFOLD_SOLID_BREP", "ifc": "ADVANCED_BREP"}[fmt])) == 1


@both
@pytest.mark.parametrize("inside", ["first", "second"])
def test_nested_booleans(inside, fmt, tmp_path):
    g = Ngeom()
    ball, cube = sphere(g), cube_brep(g, (-0.5, -0.5, -0.5))  # half of it below the box
    if inside == "first":
        root = boolean(g, "difference", boolean(g, "difference", box(g), ball), cube)
    else:
        root = boolean(g, "difference", box(g), boolean(g, "union", ball, cube))
    path = one_solid(tmp_path, fmt, g, root, 8 - HALF_BALL - 0.5)
    assert len(named(path, "BOOLEAN_RESULT")) == 2


def test_a_mirrored_placement_of_a_boolean(tmp_path):
    g = Ngeom()
    blob = g.blob(boolean(g, "difference", boolean(g, "difference", box(g), cube_brep(g)), sphere(g, (1, 0, 1))))
    out = tmp_path / "out.step"
    mirror = [-2.0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 2, 0, 5, 6, 7, 1]  # by columns; twice the size
    stats = cad.stream_ngeom_to_step([("solid", blob, None, [mirror])], str(out))
    assert (stats["solids_out"], stats["drop_reasons"]) == (1, {})
    assert volumes(out) == pytest.approx([8 * (8 - 0.5 - HALF_BALL)], rel=5e-3)


def test_the_ifc_file_is_valid(tmp_path):
    g = Ngeom()  # one file with every form: the rules take seconds to check
    cut, ball, cube = box(g), sphere(g), cube_brep(g)
    roots = [
        revolve(g, 0.0),
        revolve(g, -1.25),
        straight_sweep(g, polygon_bound(g, "lines", 12)),
        straight_sweep(g, g.circle_bound(0.5), g.circle_bound(0.4)),
        *(boolean(g, "difference", *pair) for pair in ((cut, ball), (ball, cut), (cut, cube), (cube, cut))),
        boolean(g, "difference", cut, boolean(g, "union", ball, cube)),
    ]
    stats, path = write(tmp_path, "ifc", *[g.blob(r) for r in roots])
    assert stats["solids_out"] == len(roots)
    ifcopenshell = pytest.importorskip("ifcopenshell")
    validate = pytest.importorskip("ifcopenshell.validate")
    log = validate.json_logger()
    validate.validate(ifcopenshell.open(str(path)), log, express_rules=True)
    assert not log.statements


# -- what can't be written -------------------------------------------------------------------------------


def unwritable():
    """Records with no form in either format, and the reason to count."""
    g, h, k = Ngeom(), Ngeom(), Ngeom()
    flat = h.profile([h.poly_bound([(0, 0), (1, 0)])])
    line = h.add(EXTRUDED_SOLID, struct.pack("<ii4d", flat, h.placement3(), 0, 0, 1.0, 1.0))
    no_faces = g.add(CONNECTED_FACE_SET, struct.pack("<i", 0))
    return {
        "boolean:operand-not-written": g.blob(boolean(g, "difference", box(g), no_faces)),
        "extrusion:degenerate-profile": h.blob(line),
        "sweep:too-few-stations": k.blob(k.sweep(k.profile([k.circle_bound(1)]), PATH[:1], [(1, 0, 0)], [(0, 1, 0)])),
    }


@both
@pytest.mark.filterwarnings("ignore::RuntimeWarning")
@pytest.mark.parametrize("reason", list(unwritable()))
def test_a_solid_that_is_not_written_has_a_reason(reason, fmt, tmp_path):
    g = Ngeom()
    stats, _ = write(tmp_path, fmt, g.blob(box(g)), unwritable()[reason])
    assert (stats["solids_out"], stats["solids_skipped"], stats["drop_reasons"]) == (1, 1, {reason: 1})


@pytest.mark.parametrize("num_threads", [1, 2])
@pytest.mark.parametrize("writer", ["stream_step_to_ifc", "stream_step_to_step"])
def test_step_source_that_is_not_written_has_a_reason(writer, num_threads, tmp_path):
    g = Ngeom()
    _, source = write(tmp_path, "step", g.blob(box(g)))
    text = source.read_text()
    broken = tmp_path / "broken.step"
    broken.write_text(text.replace("ENDSEC;\nEND-ISO", "#9999=MANIFOLD_SOLID_BREP('',#9998);\nENDSEC;\nEND-ISO"))
    stats = getattr(cad, writer)(str(broken), str(tmp_path / "out"), num_threads=num_threads)
    assert (stats["solids_in"], stats["solids_out"], stats["drop_reasons"]) == (2, 1, {"root:no-geometry": 1})
    if num_threads == 1:
        parity = cad.step_parity(str(broken), num_threads=1)
        assert parity["step"]["drop_reasons"] == parity["ifc"]["drop_reasons"] == {"root:no-geometry": 1}
