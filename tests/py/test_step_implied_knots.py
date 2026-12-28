"""B-splines of a STEP file that leave their knots to their type.

UNIFORM_CURVE, QUASI_UNIFORM_CURVE and BEZIER_CURVE, and the same three for surfaces, have no knots: the type says
what they are. They used to be read as nothing, which made such an edge straight and such a face the plane fitted to
its outline: a quarter cylinder of volume 1.5708 came out as 1.38 or 1.0, without an error.

Each spline here is the same quarter circle, or the cylinder over it: its control points are worked out for the knots
its type implies, which are written out below by hand. So every kind has the same volume, and the same mesh as the
solid with those knots in the file.
"""

import json
import math
import re
import struct
from itertools import groupby

import numpy as np
import pytest

cad = pytest.importorskip("adacpp.cad")

EXACT = math.pi / 2  # radius 1, height 2

# Name: (type, degree, knots, rational).
KINDS = {
    "uniform": ("UNIFORM", 3, [-3, -2, -1, 0, 1, 2, 3, 4], False),
    "uniform, 3 spans": ("UNIFORM", 3, [-3, -2, -1, 0, 1, 2, 3, 4, 5, 6], False),
    "uniform, weights": ("UNIFORM", 2, [-2, -1, 0, 1, 2, 3], True),
    "quasi-uniform": ("QUASI_UNIFORM", 3, [0, 0, 0, 0, 1, 1, 1, 1], False),
    "quasi-uniform, 3 spans": ("QUASI_UNIFORM", 3, [0, 0, 0, 0, 1, 2, 3, 3, 3, 3], False),
    "quasi-uniform, weights": ("QUASI_UNIFORM", 2, [0, 0, 0, 1, 2, 2, 2], True),
    "Bezier": ("BEZIER", 3, [0, 0, 0, 0, 1, 1, 1, 1], False),
    "Bezier, 3 spans": ("BEZIER", 3, [0, 0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3], False),
    "Bezier, weights": ("BEZIER", 2, [0, 0, 0, 1, 1, 1], True),
    "Bezier, 2 spans, weights": ("BEZIER", 2, [0, 0, 0, 1, 1, 2, 2, 2], True),
}
ACROSS = {"UNIFORM": [-1, 0, 1, 2], "QUASI_UNIFORM": [0, 0, 1, 1], "BEZIER": [0, 0, 1, 1]}  # degree 1, 2 points

# The quarter circle as one Bezier segment, in x, y and the weight: the exact one, and the cubic without weights
# that is 0.0003 off at most.
_C, _K = math.sqrt(0.5), 4 / 3 * (math.sqrt(2) - 1)
CONIC = [(1, 0, 1), (_C, _C, _C), (0, 1, 1)]
CUBIC = [(1, 0, 1), (1, _K, 1), (_K, 1, 1), (0, 1, 1)]


# -- the splines -----------------------------------------------------------------------------------------


def control_points(knots, rational):
    """[(x, y, weight)] of the quarter circle in these knots: the segment's blossom at each run of `degree` knots."""
    segment = np.array(CONIC if rational else CUBIC, float)
    p = len(segment) - 1
    n = len(knots) - p - 1
    first, last = knots[p], knots[n]
    points = []
    for i in range(n):
        row = segment
        for knot in knots[i + 1 : i + 1 + p]:
            t = (knot - first) / (last - first)
            row = row[:-1] * (1 - t) + row[1:] * t
        x, y, w = row[0]
        points.append((x / w, y / w, w))
    return points


def numbers(values):
    return f"({','.join(f'{v:.15f}' for v in values)})"


def multiplicities(knots):
    return f"({','.join(str(len(list(run))) for _, run in groupby(knots))})"


def distinct(knots):
    return numbers(sorted(set(knots)))


class Step:
    """The statements of a file with one quarter cylinder in it."""

    def __init__(self):
        self.lines = []

    def add(self, statement):
        self.lines.append(f"#{len(self.lines) + 1}={statement};\n")
        return f"#{len(self.lines)}"

    def point(self, *xyz):
        return self.add(f"CARTESIAN_POINT('',{numbers(xyz)})")

    def direction(self, *xyz):
        return self.add(f"DIRECTION('',{numbers(xyz)})")

    def axes(self, at, z, x):
        return self.add(f"AXIS2_PLACEMENT_3D('',{self.point(*at)},{self.direction(*z)},{self.direction(*x)})")

    def spline(self, noun, kind, form, base, knots, weights):
        """`form`: "simple", one record unless it has weights; "complex", one for each type; "written": with knots."""
        with_knots = f"B_SPLINE_{noun}_WITH_KNOTS"
        if form != "complex" and not weights:
            if form == "written":
                return self.add(f"{with_knots}('',{base},{knots},.UNSPECIFIED.)")
            return self.add(f"{kind}_{noun}('',{base})")
        own = f"{with_knots}({knots},.UNSPECIFIED.)" if form == "written" else f"{kind}_{noun}()"
        parts = ["REPRESENTATION_ITEM('')", "GEOMETRIC_REPRESENTATION_ITEM()", own, f"BOUNDED_{noun}()", f"{noun}()"]
        parts.append(f"B_SPLINE_{noun}({base})")
        if weights:
            parts.insert(1, f"RATIONAL_B_SPLINE_{noun}({weights})")
        # By name, as files have them. "complex" keeps the order above, with the type and weights before the points.
        return self.add(f"({''.join(parts if form == 'complex' else sorted(parts))})")

    def arc(self, name, form, z):
        if name == "conic":
            return self.add(f"CIRCLE('',{self.axes((0, 0, z), (0, 0, 1), (1, 0, 0))},1.)")
        kind, degree, knots, rational = KINDS[name]
        points = control_points(knots, rational)
        base = f"{degree},({','.join(self.point(x, y, z) for x, y, _ in points)}),.UNSPECIFIED.,.F.,.F."
        weights = numbers(w for *_, w in points) if rational else None
        return self.spline("CURVE", kind, form, base, f"{multiplicities(knots)},{distinct(knots)}", weights)

    def wall(self, name, form, arc_first):
        """The curved surface, and whether its normal looks outwards. `arc_first`: the arc runs along u."""
        if name == "conic":
            return self.add(f"CYLINDRICAL_SURFACE('',{self.axes((0, 0, 0), (0, 0, 1), (1, 0, 0))},1.)"), ".T."
        kind, degree, knots, rational = KINDS[name]
        grid = [[(x, y, z, w) for z in (0, 2)] for x, y, w in control_points(knots, rational)]
        u, v = (degree, knots), (1, ACROSS[kind])
        if not arc_first:
            grid, u, v = [list(row) for row in zip(*grid, strict=True)], v, u
        rows = ",".join(f"({','.join(self.point(*p[:3]) for p in row)})" for row in grid)
        base = f"{u[0]},{v[0]},({rows}),.UNSPECIFIED.,.F.,.F.,.F."
        weights = f"({','.join(numbers(p[3] for p in row) for row in grid)})" if rational else None
        written = f"{multiplicities(u[1])},{multiplicities(v[1])},{distinct(u[1])},{distinct(v[1])}"
        surface = self.spline("SURFACE", kind, form, base, written, weights)
        return surface, ".T." if arc_first else ".F."

    def solid(self, arcs, wall):
        """`arcs(z)` gives the curve at a height, `wall` the curved surface and its sense."""
        corners = {f"{p}{z}": (*xy, z) for z in (0, 2) for p, xy in {"o": (0, 0), "a": (1, 0), "b": (0, 1)}.items()}
        vertices = {k: self.add(f"VERTEX_POINT('',{self.point(*xyz)})") for k, xyz in corners.items()}
        edges = {}
        for name in ("o0a0", "o0b0", "o2a2", "o2b2", "o0o2", "a0a2", "b0b2", "a0b0", "a2b2"):
            p, q = name[:2], name[2:]
            if p[0] == "a" and q[0] == "b":
                curve = arcs(corners[p][2])
            else:
                along = np.subtract(corners[q], corners[p]) / math.dist(corners[q], corners[p])
                vector = self.add(f"VECTOR('',{self.direction(*along)},1.)")
                curve = self.add(f"LINE('',{self.point(*corners[p])},{vector})")
            edges[p, q] = self.add(f"EDGE_CURVE('',{vertices[p]},{vertices[q]},{curve},.T.)")

        def plane(at, z, x):
            return self.add(f"PLANE('',{self.axes(at, z, x)})"), ".T."

        faces = []
        for (surface, sense), loop in (
            (plane((0, 0, 0), (0, 0, -1), (1, 0, 0)), ("o0", "b0", "a0")),
            (plane((0, 0, 2), (0, 0, 1), (1, 0, 0)), ("o2", "a2", "b2")),
            (plane((0, 0, 0), (0, -1, 0), (1, 0, 0)), ("o0", "a0", "a2", "o2")),
            (plane((0, 0, 0), (-1, 0, 0), (0, 1, 0)), ("o0", "o2", "b2", "b0")),
            (wall, ("a0", "b0", "b2", "a2")),
        ):
            uses = []
            for p, q in zip(loop, (*loop[1:], loop[0]), strict=True):
                edge, along = (edges[p, q], ".T.") if (p, q) in edges else (edges[q, p], ".F.")
                uses.append(self.add(f"ORIENTED_EDGE('',*,*,{edge},{along})"))
            outline = self.add(f"EDGE_LOOP('',({','.join(uses)}))")
            bound = self.add(f"FACE_OUTER_BOUND('',{outline},.T.)")
            faces.append(self.add(f"ADVANCED_FACE('',({bound}),{surface},{sense})"))
        shell = self.add(f"CLOSED_SHELL('',({','.join(faces)}))")
        return self.add(f"MANIFOLD_SOLID_BREP('quarter',{shell})")

    def product(self, solid):
        metre = self.add("(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT($,.METRE.))")
        radian = self.add("(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.))")
        steradian = self.add("(NAMED_UNIT(*)SI_UNIT($,.STERADIAN.)SOLID_ANGLE_UNIT())")
        accuracy = self.add(f"UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-6),{metre},'','')")
        context = self.add(
            f"(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT(({accuracy}))"
            f"GLOBAL_UNIT_ASSIGNED_CONTEXT(({metre},{radian},{steradian}))REPRESENTATION_CONTEXT('',''))"
        )
        shape = self.add(f"ADVANCED_BREP_SHAPE_REPRESENTATION('',({solid}),{context})")
        application = self.add("APPLICATION_CONTEXT('')")
        discipline = self.add(f"PRODUCT_CONTEXT('',{application},'')")
        product = self.add(f"PRODUCT('quarter','quarter','',({discipline}))")
        formation = self.add(f"PRODUCT_DEFINITION_FORMATION('','',{product})")
        used_in = self.add(f"PRODUCT_DEFINITION_CONTEXT('',{application},'')")
        definition = self.add(f"PRODUCT_DEFINITION('','',{formation},{used_in})")
        properties = self.add(f"PRODUCT_DEFINITION_SHAPE('','',{definition})")
        self.add(f"SHAPE_DEFINITION_REPRESENTATION({properties},{shape})")

    def write(self, path):
        path.write_text(
            "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION((''),'2;1');\nFILE_NAME('','',(''),(''),'','','');\n"
            f"FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));\nENDSEC;\nDATA;\n{''.join(self.lines)}ENDSEC;\nEND-ISO-10303-21;\n"
        )
        return str(path)


def write_quarter(path, arcs="conic", wall="conic", form="simple", arc_first=True):
    s = Step()
    s.product(s.solid(lambda z: s.arc(arcs, form, z), s.wall(wall, form, arc_first)))
    return s.write(path)


# -- measuring -------------------------------------------------------------------------------------------


def volume(triangles):
    return float(np.sum(triangles[:, 0] * np.cross(triangles[:, 1], triangles[:, 2]))) / 6


def stl_triangles(path):
    data = path.read_bytes()
    (n,) = struct.unpack_from("<I", data, 80)
    rows = np.frombuffer(data, np.dtype([("normal", "<3f4"), ("corners", "<9f4"), ("rest", "<u2")]), n, 84)
    return rows["corners"].reshape(-1, 3, 3).astype(float)


def glb_triangles(path):
    """The triangles of a GLB written without meshopt, turned back from y up: that keeps the volume."""
    data = path.read_bytes()
    (n,) = struct.unpack_from("<I", data, 12)
    gltf, binary = json.loads(data[20 : 20 + n]), data[28 + n :]

    def array(accessor, width):
        a = gltf["accessors"][accessor]
        view = gltf["bufferViews"][a["bufferView"]]
        dtype = {5123: np.uint16, 5125: np.uint32, 5126: np.float32}[a["componentType"]]
        return np.frombuffer(
            binary, dtype, width * a["count"], view.get("byteOffset", 0) + a.get("byteOffset", 0)
        ).reshape(-1, width)

    parts = [p for mesh in gltf["meshes"] for p in mesh["primitives"]]
    return np.concatenate(
        [array(p["attributes"]["POSITION"], 3).astype(float)[array(p["indices"], 1)].reshape(-1, 3, 3) for p in parts]
    )


def stl_volume(source, tmp_path):
    target = tmp_path / "mesh.stl"
    cad.stream_step_to_mesh(source, str(target), "stl", deflection=0.0, angular_deg=3.0)
    return volume(stl_triangles(target))


def glb_volume(source, tmp_path, convert=cad.stream_step_to_glb):
    target = tmp_path / "mesh.glb"
    assert convert(source, str(target), angular_deg=3.0, meshopt=False) == 1
    return volume(glb_triangles(target))


def close_to_exact(got):
    return got == pytest.approx(EXACT, abs=0.004)  # 0.0024 of it is the mesh at 3 degrees


# Which of the arcs and the wall are splines, and how their records are written.
PARTS = {"arcs": (True, False), "wall": (False, True), "both": (True, True)}


@pytest.fixture(params=PARTS)
def parts(request):
    return PARTS[request.param]


def quarter(path, name, parts, **options):
    return write_quarter(path, *(name if spline else "conic" for spline in parts), **options)


# -- tests -----------------------------------------------------------------------------------------------


def test_control(tmp_path):
    source = write_quarter(tmp_path / "in.stp")
    assert close_to_exact(stl_volume(source, tmp_path))
    assert close_to_exact(glb_volume(source, tmp_path))


@pytest.mark.parametrize("name", KINDS)
def test_control_written_knots(tmp_path, name, parts):
    source = quarter(tmp_path / "in.stp", name, parts, form="written")
    assert close_to_exact(stl_volume(source, tmp_path))
    assert close_to_exact(glb_volume(source, tmp_path))


@pytest.mark.parametrize("form", ["simple", "complex"])
@pytest.mark.parametrize("name", KINDS)
def test_meshes(tmp_path, name, parts, form):
    source = quarter(tmp_path / "in.stp", name, parts, form=form)
    assert close_to_exact(stl_volume(source, tmp_path))
    assert close_to_exact(glb_volume(source, tmp_path))
    implied = stl_triangles(tmp_path / "mesh.stl")

    stl_volume(quarter(tmp_path / "written.stp", name, parts, form="written"), tmp_path)
    np.testing.assert_array_equal(implied, stl_triangles(tmp_path / "mesh.stl"))


@pytest.mark.parametrize("name", KINDS)
def test_arc_along_v(tmp_path, name):
    source = quarter(tmp_path / "in.stp", name, (True, True), arc_first=False)
    assert close_to_exact(stl_volume(source, tmp_path))


@pytest.mark.parametrize("name", KINDS)
def test_step_to_step(tmp_path, name, parts):
    source, target = quarter(tmp_path / "in.stp", name, parts), tmp_path / "out.stp"
    stats = cad.stream_step_to_step(source, str(target))
    assert (stats["faces_out"], stats["faces_dropped"], stats["edges_polyline_approx"]) == (5, 0, 0)
    assert close_to_exact(stl_volume(str(target), tmp_path))
    # The written file has the knots, so OCC reads what the implied ones were taken for.
    (shape,) = [s.shape for s in cad.read_step_shapes(target.read_bytes(), "M")]
    assert cad.volume(shape) == pytest.approx(EXACT, abs=0.001)


@pytest.mark.parametrize("name", KINDS)
def test_step_to_ifc(tmp_path, name, parts):
    source, target = quarter(tmp_path / "in.stp", name, parts), tmp_path / "out.ifc"
    stats = cad.stream_step_to_ifc(source, str(target))
    assert (stats["faces_out"], stats["faces_dropped"], stats["edges_polyline_approx"]) == (5, 0, 0)
    # The volume alone doesn't tell: a plane through true arcs comes close to it too.
    assert len(re.findall(r"=IfcPlane\(", target.read_text(), re.IGNORECASE)) == 4
    assert close_to_exact(glb_volume(str(target), tmp_path, cad.stream_ifc_to_glb))


@pytest.mark.parametrize("name", [name for name in KINDS if name == "Bezier" or not name.startswith("Bezier")])
def test_occ_takes_the_same_knots(tmp_path, name, parts):
    """OCC works the knots out by itself. Not of Bezier splines with weights or several spans, which it gets wrong."""
    source = tmp_path / "in.stp"
    quarter(source, name, parts)
    (shape,) = [s.shape for s in cad.read_step_shapes(source.read_bytes(), "M")]
    assert cad.volume(shape) == pytest.approx(EXACT, abs=0.001)


# (type, the arguments after the name) of a wall that has no knots to work out.
POINTS_3 = "(({0},{1}),({2},{3}),({4},{5}))"
REFUSED_WALLS = {
    "Bezier, no whole segments": ("BEZIER_SURFACE", "3,1,(({0},{1}),({0},{1}),({2},{3}),({4},{5}),({4},{5}))"),
    "Bezier, too few points": ("BEZIER_SURFACE", f"3,1,{POINTS_3}"),
    "quasi-uniform, too few points": ("QUASI_UNIFORM_SURFACE", f"3,1,{POINTS_3}"),
    "uniform, too few points": ("UNIFORM_SURFACE", f"3,1,{POINTS_3}"),
    "degree 0": ("BEZIER_SURFACE", f"0,1,{POINTS_3}"),
    "degree -2": ("QUASI_UNIFORM_SURFACE", f"-2,1,{POINTS_3}"),
    "degree 2000000000": ("UNIFORM_SURFACE", f"2,2000000000,{POINTS_3}"),
    "no points": ("QUASI_UNIFORM_SURFACE", "2,1,()"),
    "rows of different length": ("QUASI_UNIFORM_SURFACE", "2,1,(({0},{1}),({2}),({4},{5}))"),
    "no type that has knots": ("B_SPLINE_SURFACE", f"2,1,{POINTS_3}"),
    "unknown knots": ("PIECEWISE_BEZIER_SURFACE", f"2,1,{POINTS_3}"),
}


@pytest.mark.parametrize("name", REFUSED_WALLS)
def test_refused_wall_is_a_dropped_face(tmp_path, name):
    kind, arguments = REFUSED_WALLS[name]
    s = Step()
    points = [s.point(x, y, z) for x, y in ((1, 0), (1, 1), (0, 1)) for z in (0, 2)]
    wall = s.add(f"{kind}('',{arguments.format(*points)},.UNSPECIFIED.,.F.,.F.,.F.)")
    s.product(s.solid(lambda z: s.arc("conic", "simple", z), (wall, ".T.")))
    source = s.write(tmp_path / "in.stp")

    stats = cad.stream_step_to_step(source, str(tmp_path / "out.stp"))
    assert (stats["faces_out"], stats["faces_dropped"]) == (4, 1)
    # No plane stands in for the wall: the triangles of the other four faces are all there are.
    stl_volume(source, tmp_path)
    middle = stl_triangles(tmp_path / "mesh.stl").mean(axis=1)
    on_wall = (middle[:, 0] > 1e-6) & (middle[:, 1] > 1e-6) & (middle[:, 2] > 1e-6) & (middle[:, 2] < 2 - 1e-6)
    assert len(middle) > 4 and not on_wall.any()
