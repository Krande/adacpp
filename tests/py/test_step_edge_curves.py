"""Edges and faces of a STEP file on curves and surfaces that the reader knew nothing of.

An edge on a HYPERBOLA, PARABOLA, POLYLINE or TRIMMED_CURVE ran straight, a face on a surface of an unknown type became
the plane through its outline, and the face in an ORIENTED_FACE was lost, all without a word. The solids are parts of the
cone of radius 1 and height 2 on z = 0; their volumes and areas are integrals over z.
"""

import json
import math
import re
import shutil
import subprocess

import numpy as np
import pytest
from test_step_cavities import refs
from test_step_to_step_structure import RED, Model, by_stream

from adacpp import cad

PROGRAM = shutil.which("adacpp")
C = 0.1  # where the planes cut the base, on the x axis
S = math.sqrt(1 - C * C)
TURNS = {
    "as it is": (np.eye(3), np.zeros(3)),
    "moved": (np.array([[0, 0.6, 0.8], [1, 0, 0], [0, 0.8, -0.6]]), [5, 6, 7]),
}


def over(z1, f, n=200000):
    """The integral from 0 to z1, by the midpoints."""
    z = (np.arange(n) + 0.5) * z1 / n
    return float(np.sum(f(z)) * z1 / n)


def beyond(r, x):
    """The part of a disk of radius r beyond x."""
    return r * r * np.arccos(np.clip(x / r, -1, 1)) - x * np.sqrt(np.maximum(r * r - x * x, 0))


CUTS = {
    # kept: x > C, cut upright: a hyperbola up to (C, 0, 2 - 2 C)
    "HYPERBOLA": {
        "volume": over(2 - 2 * C, lambda z: beyond(1 - z / 2, C)),
        "cut face": over(2 - 2 * C, lambda z: 2 * np.sqrt(np.maximum((1 - z / 2) ** 2 - C * C, 0))),
        "normal": (-1, 0, 0),
        "along": (0, 1, 0),
        "curve": ((C, 0, 2), (1, 0, 0), (0, 0, -1), (2 * C, C)),
        "side": 1,
    },
    # kept: 2 x + z < 2 C, parallel to a side of the cone: a parabola up to z = 1 + C
    "PARABOLA": {
        "volume": over(1 + C, lambda z: math.pi * (1 - z / 2) ** 2 - beyond(1 - z / 2, C - z / 2)),
        "cut face": over(1 + C, lambda z: np.sqrt(5) * np.sqrt(np.maximum((1 - z / 2) ** 2 - (C - z / 2) ** 2, 0))),
        "normal": (2, 0, 1),
        "along": (0, 1, 0),
        "curve": (((C - 1) / 2, 0, 1 + C), (2, 0, 1), (1, 0, -2), ((1 - C) / (2 * math.sqrt(5)),)),
        "side": -1,
    },
    # kept: x + z < C, less steep than the side: an ellipse up to z = (1 + C) / 1.5
    "ELLIPSE": {
        "volume": over((1 + C) / 1.5, lambda z: math.pi * (1 - z / 2) ** 2 - beyond(1 - z / 2, C - z)),
        "cut face": over(
            (1 + C) / 1.5, lambda z: math.sqrt(8) * np.sqrt(np.maximum((1 - z / 2) ** 2 - (C - z) ** 2, 0))
        ),
        "normal": (1, 0, 1),
        "along": (0, 1, 0),
        "curve": ((19 / 30, 0, -8 / 15), (-1, 0, -1), (-1, 0, 1), (19 / 15 * math.sqrt(2), math.sqrt(361 / 300))),
        "side": -1,
    },
}
ENDLESS = ("HYPERBOLA", "PARABOLA")


class Cone(Model):
    """`written`: how the curve of an edge is, by the name of the edge: "cut" or "arc"."""

    def __init__(self, turn=TURNS["as it is"]):
        super().__init__()
        self.turn, self.by = np.array(turn[0], float), np.array(turn[1], float)

    def at(self, p):
        return self.add(f"CARTESIAN_POINT('',({','.join(repr(float(x)) for x in self.turn @ p + self.by)}))")

    def way(self, d):
        d = self.turn @ np.array(d, float)
        return self.add(f"DIRECTION('',({','.join(repr(float(x)) for x in d / np.linalg.norm(d))}))")

    def place(self, at, z, x):
        return self.add(f"AXIS2_PLACEMENT_3D('',#{self.at(at)},#{self.way(z)},#{self.way(x)})")

    def line(self, a, b):
        vector = self.add(f"VECTOR('',#{self.way(np.subtract(b, a))},1.)")
        return self.add(f"LINE('',#{self.at(a)},#{vector})")

    def polyline(self, points):
        return self.add(f"POLYLINE('',{refs([self.at(p) for p in points])})")

    def loop(self, *edges):
        uses = [self.add(f"ORIENTED_EDGE('',*,*,#{e},.{'FT'[along]}.)") for e, along in edges]
        return self.add(f"FACE_OUTER_BOUND('',#{self.add(f'EDGE_LOOP({chr(39) * 2},{refs(uses)})')},.T.)")

    def cut_curve(self, kind):
        """It runs from y < 0 to y > 0 for the hyperbola, and the other way for the parabola, both seen from outside."""
        at, z, x, sizes = CUTS[kind]["curve"]
        return self.add(f"{kind}('',#{self.place(at, z, x)},{','.join(map(repr, sizes))})")

    def points(self, kind, n):
        at, z, x, sizes = CUTS[kind]["curve"]
        z, x = (np.array(v, float) / np.linalg.norm(v) for v in (z, x))
        y = np.cross(z, x)
        if kind == "HYPERBOLA":
            u = np.linspace(-1, 1, n) * math.asinh(S / sizes[1])
            p = np.outer(sizes[0] * np.cosh(u), x) + np.outer(sizes[1] * np.sinh(u), y)
        elif kind == "ELLIPSE":
            u = np.linspace(-1, 1, n) * math.acos(-(C - at[0]) * math.sqrt(2) / sizes[0])
            p = np.outer(sizes[0] * np.cos(u), x) + np.outer(sizes[1] * np.sin(u), y)
        else:
            u = np.linspace(-1, 1, n) * S / (2 * sizes[0])
            p = np.outer(sizes[0] * u * u, x) + np.outer(2 * sizes[0] * u, y)
        return p + at, bool(y[1] > 0)

    def solid(self, kind, cut=None, arc=None, side=None, oriented=None, against=False):
        """`cut`, `arc`: make another curve of the cut's, and of the circle's. `side`: another surface for the round
        face. `oriented`: what becomes of the round face in the shell. `against`: the cut's edge runs against its curve.
        """
        low, high = (C, -S, 0), (C, S, 0)
        v0, v1 = (self.add(f"VERTEX_POINT('',#{self.at(p)})") for p in (low, high))
        forward = self.points(kind, 2)[1]  # the curve goes from y < 0 to y > 0
        curve = self.cut_curve(kind)
        curve = cut(self, curve) if cut else curve
        ends = (v0, v1) if forward != against else (v1, v0)
        cut_edge = self.add(f"EDGE_CURVE('',#{ends[0]},#{ends[1]},#{curve},.{'TF'[against]}.)")
        up = forward != against  # the edge goes from low to high
        circle = self.add(f"CIRCLE('',#{self.place((0, 0, 0), (0, 0, 1), (1, 0, 0))},1.)")
        circle = arc(self, circle) if arc else circle
        keeps = CUTS[kind]["side"]  # 1: the arc through (1, 0, 0), from low to high; -1: from high to low
        start, end = (v0, v1) if keeps > 0 else (v1, v0)
        arc_edge = self.add(f"EDGE_CURVE('',#{start},#{end},#{circle},.T.)")
        chord = self.add(f"EDGE_CURVE('',#{v0},#{v1},#{self.line(low, high)},.T.)")
        # counter-clockwise, seen from outside: low to high by the arc for the cone, and back by the cut
        round_face = self.loop((arc_edge, True), (cut_edge, up != (keeps > 0)))
        flat = self.loop((cut_edge, up == (keeps > 0)), (chord, keeps < 0))
        base = self.loop((arc_edge, False), (chord, keeps > 0))
        cone = self.place((0, 0, 0), (0, 0, -1), (1, 0, 0))
        cone = self.add(f"CONICAL_SURFACE('',#{cone},1.,{math.atan(0.5)!r})")
        cone = side(self, cone) if side else cone
        plane = self.add(f"PLANE('',#{self.place((C, 0, 0), CUTS[kind]['normal'], CUTS[kind]['along'])})")
        floor = self.add(f"PLANE('',#{self.place((0, 0, 0), (0, 0, -1), (1, 0, 0))})")
        faces = [
            self.add(f"ADVANCED_FACE('',(#{bound}),#{surface},.T.)")
            for bound, surface in ((round_face, cone), (flat, plane), (base, floor))
        ]
        self.faces_of_cone = list(faces)
        if oriented:
            faces[0] = oriented(self, faces[0])
        return self.add(f"MANIFOLD_SOLID_BREP('',#{self.add(f'CLOSED_SHELL({chr(39) * 2},{refs(faces)})')})")


def triangles(path, angle=3.0, closed=False):
    """`closed`: by the mesher that keeps the points of an edge in both of its faces."""
    if closed:
        (blob,) = [b for b, _ in cad.StepNgeomStream(str(path))]
        mesh = cad.tessellate_stream(blob, "cdt", deflection=0.0, angular_deg=angle)
    else:
        mesh = cad.stream_step_to_meshes(str(path), deflection=0.0, angular_deg=angle)
    return np.array(mesh.positions, float).reshape(-1, 3)[np.array(mesh.indices, int).reshape(-1, 3)]


def measured(t):
    """The volume, the area, and the sides of triangles without a partner."""
    t0 = t - t[0, 0]
    normals = np.cross(t0[:, 1] - t0[:, 0], t0[:, 2] - t0[:, 0])
    ids = np.unique(np.round(t.reshape(-1, 3), 5), axis=0, return_inverse=True)[1].reshape(-1, 3)
    sides = {}
    for a, b in np.concatenate([ids[:, [0, 1]], ids[:, [1, 2]], ids[:, [2, 0]]]):
        if a != b:
            sides[min(a, b), max(a, b)] = sides.get((min(a, b), max(a, b)), 0) + (1 if a < b else -1)
    volume = float(np.sum(t0[:, 0] * np.cross(t0[:, 1], t0[:, 2]))) / 6
    return volume, float(np.linalg.norm(normals, axis=1).sum() / 2), sum(1 for n in sides.values() if n)


def area_towards(t, normal):
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    size = np.linalg.norm(n, axis=1)
    flat = n @ normal > 0.99999 * size * np.linalg.norm(normal)
    return float(size[flat].sum() / 2)


def in_occ(path):
    (found,) = [cad.volume(x) for s in cad.read_step_shapes(path.read_bytes(), "M") for x in cad.solids(s.shape)]
    return found


def file(m, solid, tmp_path, name="in.stp"):
    m.part("part", solid)
    return m.write(tmp_path / name)


def check_everywhere(src, tmp_path, volume, tolerance=2e-3, edges="", ifc_edges=""):
    """The mesh, and what other readers find in the written STEP and IFC file."""
    assert measured(triangles(src))[0] == pytest.approx(volume, rel=tolerance)
    v, _, open_sides = measured(triangles(src, closed=True))
    assert v == pytest.approx(volume, rel=tolerance)
    assert not open_sides
    step, ifc, back = tmp_path / "out.stp", tmp_path / "out.ifc", tmp_path / "back.stp"
    for stats in [cad.stream_step_to_step(str(src), str(step), num_threads=n) for n in (3, 1)]:
        assert (stats["drop_reasons"], stats["edges_straightened"], stats["shell_notes"]) == ({}, {}, {})
        assert (stats["edges_analytic"], stats["edges_polyline_approx"]) == (3, 0)
    assert edges in step.read_text()
    assert in_occ(step) == pytest.approx(volume, rel=tolerance)
    for stats in [cad.stream_step_to_ifc(str(src), str(ifc), num_threads=n) for n in (3, 1)]:
        assert (stats["drop_reasons"], stats["edges_straightened"]) == ({}, {})
        assert stats["edges_polyline_approx"] == 0
    assert ifc_edges.lower() in ifc.read_text().lower()
    assert cad.stream_ifc_to_step(str(ifc), str(back))["edges_straightened"] == {}
    assert in_occ(back) == pytest.approx(volume, rel=tolerance)


# -- curves --------------------------------------------------------------------------------------------------


def on_surface(m, curve):
    return m.add(f"SURFACE_CURVE('',#{curve},(),.CURVE_3D.)")


def trimmed(sense, ends=("0.", "1.")):
    def write(m, curve):
        a, b = (f"(PARAMETER_VALUE({t}))" for t in ends)
        return m.add(f"TRIMMED_CURVE('',#{curve},{a},{b},.{'FT'[sense]}.,.PARAMETER.)")

    return write


@pytest.mark.parametrize("against", [False, True], ids=["along", "against"])
@pytest.mark.parametrize("place", TURNS)
@pytest.mark.parametrize("kind", CUTS)
def test_a_cut_cone(kind, place, against, tmp_path):
    m = Cone(TURNS[place])
    src = file(m, m.solid(kind, against=against), tmp_path)
    check_everywhere(
        src, tmp_path, CUTS[kind]["volume"], edges=f"={kind}(", ifc_edges="BSplineCurveWithKnots(2," * (kind in ENDLESS)
    )
    normal = m.turn @ CUTS[kind]["normal"]
    assert area_towards(triangles(src), normal) == pytest.approx(CUTS[kind]["cut face"], rel=1e-3)


@pytest.mark.parametrize("wrap", [on_surface, trimmed(True), lambda m, c: trimmed(True)(m, on_surface(m, c))])
@pytest.mark.parametrize("kind", ENDLESS)
def test_a_curve_in_others(kind, wrap, tmp_path):
    m = Cone()
    src = file(m, m.solid(kind, cut=wrap, arc=wrap), tmp_path)
    check_everywhere(src, tmp_path, CUTS[kind]["volume"], edges=f"={kind}(")


@pytest.mark.parametrize("kind", ENDLESS)
def test_a_trimmed_curve_against_its_basis(kind, tmp_path):
    """The edge runs along the trimmed curve, which runs against a circle that has its axis the other way."""

    def arc(m, _):
        circle = m.add(f"CIRCLE('',#{m.place((0, 0, 0), (0, 0, -1), (0, 1, 0))},1.)")
        return trimmed(False)(m, circle)

    def twice(m, curve):
        return trimmed(False)(m, trimmed(False)(m, curve))

    m = Cone()
    check_everywhere(file(m, m.solid(kind, cut=twice, arc=arc), tmp_path), tmp_path, CUTS[kind]["volume"])


@pytest.mark.parametrize("against", [False, True], ids=["along", "against"])
@pytest.mark.parametrize("longer", [False, True], ids=["to its ends", "a part"])
@pytest.mark.parametrize("kind", ENDLESS)
def test_polyline(kind, longer, against, tmp_path):
    """Its points are on the cut, or it goes on beyond both ends of the edge."""

    def line(m, _):
        points = list(m.points(kind, 41)[0])
        if longer:
            points = [2 * points[0] - points[1], *points, 2 * points[-1] - points[-2]]
        return m.polyline(points)

    m = Cone()
    src = file(m, m.solid(kind, cut=line, against=against), tmp_path)
    volume, _, open_sides = measured(triangles(src, closed=True))
    assert volume == pytest.approx(CUTS[kind]["volume"], rel=3e-3)
    assert not open_sides
    out = tmp_path / "out.stp"
    stats = cad.stream_step_to_step(str(src), str(out))
    assert (stats["edges_analytic"], stats["edges_straightened"], stats["drop_reasons"]) == (3, {}, {})
    assert measured(triangles(out)) == pytest.approx(measured(triangles(src)), abs=1e-9)


def plate(m, kind):
    """What is between the cut's curve and its chord, of thickness 1: planes and a spline surface."""
    (a, tip, b), forward = m.points(kind, 3)
    n = np.array(CUTS[kind]["normal"], float) / np.linalg.norm(CUTS[kind]["normal"])
    at, _, x, sizes = CUTS[kind]["curve"]
    weight = math.cosh(math.asinh(S / sizes[1])) if kind == "HYPERBOLA" else 1.0
    middle = at + sizes[0] / weight * np.array(x) if kind == "HYPERBOLA" else 2 * tip - (a + b) / 2
    low, high = (a, b) if forward else (b, a)
    cuts, chords, corners = [], [], []
    for by in (0 * n, n):
        v, w = (m.add(f"VERTEX_POINT('',#{m.at(p + by)})") for p in (low, high))
        z, x = CUTS[kind]["curve"][1:3]
        curve = m.add(f"{kind}('',#{m.place(at + by, z, x)},{','.join(map(repr, sizes))})")
        ends = (v, w) if forward else (w, v)
        cuts.append(m.add(f"EDGE_CURVE('',#{ends[0]},#{ends[1]},#{curve},.T.)"))
        chords.append(m.add(f"EDGE_CURVE('',#{v},#{w},#{m.line(low + by, high + by)},.T.)"))
        corners.append((v, w))
    ups = [
        m.add(f"EDGE_CURVE('',#{corners[0][k]},#{corners[1][k]},#{m.line(p, p + n)},.T.)")
        for k, p in enumerate((low, high))
    ]
    keeps = CUTS[kind]["side"] > 0
    along, back = forward == keeps, not keeps  # of the cut and the chord, in the face towards n
    faces = [
        (m.loop((cuts[1], along), (chords[1], back)), n),
        (m.loop((chords[0], not back), (cuts[0], not along)), -n),
    ]

    def side(edges, way, low_to_high):
        s, e = (0, 1) if low_to_high else (1, 0)
        return m.loop((edges[0], way), (ups[e], True), (edges[1], not way), (ups[s], False))

    flat = [(side(chords, back, back), np.cross((high - low) * (1 if back else -1), n))]
    faces = [
        m.add(
            f"ADVANCED_FACE('',(#{loop}),#{m.add(f'PLANE({chr(39) * 2},#{m.place(at, normal, (0, 1, 0) if abs(normal[1]) < 0.5 else (1, 0, 0))})')},.T.)"
        )
        for (loop, normal), at in zip(faces + flat, (low + n, low, low))
    ]
    net = ",".join(f"(#{m.at(p)},#{m.at(p + n)})" for p in (a, middle, b))
    weights = ",".join(f"({w!r},{w!r})" for w in (1.0, weight, 1.0))
    surface = m.add(
        f"(BOUNDED_SURFACE()B_SPLINE_SURFACE(2,1,({net}),.UNSPECIFIED.,.F.,.F.,.F.)B_SPLINE_SURFACE_WITH_KNOTS((3,3),(2,2),"
        f"(0.,1.),(0.,1.),.UNSPECIFIED.)GEOMETRIC_REPRESENTATION_ITEM()RATIONAL_B_SPLINE_SURFACE(({weights}))"
        "REPRESENTATION_ITEM('')SURFACE())"
    )
    outwards = bool(np.cross(b - a, n) @ (tip - (a + b) / 2) > 0)
    faces.append(m.add(f"ADVANCED_FACE('',(#{side(cuts, along, keeps)}),#{surface},.{'FT'[outwards]}.)"))
    return m.add(f"MANIFOLD_SOLID_BREP('',#{m.add(f'CLOSED_SHELL({chr(39) * 2},{refs(faces)})')})")


@pytest.mark.parametrize("kind", ENDLESS)
@pytest.mark.parametrize("scale", [(1, 1, 1), (2, 2, 2), (-1, 1, 1), (1, 1, 3), (1, 2, 0.5)])
def test_under_a_matrix(kind, scale, tmp_path):
    """Of an IFC map's operator: turned, and scaled by more than one number, a conic is another one of its kind."""
    m = Cone()
    points = m.points(kind, 400)[0]
    src = file(m, plate(m, kind), tmp_path)
    ((blob, _),) = cad.StepNgeomStream(str(src))
    turn = np.array([[0.8, -0.6, 0], [0.6, 0.8, 0], [0, 0, 1.0]])
    a = np.eye(4)
    a[:3, :3] = turn @ np.diag(scale) @ np.array([[1, 0, 0], [0, 0.6, -0.8], [0, 0.8, 0.6]])
    out = tmp_path / "out.stp"
    stats = cad.stream_ngeom_to_step([("solid", bytes(blob), None, [a.T.ravel().tolist()])], str(out))
    assert (stats["drop_reasons"], stats["faces_out"]) == ({}, 4)
    # OCCT's integral over the rational side is 0.7 % off
    assert in_occ(out) == pytest.approx(CUTS[kind]["cut face"] * abs(np.prod(scale)), rel=1e-2)
    assert re.findall(rf"=({kind})\(", out.read_text()) == [kind] * 2
    # every point of the image is on the written curve of its side, and on its branch
    record = {int(i): body for i, body in re.findall(r"#(\d+)=(.*);", out.read_text())}
    image, off = points @ a[:3, :3].T, []
    for place, sizes in re.findall(rf"{kind}\('',#(\d+),(.*)\)", out.read_text()):
        at, z, x = (
            np.array(eval(record[int(r)].split("'',")[1][:-1])) for r in re.findall(r"#(\d+)", record[int(place)])
        )
        sizes = [float(s) for s in sizes.split(",")]
        u, v, w = np.array([x, np.cross(z, x), z]) @ (image - at).T
        if kind == "HYPERBOLA":
            way = (u / sizes[0]) ** 2 - (v / sizes[1]) ** 2 - 1
        else:
            way = (v**2 / (4 * sizes[0]) - u) / np.ptp(v)
        off.append(max(np.abs(way).max(), np.abs(w).max(), -u.min()))
    assert min(off) < 1e-4


# -- what stays straight, and is counted ---------------------------------------------------------------------


def offset_curve(m, curve):
    return m.add(f"OFFSET_CURVE_3D('',#{curve},0.,.F.,#{m.way((0, 0, 1))})")


def damaged_spline(m, _):
    points = refs([m.at(p) for p in m.points("HYPERBOLA", 4)[0]])
    return m.add(f"B_SPLINE_CURVE_WITH_KNOTS('',3,{points},.UNSPECIFIED.,.F.,.F.,(4,1),(0.,1.),.UNSPECIFIED.)")


def no_branch(m, _):
    return m.add(f"HYPERBOLA('',#{m.place((C, 0, 2), (1, 0, 0), (0, 0, -1))},{2 * C},0.)")


STRAIGHT = {
    "curve:OFFSET_CURVE_3D": offset_curve,
    "curve:damaged": damaged_spline,
    "curve:damaged ": no_branch,
    "curve:PCURVE": lambda m, c: m.add(f"PCURVE('',#{c},#{c})"),
    "curve:COMPOSITE_CURVE": lambda m, c: m.add(
        "(BOUNDED_CURVE()COMPOSITE_CURVE((),.F.)CURVE()GEOMETRIC_REPRESENTATION_ITEM()REPRESENTATION_ITEM(''))"
    ),
    "curve:missing-record": lambda m, c: 999999,
}


@pytest.mark.parametrize("wrap", [None, on_surface], ids=["", "in a surface curve"])
@pytest.mark.parametrize("why", STRAIGHT)
def test_straight_edges_are_counted(why, wrap, tmp_path, capfd):
    """Once, though two faces have the edge; the faces stay."""
    m, want = Cone(), {why.strip(): 1}

    def cut(m, curve):
        curve = STRAIGHT[why](m, curve)
        return wrap(m, curve) if wrap else curve

    src = file(m, m.solid("HYPERBOLA", cut=cut), tmp_path)
    for n in (3, 1):
        for stats in (
            cad.stream_step_to_step(str(src), str(tmp_path / "a.stp"), num_threads=n),
            cad.stream_step_to_ifc(str(src), str(tmp_path / "a.ifc"), num_threads=n),
            cad.step_parity(str(src), num_threads=n)["ifc"],
            cad.step_parity(str(src), num_threads=n)["step"],
        ):
            assert stats["edges_straightened"] == want
            assert (stats["drop_reasons"], stats["faces_out"]) == ({}, 3)
    capfd.readouterr()
    cad.stream_step_to_glb(str(src), str(tmp_path / "a.glb"))
    cad.stream_step_to_mesh(str(src), str(tmp_path / "a.stl"), "stl")
    told = re.findall(r"\[GEOMHEALTH-JSON\] (.*)", capfd.readouterr().err)
    assert [json.loads(t)["edges_straightened"] for t in told] == [want, want]


def test_nothing_to_tell(tmp_path, capfd):
    m = Cone()
    cad.stream_step_to_glb(str(file(m, m.solid("HYPERBOLA"), tmp_path)), str(tmp_path / "a.glb"))
    assert capfd.readouterr().err == ""


@pytest.mark.parametrize(
    "curve, why", [("IFCOFFSETCURVE3D(#1,0.,.F.,#2)", "curve:IFCOFFSETCURVE3D"), (None, "curve:damaged")]
)
def test_straight_edges_from_ifc(curve, why, tmp_path, capfd):
    """The edges of two faces are two records in a written file, so two are counted."""
    m = Cone()
    src, ifc = file(m, m.solid("HYPERBOLA"), tmp_path), tmp_path / "a.ifc"
    cad.stream_step_to_ifc(str(src), str(ifc))
    text = ifc.read_text()
    spline = re.compile(r"IfcRationalBSplineCurveWithKnots\(.*\);", re.IGNORECASE)
    assert len(spline.findall(text)) == 2
    ifc.write_text(spline.sub(lambda s: f"{curve};" if curve else s[0].replace(",3),(0.", ",1),(0."), text))
    stats = cad.stream_ifc_to_step(str(ifc), str(tmp_path / "b.stp"))
    assert stats["edges_straightened"] == {why: 2}
    assert (stats["drop_reasons"], stats["faces_out"]) == ({}, 3)
    capfd.readouterr()
    cad.stream_ifc_to_glb(str(ifc), str(tmp_path / "b.glb"))
    (told,) = re.findall(r"\[GEOMHEALTH-JSON\] (.*)", capfd.readouterr().err)
    assert json.loads(told)["edges_straightened"] == {why: 2}


@pytest.mark.skipif(PROGRAM is None, reason="the program isn't installed")
def test_the_program_tells_the_same(tmp_path):
    m = Cone()
    src = file(m, m.solid("HYPERBOLA", cut=offset_curve), tmp_path)
    for out, want in (
        ("a.ifc", "1 curve:OFFSET_CURVE_3D"),
        ("a.glb", '"edges_straightened":{"curve:OFFSET_CURVE_3D":1}'),
    ):
        run = subprocess.run([PROGRAM, src, tmp_path / out, "--quiet"], capture_output=True, text=True, check=True)
        assert want in run.stderr


# -- surfaces ------------------------------------------------------------------------------------------------


def rectangular(u, v):
    return lambda m, s: m.add(f"RECTANGULAR_TRIMMED_SURFACE('',#{s},0.,6.,-1.,1.,.{'FT'[u]}.,.{'FT'[v]}.)")


@pytest.mark.parametrize("kind", ENDLESS)
def test_rectangular_trimmed_surface(kind, tmp_path):
    bounded = lambda m, s: m.add(f"CURVE_BOUNDED_SURFACE('',#{s},(),.T.)")
    for k, wrap in enumerate([rectangular(True, True), rectangular(False, False), bounded]):
        m = Cone()
        check_everywhere(file(m, m.solid(kind, side=wrap), tmp_path, f"{k}.stp"), tmp_path, CUTS[kind]["volume"])


@pytest.mark.parametrize("senses", [(True, False), (False, True)])
def test_a_trimmed_surface_with_its_normal_turned(senses, tmp_path):
    """One direction is against the basis, so the normal is too, and the face says that it is against that."""
    m = Cone()
    solid = m.solid("PARABOLA", side=rectangular(*senses))
    other_sense(m, m.faces_of_cone[0])
    check_everywhere(file(m, solid, tmp_path), tmp_path, CUTS["PARABOLA"]["volume"])


AXIS = "AXIS1_PLACEMENT('',#{},$)"


def extruded(m, curve):
    return m.add(f"SURFACE_OF_LINEAR_EXTRUSION('',#{curve},#{m.way((0, 0, 1))})")


LEFT_OUT = {
    "surface:RECTANGULAR_COMPOSITE_SURFACE": lambda m, s: m.add(f"RECTANGULAR_COMPOSITE_SURFACE('',((#{s})))"),
    "surface:SURFACE_OF_LINEAR_EXTRUSION-over-OFFSET_CURVE_3D": lambda m, s: extruded(
        m, offset_curve(m, m.cut_curve("PARABOLA"))
    ),
    "surface:SURFACE_OF_LINEAR_EXTRUSION-over-PARABOLA": lambda m, s: extruded(m, m.cut_curve("PARABOLA")),
    "surface:SURFACE_OF_REVOLUTION-over-HYPERBOLA": lambda m, s: m.add(
        f"SURFACE_OF_REVOLUTION('',#{trimmed(False)(m, m.cut_curve('HYPERBOLA'))},#{m.add(AXIS.format(m.at((0, 0, 0))))})"
    ),
    "surface:OFFSET_SURFACE-of-SURFACE_OF_LINEAR_EXTRUSION": lambda m, s: m.add(
        f"OFFSET_SURFACE('',#{rectangular(True, True)(m, extruded(m, m.line((0, 0, 0), (1, 0, 0))))},0.1,.F.)"
    ),
    "surface:OFFSET_SURFACE-without-a-radius": lambda m, s: m.add(
        f"OFFSET_SURFACE('',#{m.add(f'CYLINDRICAL_SURFACE({chr(39) * 2},#{m.place((0, 0, 0), (0, 0, 1), (1, 0, 0))},1.)')},-1.,.F.)"
    ),
    "surface:missing-record": lambda m, s: 999999,
}


@pytest.mark.parametrize("trim", [None, rectangular(True, True)], ids=["", "trimmed"])
@pytest.mark.parametrize("why", LEFT_OUT)
def test_a_face_on_an_unknown_surface_is_left_out(why, trim, tmp_path, capfd):
    m = Cone()
    side = (lambda m, s: trim(m, LEFT_OUT[why](m, s))) if trim else LEFT_OUT[why]
    src = file(m, m.solid("HYPERBOLA", side=side), tmp_path)
    for convert, out in ((cad.stream_step_to_step, "a.stp"), (cad.stream_step_to_ifc, "a.ifc")):
        for n in (3, 1):
            stats = convert(str(src), str(tmp_path / out), num_threads=n)
            assert stats["drop_reasons"] == {why: 1}
            assert (stats["faces_in"], stats["faces_out"], stats["faces_dropped"]) == (3, 2, 1)
    capfd.readouterr()
    cad.stream_step_to_glb(str(src), str(tmp_path / "a.glb"))
    told = json.loads(re.findall(r"\[GEOMHEALTH-JSON\] (.*)", capfd.readouterr().err)[0])
    assert (told["dropped_faces"], told["drop_by_surface"]) == (1, {why: 1})
    flat = CUTS["HYPERBOLA"]["cut face"] + float(beyond(1, C))
    assert measured(triangles(src))[1] == pytest.approx(flat, rel=1e-3)


def test_a_flat_face_without_a_surface_stays(tmp_path):
    m = Cone()
    src = file(m, m.solid("HYPERBOLA"), tmp_path)
    text = src.read_text()
    flat = m.faces_of_cone[1]
    src.write_text(re.sub(rf"(#{flat}=ADVANCED_FACE\('',\(#\d+\)),#\d+", r"\1,$", text))
    assert src.read_text() != text
    check_everywhere(src, tmp_path, CUTS["HYPERBOLA"]["volume"])


# -- faces in others -----------------------------------------------------------------------------------------


def other_sense(m, record):
    """Turn the flag at the end of a record over. Returns the record."""
    at = next(i for i, line in enumerate(m.lines) if line.startswith(f"#{record}="))
    m.lines[at] = re.sub(r"\.([TF])\.\);$", lambda s: f".{'TF'[s[1] == 'T']}.);", m.lines[at])
    return m.lines[at]


def in_a_face(turned=False, levels=1, colour=None):
    """The face in an ORIENTED_FACE; `turned`: the face itself looks the other way, and it turns that over."""

    def write(m, face):
        if turned:
            bound = other_sense(m, face)
            other_sense(m, int(re.search(r"\(#(\d+)\)", bound)[1]))
        for k in range(levels):
            face = m.add(f"ORIENTED_FACE('',*,#{face},.{'FT'[k > 0 or not turned]}.)")
        if colour:
            m.paint(face, colour)
        return face

    return write


@pytest.mark.parametrize("turned", [False, True])
@pytest.mark.parametrize("levels", [1, 3])
def test_oriented_face(turned, levels, tmp_path):
    m = Cone()
    src = file(m, m.solid("PARABOLA", oriented=in_a_face(turned, levels)), tmp_path)
    check_everywhere(src, tmp_path, CUTS["PARABOLA"]["volume"])


@pytest.mark.parametrize("turned", [False, True])
def test_oriented_face_as_a_shape(turned, tmp_path, monkeypatch):
    """A side of a box; OCCT's own reader loses it."""
    m = Cone()
    sides = m.box((0, 0, 0), (1, 2, 3), False)
    sides[0] = in_a_face(turned)(m, sides[0])
    solid = m.add(f"MANIFOLD_SOLID_BREP('',#{m.add(f'CLOSED_SHELL({chr(39) * 2},{refs(sides)})')})")
    src = file(m, solid, tmp_path)
    monkeypatch.setenv("ADACPP_STEP_SHAPES", "native")
    (shape,) = cad.read_step_shapes(src.read_bytes(), "M")
    assert cad.volume(shape.shape) == pytest.approx(6)
    assert len(cad.faces(shape.shape)) == 6


@pytest.mark.parametrize("on", ["the face", "the one around it"])
def test_colour_of_an_oriented_face(on, tmp_path):
    m = Cone()
    solid = m.solid("PARABOLA", oriented=in_a_face(colour=RED if on == "the one around it" else None))
    if on == "the face":
        m.paint(m.faces_of_cone[0], RED)
    src, out = file(m, solid, tmp_path), tmp_path / "out.stp"
    assert cad.stream_step_to_step(str(src), str(out))["not_kept"] == {}
    text = out.read_text()
    (item,) = re.findall(r"=STYLED_ITEM\('color',\(#\d+\),#(\d+)\)", text)
    face = re.search(rf"#{item}=ADVANCED_FACE\('',\(#\d+\),#(\d+)", text)[1]
    assert f"#{face}=CONICAL_SURFACE" in text
    assert len(by_stream(out)) == 1


def test_faces_in_too_many_others(tmp_path, capfd):
    """One that names itself, and a long chain: left out with a reason, and the rest stays."""

    def itself(m, face):
        return m.add(f"ORIENTED_FACE('',*,#{len(m.lines) + 10},.T.)")

    for k, oriented in enumerate((itself, in_a_face(levels=50))):
        m = Cone()
        src = file(m, m.solid("PARABOLA", oriented=oriented), tmp_path, f"{k}.stp")
        stats = cad.stream_step_to_step(str(src), str(tmp_path / "out.stp"))
        assert stats["drop_reasons"] == {"face:ORIENTED_FACE-in-too-many-others": 1}
        assert stats["faces_out"] == 2
        capfd.readouterr()
        cad.stream_step_to_glb(str(src), str(tmp_path / "a.glb"))
        assert "ORIENTED_FACE-in-too-many-others" in capfd.readouterr().err
