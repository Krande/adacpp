"""A face of a sphere, cone or torus is meshed as the part its loops bound, up to its own edges.

A loop that goes round the surface, holds a pole or a tip, or is all the face leaves out was meshed as the band or the
box round it: a ball with a hole through its side came out 57 % too small. The measures are exact ones: volume, area of
each face, and whether every edge of the mesh is used once each way."""

import json
import math
import random
import struct

import numpy as np
import pytest
from round_solids import Ifc, R, Step, across, ball, number, unit

cad = pytest.importorskip("adacpp.cad")

X, Y, Z = np.eye(3)
TRACKS = ("libtess2", "cdt")
DEG = 20.0  # the default; a whole number of them goes round
AROUND = [(x, y, z) for x in (-1, 0, 1) for y in (-1, 0, 1) for z in (-1, 0, 1) if (x, y, z) > (0, 0, 0)]


def read_glb(path):
    """Points, triangles, and the face number of each triangle."""
    data = path.read_bytes()
    n = struct.unpack_from("<I", data, 12)[0]
    head, body = json.loads(data[20 : 20 + n]), data[28 + n :]

    def array(i, kind, width):
        a = head["accessors"][i]
        at = head["bufferViews"][a["bufferView"]].get("byteOffset", 0) + a.get("byteOffset", 0)
        return np.frombuffer(body, kind, a["count"] * width, at).reshape(-1, width)

    (prim,) = [p for m in head["meshes"] for p in m["primitives"]]
    size = head["accessors"][prim["indices"]]["componentType"]
    points = array(prim["attributes"]["POSITION"], "<f4", 3).astype(float)
    triangles = array(prim["indices"], {5123: "<u2", 5125: "<u4"}[size], 1).reshape(-1, 3).astype(int)
    (ranges,) = head["scenes"][0]["extras"]["face_ranges_node0"].values()
    faces = np.full(len(triangles), -1)
    for start, count, _, face in ranges:
        faces[start // 3 : (start + count) // 3] = face
    return points, triangles, faces


def read_triangles(path):
    """Points and triangles of all meshes."""
    data = path.read_bytes()
    n = struct.unpack_from("<I", data, 12)[0]
    head, body = json.loads(data[20 : 20 + n]), data[28 + n :]
    points, triangles, base = [], [], 0
    for prim in (p for m in head["meshes"] for p in m["primitives"]):
        got = []
        for i, width in ((prim["attributes"]["POSITION"], 3), (prim["indices"], 1)):
            a = head["accessors"][i]
            at = head["bufferViews"][a["bufferView"]].get("byteOffset", 0) + a.get("byteOffset", 0)
            kind = {5123: "<u2", 5125: "<u4", 5126: "<f4"}[a["componentType"]]
            got.append(np.frombuffer(body, kind, a["count"] * width, at).reshape(-1, 3))
        points.append(got[0].astype(float))
        triangles.append(got[1].astype(int) + base)
        base += len(got[0])
    return np.concatenate(points), np.concatenate(triangles)


def read_stl(path):
    data = np.frombuffer(path.read_bytes()[84:], np.dtype([("n", "<f4", 3), ("p", "<f4", (3, 3)), ("a", "<u2")]))
    return data["p"].astype(float).reshape(-1, 3), np.arange(3 * len(data)).reshape(-1, 3), None


def convert(source, target, track="libtess2", deg=DEG):
    options = {"angular_deg": deg, "num_threads": 1}
    if target.suffix == ".stl":
        cad.stream_step_to_mesh(str(source), str(target), "stl", deflection=0.0, **options)
        return read_stl(target)
    to_glb = cad.stream_ifc_to_glb if source.suffix == ".ifc" else cad.stream_step_to_glb
    to_glb(str(source), str(target), meshopt=False, face_regions=True, pipeline=track, **options)
    return read_glb(target)


def corners(points, triangles):
    p = points[triangles] - points.mean(axis=0)
    return p[:, 0], p[:, 1], p[:, 2]


def mesh_volume(points, triangles):
    a, b, c = corners(points, triangles)
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6)


def areas(points, triangles):
    a, b, c = corners(points, triangles)
    return np.linalg.norm(np.cross(b - a, c - a), axis=1) / 2


def welded(points):
    """A number for each point, the same for points a millionth of the size apart."""
    p = (points - points.min(axis=0)) / (4e-6 * np.ptp(points, axis=0).max())
    cells, one = np.unique(np.floor(p).astype(int), axis=0, return_inverse=True)
    at = {c: i for i, c in enumerate(map(tuple, cells.tolist()))}
    root = np.arange(len(cells))
    # cells with a neighbour are few: only there can one point lie in two
    for (x, y, z), i in at.items():
        for dx, dy, dz in AROUND:
            j = at.get((x + dx, y + dy, z + dz))
            if j is not None:
                root[root == root[j]] = root[i]
    return root[one.reshape(-1)]


def open_edges(points, triangles):
    """How many edges aren't used as often one way as the other."""
    t = welded(points)[triangles]
    a, b = np.concatenate([t[:, [0, 1]], t[:, [1, 2]], t[:, [2, 0]]]).T
    edge, use = np.unique(np.minimum(a, b) * len(points) + np.maximum(a, b), return_inverse=True)
    return int(np.count_nonzero(np.bincount(use, weights=np.sign(b - a), minlength=len(edge))))


def check(mesh, volume, face_areas, scale=1.0, rel=0.02, small=0.0):
    points, triangles, faces = mesh
    assert mesh_volume(points, triangles) * scale**3 == pytest.approx(volume, rel=rel)
    if faces is None:
        return
    of = np.bincount(faces, weights=areas(points, triangles), minlength=len(face_areas)) * scale**2
    assert len(of) == len(face_areas)
    whole = sum(face_areas)
    for i, (got, exact) in enumerate(zip(of, face_areas)):
        assert got == pytest.approx(exact, rel=2 * rel, abs=small * whole), f"face {i}"


BALLS = {
    "hole through its side": {"cuts": [], "holes": [(X, 20.0)]},
    "cut flat at its side": {"cuts": [(X, 25.0)]},
    "cut flat at its pole": {"cuts": [(Z, 25.0)]},
    "cut flat in the middle, upright": {"cuts": [(Y, 0.0)]},
    "cut flat past its middle": {"cuts": [(X, -30.0)]},
    "cut through its pole": {"cuts": [((1, 0, 1), R * math.sqrt(0.5))]},
    "a pole on the edge of a hole": {"cuts": [], "holes": [((math.sin(0.4), 0, math.cos(0.4)), R * math.sin(0.4))]},
    "cut on all six sides": {"cuts": [(s * a, 40.0) for a in (X, Y, Z) for s in (1, -1)]},
    "a hole and four cuts": {"cuts": [(s * a, 38.0) for a in (Y, Z) for s in (1, -1)], "holes": [(X, 15.0)]},
}


def same_counts(got, was):
    """As many triangles as before, but for rounding: where a length lies on the edge of being divided once more, the
    compiler and its maths library decide. The other way of meshing is far outside of this: 1154 triangles for the
    ball's 1592, 36 and 401 for the cones' 277 to 1494, 1458 for the torus's 2240."""
    return got == pytest.approx(was, rel=0.02, abs=4)


COARSE = {"cut flat past its middle": 0.04}  # a shallow cap: 18 chords round its edge
# No face of these is one that was wrong, so they stay as they were: the right part, but the band round the ball divides
# the edge it shares with the flat face, which doesn't.
OPEN = {("cut flat past its middle", "libtess2")}
OPEN |= {(name, track) for name in ("cut flat at its pole", "cut through its pole") for track in TRACKS}
TURN = np.linalg.qr(np.array([[0.3, -0.8, 0.5], [0.9, 0.2, -0.1], [0.1, 0.6, 0.9]]))[0]
TURN *= np.linalg.det(TURN)
WAS = {"libtess2": [16, 1592], "cdt": [106, 1592]}  # triangles of each face
CONE_WAS = {
    "without its tip": {"libtess2": [277, 16, 16], "cdt": [722, 106, 106]},
    "its loop begins on the seam": {"libtess2": [1494, 94, 16], "cdt": [1494, 495, 106]},
}
FEW = list(BALLS)[:3]
MOVES = {"at the origin": None, "turned": (TURN, np.zeros(3)), "far away": (TURN, np.array((3e5, -2e5, 1e5)))}


@pytest.mark.parametrize("track", TRACKS)
@pytest.mark.parametrize("kind", [Step, Ifc])
@pytest.mark.parametrize(
    "name, move", [(n, "at the origin") for n in BALLS] + [(n, m) for n in FEW for m in MOVES if MOVES[m]]
)
def test_ball(name, move, kind, track, tmp_path):
    f = kind(MOVES[move])
    faces, volume, exact = ball(f, **BALLS[name])
    source = tmp_path / f"ball.{kind.__name__.lower()}"
    f.write(source, faces)
    mesh = convert(source, tmp_path / "ball.glb", track)
    check(mesh, volume, exact, scale=1000.0, rel=COARSE.get(name, 0.02))
    points, triangles, _ = mesh
    if move != "far away" and (name, track) not in OPEN:  # there a float is 0.03 of these millimetres
        assert open_edges(points, triangles) == 0


@pytest.mark.parametrize("name", BALLS)
def test_ball_as_stl(name, tmp_path):
    f = Step()
    faces, volume, exact = ball(f, **BALLS[name])
    f.write(tmp_path / "ball.step", faces)
    points, triangles, _ = convert(tmp_path / "ball.step", tmp_path / "ball.stl")
    scale = 1000.0 if np.ptp(points[:, 1]) < 1 else 1.0
    check((points, triangles, None), volume, exact, scale, rel=COARSE.get(name, 0.02))


def test_ball_that_was_right_stays_as_it_was(tmp_path):
    f = Step()
    faces, volume, exact = ball(f, **BALLS["cut flat at its pole"])
    f.write(tmp_path / "ball.step", faces)
    for track in TRACKS:
        mesh = convert(tmp_path / "ball.step", tmp_path / "ball.glb", track)
        check(mesh, volume, exact, scale=1000.0)
        assert same_counts(np.bincount(mesh[2]).tolist(), WAS[track])


def small_rods(f, n):
    """n cylinders beside each other, with their volume and areas like `ball`."""
    r, h = 1.0, 3.0
    faces, exact = [], []
    for i in range(n):
        low = np.array((100.0 + 3 * (i % 30), 3.0 * (i // 30), 0.0))
        for at, z in ((low, -Z), (low + h * Z, Z)):
            faces.append(f.face(f.surface("PLANE", at, z), [(at, Z, r, z is Z)]))
            exact.append(math.pi * r * r)
        faces.append(
            f.face(f.surface("CYLINDRICAL_SURFACE", low, Z, r), [(low, Z, r, True), (low + h * Z, Z, r, False)])
        )
        exact.append(2 * math.pi * r * h)
    return faces, n * math.pi * r * r * h, exact


# A solid is meshed as a whole below 64 faces; from there on several threads may share it, and in a file like the last
# one they mesh it in slices that don't know of each other.
@pytest.mark.parametrize("track", TRACKS)
@pytest.mark.parametrize("count, cuts, rods", [(63, [Y], 20), (64, [Y, -Y], 20), (2103, [Y], 700)])
def test_drilled_ball_of_many_faces(count, cuts, rods, track, tmp_path):
    f = Step()
    drilled, beside = ball(f, [(d, 40.0) for d in cuts], [(X, 15.0)]), small_rods(f, rods)
    solids = [tuple(a + b for a, b in zip(drilled, beside))]
    f.by, f.edges = np.array((0.0, 0.0, 200.0)), {}
    solids.append(ball(f, [(Y, 25.0)]))
    f.write(tmp_path / "balls.step", *(s[0] for s in solids))
    assert len(solids[0][0]) == count
    meshes = []
    for threads in (1, 3):
        target = tmp_path / f"{threads}.glb"
        cad.stream_step_to_glb(
            str(tmp_path / "balls.step"),
            str(target),
            angular_deg=DEG,
            num_threads=threads,
            meshopt=False,
            pipeline=track,
        )
        points, triangles = read_triangles(target)
        assert mesh_volume(points, triangles) * 1e9 == pytest.approx(sum(s[1] for s in solids), rel=0.02)
        assert areas(points, triangles).sum() * 1e6 == pytest.approx(sum(sum(s[2]) for s in solids), rel=0.02)
        if count < 64:
            assert open_edges(points, triangles) == 0
        corner = points[triangles].reshape(-1, 9)
        meshes.append(corner[np.lexsort(corner.T)])
    assert np.array_equal(*meshes)


@pytest.mark.parametrize("track", TRACKS)
@pytest.mark.parametrize("deg", [20.0, 5.0])
@pytest.mark.parametrize("mirror", [False, True], ids=["as built", "mirrored"])
@pytest.mark.parametrize("tube", [0.1, 0.4, 1.0])
def test_whole_torus(tube, mirror, deg, track, tmp_path):
    """Its loop is the two seams, each along and back. Mirrored they go round it the other way, and it came out empty."""
    solid = cad.build_torus((0, 0, 0), (0, 0, 1), 1.2, tube)
    if mirror:
        solid = cad.transform(solid, np.diag([-1.0, 1.0, 1.0, 1.0])[:3].ravel().tolist())
    mesh = step_mesh(solid, tmp_path, track, deg)
    volume, area = 2 * math.pi**2 * 1.2 * tube**2, 4 * math.pi**2 * 1.2 * tube
    check(mesh, volume, [area], rel=0.005 if mirror and deg == 5.0 else 0.02)
    assert open_edges(*mesh[:2]) == 0


@pytest.mark.parametrize("track", TRACKS)
@pytest.mark.parametrize("mirror", [False, True], ids=["as built", "mirrored"])
def test_whole_ball(mirror, track, tmp_path):
    """OCCT writes it with a point for a loop, no edges: all of the surface, in a grid as fine as asked for."""
    solid = placed(cad.build_sphere((0, 0, 0), 1.0), Z, mirror=mirror)
    mesh = step_mesh(solid, tmp_path, track)
    check(mesh, 4 / 3 * math.pi, [4 * math.pi], rel=0.05)
    assert open_edges(*mesh[:2]) == 0
    assert same_counts(len(mesh[1]), 324)  # 756 in the finer grid of a ball with a seam


@pytest.mark.parametrize("track", TRACKS)
@pytest.mark.parametrize("up_first", [True, False])
def test_whole_ball_with_a_seam(up_first, track, tmp_path):
    """Its loop is half a circle from pole to pole, along and back: its mesh was open there."""
    f = Step()
    poles = [f.add(f.name("VERTEX_POINT", f.point(R * z))) for z in (-Z, Z)]
    circle = f.add(f.name("CIRCLE", f"{f.axes((0, 0, 0), -Y, -Z)},{number(R)}"))  # from the lower pole by way of X
    seam = f.add(f.name("EDGE_CURVE", f"{poles[0]},{poles[1]},{circle},.T."))
    ways = ".T.", ".F."
    uses = [f.add(f.name("ORIENTED_EDGE", f"*,*,{seam},{way}")) for way in (ways if up_first else ways[::-1])]
    bound = f.add(f.name("FACE_OUTER_BOUND", f"{f.add(f.name('EDGE_LOOP', f'({uses[0]},{uses[1]})'))},.T."))
    surface = f.add(f.name("SPHERICAL_SURFACE", f"{f.axes((0, 0, 0), Z, X)},{number(R)}"))
    f.write(tmp_path / "ball.step", [f.add(f.name("ADVANCED_FACE", f"({bound}),{surface},.T."))])
    mesh = convert(tmp_path / "ball.step", tmp_path / "ball.glb", track)
    check(mesh, 4 / 3 * math.pi * R**3, [4 * math.pi * R * R], scale=1000.0, rel=0.05)
    assert open_edges(*mesh[:2]) == 0


def test_torus_that_was_right_stays_as_it_was(tmp_path):
    """On the other track the mesh of a whole torus was closed already."""
    mesh = step_mesh(cad.build_torus((0, 0, 0), (0, 0, 1), 1.2, 0.4), tmp_path, "cdt")
    assert same_counts(len(mesh[1]), 2240)


def placed(shape, z, at=(0.0, 0.0, 0.0), mirror=False):
    """`shape` with its own z along `z`, its origin at `at`."""
    z = unit(z)
    x = across(z)
    y = np.cross(z, x) * (-1 if mirror else 1)
    m = np.column_stack([x, y, z, at])
    return cad.transform(shape, m.ravel().tolist())


def rod(z, at, r, length=8.0):
    """A cylinder of that length with the middle of its axis at `at`."""
    return placed(cad.make_cylinder(r, length), z, np.asarray(at, float) - unit(z) * length / 2)


def beyond(z, at):
    """What lies on the side of a plane through `at` to which `z` points."""
    return placed(
        cad.make_box(8.0, 8.0, 8.0), z, np.asarray(at, float) + 4 * unit(z)
    )  # it has its origin in the middle


def cone():
    return cad.build_cone((0, 0, 0), (0, 0, 1), 1.0, 2.0)


def torus():
    return cad.build_torus((0, 0, 0), (0, 0, 1), 1.5, 0.5)


CUT = {
    "cone, its tip cut from the side": lambda: (cone(), [rod((0.1, 1, 0), (0.35, 0, 1.6), 0.3)]),
    "cone, cut beside its tip": lambda: (cone(), [beyond((1, 0, 0.2), (0.2, 0, 1.0))]),
    "cone with a hole": lambda: (cone(), [rod((1, 0.2, 0), (0, 0, 0.6), 0.25)]),
    "torus cut from outside": lambda: (torus(), [beyond(X, (1.6, 0, 0))]),
    "torus cut from inside": lambda: (torus(), [rod(Z, (0, 0, 0), 1.15)]),
    "torus with a hole": lambda: (torus(), [rod(X, (0, 0, 0), 0.2)]),
    "torus, half of it": lambda: (torus(), [beyond(X, (0, 0, 0))]),
    "torus, less than half cut away": lambda: (torus(), [beyond(X, (0.4, 0, 0))]),
    "torus, one side": lambda: (torus(), [beyond(Z, (0, 0, 0))]),
    "ball with two holes": lambda: (cad.make_sphere(1.0), [rod(X, (0, 0.4, 0), 0.25), rod(X, (0, -0.4, 0.1), 0.2)]),
    "ball cut obliquely through its pole": lambda: (cad.make_sphere(1.0), [beyond((1, 0.3, 1), (0, 0, 1))]),
    "ball with a dent at its side": lambda: (
        cad.make_sphere(1.0),
        [placed(cad.make_sphere(0.6), (0.2, 1, 0.3), (1.0, 0.1, 0.0))],
    ),
}


def cut(solid, tools):
    for tool in tools:
        solid = cad.boolean("DIFFERENCE", solid, tool)
    return solid


def step_mesh(solid, tmp_path, track, deg=DEG):
    cad.write_step([solid], ["solid"], [(0.5, 0.5, 0.5)], str(tmp_path / "solid.step"))
    return convert(tmp_path / "solid.step", tmp_path / "solid.glb", track, deg)


# The right part of each face, but a neighbour divides an edge they share.
OPEN_CUTS = {"cone, cut beside its tip", "cone with a hole", "torus, one side"}
# Not mirrored: OCCT writes the edges between the torus and its neighbours the same way round for both faces, so the
# torus gets the other part: 42 to 51 % of the volume is lost.
NOT_MIRRORED = {"torus cut from inside", "torus, one side"}


@pytest.mark.parametrize("track", TRACKS)
@pytest.mark.parametrize("name, mirror", [(n, False) for n in CUT] + [(n, True) for n in CUT if n not in NOT_MIRRORED])
def test_cut(name, mirror, track, tmp_path):
    solid = placed(cut(*CUT[name]()), (0.2, -0.5, 0.8), (3.0, -2.0, 1.0), mirror)
    mesh = step_mesh(solid, tmp_path, track)
    check(mesh, cad.volume(solid), [cad.area(f) for f in cad.faces(solid)], rel=0.03)
    if track == "cdt" and name not in OPEN_CUTS:
        assert open_edges(*mesh[:2]) == 0


def test_torus_that_used_up_its_triangles(tmp_path):
    """Its part was right, but the triangles ran out between the many points of its edges: 10 % of the volume was lost."""
    solid = cut(*CUT["torus, half of it"]())
    source = tmp_path / "solid.step"
    cad.write_step([solid], ["solid"], [(0.5, 0.5, 0.5)], str(source))
    cad.stream_step_to_glb(
        str(source), str(tmp_path / "solid.glb"), angular_deg=5.0, num_threads=1, meshopt=False, face_regions=True
    )
    mesh = read_glb(tmp_path / "solid.glb")
    check(mesh, cad.volume(solid), [cad.area(f) for f in cad.faces(solid)], rel=0.005)
    assert len(mesh[1]) < 20000


def random_solid(seed):
    r = random.Random(seed)
    z = [unit([r.gauss(0, 1) for _ in range(3)]) for _ in range(3)]
    solid = (cad.make_sphere(1.0), cone(), torus())[seed % 3]
    tools = []
    for i in range(1 + r.randrange(2)):
        at = np.array([r.uniform(-0.8, 0.8) for _ in range(3)])
        tools.append(
            (
                rod(z[i], at, r.uniform(0.15, 0.6)),
                beyond(z[i], at + z[i] * 0.4),
                placed(cad.make_sphere(0.6), z[i], at),
            )[r.randrange(3)]
        )
    return placed(cut(solid, tools), z[2], [r.uniform(-2, 2) for _ in range(3)])


UNCUT = (1, 2, 1)  # faces of a ball, a cone, a torus that no tool has met


@pytest.mark.parametrize("track", TRACKS)
def test_random_cuts(track, tmp_path):
    wrong = []
    for seed in range(15):
        solid = random_solid(seed)
        if len(cad.solids(solid)) != 1 or len(cad.faces(solid)) == UNCUT[seed % 3]:
            continue
        mesh = step_mesh(solid, tmp_path, track)
        try:
            check(mesh, cad.volume(solid), [cad.area(f) for f in cad.faces(solid)], rel=0.03, small=0.002)
        except AssertionError as e:
            wrong.append((seed, str(e).split("\n")[0]))
    assert wrong == []


@pytest.mark.parametrize("track", TRACKS)
@pytest.mark.parametrize("deg", [20.0, 10.0, 5.0])
@pytest.mark.parametrize("name", ["cone", "cone on a cylinder"])
def test_whole_cone(name, deg, track, tmp_path):
    """With a loop that begins at the rim its mesh was folded over at the seam and the tip, and open there."""
    solid = cone()
    if name != "cone":
        solid = cad.boolean("UNION", placed(solid, Z, (0, 0, 1)), placed(cad.make_cylinder(1.0, 1.0), Z))
        assert len(cad.faces(solid)) == 3
    mesh = step_mesh(solid, tmp_path, track, deg)
    points, triangles, faces = mesh
    exact = np.array([cad.area(f) for f in cad.faces(solid)])
    got = np.bincount(faces, weights=areas(points, triangles), minlength=len(exact))
    if track == "cdt" or name == "cone":  # the default track divides the rim of the cylinder on its own
        assert open_edges(points, triangles) == 0
    chords = round(360 / deg)  # round a circle, so many leave this share of its area
    share = chords / (2 * math.pi) * math.sin(2 * math.pi / chords)
    assert np.all(got <= exact * 1.00001)  # nothing is covered twice
    assert np.all(got >= exact * share * 0.999)
    assert share * 0.999 <= mesh_volume(points, triangles) / cad.volume(solid) <= 1


@pytest.mark.parametrize("name", CONE_WAS)
def test_cone_that_was_right_stays_as_it_was(name, tmp_path):
    if name == "without its tip":
        solid = cut(cone(), [beyond(Z, (0, 0, 1))])
    else:
        solid = cad.boolean("UNION", placed(cone(), Z, (0, 0, 1)), cad.make_cylinder(1.0, 1.0))
    for track in TRACKS:
        mesh = step_mesh(solid, tmp_path, track)
        check(mesh, cad.volume(solid), [cad.area(f) for f in cad.faces(solid)])
        assert same_counts(np.bincount(mesh[2]).tolist(), CONE_WAS[name][track])
