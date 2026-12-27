"""OBJ corners keep small details however far from the origin a placement puts the body.

The body is a sheet of triangles with corners 1 mm apart, placed up to 1,000 km away. What is compared is the distance
between the corners of the body, so the 32-bit placement, which may move the body as a whole, plays no part. The
distances of the placements are such that 32-bit floats hold them exactly where a test needs the position itself.
"""

import locale
import math
import re
import struct

import numpy as np
import pytest

cad = pytest.importorskip("adacpp.cad")

TRI_MESH = 68
N = 5  # corners along a side of the sheet
SHEET = np.array([(0.001 * i, 0.001 * j, 0.001 * ((i + j) % 2)) for j in range(N) for i in range(N)])
TRIS = [
    t
    for j in range(N - 1)
    for i in range(N - 1)
    for a in [j * N + i]
    for t in [(a, a + 1, a + N + 1), (a, a + N + 1, a + N)]
]
# Straight, and turned about an axis that lies along none of the others.
AXIS, REF = (1.0, 2.0, 3.0), (3.0, 0.0, -1.0)
STRAIGHT, TURNED = ((0.0, 0.0, 1.0), (1.0, 0.0, 0.0)), (AXIS, REF)


def _frame(axis, ref):
    z = np.array(axis) / np.linalg.norm(axis)
    x = np.array(ref) - np.dot(ref, z) * z
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


def _matrix(turn, at):
    """Column-major 4x4."""
    m = np.eye(4)
    m[:3, :3] = _frame(*turn)
    m[:3, 3] = at
    return m.T.reshape(-1).tolist()


def _blob(pos, tris) -> bytes:
    payload = struct.pack("<i", len(pos)) + b"".join(struct.pack("<3d", *p) for p in pos)
    payload += struct.pack("<i", 3 * len(tris)) + b"".join(struct.pack("<3i", *t) for t in tris)
    head = b"ADANGEOM" + struct.pack("<ii", 1, 1) + struct.pack("<ii", TRI_MESH, len(payload))
    return head + payload + struct.pack("<iii", 1, 0, 4) + b"mesh"


def _step(pos, tris, placements, unit=1.0) -> str:
    """The triangles as one faceted solid, in nested assemblies: placements[0] places the solid's own representation in
    the next one, placements[1] that one in the one after it, and so on. Each is ((axis, ref), location).
    `unit` is the length unit in metres."""
    lines = []

    def ent(text):
        lines.append(f"#{len(lines) + 1}={text};")
        return len(lines)

    def triple(kind, v):
        return ent(f"{kind}('',({','.join(format(float(x), '.12E') for x in v)}))")

    def axis2(turn, at):
        return ent(
            f"AXIS2_PLACEMENT_3D('',#{triple('CARTESIAN_POINT', at)},"
            f"#{triple('DIRECTION', turn[0])},#{triple('DIRECTION', turn[1])})"
        )

    app = ent("APPLICATION_CONTEXT('')")
    pctx = ent(f"PRODUCT_CONTEXT('',#{app},'mechanical')")
    dctx = ent(f"PRODUCT_DEFINITION_CONTEXT('part definition',#{app},'design')")
    length = ent(f"(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT({'.MILLI.' if unit == 0.001 else '$'},.METRE.))")
    if unit not in (1.0, 0.001):
        dims = ent("DIMENSIONAL_EXPONENTS(1.,0.,0.,0.,0.,0.,0.)")
        measure = ent(f"LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE({unit}),#{length})")
        length = ent(f"(CONVERSION_BASED_UNIT('OTHER',#{measure})LENGTH_UNIT()NAMED_UNIT(#{dims}))")
    ctx = ent(
        f"(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNIT_ASSIGNED_CONTEXT((#{length}))REPRESENTATION_CONTEXT('','3D'))"
    )

    def product(name, rep):
        prod = ent(f"PRODUCT('{name}','{name}','',(#{pctx}))")
        form = ent(f"PRODUCT_DEFINITION_FORMATION('','',#{prod})")
        pd = ent(f"PRODUCT_DEFINITION('design','',#{form},#{dctx})")
        shape = ent(f"PRODUCT_DEFINITION_SHAPE('','',#{pd})")
        ent(f"SHAPE_DEFINITION_REPRESENTATION(#{shape},#{rep})")
        return pd

    points = [triple("CARTESIAN_POINT", p) for p in pos]
    faces = []
    for t in tris:
        a, b, c = (np.asarray(pos[k], float) for k in t)
        plane = ent(f"PLANE('',#{axis2((np.cross(b - a, c - a), b - a), a)})")
        loop = ent(f"POLY_LOOP('',({','.join(f'#{points[k]}' for k in t)}))")
        bound = ent(f"FACE_OUTER_BOUND('',#{loop},.T.)")
        faces.append(ent(f"FACE_SURFACE('',(#{bound}),#{plane},.T.)"))
    solid = ent(f"MANIFOLD_SOLID_BREP('',#{ent(f'''CLOSED_SHELL('',({','.join(f'#{f}' for f in faces)}))''')})")
    zero = axis2(STRAIGHT, (0, 0, 0))
    child = ent(f"ADVANCED_BREP_SHAPE_REPRESENTATION('',(#{zero},#{solid}),#{ctx})")
    child_pd = product("body", child)
    for k, (turn, at) in enumerate(placements):
        axis = axis2(turn, at)
        rep = ent(f"SHAPE_REPRESENTATION('',(#{zero},#{axis}),#{ctx})")
        pd = product(f"level{k}", rep)
        how = ent(f"ITEM_DEFINED_TRANSFORMATION('','',#{zero},#{axis})")
        rel = ent(
            f"(REPRESENTATION_RELATIONSHIP('','',#{child},#{rep})"
            f"REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION(#{how})SHAPE_REPRESENTATION_RELATIONSHIP())"
        )
        use = ent(f"NEXT_ASSEMBLY_USAGE_OCCURRENCE('u{k}','','',#{pd},#{child_pd},$)")
        shape = ent(f"PRODUCT_DEFINITION_SHAPE('','',#{use})")
        ent(f"CONTEXT_DEPENDENT_SHAPE_REPRESENTATION(#{rel},#{shape})")
        child, child_pd = rep, pd
    head = "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION((''),'2;1');\nFILE_NAME('','',(''),(''),'','','');\n"
    return (
        f"{head}FILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF'));\nENDSEC;\nDATA;\n"
        + "\n".join(lines)
        + "\nENDSEC;\nEND-ISO-10303-21;\n"
    )


def _write(tmp_path, source, turn, at, fmt="obj"):
    """The sheet, placed once, by either function."""
    out = tmp_path / f"out.{fmt}"
    if source == "step":
        src = tmp_path / "in.stp"
        src.write_text(_step(SHEET, TRIS, [(turn, at)]))
        assert cad.stream_step_to_mesh(str(src), str(out), fmt, num_threads=1) == len(TRIS)
    else:
        rec = ("sheet", _blob(SHEET, TRIS), None, [_matrix(turn, at)], None)
        assert cad.stream_ngeom_to_mesh([rec], str(out), fmt, num_threads=1)["triangles"] == len(TRIS)
    return out


def _triangles(path):
    """(n, 3, 3) corners by triangle, as the faces of the OBJ file name them."""
    v, f = [], []
    for line in path.read_text().splitlines():
        kind, *rest = line.split()
        if kind == "v":
            v.append([float(x) for x in rest])
        else:
            f.append([int(x) - 1 for x in rest])
    return np.array(v)[np.array(f)]


def _detail_error(got, want):
    """The largest error of a corner's place within its body. The triangles are in any order, so each is named by where
    its middle is; the body as a whole may have moved."""

    got, want = (t - t.reshape(-1, 3).mean(axis=0) for t in (got, want))
    assert got.shape == want.shape
    d = np.linalg.norm(got[:, None, :, None, :] - want[None, :, None, :, :], axis=-1)  # triangles x triangles x 3 x 3
    # The corners of a triangle may start at any of the three, but go round the same way.
    turns = [d[:, :, [0, 1, 2], [s % 3, (s + 1) % 3, (s + 2) % 3]].max(axis=-1) for s in range(3)]
    best = np.min(turns, axis=0)
    assert sorted(best.argmin(axis=1)) == list(range(len(want))), "two triangles fell together"
    return best.min(axis=1).max()


@pytest.mark.parametrize("source", ["step", "ngeom"])
@pytest.mark.parametrize("turn", [STRAIGHT, TURNED], ids=["straight", "turned"])
@pytest.mark.parametrize("distance", [1e3, 1e4, 1e5, 1e6])
def test_details_of_a_far_body_are_kept(tmp_path, source, turn, distance):
    out = _write(tmp_path, source, turn, (distance, -distance, distance))
    want = (SHEET @ _frame(*turn).T)[np.array(TRIS)]
    assert _detail_error(_triangles(out), want) < 2e-6


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("source", ["step", "ngeom"])
@pytest.mark.parametrize("turn", [STRAIGHT, TURNED], ids=["straight", "turned"])
@pytest.mark.parametrize("unit, at", [(0.001, 1e9), (0.001, 2.0**30), (0.3048, 2.0**21)])
def test_a_far_body_in_another_unit_keeps_its_place_and_details(tmp_path, source, turn, unit, at, threads):
    """The placement is exact as a 32-bit float, but its product with the unit is not, and neither is the unit: 0.001 as
    one is 4.7e-8 of its value too large, 47 mm at 1,000 km."""
    out = tmp_path / "out.obj"
    if source == "step":
        src = tmp_path / "in.stp"
        src.write_text(_step(SHEET / unit, TRIS, [(turn, (at, -at, 0))], unit=unit))
        cad.stream_step_to_mesh(str(src), str(out), "obj", num_threads=threads)
    else:
        rec = ("sheet", _blob(SHEET / unit, TRIS), None, [_matrix(turn, (at, -at, 0))], None)
        st = cad.stream_ngeom_to_mesh([rec], str(out), "obj", num_threads=threads, unit_scale=unit)
        assert (st["unit_scale"], st["instances_out"], st["triangles"]) == (unit, 1, len(TRIS))
    got, want = _triangles(out), (SHEET @ _frame(*turn).T)[np.array(TRIS)]
    moved = got.reshape(-1, 3).mean(axis=0) - want.reshape(-1, 3).mean(axis=0)
    assert np.abs(moved - (at * unit, -at * unit, 0)).max() < 2e-6
    assert _detail_error(got, want) < 2e-6


@pytest.mark.parametrize("height", [0.5, 2048.5])
def test_far_nested_placements_that_cancel_out(tmp_path, height):
    """1,000 km out and back again: the body stands where the two placements leave it, with its details."""
    src, out = tmp_path / "in.stp", tmp_path / "out.obj"
    src.write_text(_step(SHEET, TRIS, [(TURNED, (1e6, -1e6, 1e6)), (STRAIGHT, (-1e6, 1e6, height - 1e6))]))
    cad.stream_step_to_mesh(str(src), str(out), "obj", num_threads=1)
    want = (SHEET @ _frame(*TURNED).T + (0, 0, height))[np.array(TRIS)]
    got = _triangles(out)
    assert _detail_error(got, want) < 1e-6
    assert np.abs(got.reshape(-1, 3).mean(axis=0) - want.reshape(-1, 3).mean(axis=0)).max() < 1e-6


# ---------------------------------------------------------------------------------------------
# The text of a coordinate


def _coordinates(tmp_path, values):
    """The text of each value, as the x of a corner at the origin of a triangle placed there."""
    blob = _blob([(0, 0, 0), (0, 1, 0), (0, 0, 1)], [(0, 1, 2)])
    out = tmp_path / "c.obj"
    recs = [(f"t{k}", blob, None, [_matrix(STRAIGHT, (x, 2 * k, 0))], None) for k, x in enumerate(values)]
    cad.stream_ngeom_to_mesh(recs, str(out), "obj", num_threads=1)
    lines = [line.split(" ") for line in out.read_text().splitlines() if line.startswith("v ")]
    return [
        next(x for _, x, y, z in lines[3 * k : 3 * k + 3] if (y, z) == (str(2 * k), "0")) for k in range(len(values))
    ]


def test_text_of_exact_values(tmp_path):
    values = [0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 10.0, 1200.0, 0.0625, -1024.03125, 1e6, 16777216.0, 1e10]
    want = ["0", "0", "1", "-1", "0.5", "-0.5", "10", "1200", "0.0625", "-1024.03125", "1000000", "16777216"]
    assert _coordinates(tmp_path, values) == [*want, "10000000000"]


def test_text_has_no_exponent(tmp_path):
    values = [2.0**-20, -(2.0**-30), 1e-15, -1e-15, 1e-16, -1e-16, 1e-30, 2.0**40, -(2.0**70), 2.0**126]
    got = _coordinates(tmp_path, values)
    assert all(re.fullmatch(r"-?\d+(\.\d*[1-9])?", t) for t in got), got
    assert got[2:7] == ["0.000000000000001", "-0.000000000000001", "0", "0", "0"]
    assert [int(t) for t in got[7:]] == [2**40, -(2**70), 2**126]
    assert [float(t) for t in got[:2]] == pytest.approx(values[:2], rel=1e-6)


def test_text_is_as_exact_as_ten_digits(tmp_path):
    rng = np.random.default_rng(1)
    values = np.float32(rng.uniform(1, 10, 4000) * 10.0 ** rng.integers(-5, 9, 4000) * rng.choice([-1, 1], 4000))
    values = [*values.tolist(), *np.float32([0.99999997, 9.999999, 99.99999, 999.99994, 9999.999]).tolist()]
    for text, x in zip(_coordinates(tmp_path, values), values):
        digit = 10.0 ** (math.floor(math.log10(abs(x))) - 9)  # the tenth significant one
        assert abs(float(text) - x) <= 0.5001 * min(digit, 1e-6), (text, x)


def test_text_does_not_depend_on_the_locale(tmp_path):
    before = locale.setlocale(locale.LC_NUMERIC)
    for name in ("de_DE.UTF-8", "de_DE.utf8", "nb_NO.UTF-8", "fr_FR.UTF-8", "German_Germany.1252"):
        try:
            locale.setlocale(locale.LC_NUMERIC, name)
            break
        except locale.Error:
            continue
    else:
        pytest.skip("no locale with a decimal comma here")
    try:
        assert _coordinates(tmp_path, [0.5, 2.0**50]) == ["0.5", str(2**50)]
    finally:
        locale.setlocale(locale.LC_NUMERIC, before)


@pytest.mark.parametrize("bad", [math.nan, math.inf])
def test_a_corner_that_is_no_number_is_an_error(tmp_path, bad):
    with pytest.raises(RuntimeError, match="not a finite number"):
        _coordinates(tmp_path, [1.0, bad])


@pytest.mark.parametrize("source", ["step", "ngeom"])
def test_near_the_origin_the_corners_are_those_of_the_stl(tmp_path, source):
    """Same triangles in the same order in both formats, the OBJ ones within the rounding of a 32-bit float."""
    at = (12.5, -3.25, 0.75)
    obj = _triangles(_write(tmp_path, source, TURNED, at))
    raw = _write(tmp_path, source, TURNED, at, "stl").read_bytes()
    facets = np.frombuffer(raw, np.dtype([("n", "<3f4"), ("v", "<9f4"), ("a", "<u2")]), offset=84)
    stl = facets["v"].reshape(-1, 3, 3)
    assert obj.shape == stl.shape
    assert np.abs(obj - stl).max() < 2e-6
