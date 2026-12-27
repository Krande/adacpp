"""Where a body read from IFC stands: the origin of a representation map, the operator of a mapped item, the product.

The origin of a map was not read, a swept disk stayed where its directrix is whatever its product's placement, and an
operator with some of its axes left out, or with axes not square to each other, sheared the body. The expected
positions are matrices worked out here from the numbers in the file. Where ifcopenshell is installed it has to put the
body at the same place.
"""

import itertools
import math

import numpy as np
import pytest
from test_ifc_scaled_items import Ifc, closed_solids, convert, in_every_format, volume

cad = pytest.importorskip("adacpp.cad")

LO, HI = (0, 0, 0), (1, 2, 3)  # three different sides: a wrong axis shows
CORNERS = np.array(list(itertools.product(*zip(LO, HI))), float)
HOLE = ((0.25, 0.5, -1), (0.75, 1.5, 4))  # takes 1.5 out of the box
PATH, RADIUS = [(0, 0, 0), (0, 0, 2), (0, 3, 2)], 0.25


def matrix(x=(1, 0, 0), y=(0, 1, 0), z=(0, 0, 1), at=(0, 0, 0), scale=(1, 1, 1)):
    m = np.eye(4)
    m[:3, :3] = np.array([x, y, z], float).T * scale
    m[:3, 3] = at
    return m


def base_axes(axis1=None, axis2=None, axis3=None):
    """The axes of a 3D operator: IfcBaseAxis, IfcFirstProjAxis and IfcSecondProjAxis of the IFC schema.

    None where a given axis lies in the others, given or default: the schema has no answer.
    """
    z = np.array(axis3 or (0, 0, 1), float)
    z /= np.linalg.norm(z)
    x = np.array(axis1 or ((0, 1, 0) if np.allclose(np.abs(z), (1, 0, 0)) else (1, 0, 0)), float)
    x -= x @ z * z
    if np.linalg.norm(x) < 1e-9:
        return None
    x /= np.linalg.norm(x)
    y = np.array(axis2 or (0, 1, 0), float)
    y = y - y @ z * z - y @ x * x
    if not axis2 and np.linalg.norm(y) < 1e-5:  # the schema leaves this open
        y = np.cross(z, x)
    if np.linalg.norm(y) < 1e-9:
        return None
    return x, y / np.linalg.norm(y), z


def base_axes_2d(axis1=None, axis2=None):
    """The axes of a 2D operator, by the same function of the schema."""
    if axis1:
        x = np.array(axis1, float) / np.linalg.norm(axis1)
        y = np.array((-x[1], x[0]))
        return x, -y if axis2 and np.dot(axis2, y) < 0 else y
    y = np.array(axis2 or (0, 1), float) / np.linalg.norm(axis2 or (0, 1))
    return np.array((y[1], -y[0])), y


def moved(m, points):
    return np.asarray(points, float) @ m[:3, :3].T + m[:3, 3]


class Placed(Ifc):
    def direction(self, v):
        return self.add("IFCDIRECTION((" + ",".join(repr(float(c)) for c in v) + "))") if v is not None else "$"

    def map_at(self, origin, *items):
        return self.add(f"IFCREPRESENTATIONMAP({origin},{self.shape(*items)})")

    def origin(self, m):
        return self.add(
            f"IFCAXIS2PLACEMENT3D({self.point(*m[:3, 3])},{self.direction(m[:3, 2])},{self.direction(m[:3, 0])})"
        )

    def operator(self, axis1=None, axis2=None, axis3=None, at=(0, 0, 0), scale=(1, 1, 1)):
        a, b, c = (self.direction(v) for v in (axis1, axis2, axis3))
        s = [repr(float(v)) for v in scale]
        if len(set(s)) == 1:
            return self.add(f"IFCCARTESIANTRANSFORMATIONOPERATOR3D({a},{b},{self.point(*at)},{s[0]},{c})")
        return self.add(
            f"IFCCARTESIANTRANSFORMATIONOPERATOR3DNONUNIFORM({a},{b},{self.point(*at)},{s[0]},{c},{s[1]},{s[2]})"
        )

    def target(self, m):
        """The operator whose matrix is `m`, all of its axes given."""
        scale = np.linalg.norm(m[:3, :3], axis=0)
        return self.operator(*(m[:3, :3] / scale).T, at=m[:3, 3], scale=scale)

    def use(self, source, target):
        return self.add(f"IFCMAPPEDITEM({source},{target})")

    def derived(self, axis1, axis2, at, scale):
        a, b, s = self.direction(axis1), self.direction(axis2), [repr(float(v)) for v in scale]
        kind, last = ("", "") if s[0] == s[1] else ("NONUNIFORM", "," + s[1])
        op = self.add(f"IFCCARTESIANTRANSFORMATIONOPERATOR2D{kind}({a},{b},{self.point(*at)},{s[0]}{last})")
        profile = self.add(f"IFCDERIVEDPROFILEDEF(.AREA.,$,{self.outline(LO, HI)},{op},$)")
        return self.add(f"IFCEXTRUDEDAREASOLID({profile},#2,#9,{float(HI[2])!r})")


def by_ifcopenshell(path):
    """The triangles of every product with a body, as ifcopenshell places them; None where it is not installed."""
    try:
        import ifcopenshell
        import ifcopenshell.geom
    except ImportError:
        return None
    settings = ifcopenshell.geom.settings()
    settings.set("use-world-coords", True)
    settings.set("weld-vertices", False)
    tris, file = [], ifcopenshell.open(path)  # kept alive as well
    for product in file.by_type("IfcBuildingElementProxy"):
        shape = ifcopenshell.geom.create_shape(settings, product)  # kept alive while its arrays are read
        points = np.array(shape.geometry.verts, float).reshape(-1, 3)
        tris.append(points[np.array(shape.geometry.faces, int).reshape(-1, 3)])
    return np.concatenate(tris)


def outward(tris):
    """ifcopenshell leaves the triangles of a mirrored body facing inwards."""
    return tris if volume(tris) > 0 else tris[:, ::-1]


def assert_box(tris, m, taken=0.0, rel=1e-5):
    """`tris` are the box CORNERS under `m`, less a hole, and nothing else."""
    want, points = moved(m, CORNERS), tris.reshape(-1, 3)
    assert volume(tris) == pytest.approx((6 - taken) * abs(np.linalg.det(m[:3, :3])), rel=rel)
    np.testing.assert_allclose(points.min(axis=0), want.min(axis=0), atol=1e-4)
    np.testing.assert_allclose(points.max(axis=0), want.max(axis=0), atol=1e-4)
    for corner in want:
        assert np.linalg.norm(points - corner, axis=1).min() < 1e-4, corner


def check_box(tmp_path, m, fmt, want, taken=0.0, ios=True):
    path = m.write(tmp_path / "m.ifc")
    tris = convert(path, tmp_path, fmt)
    assert_box(tris, want, taken)
    assert closed_solids(tris) == 1
    if ios and fmt == "glb" and (other := by_ifcopenshell(path)) is not None:
        assert_box(outward(other), want, taken)


def reported(tmp_path, capfd, m, why):
    """The product of `m` is left out, and said to be."""
    assert cad.stream_ifc_to_step(m.write(tmp_path / "m.ifc"), str(tmp_path / "o.stp"))["products_skipped"] == 1
    err = capfd.readouterr().err
    assert "[IFC-DROPPED]" in err and why in err


# -- the origin of a map ---------------------------------------------------------------------------------

C, S = math.cos(0.4), math.sin(0.4)
ORIGINS = {
    "moved": matrix(at=(10, 0, 0)),
    "turned": matrix((0, 0, 1), (1, 0, 0), (0, 1, 0), at=(1, 2, 3)),
    "turned a little": matrix((C, S, 0), (-S, C, 0), at=(1, 0, 0)),
}
TARGETS = {
    "identity": matrix(),
    "turned": matrix((0, 1, 0), (-1, 0, 0), at=(5, 6, 7)),
    "scaled": matrix(at=(5, 0, 0), scale=(2, 2, 2)),
    "scaled unequally": matrix((0, 1, 0), (-1, 0, 0), at=(5, 0, 0), scale=(2, 3, 0.5)),
    "mirrored": matrix(x=(-1, 0, 0), at=(5, 0, 0)),
}
origins = pytest.mark.parametrize("origin", ORIGINS.values(), ids=ORIGINS)
targets = pytest.mark.parametrize("target", TARGETS.values(), ids=TARGETS)
PRODUCT = matrix(at=(0, 0, 20))


@in_every_format
@targets
@origins
def test_a_map_with_an_origin(origin, target, fmt, tmp_path):
    """The map's body is stated in the system of its origin; the target takes that to the mapped item."""
    m = Placed()
    source = m.map_at(m.origin(origin), m.box(LO, HI))
    m.product(m.use(source, m.target(target)), at=(0, 0, 20))
    check_box(tmp_path, m, fmt, PRODUCT @ target @ origin)


@in_every_format
@pytest.mark.parametrize("turned", [False, True], ids=["moved", "turned"])
def test_a_map_with_a_2d_origin(turned, fmt, tmp_path):
    m = Placed()
    origin = m.add(f"IFCAXIS2PLACEMENT2D({m.point(10, 1)},{m.direction((0, 1)) if turned else '$'})")
    m.product(m.use(m.map_at(origin, m.box(LO, HI)), m.target(TARGETS["scaled"])))
    axes = ((0, 1, 0), (-1, 0, 0)) if turned else ()
    check_box(tmp_path, m, fmt, TARGETS["scaled"] @ matrix(*axes, at=(10, 1, 0)))


@in_every_format
def test_maps_with_origins_inside_each_other(fmt, tmp_path):
    m = Placed()
    outer, inner = (ORIGINS["turned"], TARGETS["scaled unequally"]), (ORIGINS["moved"], TARGETS["turned"])
    item = m.box(LO, HI)
    for origin, target in (inner, outer):
        item = m.use(m.map_at(m.origin(origin), item), m.target(target))
    m.product(item)
    check_box(tmp_path, m, fmt, outer[1] @ outer[0] @ inner[1] @ inner[0])


@in_every_format
@targets
def test_an_opening_whose_map_has_an_origin(target, fmt, tmp_path):
    """The host is not mapped: the opening's origin and target undo each other, but for what is left in `rest`."""
    m = Placed()
    origin = ORIGINS["turned"]
    rest = np.linalg.inv(target @ origin)
    # The hole stated so that it comes to HOLE: its corners taken back through both matrices are a box again.
    lo, hi = np.sort(moved(rest, HOLE), axis=0)
    source = m.map_at(m.origin(origin), m.box(lo.tolist(), hi.tolist()))
    m.opening(m.product(m.box(LO, HI)), m.use(source, m.target(target)))
    # ifcopenshell's OpenCASCADE kernel gives a cutter one averaged scale.
    check_box(tmp_path, m, fmt, matrix(), taken=1.5, ios=target is not TARGETS["scaled unequally"])


@in_every_format
def test_an_opening_in_a_host_whose_map_has_an_origin(fmt, tmp_path):
    m = Placed()
    where = TARGETS["turned"] @ ORIGINS["moved"]
    lo, hi = np.sort(moved(where, HOLE), axis=0)
    source = m.map_at(m.origin(ORIGINS["moved"]), m.box(LO, HI))
    m.opening(m.product(m.use(source, m.target(TARGETS["turned"]))), m.box(lo.tolist(), hi.tolist()))
    check_box(tmp_path, m, fmt, where, taken=1.5)


@pytest.mark.parametrize("fmt", ["glb", "step"])
def test_a_body_of_faces_whose_map_has_an_origin(fmt, tmp_path):
    m = Placed()
    source = m.map_at(m.origin(ORIGINS["turned"]), m.brep(LO, HI))
    m.product(m.use(source, m.target(TARGETS["turned"])))
    check_box(tmp_path, m, fmt, TARGETS["turned"] @ ORIGINS["turned"])


def test_a_far_origin_that_the_target_takes_back_keeps_the_position(tmp_path):
    """Both are 2,000,000 long and leave 0.125: single precision holds steps of 0.125 to 0.25 there."""
    m = Placed()
    source = m.map_at(m.origin(matrix(at=(2_000_000.0625, 0, 0))), m.box(LO, HI))
    m.product(m.use(source, m.target(matrix(at=(-2_000_000, 0, 0)))))
    check_box(tmp_path, m, "glb", matrix(at=(0.0625, 0, 0)))


def test_an_identity_origin_changes_no_byte(tmp_path):
    """However it is written: without axes, with them, or in 2D."""
    outputs = []
    for form in ("IFCAXIS2PLACEMENT3D(#1,$,$)", "IFCAXIS2PLACEMENT3D(#1,#9,#11)", "IFCAXIS2PLACEMENT2D(#1,$)"):
        m = Placed()
        m.lines.append("#11=IFCDIRECTION((1.,0.,0.));\n")
        source = m.map_at(m.add(form), m.box(LO, HI))
        m.product(m.use(source, m.operator((C, S, 0), (-S, C, 0), (0, 0, 1), (0.1, 0.2, 0.3), (1.1, 1.2, 1.3))))
        out = tmp_path / "o.glb"
        cad.stream_ifc_to_glb(m.write(tmp_path / "m.ifc"), str(out), meshopt=False, num_threads=1)
        outputs.append(out.read_bytes())
    assert outputs[0] == outputs[1] == outputs[2]


@pytest.mark.parametrize("opening", [False, True], ids=["body", "opening"])
@pytest.mark.parametrize("what", ["origin", "target"])
def test_a_missing_origin_or_target_is_reported(what, opening, tmp_path, capfd):
    m = Placed()
    source = m.map_at("#99" if what == "origin" else "#2", m.box(LO, HI))
    item = m.use(source, "#99" if what == "target" else m.target(matrix()))
    if opening:
        m.opening(m.product(m.box(LO, HI)), item)
    else:
        m.product(item)
    reported(tmp_path, capfd, m, "#99")


# -- swept disks -----------------------------------------------------------------------------------------


def assert_disk_ends(tris, m, tight):
    """The ends of `tris`, the disk along PATH under `m`, are where they belong. Returns `tris` taken back by `m`."""
    points = tris.reshape(-1, 3)
    around = RADIUS * np.array([(math.cos(a), math.sin(a)) for a in np.linspace(0, 2 * math.pi, 64, endpoint=False)])
    first = np.c_[around, np.zeros(64)]
    last = np.c_[around[:, 0], np.full(64, 3), 2 + around[:, 1]]
    back = moved(np.linalg.inv(m), points)
    for ring, on_plane in ((first, np.abs(back[:, 2]) < 1e-4), (last, np.abs(back[:, 1] - 3) < 1e-4)):
        assert on_plane.any()
        np.testing.assert_allclose(back[on_plane].min(axis=0), ring.min(axis=0), atol=tight)
        np.testing.assert_allclose(back[on_plane].max(axis=0), ring.max(axis=0), atol=tight)
    return back.reshape(-1, 3, 3)


def assert_disk(tris, m, plain):
    """`tris` are the disk along PATH under `m`; `plain` is the volume it has as it is."""
    assert_disk_ends(tris, m, 1e-2)
    assert volume(tris) == pytest.approx(plain * abs(np.linalg.det(m[:3, :3])), rel=1e-3)


def plain_volume(tmp_path):
    m = Placed()
    m.product(m.disk(PATH, RADIUS))
    return volume(convert(m.write(tmp_path / "plain.ifc"), tmp_path, "glb"))


def assert_disk_by_ifcopenshell(path, want):
    """By its ends, extents and surface: in ifcopenshell 0.8.5 some triangles of a bent disk face inwards, so that its
    volume depends on where it stands."""
    if (other := by_ifcopenshell(path)) is None:
        return
    back = assert_disk_ends(other, want, 3e-2)
    np.testing.assert_allclose(back.min(axis=(0, 1)), (-RADIUS, -RADIUS, 0), atol=3e-2)
    np.testing.assert_allclose(back.max(axis=(0, 1)), (RADIUS, 3, 2 + RADIUS), atol=3e-2)
    area = np.linalg.norm(np.cross(back[:, 1] - back[:, 0], back[:, 2] - back[:, 0]), axis=1).sum() / 2
    assert area == pytest.approx(2 * math.pi * RADIUS * (5 + RADIUS), rel=1e-2)  # the side and both ends


def check_disk(tmp_path, m, fmt, want):
    path = m.write(tmp_path / "m.ifc")
    assert_disk(convert(path, tmp_path, fmt), want, plain_volume(tmp_path))
    if fmt == "glb":
        assert_disk_by_ifcopenshell(path, want)


@in_every_format
def test_a_swept_disk_stands_where_its_product_does(fmt, tmp_path):
    m = Placed()
    m.product(m.disk(PATH, RADIUS), at=(7, 0, 0))
    check_disk(tmp_path, m, fmt, matrix(at=(7, 0, 0)))


@in_every_format
@targets
def test_a_mapped_swept_disk_stands_where_its_product_does(target, fmt, tmp_path):
    """Under unequal scales it is no swept disk any more, and still the right body."""
    m = Placed()
    source = m.map_at(m.origin(ORIGINS["turned"]), m.disk(PATH, RADIUS))
    m.product(m.use(source, m.target(target)), at=(0, 0, 20))
    check_disk(tmp_path, m, fmt, PRODUCT @ target @ ORIGINS["turned"])


@targets
def test_a_swept_disk_written_to_ifc_again(target, tmp_path):
    m = Placed()
    m.product(m.use(m.map_at("#2", m.disk(PATH, RADIUS)), m.target(target)), at=(0, 0, 20))
    stream = cad.IfcNgeomStream(m.write(tmp_path / "m.ifc"))
    again = str(tmp_path / "again.ifc")
    cad.stream_ngeom_to_ifc([(meta.id, bytes(blob), None, meta.transforms) for blob, meta in stream], again)
    assert_disk(convert(again, tmp_path, "glb"), PRODUCT @ target, plain_volume(tmp_path))
    assert_disk_by_ifcopenshell(again, PRODUCT @ target)


@in_every_format
def test_a_swept_disk_and_its_opening_move_together(fmt, tmp_path):
    m = Placed()
    m.opening(
        m.product(m.disk([(0, 0, 0), (0, 0, 4)], RADIUS), at=(7, 0, 0)), m.box((-1, -1, 1), (1, 1, 2)), at=(7, 0, 0)
    )
    tris = convert(m.write(tmp_path / "m.ifc"), tmp_path, fmt)
    assert volume(tris) == pytest.approx(math.pi * RADIUS**2 * 3, rel=1.5e-2)
    points = tris.reshape(-1, 3)
    np.testing.assert_allclose(points.min(axis=0), (7 - RADIUS, -RADIUS, 0), atol=1e-2)
    np.testing.assert_allclose(points.max(axis=0), (7 + RADIUS, RADIUS, 4), atol=1e-2)


# -- operators with some axes left out -------------------------------------------------------------------

AXES = {
    "square": ((0, 1, 0), (0, 0, 1), (1, 0, 0)),
    "square, turned a little": ((C, S, 0), (-S, C, 0), (0, 0, 1)),
    "left-handed": ((0, 1, 0), (0, 0, -1), (1, 0, 0)),
    "not square": ((1, 0.3, 0.2), (0.1, 1, 0.4), (0.2, -0.3, 1)),
    "not square, turned": ((-0.2, 1, 0.1), (-1, 0.3, 0.3), (0.5, 0.1, 1)),
}
GIVEN = [g for g in itertools.product((True, False), repeat=3)]
SCALES = {"one scale": (2, 2, 2), "three scales": (2, 3, 0.5)}
scales = pytest.mark.parametrize("scale", SCALES.values(), ids=SCALES)
axes_of = pytest.mark.parametrize("axes", AXES.values(), ids=AXES)


def names(given):
    return "axes " + ("".join(str(k + 1) for k, g in enumerate(given) if g) or "none")


@scales
@pytest.mark.parametrize("given", GIVEN, ids=names)
@axes_of
def test_the_axes_of_an_operator_are_made_square(axes, given, scale, tmp_path, capfd):
    m = Placed()
    stated = [a if g else None for a, g in zip(axes, given)]
    m.product(m.use(m.map(m.box(LO, HI)), m.operator(*stated, at=(5, 6, 7), scale=scale)))
    if (square := base_axes(*stated)) is None:
        reported(tmp_path, capfd, m, "flattened by its placement")
        return
    # ifcopenshell doesn't convert the product where the default of Axis1 is along Axis3.
    ios = stated[0] is not None or stated[2] != (1, 0, 0)
    check_box(tmp_path, m, "glb", matrix(*square, at=(5, 6, 7), scale=scale), ios=ios)


@in_every_format
def test_axes_that_are_not_square_in_every_format(fmt, tmp_path):
    m = Placed()
    axes = AXES["not square"]
    m.product(m.use(m.map(m.box(LO, HI)), m.operator(*axes, scale=(2, 3, 0.5))))
    check_box(tmp_path, m, fmt, matrix(*base_axes(*axes), scale=(2, 3, 0.5)))


@pytest.mark.parametrize("axis3", [(1, 0, 0), (-1, 0, 0)], ids=["x", "against x"])
def test_an_axis3_along_the_default_of_axis1(axis3, tmp_path):
    m = Placed()
    m.product(m.use(m.map(m.box(LO, HI)), m.operator(axis3=axis3)))
    x, _, z = base_axes(axis3=axis3)
    check_box(tmp_path, m, "glb", matrix(x, np.cross(z, x), z), ios=False)


def test_given_axes_along_each_other_are_reported(tmp_path, capfd):
    m = Placed()
    m.product(m.use(m.map(m.box(LO, HI)), m.operator((0, 0, 1), None, (0, 0, 1))))
    reported(tmp_path, capfd, m, "flattened by its placement")


AXES_2D = {
    "square": ((0, 1), (-1, 0)),
    "right-handed": ((C, S), (-S, C)),
    "left-handed": ((C, S), (S, -C)),
    "backwards": ((-1, 0), (0, -1)),
    "not square": ((1, 0.3), (0.2, -1)),
}


@pytest.mark.parametrize("scale", [(2, 2), (2, 0.5)], ids=["one scale", "two scales"])
@pytest.mark.parametrize("given", [(True, True), (True, False), (False, True), (False, False)], ids=names)
@pytest.mark.parametrize("axes", AXES_2D.values(), ids=AXES_2D)
def test_the_axes_of_a_2d_operator(axes, given, scale, tmp_path):
    m = Placed()
    stated = [a if g else None for a, g in zip(axes, given)]
    m.product(m.derived(*stated, (5, 6), scale))
    x, y = base_axes_2d(*stated)
    # ifcopenshell takes 2D axes as they are given: right where they are square unit axes, and Axis1 is there with Axis2.
    ios = axes is not AXES_2D["not square"] and given != (False, True)
    check_box(tmp_path, m, "glb", matrix((*x, 0), (*y, 0), at=(5, 6, 0), scale=(*scale, 1)), ios=ios)


@in_every_format
def test_a_mirrored_2d_operator_in_every_format(fmt, tmp_path):
    m = Placed()
    m.product(m.derived((1, 0), (0, -1), (5, 6), (2, 0.5)))
    check_box(tmp_path, m, fmt, matrix(y=(0, -1, 0), at=(5, 6, 0), scale=(2, 0.5, 1)))


def test_a_profile_flattened_by_its_operator_is_reported(tmp_path, capfd):
    m = Placed()
    m.product(m.derived(None, None, (5, 6), (2, 0)))
    reported(tmp_path, capfd, m, "a profile flattened by its operator")
