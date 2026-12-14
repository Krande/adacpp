"""The native STEP and IFC writers write one vertex per distinct corner.

They looked a corner up by a hash of its coordinates and took an equal hash for an equal corner. The
hash was the same for (x, y, z) and (-x, -y, z) at many sizes, so a shape centred on the origin came
out with opposite corners merged: wrong geometry, and no error.
"""

import itertools
import re

import pytest

cad = pytest.importorskip("adacpp.cad")

_HEADER = """ISO-10303-21;
HEADER;
FILE_DESCRIPTION(('synthetic box'),'2;1');
FILE_NAME('','',(''),(''),'test','','');
FILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF { 1 0 10303 442 1 1 4 }'));
ENDSEC;
DATA;
#1=APPLICATION_CONTEXT('managed model based 3d engineering');
#2=PRODUCT_CONTEXT('',#1,'mechanical');
#3=PRODUCT_DEFINITION_CONTEXT('part definition',#1,'design');
#4=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT($,.METRE.));
#5=(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.));
#6=(NAMED_UNIT(*)SI_UNIT($,.STERADIAN.)SOLID_ANGLE_UNIT());
#7=(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNIT_ASSIGNED_CONTEXT((#4,#5,#6))REPRESENTATION_CONTEXT('Context','3D'));
"""

# corner indices (x + 2y + 4z) of each face, counter-clockwise seen from outside, its normal and x direction
_FACES = [
    ((0, 2, 3, 1), (0, 0, -1), (1, 0, 0)),
    ((4, 5, 7, 6), (0, 0, 1), (1, 0, 0)),
    ((0, 4, 6, 2), (-1, 0, 0), (0, 1, 0)),
    ((1, 3, 7, 5), (1, 0, 0), (0, 1, 0)),
    ((0, 1, 5, 4), (0, -1, 0), (1, 0, 0)),
    ((2, 6, 7, 3), (0, 1, 0), (1, 0, 0)),
]


def _box_step(lo, hi) -> str:
    """A box as a B-rep with shared vertices and edges."""
    lines: list[str] = []

    def emit(body: str) -> int:
        lines.append(f"#{len(lines) + 8}={body};")
        return len(lines) + 7

    def triple(kind: str, v) -> int:
        return emit(f"{kind}('',({','.join(f'{float(c):.6f}' for c in v)}))")

    corners = [tuple((lo, hi)[(i >> axis) & 1][axis] for axis in range(3)) for i in range(8)]
    vertices = [emit(f"VERTEX_POINT('',#{triple('CARTESIAN_POINT', c)})") for c in corners]
    edges: dict[tuple[int, int], int] = {}

    def oriented(a: int, b: int) -> int:
        key = (min(a, b), max(a, b))
        if key not in edges:
            p, q = corners[key[0]], corners[key[1]]
            length = sum(abs(u - v) for u, v in zip(p, q))
            vector = emit(f"VECTOR('',#{triple('DIRECTION', [(v - u) / length for u, v in zip(p, q)])},1.)")
            line = emit(f"LINE('',#{triple('CARTESIAN_POINT', p)},#{vector})")
            edges[key] = emit(f"EDGE_CURVE('',#{vertices[key[0]]},#{vertices[key[1]]},#{line},.T.)")
        return emit(f"ORIENTED_EDGE('',*,*,#{edges[key]},{'.T.' if a < b else '.F.'})")

    faces = []
    for ring, normal, xdir in _FACES:
        loop = emit(f"EDGE_LOOP('',({','.join(f'#{oriented(a, b)}' for a, b in zip(ring, ring[1:] + ring[:1]))}))")
        bound = emit(f"FACE_OUTER_BOUND('',#{loop},.T.)")
        origin = triple("CARTESIAN_POINT", corners[ring[0]])
        axis = emit(f"AXIS2_PLACEMENT_3D('',#{origin},#{triple('DIRECTION', normal)},#{triple('DIRECTION', xdir)})")
        plane = emit(f"PLANE('',#{axis})")
        faces.append(emit(f"ADVANCED_FACE('',(#{bound}),#{plane},.T.)"))
    shell = emit(f"CLOSED_SHELL('',({','.join(f'#{f}' for f in faces)}))")
    brep = emit(f"MANIFOLD_SOLID_BREP('box',#{shell})")
    rep = emit(f"ADVANCED_BREP_SHAPE_REPRESENTATION('box',(#{brep}),#7)")
    product = emit("PRODUCT('box','box','',(#2))")
    formation = emit(f"PRODUCT_DEFINITION_FORMATION('','',#{product})")
    definition = emit(f"PRODUCT_DEFINITION('design','',#{formation},#3)")
    shape = emit(f"PRODUCT_DEFINITION_SHAPE('','',#{definition})")
    emit(f"SHAPE_DEFINITION_REPRESENTATION(#{shape},#{rep})")
    return _HEADER + "\n".join(lines) + "\nENDSEC;\nEND-ISO-10303-21;\n"


def _written_corners(text: str) -> list[tuple[float, ...]]:
    """The coordinates of every vertex point in a STEP or IFC file."""
    points = {
        m[1]: tuple(float(c) for c in m[2].split(","))
        for m in re.finditer(r"#(\d+)=(?:IFC)?CARTESIAN_?POINT\((?:'[^']*',)?\(([^)]*)\)\)", text, re.IGNORECASE)
    }
    return [points[m[1]] for m in re.finditer(r"=(?:IFC)?VERTEX_?POINT\((?:'[^']*',)?#(\d+)\)", text, re.IGNORECASE)]


@pytest.mark.parametrize("writer, suffix", [("stream_step_to_step", "stp"), ("stream_step_to_ifc", "ifc")])
@pytest.mark.parametrize("size", [(1.0, 1.0, 1.0), (0.3, 0.2, 4.0), (2.0, 6.0, 0.5), (0.011, 0.007, 0.013)])
@pytest.mark.parametrize("centred", [True, False])
def test_every_corner_of_a_box_is_written(tmp_path, writer, suffix, size, centred):
    lo = tuple(-s / 2 if centred else 10.0 for s in size)
    hi = tuple(a + s for a, s in zip(lo, size))
    src, out = tmp_path / "box.stp", tmp_path / f"out.{suffix}"
    src.write_text(_box_step(lo, hi))

    getattr(cad, writer)(str(src), str(out))

    corners = _written_corners(out.read_text())
    expected = list(itertools.product(*zip(lo, hi)))
    assert len(corners) == 8, "one vertex per corner, shared by its edges"
    assert sorted(tuple(round(c, 6) for c in p) for p in corners) == sorted(
        tuple(round(c, 6) for c in p) for p in expected
    )
