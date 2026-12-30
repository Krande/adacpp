"""A cut whose first operand has more than 1,024 faces keeps its second one.

The STEP reader drops the records it has parsed after every 1,024 faces, to keep its memory small. The record of a
BOOLEAN_RESULT is one of them, and the number of the second operand was read from it after the first operand: from
memory that was free by then. That often went well by luck, so each file is read in a process of its own, where glibc
is told to overwrite memory as it is freed (MALLOC_PERTURB_): it then fails every time, and ends that process alone.
"""

import os
import struct
import subprocess
import sys

import pytest

cad = pytest.importorskip("adacpp.cad")

BOOLEAN, SPHERE = 52, 53  # record tags
MANY = 1100

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux"), reason="only glibc overwrites freed memory on request (MALLOC_PERTURB_)"
)


class Step:
    def __init__(self):
        self.lines = []

    def add(self, body):
        self.lines.append(f"#{len(self.lines) + 1}={body};")
        return f"#{len(self.lines)}"

    def brep(self, faces):
        """A shell that lists one triangle `faces` times."""
        a, b, c = (self.add(f"CARTESIAN_POINT('',({p}))") for p in ("0.,0.,0.", "1.,0.,0.", "0.,1.,0."))
        loop = self.add(f"POLY_LOOP('',({a},{b},{c}))")
        bound = self.add(f"FACE_OUTER_BOUND('',{loop},.T.)")
        axes = self.add(f"AXIS2_PLACEMENT_3D('',{a},$,$)")
        plane = self.add(f"PLANE('',{axes})")
        face = self.add(f"ADVANCED_FACE('',({bound}),{plane},.T.)")
        shell = self.add(f"CLOSED_SHELL('',({','.join([face] * faces)}))")
        return self.add(f"MANIFOLD_SOLID_BREP('',{shell})")

    def sphere(self, radius):
        centre = self.add("CARTESIAN_POINT('',(0.,0.,0.))")
        return self.add(f"SPHERE('',{radius}.,{centre})")

    def boolean(self, operator, a, b):
        return self.add(f"BOOLEAN_RESULT('',.{operator}.,{a},{b})")

    def write(self, path, item):
        unit = self.add("(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT($,.METRE.))")
        context = self.add(
            f"(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNIT_ASSIGNED_CONTEXT(({unit}))REPRESENTATION_CONTEXT('',''))"
        )
        self.add(f"SHAPE_REPRESENTATION('',({item}),{context})")
        head = "ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('AP242'));\nENDSEC;\nDATA;\n"
        path.write_text(head + "\n".join(self.lines) + "\nENDSEC;\nEND-ISO-10303-21;\n")
        return str(path)


def cut(s):
    return s.boolean("DIFFERENCE", s.brep(MANY), s.sphere(2)), f"({MANY} - o2)"


def nested(s):
    inner = s.boolean("UNION", s.boolean("DIFFERENCE", s.brep(MANY), s.sphere(2)), s.sphere(3))
    return s.boolean("INTERSECTION", inner, s.sphere(4)), f"((({MANY} - o2) + o3) & o4)"


def both_sides(s):
    first = s.boolean("DIFFERENCE", s.brep(MANY), s.brep(MANY + 1))
    second = s.boolean("UNION", s.brep(MANY + 2), s.sphere(3))
    return s.boolean("DIFFERENCE", first, second), f"(({MANY} - {MANY + 1}) - ({MANY + 2} + o3))"


def outline(buf):
    """What a solid consists of: its operators, the number of faces of each shell, the radius of each sphere."""
    count, at, records = struct.unpack_from("<i", buf, 12)[0], 16, []
    for _ in range(count):
        tag, size = struct.unpack_from("<ii", buf, at)
        records.append((tag, at + 8))
        at += 8 + size

    def text(index):
        tag, at = records[index]
        if tag == BOOLEAN:
            op, a, b = struct.unpack_from("<iii", buf, at)
            return f"({text(a)} {'-+&'[op]} {text(b)})"
        if tag == SPHERE:
            return f"o{struct.unpack_from('<d', buf, at + 4)[0]:g}"
        return str(struct.unpack_from("<i", buf, at)[0])

    return text(struct.unpack_from("<i", buf, at + 4)[0])


@pytest.mark.parametrize("make", [cut, nested, both_sides])
def test_large_first_operand(make, tmp_path):
    s = Step()
    item, expected = make(s)
    p = subprocess.run(
        [sys.executable, __file__, s.write(tmp_path / "cut.step", item)],
        capture_output=True,
        text=True,
        timeout=120,
        env={**os.environ, "MALLOC_PERTURB_": "165"},
        check=False,
    )
    assert p.returncode == 0, f"exit code {p.returncode}\n{p.stderr[-2000:]}"
    assert p.stdout.splitlines() == [expected]


if __name__ == "__main__":
    for solid, _ in cad.StepNgeomStream(sys.argv[1]):
        print(outline(bytes(solid)))
