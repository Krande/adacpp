"""Round solids written from scratch as STEP and IFC, with loops of whole circles and no seams, for the mesher's tests."""

import math
from typing import ClassVar

import numpy as np


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def across(z):
    """A direction square to `z`."""
    z = unit(z)
    return unit(np.cross(z, (1.0, 0.0, 0.0) if abs(z[0]) < 0.6 else (0.0, 1.0, 0.0)))


def number(x):
    t = f"{float(x):.15G}"
    if "E" in t:
        mantissa, power = t.split("E")
        return (mantissa if "." in mantissa else mantissa + ".") + "E" + power
    return t if "." in t else t + "."


class Records:
    """Faces, each a surface and its loops; a circle is (centre, axis, radius) and runs round its axis."""

    def __init__(self, move=None):
        self.lines = []
        self.edges = {}
        self.turn, self.by = (np.eye(3), np.zeros(3)) if move is None else move

    def add(self, text):
        self.lines.append(text)
        return f"#{len(self.lines)}"

    def triple(self, p):
        return "(" + ",".join(number(x) for x in p) + ")"

    def point(self, p):
        return self.add(self.name("CARTESIAN_POINT", self.triple(self.turn @ np.asarray(p, float) + self.by)))

    def direction(self, d):
        return self.add(self.name("DIRECTION", self.triple(self.turn @ unit(d))))

    def axes(self, at, z, x=None):
        x = across(z) if x is None else x
        return self.add(self.name("AXIS2_PLACEMENT_3D", f"{self.point(at)},{self.direction(z)},{self.direction(x)}"))

    def surface(self, kind, at, z, *sizes):
        return self.add(self.name(kind, ",".join([self.axes(at, z), *map(number, sizes)])))

    def circle(self, at, z, r):
        """The edge of a whole circle; asked for again, the same one."""
        key = (*np.round(at, 9), *np.round(z, 9), round(r, 9))
        if key not in self.edges:
            v = self.add(self.name("VERTEX_POINT", self.point(np.asarray(at, float) + across(z) * r)))
            c = self.add(self.name("CIRCLE", f"{self.axes(at, z)},{number(r)}"))
            self.edges[key] = self.add(self.name("EDGE_CURVE", f"{v},{v},{c},.T."))
        return self.edges[key]

    def face(self, surface, circles, same=True):
        """`circles`: (centre, axis, radius, whether the loop runs round the axis)."""
        bounds = []
        for i, (at, z, r, along) in enumerate(circles):
            use = self.add(self.name("ORIENTED_EDGE", f"*,*,{self.circle(at, z, r)},.{'T' if along else 'F'}."))
            loop = self.add(self.name("EDGE_LOOP", f"({use})"))
            bounds.append(self.add(self.name("FACE_BOUND" if i else "FACE_OUTER_BOUND", f"{loop},.T.")))
        return self.add(self.name("ADVANCED_FACE", f"({','.join(bounds)}),{surface},.{'T' if same else 'F'}."))


class Step(Records):
    def name(self, entity, body):
        return f"{entity}('',{body})"

    def write(self, path, *solids):
        """Each solid is a list of its faces."""
        shells = [self.add(self.name("CLOSED_SHELL", f"({','.join(faces)})")) for faces in solids]
        solid = ",".join(self.add(f"MANIFOLD_SOLID_BREP('solid',{shell})") for shell in shells)
        mm = self.add("(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.))")
        rad = self.add("(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.))")
        sr = self.add("(NAMED_UNIT(*)SI_UNIT($,.STERADIAN.)SOLID_ANGLE_UNIT())")
        context = self.add(
            "(GEOMETRIC_REPRESENTATION_CONTEXT(3)"
            f"GLOBAL_UNIT_ASSIGNED_CONTEXT(({mm},{rad},{sr}))REPRESENTATION_CONTEXT('',''))"
        )
        shape = self.add(f"ADVANCED_BREP_SHAPE_REPRESENTATION('',({solid}),{context})")
        app = self.add("APPLICATION_CONTEXT('')")
        product = self.add(f"PRODUCT('solid','solid','',({self.add(f'PRODUCT_CONTEXT($,{app},$)')}))")
        formation = self.add(f"PRODUCT_DEFINITION_FORMATION('','',{product})")
        stage = self.add(f"PRODUCT_DEFINITION_CONTEXT('part definition',{app},'design')")
        definition = self.add(f"PRODUCT_DEFINITION('design','',{formation},{stage})")
        of = self.add(f"PRODUCT_DEFINITION_SHAPE('','',{definition})")
        self.add(f"SHAPE_DEFINITION_REPRESENTATION({of},{shape})")
        finish(self, path, "AUTOMOTIVE_DESIGN")


class Ifc(Records):
    NAMES: ClassVar = {
        "CARTESIAN_POINT": "IFCCARTESIANPOINT",
        "DIRECTION": "IFCDIRECTION",
        "AXIS2_PLACEMENT_3D": "IFCAXIS2PLACEMENT3D",
        "VERTEX_POINT": "IFCVERTEXPOINT",
        "CIRCLE": "IFCCIRCLE",
        "EDGE_CURVE": "IFCEDGECURVE",
        "ORIENTED_EDGE": "IFCORIENTEDEDGE",
        "EDGE_LOOP": "IFCEDGELOOP",
        "FACE_BOUND": "IFCFACEBOUND",
        "FACE_OUTER_BOUND": "IFCFACEOUTERBOUND",
        "ADVANCED_FACE": "IFCADVANCEDFACE",
        "PLANE": "IFCPLANE",
        "CYLINDRICAL_SURFACE": "IFCCYLINDRICALSURFACE",
        "SPHERICAL_SURFACE": "IFCSPHERICALSURFACE",
        "TOROIDAL_SURFACE": "IFCTOROIDALSURFACE",
    }

    def name(self, entity, body):
        return f"{self.NAMES[entity]}({body})"

    def write(self, path, faces):
        solid = self.add(f"IFCADVANCEDBREP({self.add(f'IFCCLOSEDSHELL(({chr(44).join(faces)}))')})")
        mm = self.add("IFCSIUNIT(*,.LENGTHUNIT.,.MILLI.,.METRE.)")
        self.turn, self.by = np.eye(3), np.zeros(3)
        origin = self.axes((0, 0, 0), (0, 0, 1))
        context = self.add(f"IFCGEOMETRICREPRESENTATIONCONTEXT($,'Model',3,1.E-6,{origin},$)")
        self.add(
            f"IFCPROJECT('0000000000000000000001',$,'',$,$,$,$,({context}),{self.add(f'IFCUNITASSIGNMENT(({mm}))')})"
        )
        shape = self.add(f"IFCSHAPEREPRESENTATION({context},'Body','AdvancedBrep',({solid}))")
        of = self.add(f"IFCPRODUCTDEFINITIONSHAPE($,$,({shape}))")
        place = self.add(f"IFCLOCALPLACEMENT($,{origin})")
        self.add(f"IFCBUILDINGELEMENTPROXY('0000000000000000000002',$,'solid',$,$,{place},{of},$,$)")
        finish(self, path, "IFC4")


def finish(records, path, schema):
    body = "\n".join(f"#{i + 1}={text};" for i, text in enumerate(records.lines))
    path.write_text(
        "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION((''),'2;1');\nFILE_NAME('','',(''),(''),'','','');\n"
        f"FILE_SCHEMA(('{schema}'));\nENDSEC;\nDATA;\n{body}\nENDSEC;\nEND-ISO-10303-21;\n"
    )


R = 50.0


def ball(f, cuts, holes=()):
    """A ball about the origin cut off flat, each cut (outward axis, distance), with round holes through its middle,
    each (axis, radius). Neither may meet another. Returns the faces, the exact volume and the exact area of each."""
    z = np.array((0.0, 0.0, 1.0))
    loops, faces, areas = [], [], []
    volume, area = 4 / 3 * math.pi * R**3, 4 * math.pi * R * R
    for axis, at in cuts:
        n, r, h = unit(axis), math.sqrt(R * R - at * at), R - at
        loops.append((n * at, n, r, False))
        faces.append(f.face(f.surface("PLANE", n * at, n), [(n * at, n, r, True)]))
        areas.append(math.pi * r * r)
        volume -= math.pi * h * h * (3 * R - h) / 3
        area -= 2 * math.pi * R * h
    for axis, r in holes:
        n, h = unit(axis), math.sqrt(R * R - r * r)
        loops += [(n * h, n, r, False), (n * -h, n, r, True)]
        wall = f.surface("CYLINDRICAL_SURFACE", (0, 0, 0), n, r)
        faces.append(f.face(wall, [(n * h, n, r, True), (n * -h, n, r, False)], same=False))
        areas.append(4 * math.pi * r * h)
        volume -= 4 / 3 * math.pi * (R**3 - h**3)
        area -= 4 * math.pi * R * (R - h)
    faces.append(f.face(f.surface("SPHERICAL_SURFACE", (0, 0, 0), z, R), loops))
    return faces, volume, areas + [area]
