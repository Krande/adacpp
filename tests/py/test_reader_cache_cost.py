"""What the streaming STEP and IFC readers pay after every solid to empty their caches.

Emptying a hash table visits every bucket it has, and an emptied one keeps them. The tables that the names and
colours of the whole model, or one very large solid, had filled made every later solid pay for that. Counted here in
buckets, not in time.
"""

import pytest

cad = pytest.importorskip("adacpp.cad")

SMALL = 2048  # buckets, in all of a reader's caches together
SETTLED = 2  # solids after which nothing of what came before may be left


class File:
    def __init__(self, step):
        self.step, self.lines = step, []

    def add(self, step, ifc=None):
        self.lines.append(f"#{len(self.lines) + 1}={step if self.step else ifc};")
        return f"#{len(self.lines)}"

    def triangle(self, z):
        points = [f"({x}.,{y}.,{z}.)" for x, y in ((0, 0), (1, 0), (0, 1))]
        corners = [self.add(f"CARTESIAN_POINT('',{p})", f"IFCCARTESIANPOINT({p})") for p in points]
        loop = ",".join(corners)
        loop = self.add(f"POLY_LOOP('',({loop}))", f"IFCPOLYLOOP(({loop}))")
        bound = self.add(f"FACE_OUTER_BOUND('',{loop},.T.)", f"IFCFACEOUTERBOUND({loop},.T.)")
        axes = self.add(f"AXIS2_PLACEMENT_3D('',{corners[0]},$,$)", f"IFCAXIS2PLACEMENT3D({corners[0]},$,$)")
        plane = self.add(f"PLANE('',{axes})", f"IFCPLANE({axes})")
        return self.add(f"ADVANCED_FACE('',({bound}),{plane},.T.)", f"IFCADVANCEDFACE(({bound}),{plane},.T.)")

    def solid(self, faces):
        shell = ",".join([self.triangle(z) for z in range(faces)])
        shell = self.add(f"CLOSED_SHELL('',({shell}))", f"IFCCLOSEDSHELL(({shell}))")
        body = self.add(f"MANIFOLD_SOLID_BREP('S',{shell})", f"IFCADVANCEDBREP({shell})")
        if self.step:
            colour = self.add("COLOUR_RGB('',0.2,0.4,0.6)")
            for wrap in (
                "FILL_AREA_STYLE_COLOUR('',{})",
                "FILL_AREA_STYLE('',({}))",
                "SURFACE_STYLE_FILL_AREA({})",
                "SURFACE_SIDE_STYLE('',({}))",
                "SURFACE_STYLE_USAGE(.BOTH.,{})",
                "PRESENTATION_STYLE_ASSIGNMENT(({}))",
            ):
                colour = self.add(wrap.format(colour))
            self.add(f"STYLED_ITEM('',({colour}),{body})")
            return
        shape = self.add("", f"IFCSHAPEREPRESENTATION($,'Body','AdvancedBrep',({body}))")
        shape = self.add("", f"IFCPRODUCTDEFINITIONSHAPE($,$,({shape}))")
        product = self.add("", f"IFCBUILDINGELEMENTPROXY('g',$,'P',$,$,$,{shape},$,$)")
        self.add("", f"IFCRELCONTAINEDINSPATIALSTRUCTURE('r',$,$,$,({product}),$)")

    def write(self, path):
        schema = "AP242" if self.step else "IFC4"
        head = f"ISO-10303-21;\nHEADER;\nFILE_SCHEMA(('{schema}'));\nENDSEC;\nDATA;\n"
        path.write_text(head + "\n".join(self.lines) + "\nENDSEC;\nEND-ISO-10303-21;\n")
        return str(path)


def buckets_after_each(tmp_path, step, solids):
    file = File(step)
    for faces in solids:
        file.solid(faces)
    path = file.write(tmp_path / ("m.step" if step else "m.ifc"))
    stream = (cad.StepNgeomStream if step else cad.IfcNgeomStream)(path)
    buckets = [stream._cache_buckets for _ in stream]
    assert len(buckets) == len(solids)
    return buckets


@pytest.mark.parametrize("step", [True, False], ids=["step", "ifc"])
def test_small_solids_of_a_large_model(tmp_path, step):
    assert max(buckets_after_each(tmp_path, step, [2] * 3000)[SETTLED:]) <= SMALL


@pytest.mark.parametrize("step", [True, False], ids=["step", "ifc"])
def test_small_solids_after_a_large_one(tmp_path, step):
    solids = [2] * 20
    solids[5] = 4000
    assert max(buckets_after_each(tmp_path, step, solids)[5 + SETTLED :]) <= SMALL
