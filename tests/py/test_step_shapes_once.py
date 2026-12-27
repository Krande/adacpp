"""read_step_shapes(each_solid_once=True): a solid with a colour of its own is not listed a second time.

The default lists a part whole and then again every sub-shape in it that has a colour, so volumes and solids
counted over that list are too high. Every file here is Part 21 text made of unit cubes, so a volume is a count.
"""

import pytest

cad = pytest.importorskip("adacpp.cad")

RED, GREEN, BLUE = (1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)
GREY = (0.5, 0.5, 0.5)  # what an entry without a colour holds
SIDES = ((0, 2, 3, 1), (4, 5, 7, 6), (0, 1, 5, 4), (2, 6, 7, 3), (0, 4, 6, 2), (1, 3, 7, 5))


class Step:
    """The records of a STEP file in metres; every method returns the id of what it wrote."""

    def __init__(self):
        self.records, self.styles = [], []
        length = self.add("(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT($,.METRE.))")
        angle = self.add("(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.))")
        solid_angle = self.add("(NAMED_UNIT(*)SI_UNIT($,.STERADIAN.)SOLID_ANGLE_UNIT())")
        self.context = self.add(
            "(GEOMETRIC_REPRESENTATION_CONTEXT(3)"
            f"GLOBAL_UNIT_ASSIGNED_CONTEXT(({length},{angle},{solid_angle}))REPRESENTATION_CONTEXT('',''))"
        )
        application = self.add("APPLICATION_CONTEXT('automotive_design')")
        self.product_context = self.add(f"PRODUCT_CONTEXT('',{application},'mechanical')")
        self.design = self.add(f"PRODUCT_DEFINITION_CONTEXT('part definition',{application},'design')")
        self.origin = self.placement(0, 0, 0)

    def add(self, record):
        self.records.append(record)
        return f"#{len(self.records)}"

    def triple(self, kind, xyz):
        return self.add(f"{kind}('',({','.join(str(float(c)) for c in xyz)}))")

    def placement(self, *xyz):
        point = self.triple("CARTESIAN_POINT", xyz)
        z, x = self.triple("DIRECTION", (0, 0, 1)), self.triple("DIRECTION", (1, 0, 0))
        return self.add(f"AXIS2_PLACEMENT_3D('',{point},{z},{x})")

    def faces(self, x0, sides):
        """Faces of the unit cube at x0, sharing their edges."""
        xyz = [(x0 + (i & 1), i >> 1 & 1, i >> 2 & 1) for i in range(8)]
        points = [self.triple("CARTESIAN_POINT", p) for p in xyz]
        vertices = [self.add(f"VERTEX_POINT('',{p})") for p in points]
        edges = {}

        def oriented_edge(i, j):
            if (j, i) in edges:
                return self.add(f"ORIENTED_EDGE('',*,*,{edges[j, i]},.F.)")
            direction = self.triple("DIRECTION", [b - a for a, b in zip(xyz[i], xyz[j])])
            vector = self.add(f"VECTOR('',{direction},1.)")
            line = self.add(f"LINE('',{points[i]},{vector})")
            edges[i, j] = self.add(f"EDGE_CURVE('',{vertices[i]},{vertices[j]},{line},.T.)")
            return self.add(f"ORIENTED_EDGE('',*,*,{edges[i, j]},.T.)")

        out = []
        for side in sides:
            loop = ",".join(oriented_edge(i, j) for i, j in zip(side, side[1:] + side[:1]))
            loop = self.add(f"EDGE_LOOP('',({loop}))")
            bound = self.add(f"FACE_OUTER_BOUND('',{loop},.T.)")
            u, v = ([b - a for a, b in zip(xyz[side[k]], xyz[side[k + 1]])] for k in (0, 1))
            normal = (u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0])
            z, x = self.triple("DIRECTION", normal), self.triple("DIRECTION", u)
            axes = self.add(f"AXIS2_PLACEMENT_3D('',{points[side[0]]},{z},{x})")
            plane = self.add(f"PLANE('',{axes})")
            out.append(self.add(f"ADVANCED_FACE('',({bound}),{plane},.T.)"))
        return out

    def cube(self, x0):
        """(solid, shell, faces)"""
        faces = self.faces(x0, SIDES)
        shell = self.add(f"CLOSED_SHELL('',({','.join(faces)}))")
        return self.add(f"MANIFOLD_SOLID_BREP('',{shell})"), shell, faces

    def sheet(self, x0):
        """A surface model of two unit squares, one above the other."""
        shells = [self.add(f"OPEN_SHELL('',({face}))") for face in self.faces(x0, SIDES[:2])]
        return self.add(f"SHELL_BASED_SURFACE_MODEL('',({','.join(shells)}))")

    def color(self, item, rgb):
        colour = self.add(f"COLOUR_RGB('',{','.join(map(str, rgb))})")
        fill = self.add(f"FILL_AREA_STYLE_COLOUR('',{colour})")
        fill = self.add(f"FILL_AREA_STYLE('',({fill}))")
        fill = self.add(f"SURFACE_STYLE_FILL_AREA({fill})")
        side = self.add(f"SURFACE_SIDE_STYLE('',({fill}))")
        usage = self.add(f"SURFACE_STYLE_USAGE(.BOTH.,{side})")
        style = self.add(f"PRESENTATION_STYLE_ASSIGNMENT(({usage}))")
        self.styles.append(self.add(f"STYLED_ITEM('',({style}),{item})"))

    def part(self, name, *items):
        """(product definition, representation)"""
        shape = self.add(f"SHAPE_REPRESENTATION('',({','.join((self.origin, *items))}),{self.context})")
        product = self.add(f"PRODUCT('{name}','{name}','',({self.product_context}))")
        formation = self.add(f"PRODUCT_DEFINITION_FORMATION('','',{product})")
        definition = self.add(f"PRODUCT_DEFINITION('','',{formation},{self.design})")
        of_product = self.add(f"PRODUCT_DEFINITION_SHAPE('','',{definition})")
        self.add(f"SHAPE_DEFINITION_REPRESENTATION({of_product},{shape})")
        return definition, shape

    def use(self, parent, child, at):
        usage = self.add(f"NEXT_ASSEMBLY_USAGE_OCCURRENCE('','','',{parent[0]},{child[0]},$)")
        of_usage = self.add(f"PRODUCT_DEFINITION_SHAPE('','',{usage})")
        move = self.add(f"ITEM_DEFINED_TRANSFORMATION('','',{self.origin},{at})")
        relation = self.add(
            f"(REPRESENTATION_RELATIONSHIP('','',{child[1]},{parent[1]})"
            f"REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION({move})SHAPE_REPRESENTATION_RELATIONSHIP())"
        )
        self.add(f"CONTEXT_DEPENDENT_SHAPE_REPRESENTATION({relation},{of_usage})")

    def data(self):
        if self.styles:
            self.add(
                "MECHANICAL_DESIGN_GEOMETRIC_PRESENTATION_REPRESENTATION"
                f"('',({','.join(self.styles)}),{self.context})"
            )
        body = "".join(f"#{i}={record};\n" for i, record in enumerate(self.records, 1))
        return (
            "ISO-10303-21;\nHEADER;\nFILE_DESCRIPTION((''),'2;1');\nFILE_NAME('','',(''),(''),'','','');\n"
            f"FILE_SCHEMA(('AUTOMOTIVE_DESIGN'));\nENDSEC;\nDATA;\n{body}ENDSEC;\nEND-ISO-10303-21;\n"
        ).encode()


def two_cubes(first=None, second=None, part=None, face=None, shell=None):
    """One part of two unit cubes at x = 0 and x = 3, with a colour on what is given one."""
    step = Step()
    (solid, its_shell, faces), other = step.cube(0), step.cube(3)[0]
    shape = step.part("Part", solid, other)[1]
    for item, rgb in ((solid, first), (other, second), (shape, part), (faces[0], face), (its_shell, shell)):
        if rgb:
            step.color(item, rgb)
    return step.data()


def read(data, **options):
    """(type, name, colour or None, volume, lowest corner) of each entry"""
    out = []
    for entry in cad.read_step_shapes(data, **options):
        kind = cad.shape_type(entry.shape)
        color = tuple(round(c, 6) for c in entry.color)
        assert entry.has_color or color == GREY
        volume = round(cad.volume(entry.shape), 6) if cad.solids(entry.shape) else 0
        corner = tuple(round(c, 5) + 0.0 for c in cad.bbox(entry.shape)[:3])
        out.append((kind, entry.name, color if entry.has_color else None, volume, corner))
    return out


def once(data, **options):
    return read(data, each_solid_once=True, **options)


WHOLE = ("compound", "Part", None, 2, (0, 0, 0))


@pytest.mark.parametrize("options", [{}, {"each_solid_once": False}])
def test_the_default_lists_a_part_and_then_each_coloured_solid_again(options):
    assert read(two_cubes(RED, GREEN), **options) == [
        WHOLE,
        ("solid", "", RED, 1, (0, 0, 0)),
        ("solid", "", GREEN, 1, (3, 0, 0)),
    ]


def test_two_coloured_solids_are_two_entries():
    assert once(two_cubes(RED, GREEN)) == [
        ("solid", "Part", RED, 1, (0, 0, 0)),
        ("solid", "Part", GREEN, 1, (3, 0, 0)),
    ]


@pytest.mark.parametrize("part", [None, BLUE])
def test_a_solid_without_a_colour_gets_the_one_of_its_part(part):
    assert once(two_cubes(second=RED, part=part)) == [
        ("solid", "Part", part, 1, (0, 0, 0)),
        ("solid", "Part", RED, 1, (3, 0, 0)),
    ]


@pytest.mark.parametrize("colors", [{}, {"face": RED}, {"shell": RED}])
def test_a_part_whose_solids_have_no_colour_stays_whole(colors):
    assert once(two_cubes(**colors)) == [WHOLE]


def test_a_part_with_a_colour_and_solids_without_stays_whole():
    # the face has one because OCCT reads the style of a representation only beside one on an item in it
    assert once(two_cubes(part=BLUE, face=RED)) == [("compound", "Part", BLUE, 2, (0, 0, 0))]


def test_a_coloured_face_of_a_coloured_solid_is_no_entry():
    data = two_cubes(RED, GREEN, face=BLUE)
    assert len(read(data)) == 4
    assert once(data) == once(two_cubes(RED, GREEN))


def test_loose_shells_beside_a_coloured_solid_are_one_more_entry():
    step = Step()
    solid, sheet, other = step.cube(0)[0], step.sheet(6), step.cube(3)[0]
    shape = step.part("Part", solid, sheet, other)[1]
    step.color(solid, RED)
    step.color(shape, BLUE)
    data = step.data()
    assert once(data) == [
        ("solid", "Part", RED, 1, (0, 0, 0)),
        ("solid", "Part", BLUE, 1, (3, 0, 0)),
        ("compound", "Part", BLUE, 0, (6, 0, 0)),
    ]
    assert len(cad.faces(cad.read_step_shapes(data, each_solid_once=True)[2].shape)) == 2


def assembly():
    """A part of two cubes, one of them red, used at the origin and 10 along y; then a part of one green cube."""
    step = Step()
    solid, other = step.cube(0)[0], step.cube(3)[0]
    pair = step.part("Pair", solid, other)
    single_solid = step.cube(0)[0]
    single = step.part("Single", single_solid)
    places = [step.placement(0, y, 0) for y in (0, 10, 20)]
    root = step.part("Root", *places)
    for part, at in zip((pair, pair, single), places):
        step.use(root, part, at)
    step.color(solid, RED)
    step.color(single_solid, GREEN)
    return step.data()


def test_a_part_used_twice_gives_its_solids_at_both_places():
    assert once(assembly()) == [
        ("solid", "Pair", RED, 1, (0, 0, 0)),
        ("solid", "Pair", None, 1, (3, 0, 0)),
        ("solid", "Pair", RED, 1, (0, 10, 0)),
        ("solid", "Pair", None, 1, (3, 10, 0)),
        ("solid", "Single", GREEN, 1, (0, 20, 0)),
    ]


def test_unit_and_matrix_apply_to_each_solid():
    move = [2, 0, 0, 100, 0, 2, 0, 0, 0, 0, 2, 0]  # twice the size, then 100 along x
    assert once(assembly(), matrix=move) == [
        ("solid", "Pair", RED, 8, (100, 0, 0)),
        ("solid", "Pair", None, 8, (106, 0, 0)),
        ("solid", "Pair", RED, 8, (100, 20, 0)),
        ("solid", "Pair", None, 8, (106, 20, 0)),
        ("solid", "Single", GREEN, 8, (100, 40, 0)),
    ]
    assert [entry[3:] for entry in once(two_cubes(RED, GREEN), unit="MM")] == [
        (1e9, (0, 0, 0)),
        (1e9, (3000, 0, 0)),
    ]
