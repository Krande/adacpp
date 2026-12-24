"""The B-rep file writers declare the length unit their coordinates are in, SI or not.

The writers copy coordinates in the source file's own unit, so the header has to name that unit. An
SI prefix can only say m/dm/cm/mm/km/um: a file in inches or feet needs a conversion-based unit over
the metre, with the exact factor. Declaring METRE instead makes the result 39.37 (inch) or 3.28
(foot) times too large.

The source is a 1 x 2 x 3 box (file units) written here, so its size in metres is known.
"""

import json
import pathlib
import re
import struct

import pytest

cad = pytest.importorskip("adacpp.cad")

BOX = (1.0, 2.0, 3.0)
# name in the source file, metres per unit, the name the writers give it (None: no usual name)
UNITS = {
    "inch": ("INCH", 0.0254, "INCH"),
    "foot": ("FOOT", 0.3048, "FOOT"),
    "yard": ("YARD", 0.9144, "YARD"),
    "mile": ("MILE", 1609.344, "MILE"),
    "unnamed": ("ELL", 0.123456789012345, None),
    # Within a few millionths of a foot, but another unit: neither its name nor its factor.
    "near foot": ("SURVEY FOOT", 1200.0 / 3937.0, None),
}
units = pytest.mark.parametrize("unit", list(UNITS))
threads = pytest.mark.parametrize("num_threads", [1, 2])

# -- sources -----------------------------------------------------------------------------------------

_STEP_HEAD = """ISO-10303-21;
HEADER;
FILE_DESCRIPTION((''),'2;1');
FILE_NAME('','',(''),(''),'','','');
FILE_SCHEMA(('AP242_MANAGED_MODEL_BASED_3D_ENGINEERING_MIM_LF { 1 0 10303 442 1 1 4 }'));
ENDSEC;
DATA;
#1=APPLICATION_CONTEXT('');
#3=PRODUCT_CONTEXT('',#1,'mechanical');
#4=PRODUCT_DEFINITION_CONTEXT('part definition',#1,'design');
#6=(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.));
#7=(NAMED_UNIT(*)SI_UNIT($,.STERADIAN.)SOLID_ANGLE_UNIT());
#8=UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-6),#5,'distance_accuracy_value','');
#9=(GEOMETRIC_REPRESENTATION_CONTEXT(3)GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#8))GLOBAL_UNIT_ASSIGNED_CONTEXT((#5,#6,#7))REPRESENTATION_CONTEXT('Context','3D'));
#10=CARTESIAN_POINT('',(0.,0.,0.));
#11=DIRECTION('',(0.,0.,1.));
#12=DIRECTION('',(1.,0.,0.));
#13=AXIS2_PLACEMENT_3D('',#10,#11,#12);
"""
_SI_MM = "#5=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));\n"


def _step_unit(name, metres):
    return (
        "#20=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));\n"
        "#21=DIMENSIONAL_EXPONENTS(1.,0.,0.,0.,0.,0.,0.);\n"
        f"#22=LENGTH_MEASURE_WITH_UNIT(LENGTH_MEASURE({metres * 1000.0!r}),#20);\n"
        f"#5=(CONVERSION_BASED_UNIT('{name}',#22)LENGTH_UNIT()NAMED_UNIT(#21));\n"
    )


# (corners as 0/1 factors of the box, outward normal, x direction) of each side
_SIDES = [
    ([(0, 0, 0), (0, 1, 0), (1, 1, 0), (1, 0, 0)], (0, 0, -1), (1, 0, 0)),
    ([(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)], (0, 0, 1), (1, 0, 0)),
    ([(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)], (0, -1, 0), (1, 0, 0)),
    ([(0, 1, 0), (0, 1, 1), (1, 1, 1), (1, 1, 0)], (0, 1, 0), (1, 0, 0)),
    ([(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)], (-1, 0, 0), (0, 1, 0)),
    ([(1, 0, 0), (1, 1, 0), (1, 1, 1), (1, 0, 1)], (1, 0, 0), (0, 1, 0)),
]


def _step_text(unit_lines, x_origins=(0.0,), placements=()):
    """One box part per entry of `x_origins`; with `placements` (x offsets), the parts are placed at
    each of them in an assembly."""
    lines = []

    def e(body):
        lines.append(f"#{100 + len(lines)}={body};")
        return f"#{99 + len(lines)}"

    def vec(kind, v):
        return e(f"{kind}('',({','.join(repr(float(c)) for c in v)}))")

    def axis2(loc, z, x):
        return e(f"AXIS2_PLACEMENT_3D('',{vec('CARTESIAN_POINT', loc)},{vec('DIRECTION', z)},{vec('DIRECTION', x)})")

    def product(name, rep):
        pr = e(f"PRODUCT('{name}','{name}','',(#3))")
        pd = e(f"PRODUCT_DEFINITION('design','',{e(f'PRODUCT_DEFINITION_FORMATION({q},{q},{pr})')},#4)")
        e(f"SHAPE_DEFINITION_REPRESENTATION({e(f'PRODUCT_DEFINITION_SHAPE({q},{q},{pd})')},{rep})")
        return pd

    q = "''"
    parts = []
    for i, x0 in enumerate(x_origins):
        faces = []
        for corners, normal, xdir in _SIDES:
            pts = [(x0 + c[0] * BOX[0], c[1] * BOX[1], c[2] * BOX[2]) for c in corners]
            plane = e(f"PLANE('',{axis2(pts[0], normal, xdir)})")
            loop = e(f"POLY_LOOP('',({','.join([vec('CARTESIAN_POINT', p) for p in pts])}))")
            faces.append(e(f"ADVANCED_FACE('',({e(f'FACE_OUTER_BOUND({q},{loop},.T.)')}),{plane},.T.)"))
        shell = e(f"CLOSED_SHELL('',({','.join(faces)}))")
        solid = e(f"MANIFOLD_SOLID_BREP('box{i}',{shell})")
        rep = e(f"ADVANCED_BREP_SHAPE_REPRESENTATION('box{i}',(#13,{solid}),#9)")
        parts.append((product(f"box{i}", rep), rep))
    if placements:
        axes = [axis2((x, 0.0, 0.0), (0, 0, 1), (1, 0, 0)) for x in placements]
        world = e(f"SHAPE_REPRESENTATION('asm',(#13,{','.join(axes)}),#9)")
        top = product("asm", world)
        for pd, rep in parts:
            for k, axis in enumerate(axes):
                occ = e(f"NEXT_ASSEMBLY_USAGE_OCCURRENCE('{k}','occ{k}','',{top},{pd},$)")
                pds = e(f"PRODUCT_DEFINITION_SHAPE('','',{occ})")
                idt = e(f"ITEM_DEFINED_TRANSFORMATION('','',#13,{axis})")
                rel = e(
                    f"(REPRESENTATION_RELATIONSHIP('','',{rep},{world})"
                    f"REPRESENTATION_RELATIONSHIP_WITH_TRANSFORMATION({idt})SHAPE_REPRESENTATION_RELATIONSHIP())"
                )
                e(f"CONTEXT_DEPENDENT_SHAPE_REPRESENTATION({rel},{pds})")
    return _STEP_HEAD + unit_lines + "\n".join(lines) + "\nENDSEC;\nEND-ISO-10303-21;\n"


def _ifc_text(name, metres):
    return f"""ISO-10303-21;
HEADER;
FILE_DESCRIPTION((''),'2;1');
FILE_NAME('','',(''),(''),'','','');
FILE_SCHEMA(('IFC4'));
ENDSEC;
DATA;
#1=IFCCARTESIANPOINT((0.,0.,0.));
#2=IFCDIRECTION((0.,0.,1.));
#3=IFCDIRECTION((1.,0.,0.));
#4=IFCAXIS2PLACEMENT3D(#1,#2,#3);
#5=IFCSIUNIT(*,.PLANEANGLEUNIT.,$,.RADIAN.);
#6=IFCGEOMETRICREPRESENTATIONCONTEXT($,'Model',3,1.E-5,#4,$);
#7=IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.);
#8=IFCDIMENSIONALEXPONENTS(1,0,0,0,0,0,0);
#9=IFCMEASUREWITHUNIT(IFCLENGTHMEASURE({metres!r}),#7);
#10=IFCCONVERSIONBASEDUNIT(#8,.LENGTHUNIT.,'{name}',#9);
#11=IFCUNITASSIGNMENT((#10,#5));
#12=IFCPROJECT('0000000000000000000001',$,'p',$,$,$,$,(#6),#11);
#13=IFCLOCALPLACEMENT($,#4);
#20=IFCCARTESIANPOINT(({BOX[0] / 2!r},{BOX[1] / 2!r}));
#21=IFCAXIS2PLACEMENT2D(#20,$);
#22=IFCRECTANGLEPROFILEDEF(.AREA.,$,#21,{BOX[0]!r},{BOX[1]!r});
#23=IFCEXTRUDEDAREASOLID(#22,#4,#2,{BOX[2]!r});
#24=IFCSHAPEREPRESENTATION(#6,'Body','SweptSolid',(#23));
#25=IFCPRODUCTDEFINITIONSHAPE($,$,(#24));
#26=IFCBUILDINGELEMENTPROXY('0000000000000000000002',$,'box',$,$,#13,#25,$,$);
ENDSEC;
END-ISO-10303-21;
"""


# -- what was written --------------------------------------------------------------------------------


def _entities(path):
    """id -> record text; every id is defined once, and every reference has a definition."""
    text = pathlib.Path(path).read_text()
    found = re.findall(r"^#(\d+)=(.*);$", text, re.MULTILINE)
    records = {int(i): body for i, body in found}
    assert len(records) == len(found), "an id is defined twice"
    refs = {int(r) for body in records.values() for r in re.findall(r"#(\d+)", re.sub(r"'[^']*'", "", body))}
    assert refs <= set(records), f"undefined: {sorted(refs - set(records))}"
    return records


def _check_name(got, want):
    if want is None:
        assert got and got.upper() not in {"INCH", "FOOT", "YARD", "MILE", "METRE", "METER"}
    else:
        assert got.upper() == want


def _check_ifc_unit(path, name, metres):
    rec = _entities(path)
    (assigned,) = (b for b in rec.values() if b.startswith("IFCUNITASSIGNMENT"))
    (unit,) = (rec[int(i)] for i in re.findall(r"#(\d+)", assigned) if ".LENGTHUNIT." in rec[int(i)])
    assert unit.startswith("IFCCONVERSIONBASEDUNIT")
    dims, got, factor = re.fullmatch(r"IFCCONVERSIONBASEDUNIT\(#(\d+),\.LENGTHUNIT\.,'([^']*)',#(\d+)\)", unit).groups()
    _check_name(got, name)
    assert rec[int(dims)] == "IFCDIMENSIONALEXPONENTS(1,0,0,0,0,0,0)"
    value, base = re.fullmatch(r"IFCMEASUREWITHUNIT\(IFCLENGTHMEASURE\(([^)]*)\),#(\d+)\)", rec[int(factor)]).groups()
    assert float(value) == pytest.approx(metres, rel=1e-14)
    assert rec[int(base)] == "IFCSIUNIT(*,.LENGTHUNIT.,$,.METRE.)"


def _check_step_unit(path, name, metres):
    rec = _entities(path)
    (context,) = (b for b in rec.values() if "GLOBAL_UNIT_ASSIGNED_CONTEXT" in b)
    assigned = re.search(r"GLOBAL_UNIT_ASSIGNED_CONTEXT\(\(([^)]*)\)\)", context).group(1)
    ((uid, unit),) = ((i, rec[int(i)]) for i in re.findall(r"#(\d+)", assigned) if "LENGTH_UNIT()" in rec[int(i)])
    assert "CONVERSION_BASED_UNIT" in unit
    got, factor, dims = re.fullmatch(
        r"\(CONVERSION_BASED_UNIT\('([^']*)',#(\d+)\)LENGTH_UNIT\(\)NAMED_UNIT\(#(\d+)\)\)", unit
    ).groups()
    _check_name(got, name)
    assert rec[int(dims)] == "DIMENSIONAL_EXPONENTS(1.,0.,0.,0.,0.,0.,0.)"
    value, base = re.fullmatch(
        r"LENGTH_MEASURE_WITH_UNIT\(LENGTH_MEASURE\(([^)]*)\),#(\d+)\)", rec[int(factor)]
    ).groups()
    assert float(value) == pytest.approx(metres, rel=1e-14)
    assert rec[int(base)] == "(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT($,.METRE.))"
    # The accuracy is a length in the same unit as the coordinates.
    (accuracy,) = (b for b in rec.values() if b.startswith("UNCERTAINTY_MEASURE_WITH_UNIT"))
    assert accuracy.startswith(f"UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-6),#{uid},")


def _size_in_metres(path):
    """Extents of the file read back, through the native GLB writer (always metres)."""
    path = pathlib.Path(path)
    glb = path.with_name(path.name + ".glb")
    convert = cad.stream_ifc_to_glb if path.suffix == ".ifc" else cad.stream_step_to_glb
    convert(str(path), str(glb), meshopt=False)
    data = glb.read_bytes()
    (n,) = struct.unpack_from("<I", data, 12)
    gltf = json.loads(data[20 : 20 + n])
    boxes = [gltf["accessors"][p["attributes"]["POSITION"]] for m in gltf["meshes"] for p in m["primitives"]]
    assert boxes
    return [max(b["max"][i] for b in boxes) - min(b["min"][i] for b in boxes) for i in range(3)]


def _check_size(path, metres, x_extent=BOX[0]):
    want = [x_extent * metres, BOX[1] * metres, BOX[2] * metres]
    assert _size_in_metres(path) == pytest.approx(want, rel=1e-6)  # a GLB stores float32


# -- tests -------------------------------------------------------------------------------------------


@units
@threads
@pytest.mark.parametrize("schema", ["IFC4", "IFC4X3_ADD2"])
def test_step_to_ifc(unit, num_threads, schema, tmp_path):
    source, metres, name = UNITS[unit]
    src, out = tmp_path / "src.stp", tmp_path / "out.ifc"
    # Two solids, so that two threads have one each and the ids are renumbered.
    src.write_text(_step_text(_step_unit(source, metres), x_origins=(0.0, 4.0)))
    stats = cad.stream_step_to_ifc(str(src), str(out), schema=schema, num_threads=num_threads)
    assert stats["solids_out"] == 2
    assert stats["unit_scale"] == pytest.approx(metres, rel=1e-14)
    _check_size(out, metres, x_extent=5.0)
    _check_ifc_unit(out, name, metres)


@units
@threads
def test_step_to_step(unit, num_threads, tmp_path):
    source, metres, name = UNITS[unit]
    src, out = tmp_path / "src.stp", tmp_path / "out.stp"
    src.write_text(_step_text(_step_unit(source, metres), x_origins=(0.0, 4.0)))
    assert cad.stream_step_to_step(str(src), str(out), num_threads=num_threads)["solids_out"] == 2
    _check_size(out, metres, x_extent=5.0)
    _check_step_unit(out, name, metres)


@pytest.mark.parametrize("unit", ["inch", "foot"])
@threads
def test_step_to_step_shared_prototype(unit, num_threads, tmp_path):
    """A solid placed more than once is written with a shared assembly root, which has reserved ids of
    its own: the unit's records must not take them."""
    source, metres, name = UNITS[unit]
    src, out = tmp_path / "src.stp", tmp_path / "out.stp"
    src.write_text(_step_text(_step_unit(source, metres), x_origins=(0.0, 1.0), placements=(0.0, 10.0)))
    stats = cad.stream_step_to_step(str(src), str(out), num_threads=num_threads)
    assert (stats["solids_out"], stats["instances_out"]) == (2, 4)
    assert out.read_text().count("MANIFOLD_SOLID_BREP") == 2  # placed, not baked
    _check_step_unit(out, name, metres)
    blobs = list(cad.StepNgeomStream(str(out)))
    assert len(blobs) == 2


@units
def test_ifc_to_step(unit, tmp_path):
    source, metres, name = UNITS[unit]
    src, out = tmp_path / "src.ifc", tmp_path / "out.stp"
    src.write_text(_ifc_text(source, metres))
    assert cad.stream_ifc_to_step(str(src), str(out))["solids_out"] == 1
    _check_size(out, metres)
    _check_step_unit(out, name, metres)


@units
def test_there_and_back(unit, tmp_path):
    source, metres, name = UNITS[unit]
    src, ifc, out = tmp_path / "src.stp", tmp_path / "mid.ifc", tmp_path / "out.stp"
    src.write_text(_step_text(_step_unit(source, metres)))
    cad.stream_step_to_ifc(str(src), str(ifc), num_threads=1)
    cad.stream_ifc_to_step(str(ifc), str(out))
    _check_size(out, metres)
    _check_step_unit(out, name, metres)


@pytest.mark.parametrize("unit", ["inch", "foot", "unnamed"])
def test_ngeom_writers(unit, tmp_path):
    """The writers that take NGEOM blobs and a unit_scale write the same headers."""
    source, metres, name = UNITS[unit]
    src = tmp_path / "src.stp"
    src.write_text(_step_text(_step_unit(source, metres)))
    blobs = [bytes(r[0]) for r in cad.StepNgeomStream(str(src))]
    records = [("box", b) for b in blobs]
    step, ifc, ifc2 = tmp_path / "out.stp", tmp_path / "out.ifc", tmp_path / "out2.ifc"
    cad.stream_ngeom_to_step(records, str(step), unit_scale=metres)
    cad.stream_ngeom_to_ifc(records, str(ifc), unit_scale=metres)
    cad.blobs_to_ifc(blobs, [], [], [], str(ifc2), unit_scale=metres)
    _check_size(step, metres)
    _check_step_unit(step, name, metres)
    for out in (ifc, ifc2):
        _check_size(out, metres)
        _check_ifc_unit(out, name, metres)


_PROJECT = {"project": {"name": "p", "guid": "0000000000000000000001"}}


def _model_file(path, metres, tmp_path):
    """The box as a product of a described model, with its surface area and volume as quantities."""
    src = tmp_path / "blob.stp"
    src.write_text(_step_text(_SI_MM))
    ((blob, _),) = cad.StepNgeomStream(str(src))
    quantities = {"q": {"Length": ("length", 3.0), "Area": ("area", 22.0), "Volume": ("volume", 6.0)}}
    product = {"ifc_class": "IfcBuildingElementProxy", "guid": "0000000000000000000002", "qsets": quantities}
    record = ("box", bytes(blob), None, None, None, product)
    cad.stream_ngeom_to_ifc([record], str(path), unit_scale=metres, model=_PROJECT, strict=True)


@units
def test_ngeom_model_writer(unit, tmp_path):
    """The writer of a described model declares area and volume units too: the length unit's square and
    cube, as its quantities are written in the model's own unit."""
    _, metres, name = UNITS[unit]
    out = tmp_path / "out.ifc"
    _model_file(out, metres, tmp_path)
    _check_size(out, metres)
    _check_ifc_unit(out, name, metres)
    rec = _entities(out)
    (assigned,) = (b for b in rec.values() if b.startswith("IFCUNITASSIGNMENT"))
    declared = {}
    for i in re.findall(r"#(\d+)", assigned):
        m = re.fullmatch(r"IFCCONVERSIONBASEDUNIT\(#(\d+),\.(\w+)\.,'([^']*)',#(\d+)\)", rec[int(i)])
        if m:
            measure = re.fullmatch(r"IFCMEASUREWITHUNIT\((\w+)\(([^)]*)\),#(\d+)\)", rec[int(m[4])])
            declared[m[2]] = (rec[int(m[1])], measure[1], float(measure[2]), rec[int(measure[3])], m[3])
    assert set(declared) == {"LENGTHUNIT", "AREAUNIT", "VOLUMEUNIT"}
    for power, kind, base, prefix in ((2, "AREA", "SQUARE_METRE", "SQUARE"), (3, "VOLUME", "CUBIC_METRE", "CUBIC")):
        dims, measure, factor, si, got = declared[f"{kind}UNIT"]
        assert dims == f"IFCDIMENSIONALEXPONENTS({power},0,0,0,0,0,0)"
        assert measure == f"IFC{kind}MEASURE"
        assert factor == pytest.approx(metres**power, rel=1e-14)
        assert si == f"IFCSIUNIT(*,.{kind}UNIT.,$,.{base}.)"
        assert got.upper() == f"{prefix} {name or declared['LENGTHUNIT'][4]}".upper()
    # Quantities are not converted: they are in the units declared.
    text = out.read_text()
    assert "IFCQUANTITYAREA('Area',$,$,22.,$)" in text
    assert "IFCQUANTITYVOLUME('Volume',$,$,6.,$)" in text


@units
def test_ifcopenshell_reads_the_model_units(unit, tmp_path):
    ifcopenshell = pytest.importorskip("ifcopenshell")
    unit_util = pytest.importorskip("ifcopenshell.util.unit")
    metres = UNITS[unit][1]
    out = tmp_path / "out.ifc"
    _model_file(out, metres, tmp_path)
    f = ifcopenshell.open(str(out))
    for power, kind in enumerate(("LENGTHUNIT", "AREAUNIT", "VOLUMEUNIT"), 1):
        assert unit_util.calculate_unit_scale(f, kind) == pytest.approx(metres**power, rel=1e-14)


@pytest.mark.parametrize(("metres", "prefix"), [(1.0, "$"), (1e-3, ".MILLI.")])
def test_model_writer_si_units_unchanged(metres, prefix, tmp_path):
    """An SI unit stays one record each for length, area and volume, with the ids they always had."""
    out = tmp_path / "out.ifc"
    _model_file(out, metres, tmp_path)
    assert (
        f"#7=IFCSIUNIT(*,.LENGTHUNIT.,{prefix},.METRE.);\n"
        f"#8=IFCSIUNIT(*,.AREAUNIT.,{prefix},.SQUARE_METRE.);\n"
        f"#9=IFCSIUNIT(*,.VOLUMEUNIT.,{prefix},.CUBIC_METRE.);\n"
        "#10=IFCSIUNIT(*,.PLANEANGLEUNIT.,$,.RADIAN.);\n"
        "#11=IFCUNITASSIGNMENT((#7,#8,#9,#10));\n"
        "#12=IFCPROJECT("
    ) in out.read_text()
    assert "CONVERSION" not in out.read_text()
    _check_size(out, metres)


@units
@threads
def test_ifcopenshell_reads_the_unit(unit, num_threads, tmp_path):
    ifcopenshell = pytest.importorskip("ifcopenshell")
    unit_util = pytest.importorskip("ifcopenshell.util.unit")
    source, metres, _ = UNITS[unit]
    src, out = tmp_path / "src.stp", tmp_path / "out.ifc"
    src.write_text(_step_text(_step_unit(source, metres)))
    cad.stream_step_to_ifc(str(src), str(out), num_threads=num_threads)
    f = ifcopenshell.open(str(out))
    assert unit_util.calculate_unit_scale(f) == pytest.approx(metres, rel=1e-14)


_IFC_MM_RECORDS = """#1=IFCCARTESIANPOINT((0.,0.,0.));
#2=IFCDIRECTION((0.,0.,1.));
#3=IFCDIRECTION((1.,0.,0.));
#4=IFCAXIS2PLACEMENT3D(#1,#2,#3);
#5=IFCSIUNIT(*,.PLANEANGLEUNIT.,$,.RADIAN.);
#6=IFCGEOMETRICREPRESENTATIONCONTEXT($,'Model',3,1.E-5,#4,$);
#7=IFCSIUNIT(*,.LENGTHUNIT.,.MILLI.,.METRE.);
#8=IFCUNITASSIGNMENT((#7,#5));
#9=IFCPROJECT("""
_STEP_MM_RECORDS = """#5=(LENGTH_UNIT()NAMED_UNIT(*)SI_UNIT(.MILLI.,.METRE.));
#6=(NAMED_UNIT(*)PLANE_ANGLE_UNIT()SI_UNIT($,.RADIAN.));
#7=(NAMED_UNIT(*)SI_UNIT($,.STERADIAN.)SOLID_ANGLE_UNIT());
#8=UNCERTAINTY_MEASURE_WITH_UNIT(LENGTH_MEASURE(1.E-6),#5,'distance_accuracy_value','edge/vertex');
#9=("""


@threads
def test_si_file_keeps_its_header(num_threads, tmp_path):
    """An SI unit is written as one SI record, and the geometry's ids start where they always did."""
    src, ifc, step = tmp_path / "src.stp", tmp_path / "out.ifc", tmp_path / "out.stp"
    src.write_text(_step_text(_SI_MM))
    cad.stream_step_to_ifc(str(src), str(ifc), num_threads=num_threads)
    cad.stream_step_to_step(str(src), str(step), num_threads=num_threads)
    assert _IFC_MM_RECORDS in ifc.read_text()
    assert _STEP_MM_RECORDS in step.read_text()
    first = {p: min(i for i in _entities(p) if i > 13) for p in (ifc, step)}
    assert first == {ifc: 101 if num_threads == 1 else 14, step: 14}
    for out in (ifc, step):
        assert "CONVERSION" not in out.read_text()
        _check_size(out, 1e-3)
