"""Names with any characters in STEP and IFC files, read and written by the native converters.

A string in such a file (ISO 10303-21) holds printable ASCII only. An apostrophe and a backslash are
doubled, and any other character is a control directive: \\X2\\00D8\\X0\\ for U+00D8. Written raw, such a name
makes the file invalid; read raw, the directive's own characters end up in the name.
"""

import json
import re
import struct

import pytest
from test_brep_writer_length_units import _SI_MM, _ifc_text, _step_text

cad = pytest.importorskip("adacpp.cad")
ios = pytest.importorskip("ifcopenshell")

NAMES = [
    "a\\b \u00d8",
    "it's 'quoted'",
    "\u65e5\u672c \u20ac",
    "\U0001f600 x",  # past U+FFFF
    "\\S\\d \\X\\41 \\X2\\0041\\X0\\ \\PA\\ \\\\n",  # directives as text
    "two\nlines\tand \x7f",
    "plain name",
]
# in the file -> what it says
ENCODED = {
    r"\X2\00D8\X0\y": "\u00d8y",
    r"\X2\00D800E5\X0\y": "\u00d8\u00e5y",
    r"\X2\D83DDE00\X0\y": "\U0001f600y",
    r"\X4\0001F600000000D8\X0\y": "\U0001f600\u00d8y",
    r"\X\D8y": "\u00d8y",
    r"\S\Xy": "\u00d8y",
    r"\PA\\S\Xy": "\u00d8y",
    r"a\\b": "a\\b",
    "it''s": "it's",
    # not valid, but found in files: raw UTF-8 and single backslashes
    "a\\b \u00d8": "a\\b \u00d8",
    # directives that can't be read stay
    r"\X2\00D": "\\X2\\00D",
    r"\PB\\S\Xy": r"\PB\\S\Xy",
}
names = pytest.mark.parametrize("name", NAMES, ids=ascii)
encoded = pytest.mark.parametrize("raw", list(ENCODED), ids=ascii)

_DIRECTIVE = re.compile(r"''|\\\\|\\X2\\((?:[0-9A-F]{4})+)\\X0\\|\\X4\\((?:[0-9A-F]{8})+)\\X0\\")


def _encode(s):
    """A valid literal, made apart from the code under test."""
    return "".join(c * 2 if c in "'\\" else c if " " <= c <= "~" else f"\\X4\\{ord(c):08X}\\X0\\" for c in s)


def _decode(raw):
    def char(m):
        if m[1]:
            return bytes.fromhex(m[1]).decode("utf-16-be")
        return bytes.fromhex(m[2]).decode("utf-32-be") if m[2] else m[0][0]

    assert "\\" not in _DIRECTIVE.sub("", raw), f"not a valid string: {raw!r}"
    return _DIRECTIVE.sub(char, raw)


def _records(path):
    """(type, its strings) of each record. The file is printable ASCII, and its strings are valid."""
    data = path.read_bytes()
    assert not re.search(rb"[^\n\x20-\x7e]", data), "characters the format does not allow"
    out = []
    for m in re.finditer(r"^#\d+=(\w+)\((.*)\);$", data.decode("ascii"), re.MULTILINE):
        out.append((m[1].upper(), [_decode(s) for s in re.findall(r"'((?:[^']|'')*)'", m[2])]))
    return out


def _names_of(path, kind, arg):
    return {strings[arg] for t, strings in _records(path) if t == kind}


def _read_step(path):
    """Solid names, and the names along each placement's path."""
    metas = [m for _blob, m in cad.StepNgeomStream(str(path))]
    return {m.id for m in metas}, {n for m in metas for p in m.instance_paths for _id, n in p}


def _ifc_names(path, kind):
    return {e.Name for e in ios.open(str(path)).by_type(kind)}


def _glb_names(convert, src, tmp_path):
    glb = tmp_path / "out.glb"
    convert(str(src), str(glb), meshopt=False)
    data = glb.read_bytes()
    (n,) = struct.unpack_from("<I", data, 12)
    tree = json.loads(data[20 : 20 + n].decode("utf-8"))["scenes"][0]["extras"]["id_hierarchy"]
    return {v[0] for v in tree.values()}


def _step_file(tmp_path, part, assembly, placements=(5.0,)):
    """One part in an assembly, the names as they stand between the quotes."""
    text = _step_text(_SI_MM, placements=placements)
    text = text.replace("'box0'", f"'{part}'").replace("'asm'", f"'{assembly}'")
    src = tmp_path / "src.stp"
    src.write_text(text, encoding="utf-8", newline="\n")
    return src


def _ifc_file(tmp_path, part, assembly):
    zone = (
        f"#30=IFCSPATIALZONE('0000000000000000000003',$,'{assembly}',$,$,#13,$,$,.NOTDEFINED.);\n"
        "#31=IFCRELAGGREGATES('0000000000000000000004',$,$,$,#12,(#30));\n"
        "#32=IFCRELCONTAINEDINSPATIALSTRUCTURE('0000000000000000000005',$,$,$,(#26),#30);\nENDSEC;\nEND-ISO"
    )
    text = _ifc_text("ell", 2.0).replace("'box'", f"'{part}'").replace("ENDSEC;\nEND-ISO", zone)
    src = tmp_path / "src.ifc"
    src.write_text(text, encoding="utf-8", newline="\n")
    return src


# -- reading -----------------------------------------------------------------------------------------


@encoded
def test_read_step_name(raw, tmp_path):
    src = _step_file(tmp_path, raw, "asm " + raw)
    want = ENCODED[raw]
    assert _read_step(src) == ({want}, {want, "asm " + want})
    assert {want, "asm " + want} <= _glb_names(cad.stream_step_to_glb, src, tmp_path)


@encoded
def test_read_ifc_name(raw, tmp_path):
    src = _ifc_file(tmp_path, raw, "asm " + raw)
    want = ENCODED[raw]
    assert {want, "asm " + want} <= _glb_names(cad.stream_ifc_to_glb, src, tmp_path)


def test_bytes_that_are_not_utf8(tmp_path):
    """They are read as ISO 8859-1, so the GLB's JSON stays valid."""
    src = _step_file(tmp_path, "part", "asm")
    src.write_bytes(src.read_bytes().replace(b"'part'", b"'p\xd8'"))
    assert "p\u00d8" in _glb_names(cad.stream_step_to_glb, src, tmp_path)


def test_ifc_material_property(files_dir, tmp_path):
    """Names and values of a material's properties, as those of a product's."""
    text = (files_dir / "my_test.ifc").read_text(encoding="utf-8")
    assert "'Grade'" in text and "'S355'" in text
    src = tmp_path / "src.ifc"
    src.write_text(text.replace("'Grade'", r"'Gr\X\E5de'").replace("'S355'", r"'S\\355'"), encoding="utf-8")
    out = tmp_path / "members.jsonl"
    cad.scan_ifc_members_to_jsonl(str(src), str(out))
    members = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert "S\\355" in [m.get("material_props", {}).get("Gr\u00e5de") for m in members]


# -- from file to file ---------------------------------------------------------------------------------


@names
@pytest.mark.parametrize("num_threads", [1, 2])
def test_step_to_step(name, num_threads, tmp_path):
    out = tmp_path / "out.stp"
    src = _step_file(tmp_path, _encode(name), _encode("asm " + name))
    cad.stream_step_to_step(str(src), str(out), num_threads=num_threads)
    assert _names_of(out, "PRODUCT", 1) == {name, "asm " + name}
    assert _read_step(out)[0] == {name}


@names
def test_step_to_step_instances(name, tmp_path):
    out = tmp_path / "out.stp"
    src = _step_file(tmp_path, _encode(name), "asm", placements=(0.0, 10.0))
    text = re.sub(r"'occ\d'", lambda _: f"'{_encode(name)}'", src.read_text(encoding="utf-8"))
    src.write_text(text, encoding="utf-8", newline="\n")
    assert cad.stream_step_to_step(str(src), str(out))["instances_out"] == 2
    assert _names_of(out, "NEXT_ASSEMBLY_USAGE_OCCURRENCE", 1) == {name}
    assert _names_of(out, "PRODUCT", 1) == {name, "asm"}


@names
@pytest.mark.parametrize("placements", [(5.0,), (0.0, 10.0)], ids=["one", "two"])
def test_step_to_ifc(name, placements, tmp_path):
    out = tmp_path / "out.ifc"
    src = _step_file(tmp_path, _encode(name), _encode("asm " + name), placements)
    cad.stream_step_to_ifc(str(src), str(out))
    _records(out)
    assert _ifc_names(out, "IfcBuildingElementProxy") == {name}
    assert _ifc_names(out, "IfcSpatialZone") == {"Model", "asm " + name}


@names
def test_step_to_glb(name, tmp_path):
    src = _step_file(tmp_path, _encode(name), _encode("asm " + name))
    assert {name, "asm " + name} <= _glb_names(cad.stream_step_to_glb, src, tmp_path)


@names
def test_ifc_to_step(name, tmp_path):
    out = tmp_path / "out.stp"
    cad.stream_ifc_to_step(str(_ifc_file(tmp_path, _encode(name), _encode("asm " + name))), str(out))
    assert {name, "asm " + name} <= _names_of(out, "PRODUCT", 1)
    assert {name, "asm " + name} <= _names_of(out, "NEXT_ASSEMBLY_USAGE_OCCURRENCE", 1)
    solids, paths = _read_step(out)
    assert solids == {name} and {name, "asm " + name} <= paths


@names
def test_ifc_to_glb(name, tmp_path):
    src = _ifc_file(tmp_path, _encode(name), _encode("asm " + name))
    assert {name, "asm " + name} <= _glb_names(cad.stream_ifc_to_glb, src, tmp_path)


# -- from records --------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def blob(tmp_path_factory):
    src = _step_file(tmp_path_factory.mktemp("blob"), "box", "asm")
    ((b, _meta),) = cad.StepNgeomStream(str(src))
    return bytes(b)


def _placed(x):
    return [1.0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, x, 0, 0, 1]


@names
@pytest.mark.parametrize("xs", [(5.0,), (0.0, 10.0)], ids=["one", "two"])
def test_records_to_step_and_ifc(name, xs, blob, tmp_path):
    paths = [[(1, "asm " + name), (2, name)] for _ in xs]
    record = (name, blob, None, [_placed(x) for x in xs], paths)
    step, ifc = tmp_path / "out.stp", tmp_path / "out.ifc"
    cad.stream_ngeom_to_step([record], str(step))
    assert name in _names_of(step, "PRODUCT", 1)
    assert name in _names_of(step, "NEXT_ASSEMBLY_USAGE_OCCURRENCE", 1)
    assert _read_step(step)[0] == {name}
    if len(xs) == 1:  # placed more than once, it goes under a shared root instead
        assert "asm " + name in _names_of(step, "PRODUCT", 1)
    cad.stream_ngeom_to_ifc([record], str(ifc))
    _records(ifc)
    assert _ifc_names(ifc, "IfcBuildingElementProxy") == {name}
    assert _ifc_names(ifc, "IfcSpatialZone") == {"Model", "asm " + name}


@names
def test_records_to_ifc_with_a_model(name, blob, tmp_path):
    out = tmp_path / "out.ifc"
    product = {"ifc_class": "IfcBuildingElementProxy", "guid": "0000000000000000000002", "name": name}
    model = {"project": {"name": "asm " + name, "guid": "0000000000000000000001"}}
    cad.stream_ngeom_to_ifc([(name, blob, None, None, None, product)], str(out), model=model)
    _records(out)
    assert _ifc_names(out, "IfcBuildingElementProxy") == {name}
    assert _ifc_names(out, "IfcProject") == {"asm " + name}
