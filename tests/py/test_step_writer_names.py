"""Names and header text outside plain ASCII in cad.write_step and cad.write_step_solids.

An ISO 10303-21 string holds printable ASCII only: a quote and a backslash are doubled, and everything
else is written as \\X2\\ (four hex digits) or \\X4\\ (eight, above the basic plane). The files are checked
on their bytes and read back with cad.read_step_shapes.
"""

import json
import random
import re

import pytest

import adacpp

cad = adacpp.cad

NAMES = {
    "latin": ("Ø 10", r"\X2\00D8\X0\ 10"),
    "greek": ("αβ", r"\X2\03B103B2\X0" + "\\"),
    "cjk": ("a梁b", r"a\X2\6881\X0\b"),
    "above_basic_plane": ("a😀b", r"a\X4\0001F600\X0\b"),
    "quote": ("a'b", "a''b"),
    "backslash": (r"a\b", r"a\\b"),
    "backslash_before_letter": ("a\\Ø", r"a\\\X2\00D8\X0" + "\\"),
    "newline": ("a\nb", r"a\X2\000A\X0\b"),
    # Text that reads like a control directive is text: its backslash must not start one.
    "like_x_directive": (r"a\X41\b", r"a\X2\005C\X0\X41\\b"),
    "like_x2_directive": (r"\X2\00D8\X0" + "\\", r"\X2\005C\X0\X2\\00D8\X2\005C\X0\X0\\"),
    "like_s_directive": (r"a\S\b", r"a\X2\005C\X0\S\\b"),
    "like_s_directive_before_letter": (r"a\SØ", r"a\X2\005C\X0\S\X2\00D8\X0" + "\\"),
    "like_p_directive": (r"a\PA\b", r"a\X2\005C\X0\PA\\b"),
    # Close to a directive, but none.
    "path": (r"C:\Temp\Xyz\P1", r"C:\\Temp\\Xyz\\P1"),
}
CASES = pytest.mark.parametrize("name, encoded", NAMES.values(), ids=NAMES.keys())


def _box(x=0.0):
    return cad.build_box([x, 0, 0], [0, 0, 1], [1, 0, 0], 1, 1, 1)


def _text(path):
    """The file's text with wrapped lines joined, once it is known to be printable ASCII."""
    data = path.read_bytes()
    assert set(data) <= {*range(0x20, 0x7F), 0x0A, 0x0D}
    return data.decode("ascii").replace("\r", "").replace("\n", "")


def _strings(text, before=""):
    """The string literals, still encoded, that follow a match of `before`."""
    return re.findall(before + r"'((?:[^']|'')*)'", text)


def _products(text):
    return _strings(text, r"=\s*PRODUCT\(")


def _read_names(path):
    return [s.name for s in cad.read_step_shapes(path.read_bytes())]


@CASES
def test_write_step_name(tmp_path, name, encoded):
    out = tmp_path / "out.stp"
    cad.write_step([_box(), _box(2)], [name, "plain"], [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0)], str(out))
    assert encoded in _products(_text(out))
    names = _read_names(out)
    assert name in names and "plain" in names


@CASES
@pytest.mark.parametrize("colors", [None, [(1.0, 0.0, 0.0), (0.0, 1.0, 0.0)]], ids=["no_colors", "colors"])
@pytest.mark.parametrize("assembly", [False, True], ids=["free", "assembly"])
def test_write_step_solids_name(tmp_path, name, encoded, colors, assembly):
    out = tmp_path / "out.stp"
    assembly_name = f"{name} group" if assembly else None
    cad.write_step_solids([_box(), _box(2)], [name, "plain"], str(out), colors=colors, assembly_name=assembly_name)
    products = _products(_text(out))
    assert encoded in products and "plain" in products
    assert not assembly or f"{encoded} group" in products
    names = _read_names(out)
    assert name in names and "plain" in names
    if assembly:  # read_step_shapes lists the parts only; the GLB of the same OCCT reader has the tree
        glb = cad.step_bytes_to_glb_bytes(out.read_bytes())
        nodes = json.loads(glb[20 : 20 + int.from_bytes(glb[12:16], "little")])["nodes"]
        assert assembly_name in [n.get("name") for n in nodes]


@CASES
def test_write_step_solids_header(tmp_path, name, encoded):
    out = tmp_path / "out.stp"
    cad.write_step_solids(
        [_box()],
        ["plain"],
        str(out),
        file_name=name + "1",
        description=name + "2",
        author=name + "3",
        organization=name + "4",
    )
    header = _text(out).split("ENDSEC;")[0]
    literals = _strings(header)
    for field in "1234":
        assert encoded + field in literals


# What a string literal is made of. A newline may stand between these, not inside one.
TOKEN = re.compile(
    r"(?P<nl>\n)|(?P<quote>'')|(?P<slash>\\\\)|(?P<plain>[ -&(-\[\]-~])"
    r"|\\X2\\(?P<x2>(?:[0-9A-F]{4})+)\\X0\\|\\X4\\(?P<x4>(?:[0-9A-F]{8})+)\\X0\\"
)


def _decode(literal):
    out, pos = [], 0
    while pos < len(literal):
        m = TOKEN.match(literal, pos)
        assert m, f"not a valid string, or a line break inside a directive: {literal[pos : pos + 40]!r}"
        kind, value = m.lastgroup, m.group(m.lastgroup)
        if kind in ("x2", "x4"):
            out.append(bytes.fromhex(value).decode("utf-16-be" if kind == "x2" else "utf-32-be"))
        elif kind != "nl":
            out.append(value[0])
        pos = m.end()
    return "".join(out)


def _decoded(path, before):
    raw = path.read_bytes().decode("ascii")
    return [_decode(s) for s in _strings(raw, before)]


def _write(function, names, out):
    # Spheres: with one face each they are written and read several times faster than boxes.
    solids = [cad.build_sphere([3.0 * i, 0, 0], 1) for i in range(len(names))]
    if function == "write_step":
        cad.write_step(solids, names, [(1.0, 0.0, 0.0)] * len(names), str(out))
    else:
        cad.write_step_solids(solids, names, str(out))


def _check_names(function, names, out):
    _write(function, names, out)
    products = _decoded(out, r"=\s*PRODUCT\(\s*")
    assert [p for p in products if p != "Assembly"] == names
    assert _read_names(out) == names


LONG = [*range(1, 81), 200]
FUNCTIONS = pytest.mark.parametrize("function", ["write_step", "write_step_solids"])
LETTERS = pytest.mark.parametrize("letters", ["Ø", "梁", "😀", "aØ", "\\", "'"], ids=ascii)


@FUNCTIONS
@LETTERS
def test_long_names_without_spaces(tmp_path, function, letters):
    names = [(letters * n)[:n] for n in LONG]
    # Something plain first moves the place where the line is broken.
    names += ["p" * k + letters * 40 for k in range(1, 80)]
    _check_names(function, names, tmp_path / "out.stp")


@LETTERS
def test_long_assembly_and_header_names_without_spaces(tmp_path, letters):
    out = tmp_path / "out.stp"
    for n in LONG:
        name = (letters * n)[:n]
        cad.write_step_solids(
            [cad.build_sphere([0, 0, 0], 1)],
            ["part"],
            str(out),
            assembly_name=name,
            file_name=name,
            description=name,
            author=name,
        )
        assert name in _decoded(out, r"=\s*PRODUCT\(\s*")
        assert _decoded(out, r"FILE_NAME\(\s*") == _decoded(out, r"FILE_DESCRIPTION\(\(\s*") == [name]
        glb = cad.step_bytes_to_glb_bytes(out.read_bytes())
        nodes = json.loads(glb[20 : 20 + int.from_bytes(glb[12:16], "little")])["nodes"]
        assert name in [node.get("name") for node in nodes]


@FUNCTIONS
def test_random_names(tmp_path, function):
    rng = random.Random(1)
    names = ["".join(rng.choices("\\\\\\''XSPNT024ØβЖ梁😀", k=rng.randint(1, 120))) for _ in range(400)]
    _check_names(function, names, tmp_path / "out.stp")


def test_long_name_with_spaces(tmp_path):
    name = "Øβ梁😀 'x' \\ " * 20 + "end"
    _check_names("write_step_solids", [name], tmp_path / "out.stp")
