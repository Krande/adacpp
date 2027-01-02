"""The pages in docs/explain and their index, and that everything in the renderer has its text in explanations.toml.

The pages may be older than the renderer, so nothing here compares the two. Making pages of the frames as they are now
needs a graphics adapter: ctest's render_frame_pages does that.
"""

import importlib
import json
import pathlib
import re
import shutil
import subprocess
import sys
import types

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
# The conda package's test run ships tests/ without docs/, src/ and tools/.
if not (ROOT / "pyproject.toml").is_file():
    pytest.skip("checks the documentation of the repository; a packaged test run has none", allow_module_level=True)

tomllib = pytest.importorskip("tomllib")

EXPLAIN = ROOT / "docs" / "explain"
KEYS = {"id": str, "title": str, "sentence": str, "file": str, "system": str, "files": list, "symbols": list}
INDEX = json.loads((EXPLAIN / "index.json").read_text(encoding="utf-8"))
WORDS = tomllib.loads((ROOT / "tools" / "render_frame" / "explanations.toml").read_text(encoding="utf-8"))
OVERVIEW = (ROOT / "docs" / "render_frame.md").read_text(encoding="utf-8")
MAX_BYTES = 3 * 1024 * 1024
# MSVC refuses a longer string literal (error C2026); adjacent ones may be longer together.
MAX_LITERAL = 16380
# Comments, raw strings, strings and characters of C++, whichever comes first: a quote in a comment starts no string.
LITERALS = re.compile(
    r"""//[^\n]*|/\*.*?\*/|R"(?P<end>\w*)\((?P<raw>.*?)\)(?P=end)"|"(?P<text>(?:\\.|[^"\\\n])*)"|'(?:\\.|[^'\\\n])+'""",
    re.DOTALL,
)
# What makes a browser fetch something: an attribute, or CSS, or a script. Links to click on (a href) load nothing.
LOADS = re.compile(
    r"""<(?!a\s)[a-z]+\b[^>]*?\s(?:src|srcset|href|data|poster|action|xlink:href)\s*=\s*(?!["']?(?:data:|\#))"""
    r"""|url\(\s*(?!["']?(?:data:|\#))|@import"""
    r"""|\bfetch\(|\bimport\s*\(|\bimportScripts\(|XMLHttpRequest|WebSocket|EventSource|sendBeacon""",
    re.IGNORECASE,
)


def index_errors(entry: dict, root: pathlib.Path = ROOT) -> list[str]:
    if {k: type(v) for k, v in entry.items()} != KEYS or not all(entry.values()):
        return [f"wants the keys {', '.join(KEYS)}, each with a value of its type"]
    if not (root / entry["file"]).is_file():
        return [f"there is no {entry['file']}"]
    errors, page = [], (root / entry["file"]).read_bytes()
    if len(page) > MAX_BYTES:
        errors.append(f"{entry['file']} has {len(page)} bytes, over {MAX_BYTES}")
    if found := loads(page.decode()):
        errors.append(f"{entry['file']} loads something from elsewhere: {found}")
    return errors


def loads(page: str) -> str | None:
    # The recording is data: it holds text of the renderer, not of the page.
    found = LOADS.search(re.sub(r'<script type="application/json".*?</script>', "", page, flags=re.DOTALL))
    return found and page_part(found)


def page_part(found: re.Match) -> str:
    return found.string[found.start() : found.end() + 60]


def labels_and_entries(files: dict[str, str]) -> tuple[set[str], set[str]]:
    """The labels the renderer gives to WebGPU's objects and passes, and the entry points of its shaders."""
    labels, entries = set(), set()
    for text in files.values():
        labels.update(re.findall(r'"(adacpp\.\w+)"', text))
        labels.update(re.findall(r'\blabel = sv\("([^"]+)"\)', text))
        for arguments in re.findall(r"\bbegin_pass\(([^;]*);", text):
            labels.update(re.findall(r'"([^"]+)"', arguments))
        entries.update(re.findall(r"@(?:vertex|fragment|compute)\b[^{;]*?\bfn\s+(\w+)", text))
    return labels - {"adacpp.render"}, entries  # the logger's name


def coverage_errors(files: dict[str, str], words: dict = WORDS) -> list[str]:
    labels, entries = labels_and_entries(files)
    keys = {key for kind in ("pass", "pipeline", "buffer", "texture", "layout") for key in words[kind]}
    # A pass that shares its label with one of another kind has the kind behind it, a layout that WebGPU makes itself has
    # the name of its pipeline, and a pipeline without a label the name of its entry point.
    keys = {re.sub(r"^of | \((?:render|compute)\)$", "", key) for key in keys}
    with_text = {
        "label": {key for key in keys if key.startswith("adacpp.") or key not in entries},
        "entry point": {key.split("/")[-1] for key in words["entry"]} | (keys & entries),
    }
    without = {
        "label": {name for group in words["unexplained"] for name in group.get("labels", [])},
        "entry point": {name for group in words["unexplained"] for name in group.get("entries", [])},
    }
    errors = []
    for kind, found in (("label", labels), ("entry point", entries)):
        errors += [
            f"the {kind} {n!r} is new in src/render: explain it in tools/render_frame/explanations.toml"
            for n in sorted(found - with_text[kind] - without[kind])
        ]
        errors += [
            f"the {kind} {n!r} of explanations.toml is not in src/render"
            for n in sorted((with_text[kind] | without[kind]) - found)
        ]
        errors += [f"the {kind} {n!r} is explained and unexplained" for n in sorted(with_text[kind] & without[kind])]
    return errors


def literals_too_long(files: dict[str, str]) -> list[str]:
    errors = []
    for name, text in files.items():
        for found in LITERALS.finditer(text):
            size = len((found["raw"] or found["text"] or "").encode())
            if size > MAX_LITERAL:
                line = text.count("\n", 0, found.start()) + 1
                errors.append(f"{name}:{line}: a string literal of {size} bytes, over {MAX_LITERAL}: split it in two")
    return errors


def load_tool(name: str):
    """A module of tools/render_frame, as a part of a package: they import each other."""
    package = types.ModuleType("render_frame_tools")
    package.__path__ = [str(ROOT / "tools" / "render_frame")]
    sys.modules.setdefault(package.__name__, package)
    return importlib.import_module(f"{package.__name__}.{name}")


@pytest.fixture(scope="module")
def renderer() -> dict[str, str]:
    paths = [p for p in sorted((ROOT / "src" / "render").rglob("*")) if p.suffix in (".h", ".cpp")]
    return {p.name: p.read_text(encoding="utf-8") for p in paths}


@pytest.mark.parametrize("entry", INDEX, ids=lambda e: str(e.get("id")))
def test_index_entry_holds(entry):
    assert index_errors(entry) == []


def test_index_and_pages_match():
    listed = [e["file"] for e in INDEX]
    assert sorted(listed) == sorted(p.relative_to(ROOT).as_posix() for p in EXPLAIN.rglob("*.html"))
    assert len({e["id"] for e in INDEX}) == len(INDEX)


def test_index_check_sees_what_is_wrong(tmp_path):
    entry = {"id": "a", "title": "A", "sentence": "An a.", "file": "a.html", "system": "s"}
    entry |= {"files": ["a.cpp"], "symbols": ["A::draw"]}
    (tmp_path / "a.html").write_text('<a href="https://example.org">out</a><img src="data:image/png;base64,AA==">')
    assert index_errors(entry, tmp_path) == []
    assert index_errors(entry | {"system": ""}, tmp_path)
    assert index_errors({k: v for k, v in entry.items() if k != "system"}, tmp_path)
    assert index_errors(entry | {"file": "b.html"}, tmp_path) == ["there is no b.html"]
    (tmp_path / "a.html").write_bytes(b" " * (MAX_BYTES + 1))
    assert len(index_errors(entry, tmp_path)) == 1


@pytest.mark.parametrize(
    "part",
    [
        '<img src="https://example.org/a.png">',
        "<script src=a.js></script>",
        '<link rel="stylesheet" href="//example.org/a.css">',
        "<style>@import 'a.css'</style>",
        "<style>a { background: url(a.png) }</style>",
        "<script>fetch('a.json')</script>",
    ],
)
def test_what_loads_is_seen(part):
    assert loads(part)


def test_everything_in_the_renderer_is_known(renderer):
    assert coverage_errors(renderer) == []


def test_a_new_pass_or_entry_point_is_seen(renderer):
    new = {
        "a.cpp": 'pass = begin_pass(enc, target, true, false, "glow");',
        "b.cpp": 'rp.label = sv("adacpp.glow_pass");',
        "c.h": "@fragment\nfn fs_glow(in: VsOut) -> @location(0) vec4<f32> {",
    }
    before = coverage_errors(renderer)
    errors = [e for e in coverage_errors(renderer | new) if e not in before]
    assert [re.search(r"'(.*?)'", e)[1] for e in errors] == ["adacpp.glow_pass", "glow", "fs_glow"]


def test_a_text_left_over_is_seen(renderer):
    words = WORDS | {"pipeline": WORDS["pipeline"] | {"adacpp.gone": {"title": "Gone", "text": "It is gone."}}}
    words |= {"entry": words["entry"] | {"fs_gone": {"text": "It is gone."}}}
    before = coverage_errors(renderer)
    assert [e for e in coverage_errors(renderer, words) if e not in before] == [
        "the label 'adacpp.gone' of explanations.toml is not in src/render",
        "the entry point 'fs_gone' of explanations.toml is not in src/render",
    ]


def test_no_string_is_too_long_for_msvc(renderer):
    assert literals_too_long(renderer) == []


def test_a_string_too_long_is_seen():
    most, over = "x" * MAX_LITERAL, "x" * (MAX_LITERAL + 1)
    fine = f"""// don't stop at a "quote\nauto a = R"W({most})W"\n    // more\n    R"W({most})W";\n"""
    assert literals_too_long({"a.h": fine}) == []
    for literal in (f'R"W({over})W"', f'"{over}"'):
        error = f"a.h:5: a string literal of {len(over)} bytes, over {MAX_LITERAL}: split it in two"
        assert literals_too_long({"a.h": f"{fine}auto b = {literal};"}) == [error]


def frame_with(passes: dict[str, list[str]]) -> tuple[list[dict], list[dict]]:
    """The objects and calls of a frame that has these passes, each with draws of these pipelines."""
    objects, frame = [], []
    for label, names in passes.items():
        frame.append({"call": "beginRenderPass", "label": label})
        for name in names:
            frame += [{"call": "setPipeline", "pipeline": len(objects)}, {"call": "draw"}]
            objects.append({"label": name})
    return objects, frame


def test_another_order_is_seen():
    order_errors = load_tool("pages").order_errors
    cut = frame_with({"adacpp.main": ["adacpp.tri_single", "adacpp.edge", "adacpp.cap_fill", "adacpp.tri_blend_cull"]})
    assert order_errors(OVERVIEW, *cut) == []
    caps = re.search(r'(caps\["5.*?"\])', OVERVIEW)[1]
    blend = re.search(r'(blend\["8.*?"\])', OVERVIEW)[1]
    turned = OVERVIEW.replace(caps, "X").replace(blend, caps).replace("X", blend)
    assert order_errors(turned, *cut) == ["draws of adacpp.tri_blend_cull are missing or come earlier in the overview"]
    two = frame_with({"early": ["adacpp.tri_single"], "late": ["adacpp.tri_single", "adacpp.edge_culled"]})
    assert order_errors(OVERVIEW, *two) == []
    renamed = OVERVIEW.replace('early["early<', 'early["first<')
    assert order_errors(renamed, *two) == ["the pass early is missing or comes earlier in the overview"]


def test_a_function_in_another_file_is_seen(tmp_path):
    (tmp_path / "a.cpp").write_text("struct A { void draw(); };")
    calls = [{"source": [["A::draw", "a.cpp"]]}, {"source": [["A::dra", "a.cpp"], ["A::draw", "b.cpp"]]}]
    found = load_tool("pages").misplaced(calls, tmp_path)
    assert found == ["A::dra is not in a.cpp", "A::draw is not in b.cpp"]


def test_an_unused_text_is_seen():
    words = types.SimpleNamespace(
        all={
            "pass": {"a": {"text": "Draws <a>.", "empty": "Draws nothing."}, "b": {"text": "Draws b."}},
            "order": {"draws": {"parts": [{"of": ["x"], "text": "First x."}, {"of": ["y"], "text": "Then y."}]}},
            "unexplained": [{"labels": ["c"]}],
        },
        used={("pass", "a"), ("order", "draws")},
    )
    found = load_tool("pages").unused(words, ["<p>draws &lt;a&gt;.</p>", "<li>First x.</li>"])
    assert found == ["pass.b", "pass.a.empty", "order.draws.parts.['y']"]


def test_a_page_says_which_version_it_shows(tmp_path):
    """The version, and the last commit that changed src/render: not a later one that changed something else."""
    if not shutil.which("git"):
        pytest.skip("needs git")

    def commit(file: str) -> str:
        path = tmp_path / file
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("text")
        who = ["-c", "user.name=a", "-c", "user.email=a@example.org", "-c", "commit.gpgsign=false"]
        for arguments in (["add", "."], [*who, "commit", "-q", "-m", file], ["rev-parse", "HEAD"]):
            done = subprocess.run(["git", "-C", tmp_path, *arguments], check=True, capture_output=True, text=True)
        return done.stdout.strip()

    version = load_tool("pages").version
    (tmp_path / "pyproject.toml").write_text('[project]\nversion = "1.2.3"\n')
    subprocess.run(["git", "init", "-q", tmp_path], check=True)
    assert version(tmp_path) == {"version": "1.2.3", "commit": None, "date": None, "changed": False}
    drawn = commit("src/render/a.cpp")
    assert commit("docs/a.md") != drawn
    found = version(tmp_path)
    assert (found["version"], found["commit"], found["changed"]) == ("1.2.3", drawn, False)

    page = load_tool("make_page").Page.__new__(load_tool("make_page").Page)
    page.version = found
    assert f"version 1.2.3, at commit <code>{drawn[:10]}</code> of {found['date']}, the last" in page.shows()
    (tmp_path / "src/render/a.cpp").write_text("another")
    page.version = version(tmp_path)
    assert page.version["changed"] and "in no commit" in page.shows()


def parts_of(document: str) -> list[list[str]]:
    """The pipelines of each box in the second diagram of docs/render_frame.md."""
    return [
        re.split(r",\s*", n)
        for n in re.findall(r'\["[^"]*<br/>(.*?)"\]', load_tool("pages").MERMAID.findall(document)[1])
    ]


def test_the_overview_and_the_explanations_give_one_order():
    parts = [part["of"] for part in WORDS["order"]["draws"]["parts"]]
    assert parts_of(OVERVIEW) == parts
    assert parts_of(OVERVIEW.replace("adacpp.cap_reset", "adacpp.cap_clear")) != parts


def test_the_overview_links_to_every_page():
    links = set(re.findall(r"\]\((explain/[^)#]+)\)", OVERVIEW))
    assert links == {entry["file"].removeprefix("docs/") for entry in INDEX}


def test_what_a_shader_does_with_its_bindings():
    shader = load_tool("wgsl").Shader(
        """
        const SIZE: u32 = 4u;
        @group(0) @binding(0) var<uniform> u: vec4<u32>;
        @group(0) @binding(1) var<storage, read_write> list: array<u32>;
        @group(0) @binding(2) var<storage, read_write> sum: array<atomic<u32>>;
        @group(0) @binding(3) var<storage, read_write> old: array<u32>;
        @group(1) @binding(0) var out: texture_storage_2d<r32float, write>;
        fn put(i: u32) { list[u.x + sum_of(i)] = old[i]; }
        fn sum_of(i: u32) -> u32 { return atomicAdd(&sum[i], 1u); }
        @compute @workgroup_size(SIZE, 2)
        fn main(@builtin(global_invocation_id) id: vec3<u32>) {
            if (id.x < textureDimensions(out).x && old[id.x] == 1u) { put(id.x); old[id.x] += 1u; }
            textureStore(out, id.xy, vec4<f32>(0.0));
        }""",
        {},
    )
    assert shader.workgroup("main") == [4, 2, 1]
    assert shader.access("main") == {(0, 0): "read", (0, 1): "write", (0, 2): "both", (0, 3): "both", (1, 0): "write"}


def test_the_picture_after_several_draws():
    """Each draw comes with its box; a step keeps what its draws changed together."""
    black, red, blue = b"\0\0\0", b"\xff\0\0", b"\0\0\xff"
    size = {"width": 3, "height": 2, "channels": 3}
    records = [
        {"draw": None, "hex": (black * 6).hex(), "box": [0, 0, 3, 2], **size},
        {"draw": 5, "hex": (red + black + red).hex(), "box": [0, 0, 3, 1], "passed": True, **size},
        {"draw": 6, "hex": (black + blue).hex(), "box": [0, 0, 1, 2], "passed": True, **size},
        {"draw": 7, "hex": "", "box": None, "passed": False, **size},
    ]
    pictures = load_tool("pictures").PassPictures(records)
    found = pictures.step(1, [5, 6])
    assert (found["changed"], found["box"]) == (2, [0, 0, 3, 2])  # the first pixel is black again
    assert pictures.now == [black, black, red, blue, black, black]
    assert pictures.step(2, [7])["changed"] == 0
    assert [s[0] for s in pictures.data(None)["steps"]] == [1]


def test_a_list_of_faces_and_lines():
    """The list of visible things holds clusters and pieces of lines: a piece takes one place, not one for each line."""
    shader = load_tool("wgsl").Shader(
        """
const LINE_CHUNK: u32 = 64u;
fn line_at(vid: u32, per: u32) -> u32 { return vid / (LINE_CHUNK * per); }
@vertex fn vs_line(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(line_at(vid, 2u)));
}
@vertex fn vs_face(@builtin(vertex_index) vid: u32) -> @builtin(position) vec4<f32> {
    return vec4<f32>(f32(vid / 372u));
}
""",
        {},
    )
    assert (shader.vertices_per_item("vs_line"), shader.items_per_place("vs_line")) == (2, 64)
    assert (shader.vertices_per_item("vs_face"), shader.items_per_place("vs_face")) == (372, 1)
