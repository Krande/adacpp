"""The pages in docs/explain: their index, and that nothing in the renderer has gone past them.

Recording the frames again needs a graphics adapter: ctest's render_frame_pages does that.
"""

import html
import importlib.util
import json
import pathlib
import re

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
MAX_BYTES = 3 * 1024 * 1024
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
    errors = [f"there is no {f}" for f in [entry["file"], *entry["files"]] if not (root / f).is_file()]
    if errors:
        return errors
    page = (root / entry["file"]).read_bytes()
    if len(page) > MAX_BYTES:
        errors.append(f"{entry['file']} has {len(page)} bytes, over {MAX_BYTES}")
    if found := loads(page.decode()):
        errors.append(f"{entry['file']} loads something from elsewhere: {found}")
    code = "\n".join((root / f).read_text(encoding="utf-8") for f in entry["files"])
    return errors + [f"{s} is in none of its files" for s in entry["symbols"] if not in_code(s, code)]


def loads(page: str) -> str | None:
    # The recording is data: it holds text of the renderer, not of the page.
    found = LOADS.search(re.sub(r'<script type="application/json".*?</script>', "", page, flags=re.DOTALL))
    return found and page_part(found)


def page_part(found: re.Match) -> str:
    return found.string[found.start() : found.end() + 60]


def in_code(symbol: str, code: str) -> bool:
    """Whether each part of a name is in the code: a method is often written inside its class, without the class's name."""
    return all(re.search(rf"\b{re.escape(part)}\b", code) for part in symbol.split("::"))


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


def load_tool(name: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / "tools" / "render_frame" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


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
    (tmp_path / "a.cpp").write_text("struct A { void draw(); };")
    assert index_errors(entry, tmp_path) == []
    assert index_errors(entry | {"system": ""}, tmp_path)
    assert index_errors({k: v for k, v in entry.items() if k != "system"}, tmp_path)
    assert index_errors(entry | {"files": ["b.cpp"]}, tmp_path) == ["there is no b.cpp"]
    assert index_errors(entry | {"symbols": ["A::dra"]}, tmp_path) == ["A::dra is in none of its files"]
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


def test_pages_hold_every_explanation():
    """A text changed in explanations.toml, but not on the pages, shows here without an adapter. Titles may start small."""
    pages = "\n".join((ROOT / e["file"]).read_text(encoding="utf-8") for e in INDEX).lower()
    missing = [
        f"{kind}.{key}.{part}"
        for kind, texts in WORDS.items()
        if kind != "unexplained"
        for key, parts in texts.items()
        for part, text in [*parts.items(), *((f"parts.{p['of']}", p["text"]) for p in parts.get("parts", []))]
        if part not in ("item", "instance", "group")
        if isinstance(text, str) and html.escape(text).lower() not in pages
    ]
    assert not missing, "make the pages again: pixi run -e render explain-render"


def test_functions_named_on_the_pages_are_in_their_files():
    for entry in INDEX:
        page = (ROOT / entry["file"]).read_text(encoding="utf-8")
        recording = re.search(r'<script type="application/json" id="recording">(.*?)</script>', page, re.DOTALL)
        for call in json.loads(recording[1])["frame"] if recording else []:
            for name, file in call["source"]:
                assert in_code(name, (ROOT / file).read_text(encoding="utf-8")), f"{name} is not in {file}"


def frame_of(page: pathlib.Path) -> tuple[list[dict], list[dict]]:
    """The objects and the calls that a page was made from."""
    held = re.search(
        r'<script type="application/json" id="recording">(.*?)</script>', page.read_text("utf-8"), re.DOTALL
    )
    facts = json.loads(held[1])
    return facts["objects"], facts["frame"]


def order_errors(document: str, objects: list[dict], frame: list[dict]) -> list[str]:
    """Where the diagrams of docs/render_frame.md give another order than a recorded frame."""
    passes, draws = (
        [re.split(r"<br/>", n, maxsplit=1) for n in re.findall(r'\["(.*?)"\]', block)]
        for block in MERMAID.findall(document)
    )
    errors = []
    names, at = [n[0] for n in passes if len(n) == 2], 0
    boxes = dict(re.findall(r'(\w+)\["(.*?)<br/>', document))
    again = {
        (boxes.get(a), boxes.get(b))
        for a, b in re.findall(r'^ *(\w+) -->\|"three times"\| (\w+)$', document, re.MULTILINE)
    }
    groups = [set(re.split(r",\s*", n[1])) for n in draws]
    group, pipe = 0, None
    for call in frame:
        if call["call"] in ("beginRenderPass", "beginComputePass"):
            if (names[at], call["label"]) in again:
                at = names.index(call["label"])
            if call["label"] not in names[at:]:
                errors.append(f"the pass {call['label']} is missing or comes earlier in the overview")
                continue
            at += names[at:].index(call["label"])
            # The second pass of a frame that the GPU culls draws faces once more.
            group = (
                groups.index(next(g for g in groups if "adacpp.tri_single" in g)) if call["label"] == "late" else group
            )
        elif call["call"] == "setPipeline":
            pipe = objects[call["pipeline"]]
        elif call["call"].startswith("draw") and names[at] in IN_ORDER:
            name = pipe["label"] or pipe["fragment"]["entry"]
            if (found := next((i for i in range(group, len(groups)) if name in groups[i]), None)) is None:
                errors.append(f"draws of {name} are missing or come earlier in the overview")
                continue
            group = found
    return errors


MERMAID = re.compile(r"```mermaid\n(.*?)```", re.DOTALL)
IN_ORDER = {
    "adacpp.main",
    "early",
    "late",
    "adacpp.ocean",
    "after_ocean",
}  # the passes that the second diagram is about
OVERVIEW = (ROOT / "docs" / "render_frame.md").read_text(encoding="utf-8")


@pytest.mark.parametrize("entry", INDEX, ids=lambda e: str(e.get("id")))
def test_the_overview_has_the_order_of_the_pages(entry):
    assert order_errors(OVERVIEW, *frame_of(ROOT / entry["file"])) == []


def parts_of(document: str) -> list[list[str]]:
    """The pipelines of each box in the second diagram of docs/render_frame.md."""
    return [re.split(r",\s*", n) for n in re.findall(r'\["[^"]*<br/>(.*?)"\]', MERMAID.findall(document)[1])]


def test_the_overview_and_the_pages_give_one_order():
    parts = [part["of"] for part in WORDS["order"]["draws"]["parts"]]
    assert parts_of(OVERVIEW) == parts
    assert parts_of(OVERVIEW.replace("adacpp.cap_reset", "adacpp.cap_clear")) != parts


def test_the_overview_links_to_every_page():
    links = set(re.findall(r"\]\((explain/[^)#]+)\)", OVERVIEW))
    assert links == {entry["file"].removeprefix("docs/") for entry in INDEX}


def test_another_order_is_seen():
    mixed = frame_of(EXPLAIN / "render-frame-mixed.html")
    caps = re.search(r'(caps\["5.*?"\])', OVERVIEW)[1]
    blend = re.search(r'(blend\["8.*?"\])', OVERVIEW)[1]
    turned = OVERVIEW.replace(caps, "X").replace(blend, caps).replace("X", blend)
    assert any("blend" in e or "cap" in e for e in order_errors(turned, *mixed))
    large = frame_of(EXPLAIN / "render-frame-large.html")
    assert any("early" in e for e in order_errors(OVERVIEW.replace('early["early<', 'early["first<'), *large))
    sea = frame_of(EXPLAIN / "render-frame-sea.html")
    once = OVERVIEW.replace('find -->|"three times"| crest', "")
    assert any("adacpp.ocean_crest" in e for e in order_errors(once, *sea))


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
