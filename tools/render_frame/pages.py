"""The pages in docs/explain that explain the renderer's frames.

    python tools/render_frame/pages.py make  <adacpp_render_frame>    record the scenes and write the pages
    python tools/render_frame/pages.py check <adacpp_render_frame>    record them and compare with the pages

`check` compares what holds on every machine: the calls, their order, labels, states, counts, sizes and the functions they
come from, then the rest of the page without its pictures. It ends with 77 where there is no adapter to draw with.
"""

import json
import pathlib
import re
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from itertools import zip_longest

if __package__:
    from .make_page import FACTS, Explanations, Page, facts_of, page_file
else:
    from make_page import FACTS, Explanations, Page, facts_of, page_file

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCENES = ("small", "large", "mixed", "sea")  # of tests/cpp/render_frame_scenes.h
PAGES = {scene: f"docs/explain/{page_file(scene)}" for scene in SCENES}
AGAIN = "To make the pages again: pixi run -e render explain-render"


def record(tool: str, scene: str) -> dict:
    with tempfile.TemporaryDirectory() as directory:
        out = pathlib.Path(directory) / "recording.json"
        done = subprocess.run([tool, scene, str(out)], check=False)
        if done.returncode:
            raise SystemExit(done.returncode)
        return json.loads(out.read_text(encoding="utf-8"))


def difference(old, new, where: str = "") -> str | None:
    """The first difference between two values of JSON, in words."""
    if isinstance(old, dict) and isinstance(new, dict):
        keys = [*old, *(k for k in new if k not in old)]
        pairs = [(f"{where}.{k}", old.get(k, "nothing"), new.get(k, "nothing")) for k in keys]
    elif isinstance(old, list) and isinstance(new, list):
        both = zip_longest(old, new, fillvalue="nothing")
        pairs = [(f"{where}[{i}]", a, b) for i, (a, b) in enumerate(both)]
    else:
        same = old == new and type(old) is type(new)
        return None if same else f"{where.lstrip('.')}: the page has {brief(old)}, the renderer now {brief(new)}"
    return next((d for at, a, b in pairs if (d := difference(a, b, at))), None)


def brief(value) -> str:
    if isinstance(value, dict):
        value = " ".join(str(value[k]) for k in ("call", "kind", "label", "id") if k in value) or value
    return str(value)[:200]


def first_difference(old: dict, new: dict) -> str | None:
    """The first difference between the facts of two recordings (make_page.facts_of), with the call or object it is in."""
    for part in dict.fromkeys([*old, *new]):
        for i, (a, b) in enumerate(zip_longest(old.get(part, []), new.get(part, []), fillvalue="nothing")):
            if found := difference(a, b):
                name = "" if "nothing" in (a, b) else f" ({brief(a)})"
                return f"{part} {i}{name}: {found.removeprefix(': ')}"
    return None


def without_machine(page: str) -> str:
    """A page without what depends on the machine it was made on: its pictures, what was measured, the adapter's name."""
    page = re.sub(r'<script type="application/json" id="pictures">.*?</script>', "", page, flags=re.DOTALL)
    page = re.sub(r"<!--measured-->.*?<!--/measured-->", "", page, flags=re.DOTALL)
    page = re.sub(r"data:image/png;base64,[A-Za-z0-9+/=]*", "", page)
    return re.sub(r"<footer>.*?</footer>", "", page, flags=re.DOTALL)


def compare(page: str, recording: dict, words: Explanations) -> str | None:
    """How the page differs from one made of the recording now."""
    held = FACTS.search(page)
    if not held:
        return "the page holds no recording"
    if found := first_difference(json.loads(held[1]), facts_of(recording)):
        return found
    old, new = (without_machine(p).splitlines() for p in (page, Page(recording, words).html()))
    for i, (a, b) in enumerate(zip_longest(old, new, fillvalue=""), 1):
        if a != b:
            at = next((k for k, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            start = max(at - 40, 0)
            return f"the calls are the same, but not the text, line {i}: {a[start:at + 60]!r}, now {b[start:at + 60]!r}"
    return None


def unused(words: Explanations) -> list[str]:
    """The explanations that no page has used."""
    kinds = {k: v for k, v in words.all.items() if k != "unexplained"}
    return [f"{kind}.{key}" for kind, texts in kinds.items() for key in texts if (kind, key) not in words.used]


def main(arguments: list[str]) -> int:
    if len(arguments) != 2 or arguments[0] not in ("make", "check"):
        print(__doc__, file=sys.stderr)
        return 2
    command, tool = arguments
    words, failed = Explanations(), False
    with ThreadPoolExecutor(2) as two:  # at a time: a software adapter fills several processors with one
        recordings = list(two.map(lambda scene: record(tool, scene), PAGES))
    for file, recording in zip(PAGES.values(), recordings, strict=True):
        path = ROOT / file
        if command == "make":
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(Page(recording, words).html().encode())
            print(f"{file}: {path.stat().st_size} bytes")
        else:
            found = (
                compare(path.read_text(encoding="utf-8"), recording, words)
                if path.is_file()
                else "there is no such page"
            )
            print(f"{file}: {found or 'up to date'}")
            failed |= found is not None
    if failed:
        print(AGAIN)
    elif left := unused(words):
        print(f"explanations.toml has texts that no page uses: {', '.join(left)}")
        failed = True
    return int(failed)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
