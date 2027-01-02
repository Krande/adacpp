"""The pages in docs/explain that explain the renderer's frames.

    python tools/render_frame/pages.py make  <adacpp_render_frame>    record the scenes and write the pages
    python tools/render_frame/pages.py check <adacpp_render_frame>    make them in a temporary folder and check those

The pages in docs/explain may be older than the renderer: each says which version it shows. `check` does not read them.
It is about the code now: whether pages can be made of its frames, with a text for everything and no text left over, and
whether the order in docs/render_frame.md is that of the frames. It ends with 77 where there is no adapter to draw with.
"""

import json
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from html import escape
from itertools import zip_longest

import tomllib

if __package__:
    from .make_page import FACTS, Explanations, Page, page_file
else:
    from make_page import FACTS, Explanations, Page, page_file

ROOT = pathlib.Path(__file__).resolve().parents[2]
SCENES = ("small", "large", "mixed", "sea")  # of tests/cpp/render_frame_scenes.h
MERMAID = re.compile(r"```mermaid\n(.*?)```", re.DOTALL)
# The passes that the second diagram of docs/render_frame.md is about.
IN_ORDER = {"adacpp.main", "early", "late", "adacpp.ocean", "after_ocean"}


def version(root: pathlib.Path = ROOT) -> dict:
    """Which renderer a page made now shows: the version, the last commit that changed src/render, and whether files
    there differ from it. The commit is None where there is no history to look in."""

    def git(*arguments: str) -> str:
        done = subprocess.run(["git", "-C", str(root), *arguments], check=False, capture_output=True, text=True)
        return done.stdout.strip() if done.returncode == 0 else ""

    project = tomllib.loads((root / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    known = shutil.which("git") and git("rev-parse", "--is-shallow-repository") == "false"
    commit, _, date = (git("log", "-1", "--format=%H %cs", "--", "src/render") if known else "").partition(" ")
    changed = bool(commit and git("status", "--porcelain", "--", "src/render"))
    return {"version": project["version"], "commit": commit or None, "date": date or None, "changed": changed}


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
        return None if same else f"{where.lstrip('.')}: {brief(old)} in the first, {brief(new)} in the second"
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


def in_code(symbol: str, code: str) -> bool:
    """Whether each part of a name is in the code: a method is often written inside its class, without the class's name."""
    return all(re.search(rf"\b{re.escape(part)}\b", code) for part in symbol.split("::"))


def misplaced(frame: list[dict], root: pathlib.Path = ROOT) -> list[str]:
    """The functions named beside the calls that are not in the file named with them."""
    errors = []
    for name, file in dict.fromkeys(tuple(place) for call in frame for place in call["source"]):
        path = root / file
        if not path.is_file() or not in_code(name, path.read_text(encoding="utf-8")):
            errors.append(f"{name} is not in {file}")
    return errors


def order_errors(document: str, objects: list[dict], frame: list[dict]) -> list[str]:
    """Where the diagrams of docs/render_frame.md give another order than a recorded frame."""
    passes, draws = (
        [re.split(r"<br/>", n, maxsplit=1) for n in re.findall(r'\["(.*?)"\]', block)]
        for block in MERMAID.findall(document)
    )
    errors = []
    names, at = [n[0] for n in passes if len(n) == 2], 0
    groups = [set(re.split(r",\s*", n[1])) for n in draws]
    group, pipe = 0, None
    for call in frame:
        if call["call"] in ("beginRenderPass", "beginComputePass"):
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


def unused(words: Explanations, pages: list[str]) -> list[str]:
    """The explanations that no page has used, or holds only a part of. Titles may start small on a page."""
    kinds = {k: v for k, v in words.all.items() if k != "unexplained"}
    left = [f"{kind}.{key}" for kind, texts in kinds.items() for key in texts if (kind, key) not in words.used]
    every = "\n".join(pages).lower()
    return left + [
        f"{kind}.{key}.{part}"
        for kind, texts in kinds.items()
        for key, parts in texts.items()
        if (kind, key) in words.used
        for part, text in [*parts.items(), *((f"parts.{p['of']}", p["text"]) for p in parts.get("parts", []))]
        if part not in ("item", "instance", "group")  # words put into sentences
        if isinstance(text, str) and escape(text).lower() not in every
    ]


def write(
    folder: pathlib.Path, recordings: dict[str, dict], words: Explanations, shown: dict
) -> dict[str, pathlib.Path]:
    folder.mkdir(parents=True, exist_ok=True)
    pages = {scene: folder / page_file(scene) for scene in recordings}
    for scene, path in pages.items():
        path.write_bytes(Page(recordings[scene], words, shown).html().encode())
    return pages


def check(recordings: dict[str, dict], words: Explanations) -> dict[str, list[str]]:
    """What is wrong with the pages made of these recordings, and with the texts that go with them."""
    overview = (ROOT / "docs" / "render_frame.md").read_text(encoding="utf-8")
    shown, found, pages = version(), {}, []
    with tempfile.TemporaryDirectory() as folder:
        for scene, path in write(pathlib.Path(folder), recordings, words, shown).items():
            pages.append(path.read_text(encoding="utf-8"))
            facts = json.loads(FACTS.search(pages[-1])[1])
            order = order_errors(overview, facts["objects"], facts["frame"])
            found[scene] = misplaced(facts["frame"]) + [f"docs/render_frame.md: {e}" for e in dict.fromkeys(order)]
            if facts["version"] != [shown]:
                found[scene].append("the page does not say which version it shows")
    found["explanations.toml"] = [f"no page uses {text}" for text in unused(words, pages)]
    return found


def main(arguments: list[str]) -> int:
    if len(arguments) != 2 or arguments[0] not in ("make", "check"):
        print(__doc__, file=sys.stderr)
        return 2
    command, tool = arguments
    shown = version()
    if command == "make" and not shown["commit"]:
        print("the pages say which commit they show, so making them needs git and the whole history", file=sys.stderr)
        return 1
    with ThreadPoolExecutor(2) as two:  # at a time: a software adapter fills several processors with one
        recordings = dict(zip(SCENES, two.map(lambda scene: record(tool, scene), SCENES), strict=True))
    if command == "make":
        for path in write(ROOT / "docs" / "explain", recordings, Explanations(), shown).values():
            print(f"{path.relative_to(ROOT)}: {path.stat().st_size} bytes")
        return 0
    found = check(recordings, Explanations())
    for name, errors in found.items():
        print("\n".join(f"{name}: {e}" for e in errors) or f"{name}: as it should be")
    return int(any(found.values()))


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
