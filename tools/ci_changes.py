"""Can a CI job be left out for this pull request, because nothing it builds or tests has changed?

    python3 tools/ci_changes.py main|render [--base <sha of the base branch>]
    python3 tools/ci_changes.py --check

Prints the reason and writes `run=true|false` to $GITHUB_OUTPUT. A job may be left out only when every file that differs
from the merge base is listed in IRRELEVANT for it. Everything else runs the job: a file no list has, one in ALWAYS, an event
that isn't a pull request, no --base, and a git command that fails.

--check holds the lists against the sources: it fails when a file a job uses includes or names something its list calls
irrelevant. It needs nothing but Python and git, and runs for every pull request, whatever has changed.
"""

from __future__ import annotations

import argparse
import os
import pathlib
import re
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]

# What decides how every job runs.
ALWAYS = (".github/", "pixi.toml", "pixi.lock", "tools/ci_changes.py")

# src/render is a CMake project of its own, and these are the files only it uses. The tests are listed one by one:
# tests/cpp has others too.
RENDER_ONLY = (
    "src/render/",
    "tests/cpp/check_recordings.py",
    "tests/cpp/check_render_calls.cmake",
    "tests/cpp/render_cost_scenes.h",
    "tests/cpp/render_cost_timing.h",
    "tests/cpp/render_frame.cmake",
    "tests/cpp/render_frame.cpp",
    "tests/cpp/render_frame_scenes.h",
    "tests/cpp/render_python.cmake",
    "tests/cpp/test_camera_controller.cpp",
    "tests/cpp/test_glb_damaged.cpp",
    "tests/cpp/test_ocean.cpp",
    "tests/cpp/test_ocean_scene.cpp",
    "tests/cpp/test_presentation_mode.cpp",
    "tests/cpp/test_render_effects.cpp",
    "tests/cpp/test_render_scene.cpp",
    "tests/cpp/wgpu_calls.h",
    "tests/cpp/wgpu_frame_record.h",
    "tests/cpp/wgpu_frame_steps.h",
    "tests/cpp/wgpu_work.h",
    "third_party/dejavu/",
    "third_party/stb/",
    "tools/build_render_wasm.sh",
    "tools/gen_overlay_fonts.py",
    "tools/render_frame/",
)
TEXT = ("CHANGELOG.md", "docs/")

# Per kind of job, what it neither builds nor tests. A name that ends in "/" is a directory with all in it. New directories
# belong to no list, so they run everything until they are added here.
IRRELEVANT = {
    # The root CMakeLists.txt: the extension, the wasm modules, the standalone program, and their tests.
    "main": RENDER_ONLY + TEXT,
    # src/render/CMakeLists.txt with its tests.
    "render": TEXT
    + (
        "CMakeLists.txt",
        "CMakePresets.json",
        "README.md",
        "cmake/",
        "conda/",
        "deploy/",
        "files/",
        "src/adacpp/",
        "src/adacpp_py_wrap.cpp",
        "src/binding_core.h",
        "src/cad/",
        "src/cadit/",
        "src/clash/",
        "src/fea/",
        "src/fem/",
        "src/frontend/",
        "src/geom/",
        "src/geom2d/",
        "src/helpers/",
        "src/kernel/",
        "src/occt_compat.h",
        "src/stp2glb/",
        "src/visit/",
        "src/wasmio/",
        "tests/cad/",
        "tests/cpp/stp2glb_tests.cmake",
        "tests/cpp/test1.cmake",
        "tests/cpp/test1.cpp",
        "tests/cpp/test_glb_shards.cpp",
        "tests/diff/",
        "tests/fea/",
        "tests/fixtures/",
        "tests/geom2d/",
        "tests/ngeom/",
        "tests/py/",
        "tests/step/",
        "tests/visit/",
        "third_party/detria/",
        "third_party/libtess2/",
        "tools/",
        "wasm-types/",
    ),
}

# Files that name a path of the other project without using it in a job that can be left out: the package jobs, which build
# both and always run, clang-tidy's script, this one, a header that says in a comment who includes it, and a test that the
# lint job runs for every pull request (test-sources in pixi.toml). pixi.toml has the tasks of both, and is in ALWAYS.
MAY_NAME = {
    "main": (".github/", "conda/", "pixi.toml", "tools/tidy_diff.py", "tests/py/test_tidy_diff.py")
    + ("tools/ci_changes.py", "tests/py/test_ci_changes.py", "src/diff/glb_checks.h", "tests/py/test_explain_pages.py"),
    "render": (),
}

CPP = (".c", ".cc", ".cpp", ".h", ".hpp", ".hxx")
TEXT_FILES = CPP + (".cmake", ".js", ".json", ".mjs", ".py", ".sh", ".toml", ".txt", ".yaml")
_INCLUDE = re.compile(r'^\s*#\s*include\s*["<]([^">]+)[">]', re.MULTILINE)


def matches(path: str, names: tuple[str, ...]) -> bool:
    return any(path.startswith(n) if n.endswith("/") else path == n for n in names)


def git(*args: str, root: pathlib.Path = ROOT) -> str:
    command = ["git", "-C", str(root), "-c", "core.quotePath=false", *args]
    return subprocess.run(command, check=True, capture_output=True, text=True, encoding="utf-8").stdout


def changed_files(base: str, root: pathlib.Path = ROOT) -> list[str]:
    """What differs between HEAD and its merge base with `base`. A moved file counts at both of its places."""
    start = git("merge-base", base, "HEAD", root=root).strip()
    return git("diff", "--no-renames", "--name-only", "-z", start, "HEAD", root=root).split("\0")[:-1]


def decide(job: str, event: str, base: str, root: pathlib.Path = ROOT) -> tuple[bool, str]:
    if event != "pull_request":
        return True, f"the event is {event or 'unknown'}, not pull_request"
    if not base:
        return True, "no base to compare with"
    try:
        files = changed_files(base, root)
    except (OSError, subprocess.CalledProcessError) as e:
        return True, f"git failed: {getattr(e, 'stderr', '') or e}".strip()
    if not files:
        return True, "no changed file found"
    for path in files:
        if matches(path, ALWAYS) or not matches(path, IRRELEVANT[job]):
            return True, f"{path} has changed"
    return False, f"none of the {len(files)} changed files is used here"


def uses(job: str, path: str) -> bool:
    """Whether --check reads `path` as something the job uses."""
    if matches(path, IRRELEVANT[job]) or matches(path, MAY_NAME[job]):
        return False
    return job != "render" or matches(path, RENDER_ONLY)


def check(files: dict[str, str]) -> list[str]:
    """What the lists have wrong, given the text of every file of the repository by its path."""
    wrong = []
    by_name: dict[str, list[str]] = {}
    for path in files:
        by_name.setdefault(path.rsplit("/", 1)[-1], []).append(path)
    for job, irrelevant in IRRELEVANT.items():
        for name in irrelevant:
            if not any(matches(path, (name,)) for path in files):
                wrong.append(f"{job}: {name} is listed, but no such file is in the repository")
        # As a path is written in a build file or a script, not as the end or the start of another one. One word alone
        # ("tools/") is too common in comments to tell.
        names = [n for n in irrelevant if "/" in n.rstrip("/")]
        named = re.compile(rf"(?<![\w.-])({'|'.join(re.escape(n.rstrip('/')) for n in names)})(?![\w-])")
        for path, text in files.items():
            if not uses(job, path) or not path.endswith(TEXT_FILES):
                continue
            for name in sorted(set(named.findall(text))):
                wrong.append(f"{job}: {path} names {name}, which is listed as irrelevant")
            if path.endswith(CPP):
                wrong += [
                    f"{job}: {path} includes {found}, which is listed as irrelevant"
                    for include in _INCLUDE.findall(text)
                    if (found := included(path, include, files, by_name)) and matches(found, irrelevant)
                ]
            if path == "src/render/CMakeLists.txt":
                for root_path in re.findall(r"\$\{ADACPP_ROOT\}/([\w./-]+)", text):
                    if matches(root_path, irrelevant) or matches(root_path + "/", irrelevant):
                        wrong.append(f"{job}: {path} takes {root_path}, which is listed as irrelevant")
    return wrong


def included(path: str, include: str, files: dict[str, str], by_name: dict[str, list[str]]) -> str | None:
    """The repository's file an #include finds: next to the including one, else any whose path ends that way."""
    beside = os.path.normpath(os.path.join(os.path.dirname(path), include)).replace(os.sep, "/")
    if beside in files:
        return beside
    tail = "/" + include.replace("../", "").removeprefix("./")
    found = [f for f in by_name.get(tail.rsplit("/", 1)[1], ()) if f.endswith(tail)]
    # Of several, one in the same project.
    return next(
        (f for f in found if matches(f, RENDER_ONLY) == matches(path, RENDER_ONLY)), found[0] if found else None
    )


def repository(root: pathlib.Path = ROOT) -> dict[str, str]:
    paths = [p for p in git("ls-files", "-z", root=root).split("\0") if p and (root / p).is_file()]
    return {p: (root / p).read_text("utf-8", "replace") if p.endswith(TEXT_FILES) else "" for p in paths}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("job", nargs="?", choices=sorted(IRRELEVANT))
    parser.add_argument("--base", default="")
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if args.check:
        wrong = check(repository())
        print("\n".join(wrong) or "the lists agree with the sources")
        return bool(wrong)
    if not args.job:
        parser.error("name a job, or --check")
    run, why = decide(args.job, os.environ.get("GITHUB_EVENT_NAME", ""), args.base)
    print(f"{'run' if run else 'leave out'}: {why}")
    if output := os.environ.get("GITHUB_OUTPUT"):
        with open(output, "a", encoding="utf-8") as f:
            f.write(f"run={str(run).lower()}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
