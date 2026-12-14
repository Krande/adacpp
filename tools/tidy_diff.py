"""clang-tidy (.clang-tidy) on the C++ lines changed since a base ref; exits 1 when it finds something there.

    pixi run -e tidy tidy-diff [--base origin/main]

Uncommitted changes count too. Each changed file is read with its compile command from the first build (-p, any number) that
has one: the extension's and the WebGPU renderer's. A header gets that of the nearest source file. A file no build compiles
(the wasm-only ones), or that clang can't parse, is listed as not checked and doesn't fail the run: after a compile error
clang-tidy's findings are guesses.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import pathlib
import re
import shlex
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
SOURCES, HEADERS = (".cpp",), (".h", ".hpp")
# The same files the clang-format gate covers (lint-cpp-check in pixi.toml).
PATHSPECS = [f"{top}/*{ext}" for top in ("src", "tests") for ext in SOURCES + HEADERS]
TIMEOUT = 900  # seconds for one file

_HUNK = re.compile(r"^@@ -\S+ \+(\d+)(?:,(\d+))? @@")
_FINDING = re.compile(r"^(/.+?):(\d+):(\d+): (?:warning|error): (.*) \[([\w.,-]+)\]$")


def git(*args: str) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], check=True, capture_output=True, text=True).stdout


def parse_diff(diff: str) -> dict[str, list[list[int]]]:
    """{path: [[first, last], ...]} of the added or changed lines in a `git diff -U0`."""
    out: dict[str, list[list[int]]] = {}
    path = None
    in_header = False
    for line in diff.splitlines():
        if line.startswith("diff --git "):
            path, in_header = None, True
        elif in_header and line.startswith("+++ "):
            path = line[6:] if line.startswith("+++ b/") else None
        elif m := _HUNK.match(line):
            in_header = False
            first, count = int(m[1]), int(m[2] or 1)
            if path and count:
                out.setdefault(path, []).append([first, first + count - 1])
    return out


def changed_lines(base: str) -> dict[str, list[list[int]]]:
    start = git("merge-base", base, "HEAD").strip()
    options = ["-c", "core.quotePath=false", "diff", "-U0", "--no-color", "--no-ext-diff", "--diff-filter=d"]
    return parse_diff(git(*options, "--src-prefix=a/", "--dst-prefix=b/", start, "--", *PATHSPECS))


def parse_output(text: str) -> tuple[list[dict], str]:
    """(findings, the first compile error or "")"""
    findings, seen, error = [], set(), ""
    for line in text.splitlines():
        if m := _FINDING.match(line):
            path, row, col, message, rule = m.groups()
            if rule.startswith("clang-diagnostic"):
                if rule == "clang-diagnostic-error":
                    error = error or f"{os.path.relpath(path, ROOT)}:{row}: {message}"
            elif (path, row, col, rule) not in seen:
                seen.add((path, row, col, rule))
                findings.append(
                    {"path": os.path.relpath(path, ROOT), "line": int(row), "message": message, "rule": rule}
                )
    return findings, error


def compiled_files(build: str) -> set[str]:
    """The repo's own sources a build compiles, relative to the root."""
    commands = json.loads((ROOT / build / "compile_commands.json").read_text(encoding="utf-8"))
    files = {os.path.relpath(os.path.join(c["directory"], c["file"]), ROOT) for c in commands}
    return {f for f in files if not f.startswith("..")}


def env_include(build: str) -> str:
    """The include dir of the conda env whose compiler the build uses. That compiler looks there by itself, so CMake leaves
    it out of the commands; clang has to be told."""
    command = json.loads((ROOT / build / "compile_commands.json").read_text(encoding="utf-8"))[0]
    compiler = (command.get("arguments") or shlex.split(command["command"]))[0]
    return str(pathlib.Path(compiler).parent.parent / "include")


def builds_for(path: str, compiled: dict[str, set[str]]) -> list[str]:
    """The builds to read a file with, best first: those that compile it. For a header any will do, so first those that
    compile a source next to it."""
    if path.endswith(SOURCES):
        return [b for b, files in compiled.items() if path in files]
    folder = os.path.dirname(path)
    return sorted(compiled, key=lambda b: not any(os.path.dirname(f) == folder for f in compiled[b]))


def check(path: str, lines: list[list[int]], builds: list[str]) -> tuple[list[dict], str, str]:
    """What the first build that can read the file says: (findings, why none could or "", clang-tidy's output)"""
    unread = ""
    for build in builds:
        findings, error, output = run_tidy(path, lines, build)
        if not error:
            return findings, "", output
        unread = unread or error
    return [], unread or "no build on linux compiles it", ""


def run_tidy(path: str, lines: list[list[int]], build: str) -> tuple[list[dict], str, str]:
    full = str(ROOT / path)
    line_filter = json.dumps([{"name": full, "lines": lines}])
    include = f"--extra-arg=-idirafter{env_include(build)}"
    argv = ["clang-tidy", "-p", build, "--quiet", include, f"--line-filter={line_filter}", full]
    try:
        done = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True, timeout=TIMEOUT, check=False)
    except subprocess.TimeoutExpired:
        return [], f"took more than {TIMEOUT} s", ""
    findings, error = parse_output(done.stdout)
    if error:
        return [], error, done.stdout
    if done.returncode and not findings:  # a crash, or a broken .clang-tidy: never "nothing found"
        raise SystemExit(f"clang-tidy failed on {path} (exit {done.returncode}):\n{done.stderr[-3000:]}")
    return findings, "", done.stdout


def annotate(level: str, message: str, path: str, line: int | None = None, title: str = "clang-tidy") -> None:
    """A note on the pull request's changed files, when run by GitHub Actions."""
    if os.environ.get("GITHUB_ACTIONS") != "true":
        return

    def escape(text: str, more: str = "") -> str:
        for char in "%\r\n" + more:
            text = text.replace(char, f"%{ord(char):02X}")
        return text

    where = f"file={escape(path, ':,')}" + (f",line={line}" if line else "")
    print(f"::{level} {where},title={escape(title, ':,')}::{escape(message)}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default="origin/main", help="check what changed since the merge base with this ref")
    parser.add_argument("-p", dest="builds", action="append", help="a directory with compile_commands.json")
    parser.add_argument("-j", dest="jobs", type=int, default=os.cpu_count() or 1)
    parser.add_argument(
        "--count", action="store_true", help="print how many changed files there are to check, and stop"
    )
    args = parser.parse_args()

    changed = changed_lines(args.base)
    if args.count:
        print(len(changed))
        return 0
    compiled = {build: compiled_files(build) for build in args.builds or ["build-tidy"]}

    found, skipped = 0, {}
    with concurrent.futures.ThreadPoolExecutor(max(1, args.jobs)) as pool:
        results = pool.map(lambda p: check(p, changed[p], builds_for(p, compiled)), changed)
        for path, (findings, unread, output) in zip(changed, results):
            if unread:
                skipped[path] = unread
                continue
            if findings:
                print(output.rstrip())
            for f in findings:
                annotate("error", f"{f['message']} [{f['rule']}]", f["path"], f["line"], f["rule"])
            found += len(findings)
    for path, why in sorted(skipped.items()):
        print(f"not checked: {path}: {why}")
        annotate("notice", f"Not checked: {why}", path)
    print(f"clang-tidy: {len(changed) - len(skipped)} of {len(changed)} changed C++ files checked, {found} finding(s)")
    if found:
        print("Fix them, or say why not with `// NOLINTNEXTLINE(check-name): why`. The rules are in .clang-tidy.")
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
