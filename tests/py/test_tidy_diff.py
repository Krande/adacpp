"""tools/tidy_diff.py: which lines it checks, and what it makes of clang-tidy's output."""

import importlib.util
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]
PATH = ROOT / "tools" / "tidy_diff.py"
# The conda package's test run ships tests/ without tools/. Keyed on pyproject.toml, so that a checkout without the script
# still fails.
if not (ROOT / "pyproject.toml").is_file():
    pytest.skip("checks a script of the repository; a packaged test run has no checkout", allow_module_level=True)

spec = importlib.util.spec_from_file_location("tidy_diff", PATH)
tidy_diff = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tidy_diff)


def test_only_added_and_changed_lines_are_checked():
    diff = """diff --git a/src/a.cpp b/src/a.cpp
--- a/src/a.cpp
+++ b/src/a.cpp
@@ -3 +3 @@ int f() {
-old
+++ counter;
@@ -10,2 +9,0 @@
-gone
-gone
@@ -20,0 +18,4 @@
+new
diff --git a/src/b.h b/src/b.h
--- a/src/b.h
+++ b/src/b.h
@@ -1,2 +0,0 @@
-gone
-gone
"""
    assert tidy_diff.parse_diff(diff) == {"src/a.cpp": [[3, 3], [18, 21]]}


def test_findings_are_told_from_compile_errors():
    source, system = tidy_diff.ROOT / "src" / "a.cpp", "/usr/include/x.h"
    finding = f"{source}:5:3: warning: use nullptr [modernize-use-nullptr]"
    text = f"warning: macro 'X' [bugprone-macro-parentheses]\n{finding}\n{source}:4:1: note: here\n{finding}\n"
    found, error = tidy_diff.parse_output(text)
    assert found == [{"path": "src/a.cpp", "line": 5, "message": "use nullptr", "rule": "modernize-use-nullptr"}]
    assert error == ""
    _, error = tidy_diff.parse_output(text + f"{system}:7:1: error: 'y.h' file not found [clang-diagnostic-error]\n")
    assert error.endswith("x.h:7: 'y.h' file not found")


def test_a_file_is_read_with_the_build_that_compiles_it():
    compiled = {"main": {"src/cad/a.cpp"}, "render": {"src/render/r.cpp"}}
    assert tidy_diff.builds_for("src/render/r.cpp", compiled) == ["render"]
    assert tidy_diff.builds_for("src/render/r.h", compiled) == ["render", "main"]
    assert tidy_diff.builds_for("src/cad/a.h", compiled) == ["main", "render"]
    assert tidy_diff.builds_for("src/render/wasm_bindings.cpp", compiled) == []
