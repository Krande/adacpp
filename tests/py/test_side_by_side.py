"""tools/side_by_side.sh: commands at the same time, with every failure seen."""

import pathlib
import shutil
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[2]

if not (ROOT / "pyproject.toml").is_file():
    pytest.skip("checks a script of the repository; a packaged test run has no checkout", allow_module_level=True)
if sys.platform == "win32" or not shutil.which("bash"):
    pytest.skip("the script runs in the linux jobs", allow_module_level=True)


def run(*args):
    command = ["bash", str(ROOT / "tools" / "side_by_side.sh"), *args]
    done = subprocess.run(command, capture_output=True, text=True, timeout=60, check=False)
    return done.returncode, done.stdout


def test_all_pass():
    code, out = run("echo one", "echo two && pwd")
    assert code == 0
    assert "one\n" in out and str(ROOT) in out
    assert out.count("ok  ") == 2


@pytest.mark.parametrize("bad", ["exit 3", "false", "no-such-command", "kill -9 $$"])
@pytest.mark.parametrize("limit", [[], ["-j", "1"], ["-j", "2"]])
def test_one_failure_fails_it_and_the_others_still_end(bad, limit, tmp_path):
    ended = tmp_path / "ended"
    for commands in ([bad, f"touch {ended}", "true"], ["true", f"touch {ended}", bad]):
        code, out = run(*limit, *commands)
        assert code == 1
        assert out.count("FAILED  ") == 1 and out.count("ok  ") == 2
        assert ended.exists()
        ended.unlink()


def test_the_output_of_each_stays_in_one_piece():
    _, out = run(*(f"for i in 1 2 3; do echo {name}$i; sleep 0.05; done" for name in "ab"))
    lines = [line for line in out.splitlines() if len(line) == 2]
    assert lines == ["a1", "a2", "a3", "b1", "b2", "b3"]


@pytest.mark.parametrize("limit, together", [([], 3), (["-j", "1"], 1), (["-j", "2"], 2)])
def test_how_many_run_at_a_time(limit, together, tmp_path):
    # Each notes how many are running while it does.
    one = f"d={tmp_path}; f=$(mktemp $d/on.XXXX); sleep 0.4; ls $d | grep -c on >> {tmp_path}/most; sleep 0.2; rm $f"
    assert run(*limit, one, one, one)[0] == 0
    assert max(int(n) for n in (tmp_path / "most").read_text().split()) == together


@pytest.mark.parametrize("args", [[], ["-j"], ["-j", "0", "true"], ["-j", "x", "true"], ["-j", "2"]])
def test_bad_arguments(args):
    assert run(*args)[0] == 2
