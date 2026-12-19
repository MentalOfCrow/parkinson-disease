"""scripts/check_setup.py reports missing packages and Git LFS pointer files without changing anything."""

import importlib.util
import json
import re
import subprocess
import sys
import tomllib
from pathlib import Path
from unittest.mock import mock_open

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "check_setup.py"
POINTER = "version https://git-lfs.github.com/spec/v1\noid sha256:abc\nsize 123\n"


def load_script():
    spec = importlib.util.spec_from_file_location("check_setup", SCRIPT)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def check_setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    module = load_script()
    (tmp_path / "a.csv").write_text("1.0\n2.0\n")
    (tmp_path / "b.csv").write_text("3.0\n")
    monkeypatch.setattr(module, "CALIBRATION_DIR", tmp_path)
    monkeypatch.setattr(module, "import_problem", lambda name: "")
    return module


def test_healthy_setup_passes(check_setup, capsys: pytest.CaptureFixture[str]) -> None:
    assert check_setup.main() == 0
    out = capsys.readouterr().out
    assert "calibration data (2 files)" in out
    assert "FAIL" not in out and "fix:" not in out


def test_lfs_pointer_files_fail_with_the_fix(check_setup, capsys) -> None:
    (check_setup.CALIBRATION_DIR / "b.csv").write_text(POINTER)
    assert check_setup.main() == 1
    out = capsys.readouterr().out
    assert "1 calibration files are Git LFS pointers: b.csv" in out
    assert "git lfs pull" in out


@pytest.mark.parametrize("with_pointer", [False, True])
def test_unreadable_calibration_fails_in_text_and_json(
    check_setup, monkeypatch, capsys, with_pointer
) -> None:
    blocked = check_setup.CALIBRATION_DIR / "a.csv"
    if with_pointer:
        (check_setup.CALIBRATION_DIR / "b.csv").write_text(POINTER)

    def open_csv(path, mode):
        if path == blocked:
            raise PermissionError("access denied")
        return open(path, mode)

    monkeypatch.setattr(check_setup, "open", open_csv, raising=False)
    assert check_setup.main() == 1
    text = capsys.readouterr()
    assert text.err == ""
    assert "[FAIL] cannot read a.csv: access denied" in text.out
    assert ("Git LFS pointers: b.csv" in text.out) == with_pointer
    assert ("git lfs pull" in text.out) == with_pointer

    assert check_setup.main(["--json"]) == 1
    captured = capsys.readouterr()
    assert captured.err == ""
    payload = json.loads(captured.out)
    assert payload["ok"] is False
    calibration = payload["calibration"]
    assert calibration["ok"] is False
    assert calibration["files"] == 2
    assert calibration["unreadable"] == {"a.csv": "access denied"}
    assert calibration["pointers"] == (["b.csv"] if with_pointer else [])


def test_calibration_read_error_after_open(check_setup, monkeypatch) -> None:
    opener = mock_open()
    opener.return_value.read.side_effect = OSError("I/O error")
    monkeypatch.setattr(check_setup, "open", opener, raising=False)
    entry = check_setup.calibration_entry()
    assert entry["ok"] is False
    assert entry["unreadable"] == {"a.csv": "I/O error", "b.csv": "I/O error"}
    assert "git lfs" not in entry["fix"]


def test_missing_calibration_data_fails(check_setup, tmp_path: Path, monkeypatch, capsys) -> None:
    monkeypatch.setattr(check_setup, "CALIBRATION_DIR", tmp_path / "missing")
    assert check_setup.main() == 1
    assert "no calibration data" in capsys.readouterr().out


def test_missing_required_package_fails(check_setup, monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        check_setup, "import_problem", lambda name: "is not installed" if name == "numpy" else ""
    )
    assert check_setup.main() == 1
    assert "[FAIL] numpy is not installed (numpy)" in capsys.readouterr().out


def test_missing_optional_package_only_warns(check_setup, monkeypatch, capsys) -> None:
    monkeypatch.setattr(
        check_setup,
        "import_problem",
        lambda name: "is not installed" if name == "gymnasium" else "",
    )
    assert check_setup.main() == 0
    out = capsys.readouterr().out
    assert "[--] gymnasium is not installed (rl extra)" in out
    assert "uv sync --inexact --extra rl" in out


def test_import_problem_tells_missing_from_broken(tmp_path: Path, monkeypatch) -> None:
    check_setup = load_script()
    (tmp_path / "broken_pkg.py").write_text("raise RuntimeError('bad build')\n")
    (tmp_path / "needs_dep.py").write_text("import no_such_dependency_xyz\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    assert check_setup.import_problem("json") == ""
    assert check_setup.import_problem("no_such_module_xyz") == "is not installed"
    assert check_setup.import_problem("broken_pkg") == "fails to import: RuntimeError: bad build"
    assert "no_such_dependency_xyz" in check_setup.import_problem("needs_dep")


def test_package_lists_match_pyproject() -> None:
    module = load_script()
    project = tomllib.loads((ROOT / "parkinsons_Motor" / "pyproject.toml").read_text("utf-8"))
    name = re.compile(r"[A-Za-z0-9_.-]+")
    dependencies = {name.match(d)[0] for d in project["project"]["dependencies"]}
    assert set(module.REQUIRED.values()) == dependencies | {project["project"]["name"]}
    extras = project["project"]["optional-dependencies"]
    for package, extra in module.OPTIONAL.items():
        assert package in {name.match(d)[0] for d in extras[extra]}
    assert f">={'.'.join(map(str, module.MIN_PYTHON))}" == project["project"]["requires-python"]


def test_runs_in_this_environment() -> None:
    result = subprocess.run([sys.executable, str(SCRIPT)], capture_output=True, text=True)
    assert result.returncode == 0, result.stdout + result.stderr


def test_json_mode_writes_one_document(check_setup, capsys) -> None:
    assert check_setup.main(["--json"]) == 0
    out = capsys.readouterr().out
    assert "Checking" not in out  # stdout is the document alone
    payload = json.loads(out)
    assert set(payload) == {"python", "required", "optional", "calibration", "ok"}
    assert payload["ok"] is True
    assert payload["python"]["ok"] is True
    assert payload["python"]["version"] == ".".join(map(str, sys.version_info[:3]))
    assert payload["required"]["numpy"]["ok"] is True
    assert payload["calibration"] == {
        "ok": True,
        "files": 2,
        "pointers": [],
        "directory": str(check_setup.CALIBRATION_DIR),
    }
    assert payload["optional"]["gymnasium"] == {"ok": True, "extra": "rl"}


def test_json_mode_reports_a_failure_and_keeps_the_exit_code(
    check_setup, monkeypatch, capsys
) -> None:
    monkeypatch.setattr(
        check_setup, "import_problem", lambda name: "is not installed" if name == "numpy" else ""
    )
    assert check_setup.main(["--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["ok"] is False
    assert payload["required"]["numpy"] == {
        "ok": False,
        "problem": "is not installed",
        "dependency": "numpy",
        "fix": check_setup.SYNC,
    }


def test_json_mode_names_the_lfs_pointers(check_setup, capsys) -> None:
    (check_setup.CALIBRATION_DIR / "b.csv").write_text(POINTER)
    assert check_setup.main(["--json"]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["calibration"]["ok"] is False
    assert payload["calibration"]["pointers"] == ["b.csv"]
    assert payload["calibration"]["fix"] == "git lfs install; git lfs pull"


def test_json_mode_prints_no_environment_value(check_setup, monkeypatch, capsys) -> None:
    monkeypatch.setenv("PARKINSONS_DOCTOR_TEST_MARKER", "super-secret-value")
    assert check_setup.main(["--json"]) == 0
    assert "super-secret-value" not in capsys.readouterr().out


def test_unknown_argument_is_refused(check_setup, capsys) -> None:
    assert check_setup.main(["--nope"]) == 2
    captured = capsys.readouterr()
    assert "--json" in captured.err
    assert captured.out == ""


@pytest.mark.parametrize(
    "argv", [["-h"], ["--help"], ["--json", "--help"], ["--help", "--json"], ["--json", "-h"]]
)
def test_help_prints_usage_without_running_any_check(
    check_setup, monkeypatch, capsys, argv: list[str]
) -> None:
    def no_checks() -> dict:
        raise AssertionError("help must not run the setup checks")

    monkeypatch.setattr(check_setup, "collect", no_checks)
    assert check_setup.main(argv) == 0
    captured = capsys.readouterr()
    assert captured.out.startswith(check_setup.USAGE)
    assert "--json writes one document" in captured.out
    # Usage only: no JSON document and no check lines, even next to --json.
    assert "{" not in captured.out and "ok" not in captured.out.lower().split()
    assert captured.err == ""


def test_an_unknown_argument_still_fails_next_to_help(check_setup, monkeypatch, capsys) -> None:
    monkeypatch.setattr(check_setup, "collect", lambda: pytest.fail("no checks expected"))
    assert check_setup.main(["--help", "--verbose"]) == 2
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "unknown argument --verbose" in captured.err
