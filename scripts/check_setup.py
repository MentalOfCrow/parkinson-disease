"""Check a local setup without changing it: Python version, packages and calibration data.

Read-only and offline: it installs, downloads and repairs nothing, and prints no tokens or
environment variables. Each package is imported, so a broken install fails as well as a
missing one; importing parkinsons_Motor has no side effects (it reads no .env and needs no
token). Each failed check suggests how to fix it. Exits with 1 if a required check
fails.

Usage (from the repository root):
    make doctor                     # uses parkinsons_Motor/.venv; never creates it
    uv run --no-sync --project parkinsons_Motor python scripts/check_setup.py
    python scripts/check_setup.py   # any Python, even when uv or the environment is broken
    python scripts/check_setup.py --json   # one JSON document on stdout, same exit code
"""

from __future__ import annotations

import importlib
import json
import sys
from pathlib import Path

MIN_PYTHON = (3, 11)  # keep in step with requires-python in parkinsons_Motor/pyproject.toml
# Required modules and the dependency in parkinsons_Motor/pyproject.toml that provides each.
REQUIRED = {
    "openenv": "openenv-core",
    "numpy": "numpy",
    "scipy": "scipy",
    "openai": "openai",
    "parkinsons_Motor": "openenv-parkinsons_Motor",
}
# Optional modules and the extra that installs each.
OPTIONAL = {"matplotlib": "analysis", "pandas": "analysis", "gymnasium": "rl"}
CALIBRATION_DIR = (
    Path(__file__).resolve().parents[1] / "parkinsons_Motor" / "fleming-model-based-brain"
) / "Model_Results"
LFS_POINTER_PREFIX = b"version https://git-lfs.github.com/spec/"
SYNC = "cd parkinsons_Motor; uv sync --extra dev"  # the install command in CONTRIBUTING.md
LFS_FIX = "git lfs install; git lfs pull"
READ_FIX = "Check the file path and read permissions."
USAGE = "usage: check_setup.py [--json]"


def import_problem(module: str) -> str:
    """Why ``module`` cannot be imported, or "" if it imports."""
    try:
        importlib.import_module(module)
    except ModuleNotFoundError as exc:
        if exc.name == module:
            return "is not installed"
        return f"fails to import: {exc}"  # a dependency of the module is missing
    except Exception as exc:
        return f"fails to import: {type(exc).__name__}: {exc}"
    return ""


def python_entry() -> dict:
    """The interpreter this script runs on."""
    version = ".".join(map(str, sys.version_info[:3]))
    needed = ".".join(map(str, MIN_PYTHON))
    ok = sys.version_info[:2] >= MIN_PYTHON
    entry = {"ok": ok, "version": version, "required": needed}
    if not ok:
        entry["fix"] = SYNC
    return entry


def required_entries() -> dict[str, dict]:
    """One entry per required module, in the order REQUIRED lists them."""
    entries = {}
    for module, dependency in REQUIRED.items():
        problem = import_problem(module)
        entry = {"ok": not problem, "dependency": dependency}
        if problem:
            entry["problem"] = problem
            entry["fix"] = SYNC
        entries[module] = entry
    return entries


def optional_entries() -> dict[str, dict]:
    """One entry per optional module, in the order OPTIONAL lists them."""
    entries = {}
    for module, extra in OPTIONAL.items():
        problem = import_problem(module)
        entry = {"ok": not problem, "extra": extra}
        if problem:
            entry["problem"] = problem
            # --inexact keeps the extras already installed; a plain `uv sync --extra` removes them.
            entry["fix"] = f"cd parkinsons_Motor; uv sync --inexact --extra {extra}"
        entries[module] = entry
    return entries


def calibration_entry() -> dict:
    """Check each CSV prefix once, recording read failures alongside Git LFS pointers."""
    csvs = sorted(CALIBRATION_DIR.glob("*.csv"))
    pointers = []
    unreadable = {}
    for path in csvs:
        try:
            with open(path, "rb") as handle:
                if handle.read(len(LFS_POINTER_PREFIX)) == LFS_POINTER_PREFIX:
                    pointers.append(path.name)
        except OSError as exc:
            unreadable[path.name] = exc.strerror or str(exc) or type(exc).__name__

    entry = {
        "ok": bool(csvs) and not pointers and not unreadable,
        "files": len(csvs),
        "pointers": pointers,
        "directory": str(CALIBRATION_DIR),
    }
    if unreadable:
        entry["unreadable"] = unreadable
        entry["fix"] = f"{LFS_FIX}\n{READ_FIX}" if pointers else READ_FIX
    elif not csvs or pointers:
        entry["fix"] = LFS_FIX
    return entry


def collect() -> dict:
    """Every check as data, so the report and --json cannot disagree.

    ``ok`` is the exit code: it covers Python, the required packages and the calibration data,
    never the optional extras.
    """
    python = python_entry()
    required = required_entries()
    optional = optional_entries()
    calibration = calibration_entry()
    ok = python["ok"] and all(entry["ok"] for entry in required.values()) and calibration["ok"]
    return {
        "python": python,
        "required": required,
        "optional": optional,
        "calibration": calibration,
        "ok": ok,
    }


def report(status: str, message: str, fix: str = "") -> None:
    print(f"  [{status}] {message}")
    if fix:
        print(f"         fix: {fix}")


def render(result: dict) -> None:
    """Print the human-readable report from the same checks as --json."""
    python = result["python"]
    print(f"Checking {sys.executable}")
    print("Required:")
    if python["ok"]:
        report("ok", f"Python {python['version']}")
    else:
        report(
            "FAIL",
            f"Python {python['version']}, but {python['required']} or newer is needed",
            python["fix"],
        )
    for module, entry in result["required"].items():
        if entry["ok"]:
            report("ok", module)
        else:
            report("FAIL", f"{module} {entry['problem']} ({entry['dependency']})", entry["fix"])
    calibration = result["calibration"]
    if calibration["ok"]:
        report("ok", f"calibration data ({calibration['files']} files)")
    elif not calibration["files"]:
        report("FAIL", f"no calibration data in {calibration['directory']}", calibration["fix"])
    elif calibration["pointers"]:
        names = ", ".join(calibration["pointers"][:3])
        more = (
            f" and {len(calibration['pointers']) - 3} more"
            if len(calibration["pointers"]) > 3
            else ""
        )
        report(
            "FAIL",
            f"{len(calibration['pointers'])} calibration files are Git LFS pointers: {names}{more}",
            LFS_FIX,
        )
    for name, problem in calibration.get("unreadable", {}).items():
        report("FAIL", f"cannot read {name}: {problem}", READ_FIX)
    print("Optional:")
    for module, entry in result["optional"].items():
        if entry["ok"]:
            report("ok", f"{module} ({entry['extra']} extra)")
        else:
            report("--", f"{module} {entry['problem']} ({entry['extra']} extra)", entry["fix"])
    print("Setup looks good." if result["ok"] else "Setup is incomplete: see the fixes above.")


def main(argv: list[str] | None = None) -> int:
    """Run the checks. ``argv`` is ``sys.argv[1:]`` under __main__; no arguments is the default."""
    args = list(argv) if argv is not None else []
    unknown = [arg for arg in args if arg not in ("--json", "-h", "--help")]
    if unknown:
        print(f"{USAGE}: unknown argument {unknown[0]}", file=sys.stderr)
        return 2
    # Asking for usage runs no check: collect() imports packages and reads calibration files.
    if "-h" in args or "--help" in args:
        print(f"{USAGE}\n\nCheck the local setup without changing it. --json writes one document.")
        return 0
    result = collect()
    if "--json" in args:
        print(json.dumps(result, indent=2))
    else:
        render(result)
    return 0 if result["ok"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
