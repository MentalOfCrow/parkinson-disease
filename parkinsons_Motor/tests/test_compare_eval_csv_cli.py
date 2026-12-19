"""Exercise the comparison CLI with synthetic evaluator reports only."""

import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "compare_eval_csv.py"
HEADER = "policy,privileged,task_id,seed,patient_profile_id,score,success,n_steps,total_reward\n"
ROW = "a,False,easy,2,p0,0.58,True,36,21.4\n"


def compare(tmp_path: Path, before: str, after: str) -> subprocess.CompletedProcess[str]:
    paths = [tmp_path / "before.csv", tmp_path / "after.csv"]
    for path, rows in zip(paths, (before, after), strict=True):
        path.write_text(HEADER + rows, encoding="utf-8")
    return subprocess.run(
        [sys.executable, "-S", str(SCRIPT), *paths], capture_output=True, text=True, check=False
    )


def test_pairs_by_key_not_position(tmp_path: Path) -> None:
    other = ROW.replace(",2,", ",10,")
    result = compare(
        tmp_path,
        other + ROW + ROW.replace("p0", "p1"),
        ROW.replace("0.58", "0.61")
        + other.replace("0.58", "0.40")
        + ROW.replace("easy", "hard")
        + ROW.replace("a,", "b,"),
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines() == [
        "policy,task_id,patient_profile_id,seed,status,score_after_minus_before",
        "a,easy,p0,2,matched,0.03",
        "a,easy,p0,10,matched,-0.18",
        "a,easy,p1,2,before_only,",
        "a,hard,p0,2,after_only,",
        "b,easy,p0,2,after_only,",
    ]


@pytest.mark.parametrize("side", ["before", "after"])
def test_duplicate_rejected_before_output(tmp_path: Path, side: str) -> None:
    duplicate = ROW + ROW.replace("0.58", "0.60")
    result = compare(
        tmp_path, duplicate if side == "before" else ROW, duplicate if side == "after" else ROW
    )
    assert result.returncode == 2
    assert result.stdout == ""
    assert f"{side}.csv:3: duplicate episode key ('a', 'easy', 'p0', 2)" in result.stderr


def test_empty_run_has_no_pairs(tmp_path: Path) -> None:
    result = compare(tmp_path, "", ROW)
    assert result.returncode == 0, result.stderr
    assert result.stdout.splitlines()[1:] == ["a,easy,p0,2,after_only,"]


@pytest.mark.parametrize("bad_score", ["", "oops", "NaN", "Infinity"])
def test_bad_score_rejected(tmp_path: Path, bad_score: str) -> None:
    result = compare(tmp_path, ROW, ROW.replace("0.58", bad_score))
    assert result.returncode == 2
    assert "after.csv:2:" in result.stderr and "score" in result.stderr
    assert result.stdout == ""
