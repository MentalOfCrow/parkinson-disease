"""Exercise the standalone CSV summary with the examples students see."""

import re
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "scripts" / "summarize_eval_csv.py"


def run_summary(tmp_path: Path, contents: str) -> subprocess.CompletedProcess[str]:
    path = tmp_path / "episodes.csv"
    path.write_text(contents, encoding="utf-8")
    return subprocess.run(
        [sys.executable, "-I", "-S", str(SCRIPT), str(path)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.parametrize("example", [0, 1], ids=["synthetic", "header-only"])
def test_recipe_output(tmp_path: Path, example: int) -> None:
    recipe = (ROOT / "docs" / "EVALUATOR_CSV_RECIPE.md").read_text(encoding="utf-8")
    contents = re.findall(r"```csv\n(.*?)```", recipe, re.DOTALL)[example]
    expected = re.findall(r"```text\n(.*?)```", recipe, re.DOTALL)[example]
    result = run_summary(tmp_path, contents)
    assert result.returncode == 0, result.stderr
    assert result.stdout == expected


def test_invalid_success_reports_line_without_partial_results(tmp_path: Path) -> None:
    result = run_summary(tmp_path, "policy,task_id,score,success\na,easy,1,True\nb,easy,0,maybe\n")
    assert result.returncode != 0
    assert "line 3: unexpected boolean value: 'maybe'" in result.stderr
    assert "Traceback" not in result.stderr
    assert not result.stdout


def test_unsorted_rows_and_padded_booleans(tmp_path: Path) -> None:
    result = run_summary(
        tmp_path, "policy,task_id,score,success\nb,easy,0, FALSE \na,easy,1,true\n"
    )
    assert result.returncode == 0, result.stderr
    first, second = result.stdout.splitlines()
    assert first.startswith("a ") and first.endswith("success=1/1 (100%)")
    assert second.startswith("b ") and second.endswith("success=0/1 (0%)")


@pytest.mark.parametrize("score", ["NaN", "inf", "-inf"])
def test_non_finite_scores_are_rejected(tmp_path: Path, score: str) -> None:
    result = run_summary(tmp_path, f"policy,task_id,score,success\na,easy,{score},true\n")
    assert result.returncode != 0
    assert "line 2: score must be finite" in result.stderr
    assert "Traceback" not in result.stderr
    assert not result.stdout


@pytest.mark.parametrize("row", ["a,easy,1", "a,easy,1,true,extra"], ids=["short", "long"])
def test_row_length_mismatch_is_rejected(tmp_path: Path, row: str) -> None:
    result = run_summary(tmp_path, f"policy,task_id,score,success\n{row}\n")
    assert result.returncode != 0
    assert "line 2: row length does not match header" in result.stderr
    assert "Traceback" not in result.stderr
    assert not result.stdout
