"""Offline unit tests for scripts/summarize_eval_csv.py."""

from __future__ import annotations

import csv
import importlib.util
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "summarize_eval_csv.py"
SPEC = importlib.util.spec_from_file_location("summarize_eval_csv", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
summarize_eval_csv = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(summarize_eval_csv)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("true", True),
        ("True", True),
        ("TRUE", True),
        ("  true \n", True),
        ("false", False),
        ("False", False),
        ("FALSE", False),
        ("\tFalse  ", False),
    ],
)
def test_parse_csv_bool_valid(raw: str, expected: bool) -> None:
    assert summarize_eval_csv.parse_csv_bool(raw) is expected


@pytest.mark.parametrize("raw", ["", "   ", "1", "0", "yes", "no", "trueish"])
def test_parse_csv_bool_invalid(raw: str) -> None:
    with pytest.raises(ValueError, match="unexpected boolean value"):
        summarize_eval_csv.parse_csv_bool(raw)


def test_summarize_csv_groups_and_averages(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    csv_file = tmp_path / "eval.csv"
    csv_file.write_text(
        "\n".join(
            [
                "policy,task_id,score,success",
                "grpo,task_b,0.5,False",
                "baseline,task_a,0.2,true",
                "baseline,task_a,0.6,FALSE",
                "grpo,task_b,1.0,True",
                "grpo,task_a,0.75, true ",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    summarize_eval_csv.summarize_csv(csv_file)
    lines = capsys.readouterr().out.strip().splitlines()

    assert lines == [
        "baseline     | task_a   | runs=2 | mean_score=0.400 | success=1/2 (50%)",
        "grpo         | task_a   | runs=1 | mean_score=0.750 | success=1/1 (100%)",
        "grpo         | task_b   | runs=2 | mean_score=0.750 | success=1/2 (50%)",
    ]


def test_summarize_csv_groups_quoted_unicode_and_multiline_records(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    quoted_policy = 'pi,"α"'
    quoted_task = "t, café"
    cjk_policy = "p_東京"

    csv_file = tmp_path / "eval_quoted.csv"
    with csv_file.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["policy", "task_id", "score", "success", "notes"])
        writer.writerow([cjk_policy, "reach", "0.8", "true", "single line"])
        writer.writerow([quoted_policy, quoted_task, "0.2", "true", "note line 1\nnote line 2"])
        writer.writerow([quoted_policy, quoted_task, "0.6", "false", 'quoted "note", ok'])

    summarize_eval_csv.summarize_csv(csv_file)
    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out == (
        f"{cjk_policy:12s} | {'reach':8s} | runs=1 | mean_score=0.800 | success=1/1 (100%)\n"
        f"{quoted_policy:12s} | {quoted_task:8s} | runs=2 | mean_score=0.400 | success=1/2 (50%)\n"
    )


@pytest.mark.parametrize(
    "content",
    [
        "policy,task_id,score,success\n",
        "",
    ],
    ids=["header-only", "empty-file"],
)
def test_summarize_csv_empty_prints_notice(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], content: str
) -> None:
    csv_file = tmp_path / "empty.csv"
    csv_file.write_text(content, encoding="utf-8")

    summarize_eval_csv.summarize_csv(csv_file)
    assert capsys.readouterr().out.strip() == "No episode rows found."


@pytest.mark.parametrize(
    ("header", "row", "missing_field"),
    [
        ("task_id,score,success", "t1,0.5,true", "policy"),
        ("policy,score,success", "grpo,0.5,true", "task_id"),
        ("policy,task_id,success", "grpo,t1,true", "score"),
        ("policy,task_id,score", "grpo,t1,0.5", "success"),
    ],
)
def test_summarize_csv_missing_required_column(
    tmp_path: Path, header: str, row: str, missing_field: str
) -> None:
    csv_file = tmp_path / "missing_col.csv"
    csv_file.write_text(f"{header}\n{row}\n", encoding="utf-8")

    with pytest.raises(ValueError, match=f"line 1: missing {missing_field}"):
        summarize_eval_csv.summarize_csv(csv_file)


@pytest.mark.parametrize("bad_score", ["abc", "", "nan", "inf", "-inf"])
def test_summarize_csv_invalid_score(tmp_path: Path, bad_score: str) -> None:
    csv_file = tmp_path / "bad_score.csv"
    csv_file.write_text(
        f"policy,task_id,score,success\ngrpo,t1,{bad_score},true\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="line 2:"):
        summarize_eval_csv.summarize_csv(csv_file)


@pytest.mark.parametrize(
    "row",
    [
        "grpo,t1,0.5",
        "grpo,t1,0.5,true,extra",
    ],
    ids=["too-few-columns", "too-many-columns"],
)
def test_summarize_csv_mismatched_row_length(tmp_path: Path, row: str) -> None:
    csv_file = tmp_path / "bad_len.csv"
    csv_file.write_text(
        f"policy,task_id,score,success\n{row}\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="line 2: row length does not match header"):
        summarize_eval_csv.summarize_csv(csv_file)


def test_main_success(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    csv_file = tmp_path / "valid.csv"
    csv_file.write_text(
        "policy,task_id,score,success\ngrpo,t1,0.8,true\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["summarize_eval_csv.py", str(csv_file)])

    summarize_eval_csv.main()
    captured = capsys.readouterr()
    assert captured.err == ""
    assert (
        "grpo         | t1       | runs=1 | mean_score=0.800 | success=1/1 (100%)" in captured.out
    )


def test_main_missing_cli_arg(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["summarize_eval_csv.py"])

    with pytest.raises(SystemExit) as exc_info:
        summarize_eval_csv.main()

    assert exc_info.value.code == 2
    assert "csv_path" in capsys.readouterr().err


def test_main_missing_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    missing = tmp_path / "missing.csv"
    monkeypatch.setattr(sys, "argv", ["summarize_eval_csv.py", str(missing)])

    with pytest.raises(SystemExit) as exc_info:
        summarize_eval_csv.main()

    assert exc_info.value.code == 2
    assert "error:" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("raw_bytes", "expected_err"),
    [
        (b"\xff\xfe", "decode"),
        (b"task_id,score,success\nt1,0.5,true\n", "missing policy"),
        (b"policy,task_id,score,success\ngrpo,t1,not_a_num,true\n", "line 2:"),
        (b"policy,task_id,score,success\ngrpo,t1,0.5,maybe\n", "unexpected boolean value"),
        (b"policy,task_id,score,success\ngrpo,t1,0.5\n", "row length does not match header"),
    ],
    ids=["invalid-utf8", "missing-col", "non-numeric-score", "invalid-bool", "row-length"],
)
def test_main_reports_csv_and_validation_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    raw_bytes: bytes,
    expected_err: str,
) -> None:
    csv_file = tmp_path / "invalid.csv"
    csv_file.write_bytes(raw_bytes)
    monkeypatch.setattr(sys, "argv", ["summarize_eval_csv.py", str(csv_file)])

    with pytest.raises(SystemExit) as exc_info:
        summarize_eval_csv.main()

    assert exc_info.value.code == 2
    err = capsys.readouterr().err
    assert "error:" in err
    assert expected_err in err


@pytest.mark.parametrize(
    ("data", "error"),
    [
        ("wrong\n", "missing policy"),
        ("policy,task_id,score,success,score\np,t,0.2,true,0.9\n", "duplicate score"),
        ("policy,task_id,score,success,success\n", "duplicate success"),
    ],
)
def test_invalid_header_rejected_before_output(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], data: str, error: str
) -> None:
    path = tmp_path / "bad.csv"
    path.write_text(data, encoding="utf-8")
    with pytest.raises(ValueError, match=f"line 1: {error}"):
        summarize_eval_csv.summarize_csv(path)
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig"])
def test_extra_column_with_optional_bom(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], encoding: str
) -> None:
    path = tmp_path / "extra.csv"
    path.write_text(
        "policy,task_id,score,success,note\ngrpo,task_a,0.75,true,ok\n", encoding=encoding
    )
    summarize_eval_csv.summarize_csv(path)
    assert capsys.readouterr().out.strip() == (
        "grpo         | task_a   | runs=1 | mean_score=0.750 | success=1/1 (100%)"
    )
