"""Offline unit tests for scripts/compare_eval_csv.py."""

from __future__ import annotations

import csv
import importlib.util
import io
import sys
from decimal import Decimal
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "compare_eval_csv.py"
SPEC = importlib.util.spec_from_file_location("compare_eval_csv", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
compare_eval_csv = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(compare_eval_csv)

HEADER = "policy,task_id,patient_profile_id,seed,score"


def _write_csv(path: Path, contents: str) -> Path:
    path.write_text(contents, encoding="utf-8")
    return path


def test_read_scores_valid_with_extra_columns_and_utf8_bom(tmp_path: Path) -> None:
    csv_path = tmp_path / "scores.csv"
    csv_path.write_bytes(
        (
            "\ufeffpolicy,task_id,patient_profile_id,seed,score,success\n"
            "pi_a,easy,p1,0,0.25,true\n"
            "pi_b,hard,p2,-1,1.50,false\n"
        ).encode("utf-8")
    )

    scores = compare_eval_csv.read_scores(csv_path)

    assert scores == {
        ("pi_a", "easy", "p1", 0): Decimal("0.25"),
        ("pi_b", "hard", "p2", -1): Decimal("1.50"),
    }


def test_read_scores_header_only_returns_empty_dict(tmp_path: Path) -> None:
    csv_path = _write_csv(tmp_path / "empty_rows.csv", f"{HEADER}\n")
    assert compare_eval_csv.read_scores(csv_path) == {}


def test_read_scores_duplicate_episode_key_raises(tmp_path: Path) -> None:
    csv_path = _write_csv(
        tmp_path / "dup_key.csv",
        f"{HEADER}\npi_a,easy,p1,1,0.5\npi_a,easy,p1,01,0.7\n",
    )

    with pytest.raises(ValueError, match="duplicate episode key"):
        compare_eval_csv.read_scores(csv_path)


@pytest.mark.parametrize(
    "header",
    [
        "",
        "task_id,patient_profile_id,seed,score",
        "policy,patient_profile_id,seed,score",
        "policy,task_id,seed,score",
        "policy,task_id,patient_profile_id,score",
        "policy,task_id,patient_profile_id,seed",
    ],
    ids=[
        "empty-file",
        "missing-policy",
        "missing-task_id",
        "missing-patient_profile_id",
        "missing-seed",
        "missing-score",
    ],
)
def test_read_scores_missing_required_header_raises(tmp_path: Path, header: str) -> None:
    csv_path = _write_csv(tmp_path / "missing_header.csv", f"{header}\n")

    with pytest.raises(ValueError, match="expected exactly one"):
        compare_eval_csv.read_scores(csv_path)


@pytest.mark.parametrize("field", ["policy", "task_id", "patient_profile_id", "seed", "score"])
def test_read_scores_duplicate_header_column_raises(tmp_path: Path, field: str) -> None:
    csv_path = _write_csv(tmp_path / "dup_header.csv", f"{HEADER},{field}\n")

    with pytest.raises(ValueError, match=f"expected exactly one '{field}' column"):
        compare_eval_csv.read_scores(csv_path)


@pytest.mark.parametrize(
    "row",
    ["pi_a,easy,p1,1", "pi_a,easy,p1,1,0.5,extra"],
    ids=["short", "long"],
)
def test_read_scores_row_length_mismatch_raises(tmp_path: Path, row: str) -> None:
    csv_path = _write_csv(tmp_path / "mismatch.csv", f"{HEADER}\n{row}\n")

    with pytest.raises(ValueError, match="row length does not match header"):
        compare_eval_csv.read_scores(csv_path)


@pytest.mark.parametrize(
    "row",
    [
        " ,easy,p1,1,0.5",
        "pi_a,,p1,1,0.5",
        "pi_a,easy,  ,1,0.5",
        "pi_a,easy,p1,,0.5",
        "pi_a,easy,p1, ,0.5",
    ],
    ids=["empty-policy", "empty-task_id", "empty-patient_profile_id", "empty-seed", "blank-seed"],
)
def test_read_scores_empty_episode_key_field_raises(tmp_path: Path, row: str) -> None:
    csv_path = _write_csv(tmp_path / "empty_key.csv", f"{HEADER}\n{row}\n")

    with pytest.raises(ValueError, match="empty episode key field"):
        compare_eval_csv.read_scores(csv_path)


@pytest.mark.parametrize("seed", ["abc", "1.5", "1e2"])
def test_read_scores_invalid_seed_raises(tmp_path: Path, seed: str) -> None:
    csv_path = _write_csv(tmp_path / "bad_seed.csv", f"{HEADER}\npi_a,easy,p1,{seed},0.5\n")

    with pytest.raises(ValueError, match="invalid seed"):
        compare_eval_csv.read_scores(csv_path)


@pytest.mark.parametrize("score", ["", "abc", "1.2.3"])
def test_read_scores_invalid_score_raises(tmp_path: Path, score: str) -> None:
    csv_path = _write_csv(tmp_path / "bad_score.csv", f"{HEADER}\npi_a,easy,p1,1,{score}\n")

    with pytest.raises(ValueError, match="invalid score"):
        compare_eval_csv.read_scores(csv_path)


@pytest.mark.parametrize("score", ["nan", "NaN", "inf", "-inf", "Infinity", "-Infinity"])
def test_read_scores_non_finite_score_raises(tmp_path: Path, score: str) -> None:
    csv_path = _write_csv(tmp_path / "non_finite.csv", f"{HEADER}\npi_a,easy,p1,1,{score}\n")

    with pytest.raises(ValueError, match="non-finite score"):
        compare_eval_csv.read_scores(csv_path)


def test_read_scores_malformed_csv_raises_csv_error(tmp_path: Path) -> None:
    csv_path = _write_csv(tmp_path / "malformed.csv", f'{HEADER}\n"unclosed,easy,p1,1,0.5\n')

    with pytest.raises(csv.Error):
        compare_eval_csv.read_scores(csv_path)


def test_main_diff_statuses_and_sorted_ordering(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    before = _write_csv(
        tmp_path / "before.csv",
        "\n".join(
            [
                HEADER,
                "pi_b,easy,p1,10,0.5",
                "pi_a,easy,p1,2,0.1",
                "pi_a,easy,p1,1,0.8",
            ]
        )
        + "\n",
    )
    after = _write_csv(
        tmp_path / "after.csv",
        "\n".join(
            [
                HEADER,
                "pi_a,easy,p1,2,0.3",
                "pi_c,hard,p2,0,0.9",
                "pi_b,easy,p1,10,0.4",
            ]
        )
        + "\n",
    )
    monkeypatch.setattr(sys, "argv", ["compare_eval_csv.py", str(before), str(after)])

    compare_eval_csv.main()

    captured = capsys.readouterr()
    assert captured.err == ""
    rows = list(csv.DictReader(io.StringIO(captured.out)))
    assert rows == [
        {
            "policy": "pi_a",
            "task_id": "easy",
            "patient_profile_id": "p1",
            "seed": "1",
            "status": "before_only",
            "score_after_minus_before": "",
        },
        {
            "policy": "pi_a",
            "task_id": "easy",
            "patient_profile_id": "p1",
            "seed": "2",
            "status": "matched",
            "score_after_minus_before": "0.2",
        },
        {
            "policy": "pi_b",
            "task_id": "easy",
            "patient_profile_id": "p1",
            "seed": "10",
            "status": "matched",
            "score_after_minus_before": "-0.1",
        },
        {
            "policy": "pi_c",
            "task_id": "hard",
            "patient_profile_id": "p2",
            "seed": "0",
            "status": "after_only",
            "score_after_minus_before": "",
        },
    ]
    statuses = [row["status"] for row in rows]
    assert statuses.count("matched") == 2
    assert statuses.count("before_only") == 1
    assert statuses.count("after_only") == 1


def test_main_exact_decimal_differences(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    before = _write_csv(
        tmp_path / "before.csv",
        "\n".join(
            [
                HEADER,
                "pi,t,p,1,0.1",
                "pi,t,p,2,0.3",
                "pi,t,p,3,0.50",
            ]
        )
        + "\n",
    )
    after = _write_csv(
        tmp_path / "after.csv",
        "\n".join(
            [
                HEADER,
                "pi,t,p,1,0.3",
                "pi,t,p,2,0.1",
                "pi,t,p,3,0.50",
            ]
        )
        + "\n",
    )
    monkeypatch.setattr(sys, "argv", ["compare_eval_csv.py", str(before), str(after)])

    compare_eval_csv.main()

    out = capsys.readouterr().out
    rows = list(csv.DictReader(io.StringIO(out)))
    assert [row["score_after_minus_before"] for row in rows] == ["0.2", "-0.2", "0.00"]


def test_main_handles_quoting_unicode_multiline_and_reordered_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    header = ["policy", "task_id", "patient_profile_id", "seed", "score"]
    quoted_policy = 'pi,"αβγ"'
    quoted_task = "task, café"
    quoted_patient = 'patient "01"'
    multiline_policy = "pi_multi"
    multiline_task = "line1\nline2"
    cjk_patient = "p_東京"

    before = tmp_path / "before_quoted.csv"
    with before.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        writer.writerow([multiline_policy, multiline_task, cjk_patient, "2", "1.10"])
        writer.writerow([quoted_policy, quoted_task, quoted_patient, "1", "0.25"])

    after = tmp_path / "after_quoted.csv"
    with after.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        # Reordered relative to baseline to verify key-based pairing.
        writer.writerow([quoted_policy, quoted_task, quoted_patient, "1", "0.75"])
        writer.writerow([multiline_policy, multiline_task, cjk_patient, "2", "0.60"])

    monkeypatch.setattr(sys, "argv", ["compare_eval_csv.py", str(before), str(after)])

    compare_eval_csv.main()

    captured = capsys.readouterr()
    assert captured.err == ""
    rows = list(csv.DictReader(io.StringIO(captured.out, newline="")))
    assert rows == [
        {
            "policy": quoted_policy,
            "task_id": quoted_task,
            "patient_profile_id": quoted_patient,
            "seed": "1",
            "status": "matched",
            "score_after_minus_before": "0.50",
        },
        {
            "policy": multiline_policy,
            "task_id": multiline_task,
            "patient_profile_id": cjk_patient,
            "seed": "2",
            "status": "matched",
            "score_after_minus_before": "-0.50",
        },
    ]


@pytest.mark.parametrize("argv", [["compare_eval_csv.py"], ["compare_eval_csv.py", "only_one.csv"]])
def test_main_missing_cli_args_exits(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], argv: list[str]
) -> None:
    monkeypatch.setattr(sys, "argv", argv)

    with pytest.raises(SystemExit) as exc_info:
        compare_eval_csv.main()

    assert exc_info.value.code != 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "usage:" in captured.err


def test_main_missing_file_exits_with_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    before = _write_csv(tmp_path / "before.csv", f"{HEADER}\n")
    missing = tmp_path / "does_not_exist.csv"
    monkeypatch.setattr(sys, "argv", ["compare_eval_csv.py", str(before), str(missing)])

    with pytest.raises(SystemExit) as exc_info:
        compare_eval_csv.main()

    assert exc_info.value.code != 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "does_not_exist.csv" in captured.err
    assert "Traceback" not in captured.err


def test_main_invalid_utf8_exits_with_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    before = _write_csv(tmp_path / "before.csv", f"{HEADER}\n")
    bad_utf8 = tmp_path / "bad_utf8.csv"
    bad_utf8.write_bytes(b"\xff\xfe\x00invalid")
    monkeypatch.setattr(sys, "argv", ["compare_eval_csv.py", str(before), str(bad_utf8)])

    with pytest.raises(SystemExit) as exc_info:
        compare_eval_csv.main()

    assert exc_info.value.code != 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.strip()
    assert "Traceback" not in captured.err


@pytest.mark.parametrize(
    ("contents", "expected_err"),
    [
        (f"{HEADER}\npi,t,p,1,0.1\npi,t,p,1,0.2\n", "duplicate episode key"),
        (f"{HEADER}\npi,t,p,1,nan\n", "non-finite score"),
        (f'{HEADER}\n"unclosed,t,p,1,0.1\n', "error:"),
    ],
    ids=["duplicate-key", "non-finite", "malformed-csv"],
)
def test_main_validation_errors_exit_with_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    contents: str,
    expected_err: str,
) -> None:
    before = _write_csv(tmp_path / "before.csv", f"{HEADER}\n")
    after = _write_csv(tmp_path / "after.csv", contents)
    monkeypatch.setattr(sys, "argv", ["compare_eval_csv.py", str(before), str(after)])

    with pytest.raises(SystemExit) as exc_info:
        compare_eval_csv.main()

    assert exc_info.value.code != 0
    captured = capsys.readouterr()
    assert captured.out == ""
    assert expected_err in captured.err
    assert "Traceback" not in captured.err
