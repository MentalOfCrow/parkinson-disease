"""The multi-seed evaluator: summaries, files and the Markdown table."""

import csv
import json
import os
from pathlib import Path

import pytest

from parkinsons_Motor.evaluation.evaluate import (
    TASK_GROUPS,
    SeedSpecError,
    evaluate,
    expand_tasks,
    main,
    parse_seeds,
    to_markdown,
    write_report,
)
from parkinsons_Motor.patient_profiles import PROFILE_REGISTRY
from parkinsons_Motor.tasks.registry import TASK_REGISTRY


def test_parse_seeds_accepts_ranges_and_single_values():
    assert parse_seeds(["0-3", "10"]) == [0, 1, 2, 3, 10]


@pytest.mark.parametrize(
    ("specs", "expected"),
    [
        (["2", "2", "2"], [2]),
        (["0-2", "2", "1-3"], [0, 1, 2, 3]),
        (["5", "1-2", "5"], [5, 1, 2]),
    ],
)
def test_parse_seeds_preserves_first_occurrence(specs, expected):
    assert parse_seeds(specs) == expected


def test_cli_evaluates_each_seed_once(monkeypatch):
    from parkinsons_Motor.evaluation import evaluate as evaluate_module

    calls = []

    def record_seeds(policies, tasks, seeds, **kwargs):
        calls.append(seeds)
        return {}

    monkeypatch.setattr(evaluate_module, "evaluate", record_seeds)
    monkeypatch.setattr(evaluate_module, "to_markdown", lambda report: "")
    main(["--seeds", "5", "1-2", "5", "2-3"])
    assert calls == [[5, 1, 2, 3]]


def test_cli_lists_profiles_without_running_evaluation(monkeypatch, tmp_path, capsys):
    from parkinsons_Motor.evaluation import evaluate as evaluate_module

    def unexpected_evaluation(*args, **kwargs):
        pytest.fail("Listing profiles started an evaluation")

    monkeypatch.setattr(evaluate_module, "evaluate", unexpected_evaluation)
    args = [
        "--list-profiles",
        "--out",
        str(tmp_path / "report"),
        "--trajectories",
        str(tmp_path / "trajectories.jsonl"),
    ]
    assert main(args) is None

    assert capsys.readouterr().out.splitlines() == list(PROFILE_REGISTRY)
    assert not list(tmp_path.iterdir())


@pytest.fixture(scope="module")
def report():
    return evaluate(["const_mid", "reference"], ["easy", "medium"], [0, 1, 2])


def test_every_episode_is_kept_and_summarised(report):
    assert len(report["episodes"]) == 2 * 2 * 3
    s = report["results"]["const_mid"]["tasks"]["easy"]
    assert s["n"] == 3
    assert s["ci95_low"] <= s["mean"] <= s["ci95_high"]
    assert 0.0 <= s["success_rate"] <= 1.0
    assert s["threshold"] > 0.0


def test_report_records_provenance_and_config(report):
    assert {
        "git_commit",
        "generated_on",
        "python_version",
        "numpy_version",
        "scipy_version",
    } <= set(report["provenance"])
    assert report["config"]["seeds"] == [0, 1, 2]


def test_write_report_exports_runtime_versions_to_json(tmp_path):
    from parkinsons_Motor.evaluation.eval_suite import provenance

    synthetic_report = {
        "provenance": provenance(),
        "config": {"policies": ["no_dbs"], "tasks": ["easy"], "seeds": [0]},
        "results": {},
        "episodes": [],
    }
    json_path, _ = write_report(synthetic_report, tmp_path / "synthetic")
    exported = json.loads(json_path.read_text(encoding="utf-8"))
    prov = exported["provenance"]
    for key in ("python_version", "numpy_version", "scipy_version"):
        assert isinstance(prov[key], str) and prov[key]


def test_markdown_marks_the_oracle(report):
    md = to_markdown(report)
    assert "| reference (oracle) |" in md
    assert "| const_mid |" in md


def test_write_report_uses_utf8(tmp_path, monkeypatch):
    policy = "café, 東京"
    report = {"episodes": [{"policy": policy}]}
    encodings = {}
    original_open = Path.open
    original_write_text = Path.write_text

    # Check the arguments before pathlib can substitute the platform default.
    def record_write_text(path, data, *args, **kwargs):
        encodings[path] = kwargs.get("encoding")
        return original_write_text(path, data, *args, **kwargs)

    def record_open(path, mode="r", *args, **kwargs):
        if "w" in mode and path.suffix == ".csv":
            encodings[path] = kwargs.get("encoding")
        return original_open(path, mode, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(Path, "write_text", record_write_text)
        patch.setattr(Path, "open", record_open)
        json_path, csv_path = write_report(report, tmp_path / "synthetic")

    assert encodings == {json_path: "utf-8", csv_path: "utf-8"}
    assert json.loads(json_path.read_text(encoding="utf-8")) == report
    with csv_path.open(encoding="utf-8", newline="") as stream:
        assert [row["policy"] for row in csv.DictReader(stream)] == [policy]


def test_files_round_trip(report, tmp_path):
    json_path, csv_path = write_report(report, tmp_path / "run")
    assert json.loads(json_path.read_text(encoding="utf-8"))["config"] == report["config"]
    with csv_path.open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == len(report["episodes"])
    assert {r["policy"] for r in rows} == {"const_mid", "reference"}


def test_cli_writes_both_files(tmp_path, capsys):
    main(["--policies", "no_dbs", "--tasks", "easy", "--seeds", "0", "--out", str(tmp_path / "x")])
    assert (tmp_path / "x.json").exists() and (tmp_path / "x.csv").exists()
    assert "| no_dbs |" in capsys.readouterr().out


def test_task_groups_come_from_the_registry_difficulty():
    assert TASK_GROUPS["public"] == ["easy", "medium", "hard"]
    assert len(TASK_GROUPS["expert"]) == 7
    assert all(TASK_REGISTRY[t].difficulty == "expert" for t in TASK_GROUPS["expert"])
    assert TASK_GROUPS["all"] == TASK_GROUPS["public"] + TASK_GROUPS["expert"]
    # Only canonical ids: the legacy aliases appear in no group.
    assert set(TASK_GROUPS["all"]) == {t.task_id for t in TASK_REGISTRY.values()}
    assert "beta_suppression" not in TASK_GROUPS["all"]


def test_expand_tasks_expands_groups_and_keeps_ids_and_aliases():
    assert expand_tasks(["expert"]) == TASK_GROUPS["expert"]
    assert expand_tasks(["public", "fragile_patient"]) == [
        "easy",
        "medium",
        "hard",
        "fragile_patient",
    ]
    assert expand_tasks(["hard", "easy"]) == ["hard", "easy"]
    assert expand_tasks(["beta_suppression"]) == ["beta_suppression"]
    # Repeats are dropped, keeping the first occurrence.
    assert expand_tasks(["easy", "public", "all"]) == TASK_GROUPS["all"]


def _cli_config(tmp_path, *tasks):
    main(["--policies", "no_dbs", *tasks, "--seeds", "0", "--out", str(tmp_path / "run")])
    return json.loads((tmp_path / "run.json").read_text(encoding="utf-8"))["config"]


def test_cli_evaluates_the_expert_group(tmp_path, capsys):
    config = _cli_config(tmp_path, "--tasks", "expert")
    assert config["tasks"] == TASK_GROUPS["expert"]
    header = capsys.readouterr().out.splitlines()[2]
    assert header == "| Policy | " + " | ".join(TASK_GROUPS["expert"]) + " |"


def test_cli_default_is_still_easy_medium_hard(tmp_path):
    assert _cli_config(tmp_path)["tasks"] == ["easy", "medium", "hard"]


def test_cli_still_accepts_a_legacy_alias(tmp_path):
    assert _cli_config(tmp_path, "--tasks", "beta_suppression")["tasks"] == ["beta_suppression"]


def test_cli_rejects_an_unknown_task(capsys):
    with pytest.raises(SystemExit) as exc:
        main(["--tasks", "no_such_task"])
    assert exc.value.code == 2
    assert "unknown task 'no_such_task'" in capsys.readouterr().err


def test_help_lists_only_canonical_task_ids(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    out = capsys.readouterr().out
    assert "fragile_patient" in out and "public" in out
    assert "beta_suppression" not in out and "full_episode" not in out


def test_version_prints_the_package_version_without_evaluating(tmp_path, capsys, monkeypatch):
    import parkinsons_Motor
    from parkinsons_Motor.evaluation import evaluate as evaluate_module

    def no_evaluation(*args, **kwargs):
        raise AssertionError("--version must not start an evaluation")

    monkeypatch.setattr(evaluate_module, "evaluate", no_evaluation)
    out, trajectories = tmp_path / "report", tmp_path / "steps.jsonl"
    with pytest.raises(SystemExit) as exc:
        main(["--version", "--out", str(out), "--trajectories", str(trajectories)])
    assert exc.value.code == 0
    printed = capsys.readouterr().out.split()
    assert printed[-1] == parkinsons_Motor.__version__
    assert list(tmp_path.iterdir()) == []


def test_version_is_the_same_for_the_module_invocation():
    import subprocess
    import sys

    import parkinsons_Motor

    done = subprocess.run(
        [sys.executable, "-m", "parkinsons_Motor.evaluation.evaluate", "--version"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0
    assert done.stdout.split()[-1] == parkinsons_Motor.__version__


class _EvaluationStarted(Exception):
    pass


@pytest.fixture
def no_evaluation(monkeypatch):
    from parkinsons_Motor.evaluation import evaluate as evaluate_module

    def start(*args, **kwargs):
        raise _EvaluationStarted

    monkeypatch.setattr(evaluate_module, "evaluate", start)


@pytest.mark.parametrize("suffix", [".json", ".csv"])
def test_cli_rejects_trajectories_that_collide_with_a_report_path(
    tmp_path, monkeypatch, capsys, no_evaluation, suffix
):
    # The report would overwrite the trajectories written before it.
    monkeypatch.chdir(tmp_path)
    sentinel = tmp_path / f"run{suffix}"
    sentinel.write_text("keep me\n")
    with pytest.raises(SystemExit) as exc:
        main(["--out", "run", "--trajectories", str(sentinel)])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert "--trajectories" in err and f"run{suffix}" in err
    assert sentinel.read_text() == "keep me\n"


def test_cli_compares_normalized_output_paths(tmp_path, monkeypatch, capsys, no_evaluation):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "sub").mkdir()
    with pytest.raises(SystemExit) as exc:
        main(["--out", str(tmp_path / "run.json"), "--trajectories", "sub/../run.csv"])
    assert exc.value.code == 2
    assert "run.csv" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == [tmp_path / "sub"]


def test_cli_starts_the_evaluation_when_output_paths_differ(tmp_path, no_evaluation):
    with pytest.raises(_EvaluationStarted):
        main(["--out", str(tmp_path / "run"), "--trajectories", str(tmp_path / "run.jsonl")])


# ── #330: a seed the evaluator cannot read is refused at the CLI boundary ──


@pytest.mark.parametrize("specs", [["abc"], ["4-1"], ["1-"], ["-2"], ["0-3", "x"], ["3.5"]])
def test_parse_seeds_refuses_unusable_specs(specs):
    with pytest.raises(SeedSpecError):
        parse_seeds(specs)


def test_parse_seeds_names_the_offending_value():
    with pytest.raises(SeedSpecError) as caught:
        parse_seeds(["0-2", "abc"])
    assert "'abc'" in str(caught.value)


def test_parse_seeds_keeps_valid_mixed_input_in_order():
    assert parse_seeds(["0-2", "5", "1-3"]) == [0, 1, 2, 5, 3]


@pytest.mark.parametrize("seeds", ["abc", "4-1"])
def test_cli_refuses_a_bad_seed_with_status_2(monkeypatch, capsys, seeds):
    from parkinsons_Motor.evaluation import evaluate as evaluate_module

    monkeypatch.setattr("sys.argv", ["evaluate", "--seeds", seeds])
    with pytest.raises(SystemExit) as caught:
        evaluate_module.main()
    assert caught.value.code == 2
    assert seeds in capsys.readouterr().err


def _case_insensitive(directory):
    probe = directory / "CaseProbe"
    probe.write_text("")
    try:
        return (directory / "caseprobe").exists()
    finally:
        probe.unlink()


def test_cli_rejects_a_case_alias_of_an_existing_report_file(
    tmp_path, monkeypatch, capsys, no_evaluation
):
    if not _case_insensitive(tmp_path):
        pytest.skip("the temporary directory is on a case-sensitive file system")
    # On macOS and Windows an existing Run.json is also reachable as run.json.
    monkeypatch.chdir(tmp_path)
    sentinel = tmp_path / "Run.json"
    sentinel.write_text("keep me\n")
    with pytest.raises(SystemExit) as exc:
        main(["--out", "Run", "--trajectories", "run.json"])
    assert exc.value.code == 2
    assert "--trajectories run.json" in capsys.readouterr().err
    assert sentinel.read_text() == "keep me\n"


def test_cli_keeps_files_that_differ_only_in_case_apart_on_a_case_sensitive_file_system(
    tmp_path, monkeypatch, no_evaluation
):
    if _case_insensitive(tmp_path):
        pytest.skip("the temporary directory is on a case-insensitive file system")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "Run.json").write_text("report\n")
    (tmp_path / "run.json").write_text("trajectories\n")
    with pytest.raises(_EvaluationStarted):
        main(["--out", "Run", "--trajectories", "run.json"])


def test_cli_rejects_trajectories_that_are_a_hard_link_to_a_report_file(
    tmp_path, capsys, no_evaluation
):
    report = tmp_path / "run.csv"
    report.write_text("keep me\n")
    link = tmp_path / "steps.jsonl"
    try:
        os.link(report, link)
    except OSError as error:
        pytest.skip(f"hard links are not available here: {error}")
    with pytest.raises(SystemExit) as exc:
        main(["--out", str(tmp_path / "run"), "--trajectories", str(link)])
    assert exc.value.code == 2
    assert "run.csv" in capsys.readouterr().err
    assert report.read_text() == "keep me\n"
