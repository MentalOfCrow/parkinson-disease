"""The multi-seed evaluator: summaries, files and the Markdown table."""

import csv
import json

import pytest

from parkinsons_Motor.evaluation.evaluate import (
    TASK_GROUPS,
    evaluate,
    expand_tasks,
    main,
    parse_seeds,
    to_markdown,
    write_report,
)
from parkinsons_Motor.tasks.registry import TASK_REGISTRY


def test_parse_seeds_accepts_ranges_and_single_values():
    assert parse_seeds(["0-3", "10"]) == [0, 1, 2, 3, 10]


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
