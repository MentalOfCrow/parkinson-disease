"""Tests for the helpers in evaluation/tremor_policy_search.py.

The real ``search()`` sweep runs hundreds of medium episodes. Here it only runs
with ``run_episode`` stubbed out, to check how it ranks candidates and what it writes.
"""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from parkinsons_Motor.core.models import ParkinsonsMotorAction
from parkinsons_Motor.evaluation import tremor_policy_search as tps


def test_summarize_a_known_list() -> None:
    summary = tps.summarize([0.2, 0.4, 0.6])

    assert summary["mean"] == pytest.approx(0.4)
    # Population standard deviation: sqrt(((-0.2)^2 + 0 + 0.2^2) / 3).
    assert summary["std"] == pytest.approx((0.08 / 3) ** 0.5)
    assert summary["min"] == 0.2
    assert summary["max"] == 0.6


def test_summarize_a_single_value_has_no_spread() -> None:
    assert tps.summarize([0.7]) == {"mean": 0.7, "std": 0.0, "min": 0.7, "max": 0.7}


def test_constant_policy_sets_amplitude_and_pulse_width() -> None:
    policy = tps.constant_policy_factory(amp=1.2, pw=0.08, gain=1.0)

    action = policy(SimpleNamespace(target_output=0.3))

    assert isinstance(action, ParkinsonsMotorAction)
    assert action.dbs_amplitude == 1.2
    assert action.dbs_pulse_width == 0.08
    assert action.motor_command == pytest.approx(0.3)


@pytest.mark.parametrize(
    "target, expected",
    [(0.5, 0.65), (0.9, 1.0), (-0.9, -1.0)],
)
def test_constant_policy_scales_and_clamps_the_motor_command(
    target: float, expected: float
) -> None:
    policy = tps.constant_policy_factory(amp=0.8, pw=0.10, gain=1.3)

    action = policy(SimpleNamespace(target_output=target))

    assert action.motor_command == pytest.approx(expected)
    assert -1.0 <= action.motor_command <= 1.0


def test_run_episode_scores_a_seeded_episode_reproducibly() -> None:
    policy = tps.constant_policy_factory(amp=0.8, pw=0.10, gain=1.0)

    first = tps.run_episode(policy, seed=0)
    second = tps.run_episode(policy, seed=0)

    assert 0.0 <= first["score"] <= 1.0
    assert isinstance(first["success"], bool)
    assert first == second


def test_run_episode_uses_the_requested_patient_profile() -> None:
    policy = tps.constant_policy_factory(amp=0.8, pw=0.10, gain=1.0)

    run = tps.run_episode(policy, tps.HELDOUT["seed"], tps.HELDOUT["patient_profile_id"])

    assert run["patient_profile_id"] == "fragile"
    assert 0.0 <= run["score"] <= 1.0


def test_search_ranks_candidates_and_writes_both_reports(monkeypatch, tmp_path, capsys) -> None:
    def fake_run_episode(policy_fn, seed, patient_profile_id=None):
        # Score depends only on the policy's amplitude, so 1.0 mA should win.
        amp = policy_fn(SimpleNamespace(target_output=0.0)).dbs_amplitude
        score = 1.0 - abs(amp - 1.0)
        return {"score": score, "success": score > 0.9, "patient_profile_id": patient_profile_id}

    public_seeds = [0, 1, 4]
    assert len(public_seeds) != 4

    monkeypatch.setattr(tps, "run_episode", fake_run_episode)
    monkeypatch.setattr(tps, "PUBLIC_SEEDS", public_seeds)
    monkeypatch.setattr(tps, "OUTPUT_DIR", tmp_path / "search")
    monkeypatch.setattr(tps, "JSON_PATH", tmp_path / "search" / "result.json")
    monkeypatch.setattr(tps, "MD_PATH", tmp_path / "search" / "result.md")

    tps.search()

    payload = json.loads((tmp_path / "search" / "result.json").read_text(encoding="utf-8"))
    best = payload["best_candidate"]
    assert best["amp"] == 1.0
    assert best["public_successes"] == len(public_seeds)
    assert best["public_summary"]["std"] == 0.0
    assert len(payload["top_candidates"]) == 12
    objectives = [candidate["objective"] for candidate in payload["top_candidates"]]
    assert objectives == sorted(objectives, reverse=True)

    markdown = (tmp_path / "search" / "result.md").read_text(encoding="utf-8")
    assert markdown.startswith("# Tremor Policy Search")
    assert "- amplitude: `1.00` mA" in markdown
    assert f"- public successes: `{best['public_successes']}/{len(public_seeds)}`" in markdown
    assert markdown.count("\n| ") == 1 + 12  # header row plus the top 12
    assert markdown.count(f"/{len(public_seeds)} |") == 12  # every table row uses the seed count
    assert "Wrote" in capsys.readouterr().out


def test_search_writes_to_custom_output_dir_without_touching_default_outputs(
    monkeypatch, tmp_path
) -> None:
    def fake_run_episode(policy_fn, seed, patient_profile_id=None):
        amp = policy_fn(SimpleNamespace(target_output=0.0)).dbs_amplitude
        score = 1.0 - abs(amp - 1.0)
        return {"score": score, "success": score > 0.9, "patient_profile_id": patient_profile_id}

    monkeypatch.setattr(tps, "run_episode", fake_run_episode)
    monkeypatch.setattr(tps, "PUBLIC_SEEDS", [0, 1])

    default_files = (tps.JSON_PATH, tps.MD_PATH)
    before_state = {
        path: (path.exists(), path.stat().st_mtime_ns if path.exists() else None)
        for path in default_files
    }

    custom_dir = tmp_path / "nested" / "search_out"
    tps.search(output_dir=custom_dir)

    json_file = custom_dir / "tremor_policy_search.json"
    md_file = custom_dir / "tremor_policy_search.md"
    assert json_file.is_file()
    assert md_file.is_file()

    payload = json.loads(json_file.read_text(encoding="utf-8"))
    assert payload["best_candidate"]["amp"] == 1.0
    assert md_file.read_text(encoding="utf-8").startswith("# Tremor Policy Search")

    after_state = {
        path: (path.exists(), path.stat().st_mtime_ns if path.exists() else None)
        for path in default_files
    }
    assert after_state == before_state


def test_main_forwards_output_dir_path(monkeypatch, tmp_path) -> None:
    calls = []

    def fake_search(output_dir=tps.OUTPUT_DIR):
        calls.append(output_dir)

    monkeypatch.setattr(tps, "search", fake_search)
    custom_dir = tmp_path / "cli_out"

    tps.main(["--output-dir", str(custom_dir)])

    assert calls == [custom_dir]
    assert isinstance(calls[0], Path)


def test_main_uses_default_output_dir_when_omitted(monkeypatch) -> None:
    calls = []

    def fake_search(output_dir=tps.OUTPUT_DIR):
        calls.append(output_dir)

    monkeypatch.setattr(tps, "search", fake_search)

    tps.main([])

    assert calls == [tps.OUTPUT_DIR]
    assert isinstance(calls[0], Path)


def test_main_help_exits_cleanly_without_calling_search_or_creating_dirs(
    monkeypatch, tmp_path, capsys
) -> None:
    called = False

    def fake_search(output_dir=tps.OUTPUT_DIR):
        nonlocal called
        called = True

    missing_dir = tmp_path / "should_not_exist"
    monkeypatch.setattr(tps, "search", fake_search)
    monkeypatch.setattr(tps, "OUTPUT_DIR", missing_dir)

    with pytest.raises(SystemExit) as exc_info:
        tps.main(["--help"])

    assert exc_info.value.code == 0
    assert not called
    assert not missing_dir.exists()
    assert "--output-dir" in capsys.readouterr().out
