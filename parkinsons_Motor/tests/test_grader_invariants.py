"""Invariants of the episode grader (graders/base_grader.py), checked on real episodes."""

from dataclasses import replace
from pathlib import Path

import pytest
import yaml

from parkinsons_Motor.core.models import ParkinsonsMotorAction
from parkinsons_Motor.graders.dbs_graders import (
    GRADER_REGISTRY,
    compute_score,
    compute_score_details,
)
from parkinsons_Motor.graders.scenario_graders import (
    EXERCISE_BOUT_WEIGHTS,
    MEDICATION_INTERACTION_WEIGHTS,
    NOCTURNAL_TRANSITION_WEIGHTS,
    SURGICAL_FOLLOWUP_WEIGHTS,
)
from parkinsons_Motor.server.parkinsons_Motor_environment import ParkinsonsMotorEnvironment
from parkinsons_Motor.tasks.registry import TASK_REGISTRY

MANIFEST = Path(__file__).resolve().parents[1] / "openenv.yaml"
PUBLIC_TASKS = [task["id"] for task in yaml.safe_load(MANIFEST.read_text())["tasks"]]
COMPONENTS = (
    "force_score", "beta_score", "tremor_score", "tracking_score", "safety_score",
    "smoothness_score", "terminal_stability_score", "recovery_score", "efficiency_score",
)  # fmt: skip
POLICIES = {
    "no_stimulation": (0.0, 0.06),
    "moderate": (1.0, 0.13),
    "maximum": (5.0, 0.20),
}


def clamp(x: float) -> float:
    return max(0.0, min(1.0, x))


def final_details(task_id: str, amplitude: float, pulse_width: float):
    env = ParkinsonsMotorEnvironment()
    obs = env.reset(task_id=task_id, seed=7)
    while not obs.done:
        obs = env.step(
            ParkinsonsMotorAction(
                motor_command=obs.target_output,
                dbs_amplitude=amplitude,
                dbs_pulse_width=pulse_width,
            )
        )
    return obs, obs.metadata["score_details"]


CASES = [(t, p) for t in PUBLIC_TASKS for p in POLICIES]


@pytest.fixture(scope="module", params=CASES, ids=[f"{t}-{p}" for t, p in CASES])
def episode(request):
    task_id, policy = request.param
    obs, details = final_details(task_id, *POLICIES[policy])
    return task_id, obs, details


def test_components_are_in_unit_interval(episode) -> None:
    _, _, details = episode
    for name in (*COMPONENTS, "therapeutic_engagement", "pre_penalty_score", "overall_score"):
        assert 0.0 <= details[name] <= 1.0, name


def test_therapeutic_engagement_formula(episode) -> None:
    _, _, d = episode
    expected = clamp(0.40 * d["force_score"] + 0.30 * d["beta_score"] + 0.30 * d["tremor_score"])
    assert d["therapeutic_engagement"] == pytest.approx(expected)


def test_gates_follow_their_thresholds(episode) -> None:
    _, _, d = episode
    assert d["passes_safety_gate"] == (1.0 if d["safety_score"] >= 0.45 else 0.0)
    assert d["passes_symptom_gate"] == (
        1.0 if min(d["beta_score"], d["tremor_score"]) >= 0.35 else 0.0
    )
    assert d["passes_motor_gate"] == (
        1.0 if min(d["force_score"], d["tracking_score"]) >= 0.30 else 0.0
    )


def test_overall_is_pre_penalty_minus_penalty(episode) -> None:
    _, _, d = episode
    assert d["hard_failure_penalty"] >= 0.0
    assert d["overall_score"] == pytest.approx(
        clamp(d["pre_penalty_score"] - d["hard_failure_penalty"])
    )


def test_reported_score_and_success_match_details(episode) -> None:
    task_id, obs, d = episode
    assert obs.grader_score == pytest.approx(d["overall_score"])
    assert obs.episode_success == (obs.grader_score >= TASK_REGISTRY[task_id].success_threshold)


SCENARIO_WEIGHT_MAPS = {
    "exercise_bout": EXERCISE_BOUT_WEIGHTS,
    "medication_interaction": MEDICATION_INTERACTION_WEIGHTS,
    "nocturnal_transition": NOCTURNAL_TRANSITION_WEIGHTS,
    "surgical_followup": SURGICAL_FOLLOWUP_WEIGHTS,
}


@pytest.mark.parametrize("weights", SCENARIO_WEIGHT_MAPS.values(), ids=SCENARIO_WEIGHT_MAPS.keys())
def test_scenario_grader_weight_maps_are_positive_and_sum_to_one(weights) -> None:
    assert all(weight > 0 for weight in weights.values())
    assert sum(weights.values()) == pytest.approx(1.0)
    assert set(weights) <= set(COMPONENTS)


@pytest.mark.parametrize("scorer", [compute_score_details, compute_score])
def test_unknown_task_id_raises_value_error(scorer) -> None:
    unknown_task_id = "unknown_task_id"
    assert unknown_task_id not in GRADER_REGISTRY
    task = replace(TASK_REGISTRY["easy"], task_id=unknown_task_id)
    with pytest.raises(ValueError, match=unknown_task_id):
        scorer(task, [])


def test_compute_score_matches_compute_score_details_overall_score() -> None:
    task_id = "easy"
    assert task_id in GRADER_REGISTRY
    task = TASK_REGISTRY[task_id]
    trajectory = [
        {
            "force_preserved": 0.85,
            "beta_arv": 0.20,
            "tremor_arv": 0.15,
            "task_error": 0.10,
            "side_effect_load": 0.10,
            "dbs_amplitude": 0.8,
            "dbs_pulse_width": 0.10,
        },
        {
            "force_preserved": 0.88,
            "beta_arv": 0.18,
            "tremor_arv": 0.12,
            "task_error": 0.08,
            "side_effect_load": 0.10,
            "dbs_amplitude": 0.8,
            "dbs_pulse_width": 0.10,
        },
    ]

    details = compute_score_details(task, trajectory)
    score = compute_score(task, trajectory)

    assert isinstance(score, float)
    assert 0.0 <= score <= 1.0
    assert score == details["overall_score"]
