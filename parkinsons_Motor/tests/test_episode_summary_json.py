"""Episode summaries remain JSON-safe without serialising trajectories."""

import json

import pytest

from parkinsons_Motor.policies.rollout import EpisodeResult
from parkinsons_Motor.training.trajectory import DBSTrajectory


@pytest.mark.parametrize("recorded", [False, True])
def test_episode_summary_serializes_without_trajectory(recorded: bool) -> None:
    details = {"motor_score": 0.75, "safe": True} if recorded else {}
    result = EpisodeResult(
        policy="synthetic",
        task_id="sample",
        seed=7 if recorded else None,
        patient_profile_id="sample-profile",
        score=0.75,
        success=True,
        n_steps=3,
        total_reward=1.5,
        privileged=False,
        score_details=details,
        trajectory=DBSTrajectory(episode_id="sample-episode", task_id="sample")
        if recorded
        else None,
    )
    summary = json.loads(json.dumps(result.to_dict()))
    assert summary == {
        "policy": "synthetic",
        "task_id": "sample",
        "seed": 7 if recorded else None,
        "patient_profile_id": "sample-profile",
        "score": 0.75,
        "success": True,
        "n_steps": 3,
        "total_reward": 1.5,
        "privileged": False,
        "score_details": details,
    }
    assert "trajectory" not in summary
