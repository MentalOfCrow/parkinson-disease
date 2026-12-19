"""The bookkeeping of DBSTrajectory.add_step, on a three-step example worked out by hand.

No environment runs here and no calibration data is read: every observation is a small dict,
so a failure points at add_step itself.
"""

import pytest

from parkinsons_Motor.training.trajectory import DBSTrajectory

ACTION = {"dbs_amplitude": 1.0, "dbs_pulse_width": 60.0, "dbs_frequency": 130.0}
COMPONENTS = {"beta_suppression": 0.8, "side_effects": 0.6}


def _three_steps() -> DBSTrajectory:
    traj = DBSTrajectory(episode_id="easy-0-test", task_id="easy", seed=0, policy="test")
    # Step 0: a normal turn.
    traj.add_step(ACTION, {"grader_score": 0.0}, reward=0.25, done=False)
    # Step 1: the model's output could not be parsed, and the observation already carries a
    # grade. Neither may finish the episode: only done=True does.
    traj.add_step(
        ACTION,
        {"grader_score": 0.9, "episode_success": True, "grader_components": {"early": 1.0}},
        reward=-0.5,
        done=False,
        parsed=False,
    )
    # Step 2: the last turn, which carries the final grade.
    traj.add_step(
        ACTION,
        {"grader_score": 0.7, "episode_success": True, "grader_components": COMPONENTS},
        reward=1.0,
        done=True,
    )
    return traj


def test_steps_are_numbered_from_zero_in_the_order_they_were_added():
    traj = _three_steps()

    assert [step.step_index for step in traj.steps] == [0, 1, 2]
    assert [step.done for step in traj.steps] == [False, False, True]
    assert len(traj) == traj.n_steps == 3


def test_rewards_are_summed_and_averaged():
    traj = _three_steps()

    # 0.25 - 0.5 + 1.0 = 0.75, and 0.75 / 3 = 0.25.
    assert [step.reward for step in traj.steps] == [0.25, -0.5, 1.0]
    assert traj.total_reward == pytest.approx(0.75)
    assert traj.mean_reward == pytest.approx(0.25)


def test_only_the_unparsed_turn_counts_as_invalid():
    traj = _three_steps()

    assert [step.parsed for step in traj.steps] == [True, False, True]
    assert traj.invalid_count == 1


def test_a_grade_on_an_unfinished_step_does_not_finalise_the_trajectory():
    traj = DBSTrajectory(episode_id="easy-0-test", task_id="easy")
    traj.add_step(
        ACTION,
        {"grader_score": 0.9, "episode_success": True, "grader_components": {"early": 1.0}},
        reward=0.25,
        done=False,
    )

    assert traj.grader_score == 0.0
    assert traj.success is False
    assert traj.grader_components == {}


def test_the_terminal_step_sets_the_final_grade_success_and_components():
    traj = _three_steps()

    # The values from step 2, not the 0.9 and {"early": 1.0} that step 1 carried.
    assert traj.grader_score == pytest.approx(0.7)
    assert traj.success is True
    assert traj.grader_components == {"beta_suppression": 0.8, "side_effects": 0.6}


def test_the_summary_dict_carries_the_same_bookkeeping():
    data = _three_steps().to_dict()

    assert [step["step_index"] for step in data["steps"]] == [0, 1, 2]
    assert data["total_reward"] == pytest.approx(0.75)
    assert data["invalid_count"] == 1
    assert data["grader_score"] == pytest.approx(0.7)
    assert data["success"] is True
    assert data["grader_components"] == COMPONENTS
