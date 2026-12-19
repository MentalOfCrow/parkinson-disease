"""The policy interface: every registered policy plays a full, graded episode."""

import itertools
from types import SimpleNamespace

import pytest

from parkinsons_Motor.evaluation import eval_suite
from parkinsons_Motor.policies import Policy, list_policies, make_policy, run_episode
from parkinsons_Motor.policies.scripted import constant_policy
from parkinsons_Motor.tasks.registry import TASK_REGISTRY


@pytest.mark.parametrize("name", list_policies())
def test_every_policy_plays_a_full_graded_episode(name):
    policy = make_policy(name)
    assert isinstance(policy, Policy)
    result = run_episode(policy, "easy", seed=0)
    assert result.n_steps == TASK_REGISTRY["easy"].n_steps
    assert 0.0 <= result.score <= 1.0
    assert result.policy == name


def test_only_the_oracle_is_privileged():
    assert [n for n in list_policies() if make_policy(n).privileged] == ["reference"]


@pytest.mark.parametrize("name", sorted(eval_suite.POLICIES))
@pytest.mark.parametrize("task_id", ["easy", "hard"])
def test_runner_matches_the_eval_suite(name, task_id):
    """Moving the policies must not change any benchmark number."""
    old = eval_suite.run_episode(task_id, 0, eval_suite.POLICIES[name])
    new = run_episode(make_policy(name), task_id, seed=0)
    assert new.score == old["score"]
    assert new.success == old["success"]


def test_unknown_policy_is_rejected():
    with pytest.raises(ValueError, match="Unknown policy"):
        make_policy("nope")


def test_registry_keeps_a_keyerror_raised_inside_a_factory(monkeypatch):
    from parkinsons_Motor.policies import registry

    def broken_factory():
        raise KeyError("missing_setting")

    monkeypatch.setitem(registry.POLICY_FACTORIES, "broken", broken_factory)
    with pytest.raises(KeyError, match="missing_setting"):
        make_policy("broken")


def test_registry_unknown_name_still_lists_the_available_policies():
    with pytest.raises(ValueError, match=r"Unknown policy 'nope'\. Available: .*'heuristic'"):
        make_policy("nope")


def test_registry_factory_still_builds_a_working_policy():
    policy = make_policy("pid")
    assert isinstance(policy, Policy)
    assert policy.name == "pid"


def test_stateful_policies_are_fresh_per_call():
    assert make_policy("heuristic") is not make_policy("heuristic")
    assert make_policy("pid") is not make_policy("pid")


def test_heuristic_moves_at_most_0_3_ma_per_step():
    from parkinsons_Motor.server.parkinsons_Motor_environment import ParkinsonsMotorEnvironment

    env, policy = ParkinsonsMotorEnvironment(), make_policy("heuristic")
    obs = env.reset(task_id="medium", seed=3)
    policy.reset("medium", 3)
    amps = []
    while not obs.done:
        action = policy.act(obs)
        amps.append(action.dbs_amplitude)
        obs = env.step(action)
    assert max(abs(b - a) for a, b in itertools.pairwise(amps)) <= 0.3 + 1e-9


def test_pid_moves_at_most_0_15_ma_per_step_and_resets_cleanly():
    from parkinsons_Motor.server.parkinsons_Motor_environment import ParkinsonsMotorEnvironment

    env, policy = ParkinsonsMotorEnvironment(), make_policy("pid")
    obs = env.reset(task_id="hard", seed=0)
    policy.reset("hard", 0)
    amps = []
    while not obs.done:
        action = policy.act(obs)
        amps.append(action.dbs_amplitude)
        obs = env.step(action)
    assert max(abs(b - a) for a, b in itertools.pairwise(amps)) <= 0.15 + 1e-9

    # Running again after reset() reproduces the exact same score.
    first = run_episode(policy, "medium", seed=1)
    second = run_episode(policy, "medium", seed=1)
    assert first.score == second.score


class _RecordingPolicy:
    """A stateful-controller stand-in that records every call it receives (#486)."""

    name = "recording"
    privileged = False

    def __init__(self, calls):
        self.calls = calls

    def reset(self, task_id, seed):
        self.calls.append(("reset", task_id, seed))

    def act(self, obs):
        self.calls.append(("act",))
        return {"action": "hold"}


class _Step:
    def __init__(self, done, reward):
        self.done = done
        self.reward = reward
        self.metadata = {"patient_profile_id": "p-1"}
        self.grader_score = 1.0 if done else 0.0
        self.episode_success = bool(done)


class _Episode:
    """A two-step stub environment: no calibration files, no model inference."""

    def __init__(self, steps=2):
        self.steps = steps
        self.seen = 0

    def reset(self, *, task_id, seed, patient_profile_id=None):
        self.seen = 0
        return _Step(False, 0.0)

    def step(self, action):
        self.seen += 1
        return _Step(self.seen >= self.steps, 1.0)


def test_run_episode_resets_the_policy_once_before_the_first_action():
    calls = []
    result = run_episode(
        _RecordingPolicy(calls), "easy", seed=3, patient_profile_id="p-1", env=_Episode()
    )

    assert result.n_steps == 2
    assert calls == [("reset", "easy", 3), ("act",), ("act",)]


def test_a_second_run_resets_the_policy_again_before_its_first_action():
    calls = []
    policy = _RecordingPolicy(calls)

    run_episode(policy, "easy", seed=0, env=_Episode())
    calls.append(("---",))
    run_episode(policy, "hard", seed=1, env=_Episode())

    assert calls == [
        ("reset", "easy", 0),
        ("act",),
        ("act",),
        ("---",),
        ("reset", "hard", 1),
        ("act",),
        ("act",),
    ]


# Issue #425: test constant-policy gain and clipping without running an episode.


@pytest.mark.parametrize(
    ("target", "gain", "expected"),
    [
        (0.0, 1.0, 0.0),  # Zero
        (0.5, 1.0, 0.5),  # Interior value
        (-1.0, 1.0, -1.0),  # Exact lower boundary
        (1.0, 1.0, 1.0),  # Exact upper boundary
        (0.75, 2.0, 1.0),  # Clip above +1
        (-0.75, 2.0, -1.0),  # Clip below -1
    ],
)
def test_constant_policy_gain_and_clipping(target, gain, expected):
    policy = constant_policy(amp=2.0, pw=0.10, gain=gain)

    obs = SimpleNamespace(target_output=target)
    action = policy(obs)

    assert action.motor_command == expected
    assert action.dbs_amplitude == 2.0
    assert action.dbs_pulse_width == 0.10


def test_constant_policy_uses_default_gain():
    policy = constant_policy(amp=1.5, pw=0.08)

    obs = SimpleNamespace(target_output=0.4)
    action = policy(obs)

    assert action.motor_command == 0.4
    assert action.dbs_amplitude == 1.5
    assert action.dbs_pulse_width == 0.08


def test_constant_policies_keep_independent_settings():
    policy_one = constant_policy(amp=1.0, pw=0.08, gain=2.0)
    policy_two = constant_policy(amp=3.0, pw=0.15, gain=0.5)

    obs = SimpleNamespace(target_output=0.4)

    action_one = policy_one(obs)
    action_two = policy_two(obs)

    assert action_one.motor_command == 0.8
    assert action_one.dbs_amplitude == 1.0
    assert action_one.dbs_pulse_width == 0.08

    assert action_two.motor_command == 0.2
    assert action_two.dbs_amplitude == 3.0
    assert action_two.dbs_pulse_width == 0.15
