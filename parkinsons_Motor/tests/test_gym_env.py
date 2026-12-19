"""The Gymnasium wrapper matches the environment it wraps and hides privileged state."""

import warnings
from types import SimpleNamespace

import numpy as np
import pytest

gym = pytest.importorskip("gymnasium")
from gymnasium.utils.env_checker import check_env  # noqa: E402

from parkinsons_Motor import gym_env  # noqa: E402
from parkinsons_Motor.policies import make_policy, run_episode  # noqa: E402
from parkinsons_Motor.tasks.registry import TASK_REGISTRY, get_task  # noqa: E402

TASKS = sorted({t.task_id for t in TASK_REGISTRY.values()})


@pytest.mark.parametrize("task_id", TASKS)
def test_every_task_is_registered_and_passes_the_gymnasium_checker(task_id):
    env = gym.make(f"MotorAssist/{task_id}-v0", rescale_actions=True)
    # The observations are unbounded by design (docs/RL.md); the checker only advises on it.
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*Box observation space (minimum|maximum).*")
        check_env(env.unwrapped, skip_render_check=True)


@pytest.mark.parametrize("task_id", ["easy", "medium", "hard"])
def test_random_episode_stays_finite_and_has_the_task_length(task_id):
    env = gym_env.MotorAssistGymEnv(task_id)
    env.action_space.seed(0)
    obs, info = env.reset(seed=0)
    profile_id = info["patient_profile_id"]
    assert isinstance(profile_id, str)
    assert profile_id in get_task(task_id).patient_profile_ids
    steps, terminated = 0, False
    while not terminated:
        obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
        assert info["patient_profile_id"] == profile_id
        assert env.observation_space.contains(obs) and np.isfinite(obs).all()
        assert np.isfinite(reward) and not truncated
        steps += 1
    assert steps == TASK_REGISTRY[task_id].n_steps
    assert obs[-1] == 1.0 and 0.0 <= info["grader_score"] <= 1.0


def _wrapper_rollout(policy_name, task_id, seed, reward_mode="dense"):
    policy = make_policy(policy_name)
    env = gym_env.MotorAssistGymEnv(task_id, reward_mode=reward_mode)
    env.reset(seed=seed)
    policy.reset(task_id, seed)
    obs, rewards, terminated = env._env._last_obs_for_test, [], False
    while not terminated:
        action = policy.act(obs)
        vec = [
            action.motor_command,
            action.dbs_amplitude,
            action.dbs_pulse_width,
            action.dbs_frequency,
        ]
        _, reward, terminated, _, info = env.step(np.asarray(vec, dtype=np.float32))
        obs = env._env._last_obs_for_test
        rewards.append(reward)
    return rewards, info


@pytest.fixture(autouse=True)
def _expose_last_observation(monkeypatch):
    """Let the parity test drive a scripted policy, which needs the full observation object."""
    reset, step = (
        gym_env.ParkinsonsMotorEnvironment.reset,
        gym_env.ParkinsonsMotorEnvironment.step,
    )

    def keep(fn):
        def wrapped(self, *args, **kwargs):
            self._last_obs_for_test = fn(self, *args, **kwargs)
            return self._last_obs_for_test

        return wrapped

    monkeypatch.setattr(gym_env.ParkinsonsMotorEnvironment, "reset", keep(reset))
    monkeypatch.setattr(gym_env.ParkinsonsMotorEnvironment, "step", keep(step))


@pytest.mark.parametrize("task_id", ["easy", "hard"])
def test_wrapper_reproduces_run_episode(task_id):
    expected = run_episode(make_policy("heuristic"), task_id, seed=3)
    rewards, info = _wrapper_rollout("heuristic", task_id, 3)
    assert sum(rewards) == pytest.approx(expected.total_reward, abs=1e-6)
    assert info["grader_score"] == pytest.approx(expected.score, abs=1e-6)


def test_reward_modes():
    dense, info = _wrapper_rollout("const_mid", "easy", 1, "dense")
    terminal, _ = _wrapper_rollout("const_mid", "easy", 1, "terminal")
    both, _ = _wrapper_rollout("const_mid", "easy", 1, "dense+terminal")
    assert terminal[:-1] == [0.0] * (len(terminal) - 1)
    assert terminal[-1] == pytest.approx(info["grader_score"])
    assert both == pytest.approx([*dense[:-1], dense[-1] + info["grader_score"]])


def test_observation_ignores_the_hidden_ground_truth():
    env = gym_env.MotorAssistGymEnv("easy")
    env.reset(seed=0)
    obs = env._env._last_obs_for_test
    before = gym_env.encode_observation(obs, 0, 36)
    obs.metadata["ground_truth_dbs_ma"] = 99.0
    assert np.array_equal(before, gym_env.encode_observation(obs, 0, 36))
    assert (
        "metadata" not in gym_env.OBS_FIELDS and "event_schedule_summary" not in gym_env.OBS_FIELDS
    )


def test_synthetic_observation_order_scaling_and_progress():
    # The expected vector is written out by hand (it is not derived from gym_env.OBS_FIELDS).
    # The observation vector order is an intentional interface contract: changing it is an
    # interface change, so this test must be reviewed/updated when the order changes.
    obs = SimpleNamespace(
        beta_arv=0.1,
        tremor_arv=0.2,
        semg_arv=0.3,
        force_amplitude=50000.0,
        force_preserved=0.4,
        disease_severity=0.55,
        beta_suppression=0.6,
        beta_trend=0.65,
        tremor_trend=0.7,
        side_effect_rate=0.75,
        target_output=0.8,
        effective_motor_output=0.85,
        task_error=0.9,
        tracking_accuracy=0.95,
        dbs_amplitude_ma=1.0,
        dbs_pulse_width_ms=1.1,
        dbs_entrainment=1.2,
        recent_dbs_avg_ma=1.3,
        recent_dbs_avg_pw_ms=1.4,
        side_effect_load=1.5,
        action_smoothness_cost=1.6,
        dbs_constraint_violation=1.7,
        gamma_arv=1.8,
        medication_phase=1.9,
        battery_drain_rate=2.0,
        stim_washout=2.1,
    )
    # The expected scaled field values, in the documented observation order (26 fields, then
    # progress). force_amplitude is divided by 1e5, so 50000 becomes 0.5.
    expected_fields = [
        0.1,
        0.2,
        0.3,
        0.5,
        0.4,
        0.55,
        0.6,
        0.65,
        0.7,
        0.75,
        0.8,
        0.85,
        0.9,
        0.95,
        1.0,
        1.1,
        1.2,
        1.3,
        1.4,
        1.5,
        1.6,
        1.7,
        1.8,
        1.9,
        2.0,
        2.1,
    ]
    for step, n_steps, progress in ((0, 4, 0.0), (2, 4, 0.5), (4, 4, 1.0)):
        vector = gym_env.encode_observation(obs, step, n_steps)
        assert vector.shape == (27,)
        assert vector.dtype == np.float32
        expected = np.array([*expected_fields, progress], dtype=np.float32)
        assert np.allclose(vector, expected)
        # force_amplitude (the fourth field) is 50000 / 1e5 = 0.5; the other fields keep their
        # values, and progress is step / n_steps (0.0, 0.5, and 1.0 at start, midpoint, end).
        assert vector[3] == pytest.approx(0.5)
        assert vector[4] == pytest.approx(obs.force_preserved)
        assert vector[-1] == pytest.approx(progress)


def test_rescaled_actions_map_onto_the_bounds():
    low = gym_env.to_action(-np.ones(4), rescaled=True)
    high = gym_env.to_action(np.ones(4), rescaled=True)
    assert (low.motor_command, low.dbs_amplitude, low.dbs_pulse_width, low.dbs_frequency) == (
        pytest.approx(-1.0),
        pytest.approx(0.0),
        pytest.approx(0.06),
        pytest.approx(60.0),
    )
    assert (high.dbs_amplitude, high.dbs_frequency) == (pytest.approx(5.0), pytest.approx(185.0))
    out_of_range = gym_env.to_action(np.array([9.0, -3.0, 1.0, 1000.0]))
    assert out_of_range.dbs_amplitude == 0.0 and out_of_range.dbs_frequency == 185.0


# Each of these used to be accepted silently or to fail with a message about NumPy or pydantic and not
# about the action. The first two are the dangerous ones: broadcasting turned them into four controls.
MALFORMED_ACTIONS = {
    "scalar": (0.5, ValueError, "shape"),
    "one element": ([0.5], ValueError, "shape"),
    "too short": ([0.1, 0.2], ValueError, "shape"),
    "too long": ([0.1] * 5, ValueError, "shape"),
    "empty": ([], ValueError, "shape"),
    "nested": ([[0.1, 0.2], [0.3, 0.4]], ValueError, "shape"),
    "column": ([[0.1], [0.1], [0.1], [0.1]], ValueError, "shape"),
    "nan": ([0.1, float("nan"), 0.1, 0.1], ValueError, "finite"),
    "inf": ([0.1, 0.1, 0.1, float("inf")], ValueError, "finite"),
    "negative inf": ([float("-inf"), 0.1, 0.1, 0.1], ValueError, "finite"),
    "complex": ([1 + 1j] * 4, TypeError, "real numbers"),
    "text": ("abcd", TypeError, "real numbers"),
    "none": (None, TypeError, "real numbers"),
}


@pytest.mark.parametrize("name", MALFORMED_ACTIONS)
@pytest.mark.parametrize("rescaled", [False, True])
def test_malformed_actions_are_rejected_with_a_message_about_the_action(name, rescaled):
    action, error, hint = MALFORMED_ACTIONS[name]
    with pytest.raises(error, match=hint):
        gym_env.to_action(action, rescaled=rescaled)


@pytest.mark.parametrize(
    "action",
    [
        [0.1, 0.5, 0.1, 100.0],
        (0.1, 0.5, 0.1, 100.0),
        np.array([0.1, 0.5, 0.1, 100.0], dtype=np.float32),
        np.array([0, 1, 0, 100]),
        [9.0, -3.0, 1.0, 1000.0],
    ],
    ids=["list", "tuple", "float32 array", "int array", "finite but out of range"],
)
def test_valid_actions_still_convert_and_finite_out_of_range_values_are_clipped(action):
    converted = gym_env.to_action(action)
    assert -1.0 <= converted.motor_command <= 1.0
    assert 0.0 <= converted.dbs_amplitude <= 5.0
    assert 0.06 <= converted.dbs_pulse_width <= 0.20
    assert 60.0 <= converted.dbs_frequency <= 185.0


@pytest.mark.parametrize("name", ["scalar", "too short", "nested", "nan", "inf"])
def test_a_rejected_action_does_not_advance_the_episode(name):
    """step() must fail before it reaches the environment, so the next valid step is unaffected."""
    bad = MALFORMED_ACTIONS[name][0]
    good = np.zeros(4, dtype=np.float32)
    touched, untouched = gym_env.MotorAssistGymEnv("easy"), gym_env.MotorAssistGymEnv("easy")
    touched.reset(seed=3)
    untouched.reset(seed=3)
    with pytest.raises((ValueError, TypeError)):
        touched.step(bad)
    assert touched._step == untouched._step == 0
    for _ in range(3):
        obs_a, reward_a, *_ = touched.step(good)
        obs_b, reward_b, *_ = untouched.step(good)
        assert np.array_equal(obs_a, obs_b) and reward_a == reward_b


def test_unseeded_wrapper_is_reproducible_from_its_own_seed():
    a = gym_env.MotorAssistGymEnv("medium")
    b = gym_env.MotorAssistGymEnv("medium")
    a.reset(seed=7)
    b.reset(seed=7)
    first_a, _ = a.reset()
    first_b, _ = b.reset()
    assert np.array_equal(first_a, first_b)


def test_ansi_render_mode_passes_the_gymnasium_checker():
    env = gym.make("MotorAssist/easy-v0", render_mode="ansi", rescale_actions=True)
    assert env.unwrapped.render_mode == "ansi"
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*Box observation space (minimum|maximum).*")
        check_env(env.unwrapped)


def test_ansi_render_describes_the_last_step():
    env = gym_env.MotorAssistGymEnv("easy", render_mode="ansi")
    env.reset(seed=0)
    obs = env._env._last_obs_for_test
    assert env.render() == (
        f"step 0/36 | action - | beta {obs.beta_arv:.3f} | tremor {obs.tremor_arv:.3f} | "
        f"side_effect_load {obs.side_effect_load:.3f} | reward -"
    )

    _, reward, _, _, _ = env.step(np.array([0.1, 0.8, 0.10, 130.0]))
    obs = env._env._last_obs_for_test
    text = env.render()
    assert isinstance(text, str) and "\n" not in text
    assert text == (
        f"step 1/36 | amp 0.80 mA, pw 0.10 ms, freq 130 Hz | beta {obs.beta_arv:.3f} | "
        f"tremor {obs.tremor_arv:.3f} | side_effect_load {obs.side_effect_load:.3f} | "
        f"reward {reward:+.3f}"
    )


def test_render_shows_the_stimulation_the_environment_applied():
    env = gym_env.MotorAssistGymEnv("easy", render_mode="ansi")
    env.reset(seed=0)
    # The wrapper clips this to 5 mA / 0.20 ms / 60 Hz; easy's limits then clip it further.
    obs_vector, *_ = env.step(np.array([0.0, 9.0, 0.5, 20.0]))
    obs = env._env._last_obs_for_test
    amp, pw = obs.dbs_amplitude_ma, obs.dbs_pulse_width_ms
    assert amp < 5.0 and pw < 0.20
    assert obs_vector[gym_env.OBS_FIELDS.index("dbs_amplitude_ma")] == pytest.approx(amp)
    assert (
        f"amp {amp:.2f} mA, pw {pw:.2f} ms, freq 60 Hz (clipped from amp 5.00 mA, pw 0.20 ms)"
        in env.render()
    )


def test_render_omits_the_request_when_nothing_was_clipped():
    env = gym_env.MotorAssistGymEnv("easy", render_mode="ansi")
    env.reset(seed=0)
    env.step(np.array([0.1, 0.8, 0.10, 130.0]))
    assert "clipped" not in env.render()


def test_rendering_is_off_by_default():
    env = gym.make("MotorAssist/easy-v0")
    assert env.unwrapped.render_mode is None
    env.reset(seed=0)
    assert env.unwrapped.render() is None


def test_unknown_render_mode_is_rejected():
    with pytest.raises(ValueError, match="render_mode"):
        gym_env.MotorAssistGymEnv("easy", render_mode="human")


def test_reset_with_options_overrides_task_and_profile():
    """Per-reset override of task and patient profile is reflected in info and observation."""
    env = gym_env.MotorAssistGymEnv(task_id="easy", patient_profile_id="balanced")
    try:
        obs, info = env.reset(seed=42, options={"task_id": "hard", "patient_profile_id": "fragile"})
        assert info["task_id"] == "hard"
        assert info["patient_profile_id"] == "fragile"
        assert info["step"] == 0
        assert env._episode_task == "hard"
        assert env._n_steps == get_task("hard").n_steps
        assert obs[-1] == 0.0
        _, _, _, _, info = env.step(env.action_space.low)
        assert info["patient_profile_id"] == "fragile"
    finally:
        env.close()


def test_reset_without_options_returns_to_constructor_defaults():
    """Resetting without options returns to the constructor's task and profile, progress zero."""
    env = gym_env.MotorAssistGymEnv(task_id="easy", patient_profile_id="balanced")
    try:
        _, info = env.reset(seed=0)
        assert info["patient_profile_id"] == "balanced"
        _, info = env.reset(seed=0, options={"task_id": "hard", "patient_profile_id": "fragile"})
        assert info["patient_profile_id"] == "fragile"
        obs, info = env.reset(seed=0)
        assert info["task_id"] == "easy"
        assert info["patient_profile_id"] == "balanced"
        assert env._episode_task == "easy"
        assert env._n_steps == get_task("easy").n_steps
        # Progress should be zero after reset
        assert obs[-1] == 0.0
    finally:
        env.close()


def test_overridden_episode_step_count_matches_task():
    """Episode n_steps matches the selected task's registry values after reset with options."""
    env = gym_env.MotorAssistGymEnv(task_id="easy")
    try:
        obs, info = env.reset(seed=0, options={"task_id": "medium"})
        # Medium task has 60 steps; verify _n_steps was set correctly
        assert env._n_steps == get_task("medium").n_steps
        # Verify info reflects the overridden task
        assert info["task_id"] == "medium"
        # Verify progress starts at 0
        assert obs[-1] == 0.0
    finally:
        env.close()


def test_caller_options_dict_unchanged_and_cleanup():
    """Caller's options dictionary is unchanged after reset, and environment is closed in finally."""
    env = gym_env.MotorAssistGymEnv(task_id="easy")
    try:
        options = {"task_id": "hard", "patient_profile_id": "fragile"}
        # Pass options dict directly; wrapper should not mutate it
        _obs, info = env.reset(seed=0, options=options)
        # Options dict should be unchanged
        assert options == {"task_id": "hard", "patient_profile_id": "fragile"}
        # Info reflects the overridden task
        assert info["task_id"] == "hard"
    finally:
        env.close()
