"""A Gymnasium interface to MotorAssistEnv, for standard RL libraries (PPO, SAC, ...).

Install the ``rl`` extra (``uv sync --extra rl``), then::

    import gymnasium as gym
    import parkinsons_Motor.gym_env  # registers the MotorAssist/* ids

    env = gym.make("MotorAssist/medium-v0")
    obs, info = env.reset(seed=0)

The wrapper runs the environment in-process. Observations hold only what a deployable
controller could measure: the hidden ground truth in ``metadata`` (read only by oracle
baselines) and the event schedule, which reveals future events (#129), are left out.
Episodes have a fixed length per task, so ``truncated`` is always ``False``.
Pass ``render_mode="ansi"`` to get a one-line text summary of the last step from ``render()``.
"""

from __future__ import annotations

from typing import Any, ClassVar

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .core.models import ParkinsonsMotorAction, ParkinsonsMotorObservation
from .server.parkinsons_Motor_environment import ParkinsonsMotorEnvironment
from .tasks.registry import TASK_REGISTRY, get_task

# Order of the observation vector. ``progress`` (step / episode length) is appended last.
OBS_FIELDS: tuple[str, ...] = (
    "beta_arv",
    "tremor_arv",
    "semg_arv",
    "force_amplitude",
    "force_preserved",
    "disease_severity",
    "beta_suppression",
    "beta_trend",
    "tremor_trend",
    "side_effect_rate",
    "target_output",
    "effective_motor_output",
    "task_error",
    "tracking_accuracy",
    "dbs_amplitude_ma",
    "dbs_pulse_width_ms",
    "dbs_entrainment",
    "recent_dbs_avg_ma",
    "recent_dbs_avg_pw_ms",
    "side_effect_load",
    "action_smoothness_cost",
    "dbs_constraint_violation",
    "gamma_arv",
    "medication_phase",
    "battery_drain_rate",
    "stim_washout",
)
# Fixed divisors, so the scale doesn't depend on running statistics. force_amplitude is about
# 4e4 in the calibration data; every other field is already of order 1.
OBS_SCALE: dict[str, float] = {"force_amplitude": 1e5}

# (motor_command, dbs_amplitude mA, dbs_pulse_width ms, dbs_frequency Hz), as validated by
# ParkinsonsMotorAction.
# Clipping uses float64 bounds: float32(0.06) is just below 0.06 and fails validation.
ACTION_LOW = np.array([-1.0, 0.0, 0.06, 60.0])
ACTION_HIGH = np.array([1.0, 5.0, 0.20, 185.0])

REWARD_MODES = ("dense", "dense+terminal", "terminal")


def encode_observation(obs: Any, step: int, n_steps: int) -> np.ndarray:
    """The flat observation vector for an environment observation at ``step`` of ``n_steps``."""
    values = [float(getattr(obs, name)) / OBS_SCALE.get(name, 1.0) for name in OBS_FIELDS]
    values.append(step / n_steps)
    return np.asarray(values, dtype=np.float32)


def _checked_action_vector(vector: Any) -> np.ndarray:
    """The action as a float64 array of shape (4,), or an error that says what was wrong.

    Without this check NumPy broadcasting turns a scalar or one-element input into four equal
    controls, an infinity is clipped to the bound as if it were a valid request, and a complex
    number loses its imaginary part. Wrong shapes fail inside ``np.clip`` with a message that
    never mentions the action. Checking first also keeps a rejected action from reaching the
    environment, so it cannot advance the episode.
    """
    a = np.asarray(vector)
    if a.dtype.kind not in "biuf":
        raise TypeError(f"action must hold real numbers, got dtype {a.dtype} from {vector!r}")
    if a.shape != (4,):
        raise ValueError(
            f"action must have shape (4,) = (motor_command, dbs_amplitude, dbs_pulse_width, "
            f"dbs_frequency), got shape {a.shape}"
        )
    a = a.astype(np.float64)
    if not np.isfinite(a).all():
        raise ValueError(f"action components must be finite, got {a.tolist()}")
    return a


def to_action(vector: np.ndarray, *, rescaled: bool = False) -> ParkinsonsMotorAction:
    """Build an environment action, clipped into its bounds. ``rescaled`` maps [-1, 1]^4 first.

    The vector must have exactly four finite real components; anything else raises, so a
    malformed action is never silently turned into a different one. Finite values outside the
    bounds are still clipped.
    """
    a = _checked_action_vector(vector)
    if rescaled:
        a = ACTION_LOW + (np.clip(a, -1.0, 1.0) + 1.0) * 0.5 * (ACTION_HIGH - ACTION_LOW)
    a = np.clip(a, ACTION_LOW, ACTION_HIGH)
    return ParkinsonsMotorAction(
        motor_command=float(a[0]),
        dbs_amplitude=float(a[1]),
        dbs_pulse_width=float(a[2]),
        dbs_frequency=float(a[3]),
    )


class MotorAssistGymEnv(gym.Env):
    """MotorAssistEnv as a ``gymnasium.Env`` with a Box action and observation space.

    Args:
        task_id: Task to run; ``reset(options={"task_id": ...})`` overrides it per episode.
        reward_mode: ``"dense"`` returns the environment's per-step reward (what the released
            replay-GRPO adapter optimised); ``"dense+terminal"`` also adds the grader score on
            the last step; ``"terminal"`` returns only the grader score. The leaderboard ranks
            by the grader score.
        rescale_actions: Expose actions as [-1, 1]^4 and map them into the physical bounds.
        patient_profile_id: Patient profile; ``None`` keeps the environment's default.
        render_mode: ``"ansi"`` makes ``render()`` return a one-line text summary of the last
            step; ``None`` (the default) disables rendering.
    """

    # One environment step is a 20 ms control decision.
    metadata: ClassVar[dict[str, Any]] = {"render_modes": ["ansi"], "render_fps": 50}

    def __init__(
        self,
        task_id: str = "easy",
        *,
        reward_mode: str = "dense",
        rescale_actions: bool = False,
        patient_profile_id: str | None = None,
        render_mode: str | None = None,
    ) -> None:
        if reward_mode not in REWARD_MODES:
            raise ValueError(f"reward_mode must be one of {REWARD_MODES}, got {reward_mode!r}")
        if render_mode is not None and render_mode not in self.metadata["render_modes"]:
            raise ValueError(
                f"render_mode must be None or one of {self.metadata['render_modes']}, "
                f"got {render_mode!r}"
            )
        self.render_mode = render_mode
        self.task_id = get_task(task_id).task_id
        self.reward_mode = reward_mode
        self.rescale_actions = rescale_actions
        self.patient_profile_id = patient_profile_id
        self._env = ParkinsonsMotorEnvironment()
        self._episode_task = self.task_id
        self._n_steps = get_task(self.task_id).n_steps
        self._step = 0
        self._seed: int | None = None
        self._last_obs: Any = None
        self._last_action: ParkinsonsMotorAction | None = None
        self._last_reward: float | None = None
        if rescale_actions:
            self.action_space = spaces.Box(-1.0, 1.0, shape=(4,), dtype=np.float32)
        else:
            self.action_space = spaces.Box(
                ACTION_LOW.astype(np.float32), ACTION_HIGH.astype(np.float32), dtype=np.float32
            )
        self.observation_space = spaces.Box(
            -np.inf, np.inf, shape=(len(OBS_FIELDS) + 1,), dtype=np.float32
        )

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}
        task = get_task(options.get("task_id", self.task_id))
        self._episode_task, self._n_steps, self._step = task.task_id, task.n_steps, 0
        # The environment draws its own seed when none is given; draw it from the Gymnasium
        # generator so a seeded wrapper gives reproducible episodes.
        self._seed = int(self.np_random.integers(2**31)) if seed is None else int(seed)
        obs = self._env.reset(
            task_id=task.task_id,
            seed=self._seed,
            patient_profile_id=options.get("patient_profile_id", self.patient_profile_id),
        )
        self._last_obs, self._last_action, self._last_reward = obs, None, None
        return encode_observation(obs, 0, self._n_steps), self._info(obs)

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        env_action = to_action(action, rescaled=self.rescale_actions)
        obs = self._env.step(env_action)
        self._step += 1
        terminated = bool(obs.done)
        info = self._info(obs)
        grade = 0.0
        if terminated:
            grade = float(obs.grader_score)
            info.update(
                grader_score=grade,
                episode_success=bool(obs.episode_success),
                grader_components=dict(obs.grader_components),
            )
        # reward is Optional on the OpenEnv base type, but step() always sets it.
        dense = float(obs.reward or 0.0)
        reward = {
            "dense": dense,
            "dense+terminal": dense + grade,
            "terminal": grade,
        }[self.reward_mode]
        self._last_obs, self._last_action, self._last_reward = obs, env_action, reward
        return encode_observation(obs, self._step, self._n_steps), reward, terminated, False, info

    def render(self) -> str | None:
        """With ``render_mode="ansi"``, a one-line summary of the last step; otherwise ``None``.

        The line shows the step, the stimulation the environment applied, ``beta_arv``,
        ``tremor_arv``, ``side_effect_load`` and the last reward. Amplitude and pulse width are
        the observation's ``dbs_amplitude_ma`` and ``dbs_pulse_width_ms``, after the task and
        patient limits; when these differ from the requested action, the request is shown too.
        Right after ``reset()`` the action and reward are shown as ``-``.
        """
        if self.render_mode != "ansi":
            return None
        if self._last_obs is None:
            return "not reset yet: call reset() before render()"
        obs, action = self._last_obs, self._last_action
        if action is None:
            action_text = "action -"
        else:
            amp, pw = float(obs.dbs_amplitude_ma), float(obs.dbs_pulse_width_ms)
            # The environment clamps frequency to the same [60, 185] Hz as ACTION_LOW/HIGH, so
            # the wrapper-clipped request is the applied frequency.
            action_text = f"amp {amp:.2f} mA, pw {pw:.2f} ms, freq {action.dbs_frequency:.0f} Hz"
            if not (
                np.isclose(amp, action.dbs_amplitude) and np.isclose(pw, action.dbs_pulse_width)
            ):
                action_text += (
                    f" (clipped from amp {action.dbs_amplitude:.2f} mA, "
                    f"pw {action.dbs_pulse_width:.2f} ms)"
                )
        reward_text = "-" if self._last_reward is None else f"{self._last_reward:+.3f}"
        return (
            f"step {self._step}/{self._n_steps} | {action_text} | "
            f"beta {obs.beta_arv:.3f} | tremor {obs.tremor_arv:.3f} | "
            f"side_effect_load {obs.side_effect_load:.3f} | reward {reward_text}"
        )

    def _info(self, obs: ParkinsonsMotorObservation) -> dict[str, Any]:
        return {
            "task_id": self._episode_task,
            "patient_profile_id": str(obs.metadata["patient_profile_id"]),
            "seed": self._seed,
            "step": self._step,
        }


def _register() -> None:
    for task_id in {t.task_id for t in TASK_REGISTRY.values()}:
        env_id = f"MotorAssist/{task_id}-v0"
        if env_id not in gym.registry:
            gym.register(
                id=env_id,
                entry_point="parkinsons_Motor.gym_env:MotorAssistGymEnv",
                kwargs={"task_id": task_id},
            )


_register()
