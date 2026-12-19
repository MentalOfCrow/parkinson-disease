# Training with standard RL libraries

MotorAssistEnv ships a [Gymnasium](https://gymnasium.farama.org) interface, so PPO, SAC and other
standard algorithms can train on it without an LLM. It runs the environment in-process.

## Install

For running or training controllers, install from PyPI. The wheel bundles the calibration data,
so no repository clone or Git LFS setup is needed:

```bash
python -m pip install openenv-parkinsons-motor          # core environment, evaluator and server
python -m pip install "openenv-parkinsons-motor[rl]"    # or: also install Gymnasium for this page
```

Choose the `rl` extra to run the examples below. Use a source checkout only when editing the
project—for example, to register a new policy in `policies/registry.py` and submit it in a pull
request:

```bash
git lfs install
git clone https://github.com/VirusHacks/parkinson-disease.git
cd parkinson-disease
git lfs pull
cd parkinsons_Motor
uv sync --extra dev --extra rl
```

In a source checkout, run Python and installed commands through `uv run`.

## Use

```python
import gymnasium as gym
import parkinsons_Motor.gym_env  # registers MotorAssist/<task>-v0 for all 10 tasks

env = gym.make("MotorAssist/medium-v0", reward_mode="dense+terminal", rescale_actions=True)
obs, info = env.reset(seed=1000)
obs, reward, terminated, truncated, info = env.step(env.action_space.sample())
```

To run another task or patient profile in the same environment, pass it to `reset`:
`env.reset(seed=0, options={"task_id": "hard", "patient_profile_id": "fragile"})`.

Both `reset()` and every `step()` return the selected profile ID as a string in
`info["patient_profile_id"]`. If you leave the profile unspecified, this is the ID sampled
for the episode. A reset override applies to one episode only. The profile ID stays out
of the observation vector.

To print the state while debugging a policy, create the environment with
`gym.make("MotorAssist/easy-v0", render_mode="ansi")`: after each step, `env.render()` returns a line
with the stimulation the environment applied (and the request, if the task's limits clipped it),
such as `step 1/36 | amp 0.80 mA, pw 0.10 ms, freq 130 Hz | beta 0.708 | tremor 0.192 | side_effect_load 0.045 | reward +0.608`.

## Spaces

**Action:** `Box(4)`. The four parameters are motor command [-1, 1], amplitude [0, 5] mA, pulse
width [0.06, 0.20] ms and frequency [60, 185] Hz. Finite out-of-range values are clipped; an action that is not four finite real numbers
(a scalar, the wrong length, nested, `NaN` or infinite) raises before the episode advances. With
`rescale_actions=True` the space is [-1, 1]^4 and is mapped onto these bounds, which is what most
algorithms expect. Gymnasium's checker warns about the unscaled space, so use the rescaled one.

**Observation:** `Box(27)`, `float32`. These are the 26 numeric fields in `gym_env.OBS_FIELDS`,
then the episode progress (step / episode length). `force_amplitude` is divided by 1e5; the
other fields are already of order 1. See [STATE_ACTION_SPACE.md](./STATE_ACTION_SPACE.md) for
what each field means.

Some fields are left out on purpose:

| Left out | Why |
|---|---|
| `metadata` | Holds the hidden ground-truth amplitude, which only oracle baselines may read |
| `event_schedule_summary` | Reveals future clinical events ([#129](https://github.com/VirusHacks/parkinson-disease/issues/129)) |
| `active_events` | A list of strings, not a number; an encoding is a possible extension |
| `grader_score`, `episode_success`, `grader_components`, `reward`, `done` | Outputs of the step, not inputs |

## Episodes and reward

Episodes have a fixed length per task: easy 36 steps, medium 60, hard 150 (see
[TASKS.md](./TASKS.md)). `terminated` is `True` on the last step and `truncated` is always
`False`. The grader scores only the whole episode, so the score is available on the last step,
in `info["grader_score"]`.

| `reward_mode` | Reward |
|---|---|
| `"dense"` (default) | The environment's per-step reward. The released adapter was trained on this one-step signal ([MODEL.md](./MODEL.md)). |
| `"dense+terminal"` | The per-step reward plus the grader score on the last step |
| `"terminal"` | The grader score on the last step, 0 otherwise |

The [leaderboard](./LEADERBOARD.md) ranks by the grader score, not by the summed reward.

## Seeds

`reset(seed=s)` gives the same episode as `run_episode(policy, task, seed=s)` and the evaluator.
The leaderboard evaluates on seeds 0-9, so **train on other seeds** (for example 1000 and up) to
avoid fitting the evaluation episodes. Without a seed, the wrapper draws one from its own
generator, so a wrapper seeded once gives a reproducible sequence of episodes.

## Score registered controllers

The PyPI package also installs `motorassist-eval`. Use it to compare bundled controllers on the
leaderboard tasks and seeds:

```bash
motorassist-eval --policies heuristic pid --tasks easy medium hard --seeds 0-9
```

The command prints mean grader scores, 95% confidence intervals and success rates. A source
checkout can run the same command as `uv run motorassist-eval`. To make a new controller available
by name, register it in `policies/registry.py`; see
[EXTENDING.md](./EXTENDING.md#add-a-policy-and-put-it-on-the-leaderboard).

## Throughput

One environment runs a few thousand steps per second on a single CPU core, with no GPU.
`scripts/benchmark_speed.py` times episodes of random actions, both on `ParkinsonsMotorEnvironment`
directly and through the Gymnasium wrapper. The calibration is loaded before timing starts:

```bash
uv run --project parkinsons_Motor --extra rl python scripts/benchmark_speed.py --episodes 20
```

Measured on 2026-12-07 on a Windows 10 desktop with an Intel Core 10th-generation (Comet Lake)
CPU, Python 3.14 and numpy 2.4, 20 episodes per row:

| Task | Interface | Steps/s | Episodes/s |
|---|---|---:|---:|
| easy | `ParkinsonsMotorEnvironment` | 3,550 | 98.6 |
| easy | Gymnasium wrapper | 2,518 | 69.9 |
| medium | `ParkinsonsMotorEnvironment` | 3,891 | 64.9 |
| medium | Gymnasium wrapper | 3,634 | 60.6 |
| hard | `ParkinsonsMotorEnvironment` | 4,479 | 29.9 |
| hard | Gymnasium wrapper | 3,664 | 24.4 |

Treat these as orders of magnitude: repeated runs on the same machine differed by up to about 30%.
At about 3,000 steps/s, one million steps take roughly 6 minutes in one environment. The script
runs in about 15 seconds with `--episodes 20`.

## Before reporting a result

- **Easy is exploitable.** Six degenerate policies pass it
  ([REWARD_DESIGN.md §6](./REWARD_DESIGN.md)). Report medium and hard first.
- **The 1.2 mA cut-off.** A policy that settles at about 1.2 mA on easy can gain or lose a 0.14
  penalty from rounding ([#229](https://github.com/VirusHacks/parkinson-disease/issues/229)).
- Report the seeds, the reward mode, the number of environment steps and the wall-clock time.
