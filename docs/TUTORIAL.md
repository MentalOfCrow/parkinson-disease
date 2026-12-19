# Tutorial: your first controller

This walkthrough takes about 10 minutes. You install the project, run one episode, write a simple
stimulation controller, score it on the standard seeds and compare it with the
[leaderboard](./LEADERBOARD.md). [EXTENDING.md](./EXTENDING.md) is the reference for each step;
this page shows the whole path once.

Every command below was run while writing this page. Your numbers should match, because
episodes are deterministic for a given task and seed.

## 1. Install

You need Python 3.11 or newer. If you only want to run the environment or its bundled
controllers, install from PyPI. The wheel includes the calibration data, so this path needs
neither a repository clone nor Git LFS:

```bash
python -m pip install openenv-parkinsons-motor          # core environment, evaluator and server
python -m pip install "openenv-parkinsons-motor[rl]"    # or: also install the Gymnasium interface
```

Choose one of those commands; the core install is enough for this tutorial. Use the `rl` extra
if you also want to train through Gymnasium as described in [RL.md](./RL.md).

### Source checkout for contributors

Use a source checkout instead if you plan to edit the project. In particular, section 3 changes
`policies/scripted.py` and `policies/registry.py`, so following it for a pull request requires the
repository, [uv](https://docs.astral.sh/uv/) and [Git LFS](https://git-lfs.com):

```bash
git lfs install
git clone https://github.com/VirusHacks/parkinson-disease.git
cd parkinson-disease
git lfs pull

cd parkinsons_Motor
uv sync --extra dev
```

Source-checkout commands below run from `parkinsons_Motor/` and use `uv run`. With a PyPI
installation, run `python` and the installed `motorassist-eval` command directly.

## 2. Run one episode

Save this as `first_episode.py` in `parkinsons_Motor/`:

```python
from parkinsons_Motor.core.models import ParkinsonsMotorAction
from parkinsons_Motor.policies import make_policy, run_episode
from parkinsons_Motor.server.parkinsons_Motor_environment import ParkinsonsMotorEnvironment

# One step by hand: reset, look at the observation, send one action.
env = ParkinsonsMotorEnvironment()
obs = env.reset(task_id="easy", seed=0)
print(f"beta {obs.beta_arv:.3f}  tremor {obs.tremor_arv:.3f}  target {obs.target_output:.2f}")

obs = env.step(ParkinsonsMotorAction(motor_command=obs.target_output, dbs_amplitude=0.8,
                                     dbs_pulse_width=0.10, dbs_frequency=130.0))
print(f"after 0.8 mA: beta {obs.beta_arv:.3f}  reward {obs.reward:.3f}  done {obs.done}")

# A whole episode with a scripted policy, graded at the end.
result = run_episode(make_policy("const_mid"), "easy", seed=0)
print(f"const_mid on easy, seed 0: score {result.score:.3f}, success {result.success}, "
      f"{result.n_steps} steps")
```

```bash
python first_episode.py          # PyPI installation
uv run python first_episode.py   # source checkout
```

```text
beta 0.854  tremor 0.076  target 0.10
after 0.8 mA: beta 0.708  reward 0.608  done False
const_mid on easy, seed 0: score 0.572, success True, 36 steps
```

What you are looking at:

- **`beta_arv`** is beta-band power in the basal ganglia, the main Parkinsonian biomarker. Higher
  is worse. One step at 0.8 mA already lowers it.
- **`tremor_arv`** is tremor amplitude, and **`target_output`** is the motor output the patient is
  trying to produce. Your `motor_command` should follow it.
- **`reward`** is the per-step signal. The **score** is the grader's verdict on the whole episode,
  available only at the end. The leaderboard ranks by score.

Every field is described in [STATE_ACTION_SPACE.md](./STATE_ACTION_SPACE.md).

## 3. Write a controller

A registered controller is a source contribution. PyPI-only users can experiment in a standalone
script, but need a source checkout before adding a named policy for evaluation or a pull request.

A simple idea: stimulate more when beta is high. Add this function to the end of
`policies/scripted.py`:

```python
def beta_proportional_policy(obs) -> ParkinsonsMotorAction:
    """More stimulation when beta power is high, capped at 2 mA."""
    return ParkinsonsMotorAction(
        motor_command=max(-1.0, min(1.0, obs.target_output)),
        dbs_amplitude=min(2.0, 2.5 * obs.beta_arv),
        dbs_pulse_width=0.10,
        dbs_frequency=130.0,
    )
```

Then register it by name in `policies/registry.py`. Import it with the other scripted policies,
and add an entry to `POLICY_FACTORIES`:

```python
from .scripted import (
    beta_proportional_policy,
    # ... the existing imports
)

POLICY_FACTORIES: dict[str, Callable[[], Policy]] = {
    # ... the existing policies
    "beta_proportional": lambda: FunctionPolicy(
        "beta_proportional",
        beta_proportional_policy,
        description="Amplitude proportional to beta ARV, capped at 2 mA.",
    ),
}
```

The policy reads only what a real device could measure. Don't read `obs.metadata` (hidden ground
truth) or `obs.event_schedule_summary` (future events); see [EXTENDING.md](./EXTENDING.md#add-a-policy-and-put-it-on-the-leaderboard).

## 4. Score it on seeds 0-9

The PyPI package installs `motorassist-eval`. You can immediately score bundled policies on the
leaderboard's seeds 0-9 for easy, medium and hard:

```bash
motorassist-eval --policies const_mid heuristic --tasks easy medium hard --seeds 0-9
```

Run `motorassist-eval --list-profiles` to see the IDs accepted by `--patient-profile`
without running an evaluation.

After registering `beta_proportional` in a source checkout, run it next to the `heuristic`
baseline with the same command through the project environment:

```bash
uv run motorassist-eval --policies beta_proportional heuristic --tasks easy medium hard --seeds 0-9
```

```text
Seeds: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9]. Mean score [95% CI], success rate.

| Policy | easy | medium | hard |
|---|---|---|---|
| beta_proportional | 0.585 [0.577, 0.593], 100% | 0.308 [0.263, 0.354], 0% | 0.097 [0.078, 0.116], 0% |
| heuristic | 0.721 [0.690, 0.751], 100% | 0.490 [0.468, 0.511], 10% | 0.238 [0.200, 0.276], 0% |
```

This takes about 20 seconds. Each cell is the mean grader score over the 10 seeds, its 95%
confidence interval, and the share of seeds that passed the task's success threshold
(easy 0.55, medium 0.52, hard 0.42). If you pass `--out outputs/eval/baselines` to save per-episode rows to CSV, see [EVALUATOR_CSV_RECIPE.md](./EVALUATOR_CSV_RECIPE.md) for a standard-library script to summarize results by `(policy, task_id)`.

## 5. Compare with the leaderboard

On the [leaderboard](./LEADERBOARD.md), `beta_proportional` sits just above `const_mid`. That
policy holds 0.8 mA and scores 0.576 / 0.262 / 0.086. It is well below `heuristic`
(0.721 / 0.490 / 0.238), and no scripted policy passes hard.

**Why easy is easy.** Easy is the smoke test: a calm, responsive patient for 36 steps
([TASKS.md](./TASKS.md)). Holding a sensible constant dose already clears its 0.55 threshold,
which is why `const_mid` and `beta_proportional` both pass it on every seed. Several shortcut
policies pass it too, such as ignoring the motor command or stimulating at 185 Hz
([REWARD_DESIGN.md §6](./REWARD_DESIGN.md#6-what-shortcuts-could-an-adversarial-agent-try-and-what-blocks-each)).
So **a pass on easy says little about control quality. Judge a controller by medium and hard.**

**Why your controller loses on medium and hard.** It reacts to beta only. Medium and hard bring
harder patients and clinical events: a second deterioration wave and dyskinesia pressure on medium,
overlapping crises over 150 steps on hard ([TASKS.md](./TASKS.md)). `heuristic` also watches
tremor and backs off as `side_effect_load` rises. Things to try next:

- read `obs.side_effect_load` and lower the amplitude as it rises;
- respond to `obs.tremor_arv` as well as beta;
- keep state between steps, such as a smoothed amplitude, by implementing the policy protocol
  directly, as `HeuristicPolicy` in `policies/scripted.py` does.

When you have a controller worth sharing, follow
[EXTENDING.md](./EXTENDING.md#add-a-policy-and-put-it-on-the-leaderboard) to regenerate the
leaderboard, then open a pull request. For neural-network policies, see
[RL.md](./RL.md).
