# Extending MotorAssistEnv

How to add the three things contributors most often add: a **policy** (a controller to compare
on the leaderboard), a **patient profile** and a **task**. Read
[CONTRIBUTING.md](../CONTRIBUTING.md) first for setup and the pull-request checklist.

Paths below are relative to `parkinsons_Motor/`.

## Add a policy and put it on the leaderboard

A policy is anything with `name`, `privileged`, `reset(task_id, seed)` and `act(obs)`
(`policies/base.py`). For a stateless controller, wrap a function:

```python
# policies/scripted.py
from ..core.models import ParkinsonsMotorAction

def proportional_policy(obs):
    amp = min(2.0, 2.5 * obs.beta_arv)  # more stimulation when beta is high
    return ParkinsonsMotorAction(
        motor_command=max(-1.0, min(1.0, obs.target_output)),
        dbs_amplitude=amp,
        dbs_pulse_width=0.10,
        dbs_frequency=130.0,
    )
```

Register it by name in `policies/registry.py`:

```python
"proportional": lambda: FunctionPolicy(
    "proportional", proportional_policy, description="Amplitude proportional to beta ARV."
),
```

Policies that keep state between steps (a PID controller, a trained network) subclass or
implement the protocol directly; `HeuristicPolicy` in `policies/scripted.py` is an example.

**Rules:**
- A policy must not read `obs.metadata`. It holds the hidden ground truth. A policy that reads it
  is an oracle: set `privileged=True`, and the leaderboard marks it as one.
- Don't read `obs.event_schedule_summary` either: it reveals future events
  ([#129](https://github.com/VirusHacks/parkinson-disease/issues/129)).

**Evaluate it**, then regenerate the leaderboard. Every registered policy is included:

```bash
uv run python -m parkinsons_Motor.evaluation.evaluate --policies proportional heuristic --seeds 0-9
uv run python -m parkinsons_Motor.evaluation.leaderboard --rerun   # rewrites outputs/eval/baselines.* and docs/LEADERBOARD.md
uv run pytest tests/test_leaderboard.py tests/test_exploit_policies.py
```

Commit the regenerated files with the policy. Run the commands from a clean checkout, because
the results record the commit they came from.

**Leaderboard submission checklist:**
- [ ] Tune hyperparameters only on held-out seeds (e.g., `100-109`), never on leaderboard seeds `0-9`.
- [ ] Confirm the policy is non-privileged (`privileged=False`, and no reads of `obs.metadata` or `obs.event_schedule_summary`).
- [ ] Run `uv run python -m parkinsons_Motor.evaluation.leaderboard --rerun` from a clean checkout.
- [ ] Run `uv run pytest tests/test_policies.py tests/test_leaderboard.py tests/test_exploit_policies.py` from `parkinsons_Motor/`.

For a policy trained with an RL library, see [RL.md](./RL.md).

## Add a patient profile

Profiles scale the simulated patient's physiology: symptom levels, responsiveness to
stimulation, side-effect sensitivity, recovery and noise.

1. In `patient_profiles.py`, define a `PatientProfile` next to `PROFILE_BALANCED` and the others,
   and add it to `PROFILE_REGISTRY`. Every field is a multiplier on the balanced patient, so
   start from `PROFILE_BALANCED` and change only what the new patient differs in.
2. Say which tasks may draw it: add its id to `patient_profile_ids` in those tasks (see below).
   A profile that no task lists is only used when requested by id.
3. Cite the clinical source for each value you changed in the docstring, and add the profile to
   [TASKS.md](./TASKS.md), which lists each task's profiles and their amplitude scaling.
4. Run `uv run pytest tests/test_patient_profiles.py`.

## Add a task

A task is a `DBSTask` (`tasks/base.py`): episode length, amplitude and side-effect limits,
targets, success threshold, eligible patient profiles and an event profile.

1. **Define it** in a new module under `tasks/`, following `tasks/exercise_bout.py`: a module
   docstring with the clinical scenario and why it is hard, and a `get_<name>_task()` function.
2. **Register it** in `tasks/registry.py` (`TASK_REGISTRY`) and export it from
   `tasks/__init__.py`.
3. **Give it a grader.** Map the task id to a grader in `graders/dbs_graders.py`. Scenario tasks
   reuse `grade_scenario` with their own weights in `graders/scenario_graders.py`. Add
   task-specific failure rules to `graders/rules.py` only if the scenario needs them.
4. **Events.** If the task needs new clinical events, add an event profile in `core/events.py`
   and set `event_profile`.
5. **Manifest and docs.** Add the task to `openenv.yaml` (`tests/test_manifest.py` checks the
   difficulty and episode length against the registry) and to [TASKS.md](./TASKS.md).
6. **Check it can't be gamed.** Run the exploit policies against it:
   `uv run pytest tests/test_exploit_policies.py`. A task that a degenerate policy passes needs a
   stricter grader, or the result belongs in `KNOWN_PASSES` with an explanation.
7. **Golden scores.** The pinned scores cover every task in `openenv.yaml`, so regenerate them
   with `uv run python -m parkinsons_Motor.tests.golden` and say so in the pull request.

The Gymnasium interface registers every task in `TASK_REGISTRY` automatically, as
`MotorAssist/<task_id>-v0`.

## Inspect a saved trajectory

To inspect what a controller did step by step, you can plot a saved JSONL trajectory (for
example from `motorassist-eval --trajectories ...`) with
[`scripts/plot_trajectory.py`](../scripts/plot_trajectory.py). It loads one episode using
`DBSTrajectoryDataset.load_jsonl` and renders a two-panel figure against `step_index`
(20 ms/step):

- **Top panel:** `beta_arv` (13–30 Hz, normalized `[0, 1]`) and `tremor_arv` (3–8 Hz, normalized `[0, 1]`).
- **Bottom panel:** applied DBS amplitude (`dbs_amplitude_ma`, mA).

Install the `analysis` optional dependency extra from `parkinsons_Motor/`:

```bash
uv sync --extra analysis
```

Run the example offline from `parkinsons_Motor/`:

```bash
uv run python ../scripts/plot_trajectory.py
```

Without `--trajectory` or `--output`, the script generates a small synthetic/demo JSONL episode
in a temporary directory, loads it back, and writes the PNG only to that temporary directory so
the repository stays clean. Pass `--trajectory <path.jsonl> --output <plot.png>` (and optionally
`--index <n>`) to plot a specific saved episode. See
[STATE_ACTION_SPACE.md](./STATE_ACTION_SPACE.md) for signal definitions and
[TUTORIAL.md](./TUTORIAL.md) if you have not yet run your first controller.

## Changing existing dynamics, rewards or graders

That changes published numbers. Follow "Changes that affect results" in
[CONTRIBUTING.md](../CONTRIBUTING.md): give before-and-after scores, regenerate the golden
scores and the leaderboard, and note it in the CHANGELOG.
