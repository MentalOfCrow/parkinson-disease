---
title: Parkinsons Motor Environment Server
emoji: 🧠
colorFrom: indigo
colorTo: pink
sdk: docker
pinned: true
app_port: 8000
base_path: /viewer
tags:
  - agent-environment
  - openenv
---

# MotorAssistEnv: Closed-Loop DBS Agent for Parkinson's Disease

An [OpenEnv](https://github.com/meta-pytorch/OpenEnv) reinforcement-learning environment in which an
agent acts as a closed-loop Deep Brain Stimulation (DBS) programmer: every 20 ms it reads beta and
tremor biomarkers and sets stimulation amplitude, pulse width and frequency, trading symptom relief
against side effects. Dynamics are calibrated to the Fleming et al. (2023) motor-network simulation;
ten tasks range from early stabilisation to post-surgical and medication-interaction scenarios.

> **Research simulator, not a medical device.** Do not use it, or policies trained in it, to
> program real devices or inform patient care.

Source code, documentation and issues: **[github.com/VirusHacks/parkinson-disease](https://github.com/VirusHacks/parkinson-disease)**.

## Endpoints

- `/viewer`: live 3D demo of an agent controlling stimulation
- `/docs`: interactive API documentation
- `/reset`, `/step`, `/state`, `/schema`, `/ws`: the OpenEnv HTTP and WebSocket API

## Using the Python client

```python
from parkinsons_Motor import ParkinsonsMotorAction, ParkinsonsMotorEnv

with ParkinsonsMotorEnv(base_url="https://virustechhacks-parkinsons-motor.hf.space").sync() as env:
    result = env.reset(task_id="medium", seed=0)
    print(f"Tremor ARV: {result.observation.tremor_arv:.3f}")

    action = ParkinsonsMotorAction(motor_command=0.4, dbs_amplitude=1.5, dbs_pulse_width=0.13)
    result = env.step(action)
    print(f"Force preserved: {result.observation.force_preserved:.3f}, reward: {result.reward:.3f}")
```

Use `base_url="http://localhost:8000"` for a local server (`cd parkinsons_Motor && uv run server`).

## Running an LLM agent

From a clone of the repository, put your credentials in a `.env` file at the repository root:

```env
OPENAI_API_KEY="sk-..."    # or HF_TOKEN=... for the Hugging Face router
OPENAI_MODEL=gpt-4o-mini   # optional
```

then run the agent on `easy`, `medium` and `hard` (change the tasks with `INFERENCE_TASKS`):

```bash
uv run --project parkinsons_Motor python scripts/run_local_inference.py
```

## Learn more

- [The clinical problem](https://github.com/VirusHacks/parkinson-disease/blob/main/docs/PROBLEM.md)
- [Tasks](https://github.com/VirusHacks/parkinson-disease/blob/main/docs/TASKS.md) and [state and action space](https://github.com/VirusHacks/parkinson-disease/blob/main/docs/STATE_ACTION_SPACE.md)
- [Limitations](https://github.com/VirusHacks/parkinson-disease/blob/main/docs/LIMITATIONS.md)
- [Contributing](https://github.com/VirusHacks/parkinson-disease/blob/main/CONTRIBUTING.md)

## Deploying your own Space

```bash
openenv push parkinsons_Motor --repo-id <your-namespace>/parkinsons_Motor
```
