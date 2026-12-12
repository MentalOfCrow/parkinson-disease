---
title: parkinsons-Motor
emoji: 🧠
colorFrom: purple
colorTo: blue
sdk: docker
app_port: 8000
pinned: true
license: mit
tags:
  - agent-environment
  - openenv
  - rlvr
  - rlve
  - grpo
  - trl
  - unsloth
  - parkinson
  - dbs
  - reinforcement-learning
  - medical-ai
  - neurostimulation
short_description: RL environment for adaptive closed-loop Deep Brain Stimulation control
---

# MotorAssistEnv

![MotorAssistEnv — Closed-Loop Deep Brain Stimulation RL Benchmark for Parkinson's Disease](./docs/images/social-preview.jpg)

> An OpenEnv reinforcement-learning environment for adaptive, closed-loop Deep Brain Stimulation in Parkinson's disease.

[![CI](https://github.com/VirusHacks/parkinson-disease/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/VirusHacks/parkinson-disease/actions/workflows/ci.yml) [![PyPI](https://img.shields.io/pypi/v/openenv-parkinsons-motor?label=PyPI)](https://pypi.org/project/openenv-parkinsons-Motor/) [![PyPI Downloads](https://img.shields.io/pypi/dm/openenv-parkinsons-motor?label=PyPI%20downloads)](https://pepy.tech/projects/openenv-parkinsons-motor) [![OpenSSF Scorecard](https://api.scorecard.dev/projects/github.com/VirusHacks/parkinson-disease/badge)](https://scorecard.dev/viewer/?uri=github.com/VirusHacks/parkinson-disease) [![Open Source Helpers](https://www.codetriage.com/virushacks/parkinson-disease/badges/users.svg)](https://www.codetriage.com/virushacks/parkinson-disease) [![Docs](https://img.shields.io/badge/docs-site-blue)](https://virushacks.github.io/parkinson-disease/) [![HF Space](https://img.shields.io/badge/HuggingFace-Space-blue)](https://huggingface.co/spaces/virustechhacks/parkinsons_Motor) [![Model](https://img.shields.io/badge/HuggingFace-Model-orange)](https://huggingface.co/virustechhacks/dbs-grpo-qwen3-4b) [![WandB](https://img.shields.io/badge/WandB-Training_Logs-yellow)](https://wandb.ai/daksh-jain24-spit/parkinsons-motor-env) [![YouTube](https://img.shields.io/badge/YouTube-Demo-red)](https://youtu.be/ocF6SzPHexE) [![OpenEnv](https://img.shields.io/badge/OpenEnv-Compatible-green)](https://github.com/meta-pytorch/OpenEnv) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

[Intended use](#intended-use-and-medical-disclaimer) · [Installation](#installation) · [The Problem](#the-problem) · [What This Is](#what-this-is) · [How It Works](#how-it-works) · [Tasks](#tasks) · [Training](#training) · [Results](#results) · [Quick Start](#quick-start) · [Docs](#docs) · [Cite](#how-to-cite)

---

## Links

| Artifact | URL |
| :--- | :--- |
| 🟢 Live HF Space (env server) | [huggingface.co/spaces/virustechhacks/parkinsons_Motor](https://huggingface.co/spaces/virustechhacks/parkinsons_Motor) |
| 🤖 Trained LoRA model | [huggingface.co/virustechhacks/dbs-grpo-qwen3-4b](https://huggingface.co/virustechhacks/dbs-grpo-qwen3-4b) |
| 🎬 Demo video (YouTube) | [youtu.be/ocF6SzPHexE](https://youtu.be/ocF6SzPHexE) |
| 📓 Training notebook (Google Colab) | [Open in Colab](https://colab.research.google.com/drive/1zJTiyyTcD_BahARPGa_2xlzH9MGCb8ye?usp=sharing) |
| 📈 Training logs (WandB) | [wandb.ai/daksh-jain24-spit/parkinsons-motor-env](https://wandb.ai/daksh-jain24-spit/parkinsons-motor-env) |
| 💻 GitHub source | [github.com/VirusHacks/parkinson-disease](https://github.com/VirusHacks/parkinson-disease/) |
| 📝 Blog post | [BLOG.md](./docs/BLOG.md) |
| 🏆 Leaderboard (every committed result) | [LEADERBOARD.md](./docs/LEADERBOARD.md) |
| 📊 Full results & training narrative | [RESULTS.md](./docs/RESULTS.md) |
| 🔬 Reward design + exploit-block audit | [REWARD_DESIGN.md](./docs/REWARD_DESIGN.md) |
| 🚀 5-min CPU starter (Gymnasium) | [notebooks/quickstart_gym_controller.ipynb](./notebooks/quickstart_gym_controller.ipynb) |
| 🧩 Project & capstone ideas | [PROJECT_IDEAS.md](./docs/PROJECT_IDEAS.md) |

> **🏆 Open Leaderboard Challenge — Beat `hard` (≥ 0.42):** No deployable controller on the [leaderboard](./docs/LEADERBOARD.md) has any recorded `hard` episode success (recorded `hard` pass rate 0.0 over 86 episodes; the highest recorded `hard` mean is `0.346`, threshold `0.42`). Train an RL agent (PPO/SAC), build a classical controller (PID/MPC), or fine-tune an LLM — then open a PR via [EXTENDING.md](./docs/EXTENDING.md#add-a-policy-and-put-it-on-the-leaderboard) or share your experiment in [Show and tell](https://github.com/VirusHacks/parkinson-disease/discussions/258).

## Intended use and medical disclaimer

MotorAssistEnv is a **research simulator** for developing and benchmarking control policies. It is **not a medical device** and has not been clinically validated.

- Do not use its outputs, or any policy trained in it, to program, adjust or advise on real DBS devices or patient care.
- Its patient dynamics are a simplified model calibrated to one published simulation (Fleming et al., 2023), not to patient data. Good scores here do not imply safety or efficacy in people.
- Clinical parameter ranges and terminology are included for realism and do not constitute clinical guidance.

## The Problem

Parkinson's disease disrupts the brain signals responsible for movement, leading to tremors, stiffness, and slowed motor control. Deep Brain Stimulation can reduce these symptoms - but tuning stimulation parameters today is still a difficult, manual trial-and-error process.

A neurologist sets amplitude, frequency, and pulse width once, and the device runs at those fixed settings for months. Meanwhile, the patient's brain changes every single day. Medication wears off. Stress spikes oscillations. Exercise shifts the baseline. The device doesn't know any of this. It just keeps firing.

**The gap between visits is where patients suffer.**

Adaptive DBS - where the device reads biomarkers and adjusts stimulation in real time - is where the field is heading. Clinical trials have already shown it reduces side effects and improves motor outcomes. What's missing is the *policy*: a controller intelligent enough to do the adapting continuously, not just on the day of the clinic visit.

To our knowledge, training a language model to be that controller had not been tried before.

---

## What This Is

**MotorAssistEnv** is a scientifically grounded reinforcement learning environment for training AI agents to optimize Parkinson's treatment automatically.

At its core, it simulates the brain's Parkinsonian motor circuitry - including the Subthalamic Nucleus, where abnormal neural activity is strongly linked to motor symptoms - and models how Deep Brain Stimulation interacts with this circuit in real time.

Through the OpenEnv interface, DBS parameters - amplitude, pulse width, and frequency - become the agent's action space. Each action updates the patient's neural and motor state, creating a true closed-loop control environment. The environment is calibrated against **Fleming et al. (2023)**, a peer-reviewed Hodgkin-Huxley simulation of 400 neurons published in the *Journal of Neural Engineering*. This is not a proxy. The numbers are real.

To make this physically grounded, the environment integrates **Meta's MyoSuite biomechanical simulation framework**, allowing neural activity to directly drive anatomically accurate musculoskeletal movement. The agent is not learning on abstract numbers alone - it is learning through realistic body dynamics. As Parkinsonian activity increases, the model develops visible tremor and slower movement. As stimulation improves, the body regains smoother and stronger motor control.

The agent receives rich observations - tremor severity, beta activity, movement force, tracking quality, side-effect estimates - then learns policies that maximize symptom relief while minimizing adverse effects. By combining neuroscience simulation, real biomechanical feedback, and reinforcement learning, MotorAssistEnv creates a high-fidelity digital patient environment that brings AI training significantly closer to real-world therapeutic deployment.

**This is the first RL benchmark for adaptive closed-loop DBS control with language models - and a direct step toward adaptive, personalized, and autonomous neurostimulation systems for the future of Parkinson's care.**

---

## How It Works

One step = one 20 ms DBS cycle, the same cadence as real hardware. The agent and the patient's brain run in a continuous closed loop - sense, decide, stimulate, repeat.

```
  ┌─────────────────────────────────────────────────────────────────┐
  │                    CLOSED-LOOP CONTROL CYCLE                    │
  │                       (every 20 ms)                             │
  └─────────────────────────────────────────────────────────────────┘

  ┌──────────────────────────────────────┐
  │         Patient Brain State          │  ← noisy sensor reading
  │                                      │    (what the DBS device sees)
  │  beta_arv    ← suppress this         │
  │  tremor_arv  ← suppress this         │
  │  force       ← protect this          │
  │  side_effect ← don't exceed budget   │
  │  beta_trend  ← getting better/worse? │
  │  + 25 more fields                    │
  └─────────────────┬────────────────────┘
                    │  observe
                    ▼
  ┌──────────────────────────────────────┐
  │     Agent  (Qwen3-4B + LoRA)         │
  │     trained with GRPO                │
  └─────────────────┬────────────────────┘
                    │  decide
                    ▼
  ┌──────────────────────────────────────┐
  │              DBS Action              │
  │                                      │
  │  amplitude   (mA)                    │
  │  pulse_width (µs)                    │
  │  frequency   (Hz)                    │
  │  motor_command                       │
  └─────────────────┬────────────────────┘
                    │  stimulate
                    ▼
  ┌──────────────────────────────────────┐
  │        Patient Brain Responds        │  ← true latent state
  │                                      │    (what the grader reads)
  │  new beta, tremor, force, side-fx    │
  │  → dense reward signal               │
  └─────────────────┬────────────────────┘
                    │
          ┌─────────┴──────────┐
          │ next step (loop)   │  ──────────────────────────► back to top
          │                    │
          │ at episode end ↓   │
          └─────────┬──────────┘
                    ▼
  ┌──────────────────────────────────────┐
  │    9-component clinical grader       │
  │    deterministic · cannot be gamed   │
  │    final score  ∈  [0.0 , 1.0]       │
  └──────────────────────────────────────┘
```

The agent never sees the true brain state - it sees a noisy sensor reading, just like a real DBS device. The grader reads the true latent state. This is exactly how clinical outcomes work: a noisy LFP signal to control with, a neurologist's assessment to be judged by. The two are deliberately separate.

---

## Why RL Fits This Problem

DBS control has every structural property that makes RL both necessary and tractable - and that breaks every classical controller:

- **Decisions compound over time.** A wrong dose at step 10 echoes for 140 more steps. The agent must think across the episode, not just react to the current snapshot.
- **No fixed optimal policy.** The right settings depend on patient profile, disease phase, medication level, and what the agent has already done. A lookup table won't work.
- **Partial observability.** The agent sees noisy sensor readings - just like a real DBS device. The true neural state is hidden. It must infer and act under uncertainty.
- **Dense reward every 20 ms.** Every action gets a signal. Credit assignment is tractable and clinically grounded.
- **Multi-objective, no shortcuts.** Beta suppression, tremor reduction, force preservation, and side-effect budget must all be satisfied simultaneously. Maxing any one collapses the others. Degenerate strategies are measured by tests ([REWARD_DESIGN.md §6](./docs/REWARD_DESIGN.md)).
- **Non-stationary dynamics.** Tachyphylaxis, medication dropout, and motor surges change the environment mid-episode. The policy has to keep working on a brain that is actively fighting back.

---

## Tasks

Ten tasks across a strict difficulty ladder. The ordering isn't aspirational - it's empirically proven. A constant 1.0 mA baseline was run across 5 seeds per task:

| Task | Steps | What the Agent Faces | Pass Threshold |
|---|:---:|---|:---:|
| `easy` | 36 | Calm patient, steady biomarkers. Prove DBS works. | 0.55 |
| `medium` | 60 | Mid-episode deterioration. Rescue without causing dyskinesia. | 0.52 |
| `hard` | 150 | Four simultaneous crises: tachyphylaxis + off-med emergency + dyskinesia spikes + motor surges. Refractory patient. | 0.42 |

> **Constant baseline scores:** easy 0.72–0.80 ✅ · medium 0.47–0.52 ❌ · hard 0.23–0.36 ❌
>
> Passing means the agent reasoned. Constant stimulation always fails medium and hard.

**Plus 7 expert tasks** that test transfer, not just performance: fragile patients with narrow therapeutic windows, refractory patients who stop responding, surgical follow-up windows where exceeding 0.6 mA is catastrophic, nocturnal transitions that tighten every biomarker target mid-episode.

An agent that passes all three buckets hasn't memorised a dose - it's understood what DBS is for.

---

## Reward Design

Two layers. A dense per-step signal that gives gradient feedback every 20 ms, and a deterministic 9-component grader at episode end that cannot be gamed.

Every reward term maps to a clinical measurement from a published study:

| Term | What it measures | Clinical source |
|---|---|---|
| Beta ARV suppression | Primary DBS objective | Little et al. 2013, 2016 |
| Tremor ARV suppression | Secondary biomarker | Tinkhauser et al. 2017 |
| Force preserved | Voluntary motor function | Limousin et al. 1995 |
| Safety (side-effect load) | Dyskinesia risk | Swann et al. 2018 |
| Efficiency | Battery longevity | Priori et al. 2013 |
| Smoothness | Abrupt-change dyskinesia | Velisar et al. 2019 |
| Terminal stability | Last 5 steps only - blocks front-loading | - |

**The reward cannot be gamed.** We tested 15 adversarial strategies - zero stimulation, constant maximum amplitude, front-loading early steps, sensor-fooling, memorising trajectories - and every single one is explicitly blocked. The only way to score well is to actually treat the patient.

> Full reward formula, per-task weight tables, and all 15 exploit-blocks: [REWARD_DESIGN.md](./docs/REWARD_DESIGN.md)

---

## Training

### Approach: SFT First, Then GRPO

Starting GRPO from a blank model on a medical control task is a recipe for failure. Without SFT, the model has no idea what a valid DBS action looks like - it produces outputs like "2.2 mA constant amplitude" that trip the safety budget immediately. We saw this exact failure in our zero-shot baseline runs.

The training pipeline:

1. **SFT** - Roll out the reference adaptive policy. Each step becomes a training example: *this observation → this action*. The model learns what clinical validity looks like before RL starts.
2. **GRPO Run 1** - 67 steps, group size 6, curriculum across easy/medium/hard. The model learns which valid action is best. *(79 minutes, Kaggle T4)*
3. **GRPO Run 2** - 270 steps, full epoch, cosine LR schedule to completion. Policy continues improving. *(37 minutes)*

**Total: 337 GRPO steps · 116 minutes · free Kaggle T4 GPU**

### What the Training Looked Like

![GRPO Training Dashboard](./plots/09_combined_dashboard.png)

*Four signals, all healthy. Policy loss converging. Reward stable above 0.86. KL divergence rising - the policy is genuinely moving away from the base model. Reward std nonzero - GRPO always has signal to discriminate on. Every number here is a good sign.*

![Policy Loss](./plots/01_policy_loss.png)

*Loss spikes early as the model explores, then settles. This is normal GRPO behaviour: high-variance exploration followed by exploitation of discovered strategies.*

![Mean Reward](./plots/02_mean_reward.png)

*Mean reward averaged 0.867 over Run 1, peaking at 0.985 at step 9. The high starting point is the SFT benefit - the model begins competent and GRPO refines from there.*

![KL Divergence](./plots/03_kl_divergence.png)

*KL divergence climbed from 0.41 to 0.77 across both runs - a total drift of +0.37 from base. This is the fingerprint of genuine learning. A flat KL means training changed nothing. Ours rose every run.*

![Phase Comparison](./plots/07_phase_comparison.png)

*Reward stays stable across training phases (early 0.865 → late 0.859) while KL keeps climbing (0.43 → 0.51). The policy is still moving at step 67. Not stuck. Not collapsed.*

**Format compliance across all 337 steps: 100%.** Not a single generation failed to produce parseable JSON within the token budget. SFT eliminated cold-start failures before GRPO began.

---

## Results

All numbers below come from **committed, reproducible evaluation runs** in `outputs/` (see [LEADERBOARD.md](./docs/LEADERBOARD.md) for 95% confidence intervals and source files, and [EVALUATING_THE_ADAPTER.md](./docs/EVALUATING_THE_ADAPTER.md) for the paired adapter protocol).

| Policy / Model | Kind | `easy` (≥ 0.55) | `medium` (≥ 0.52) | `hard` (≥ 0.42) |
|---|---|---:|---:|---:|
| **Qwen3-4B + GRPO LoRA** | Fine-tuned LLM (n=5) | 0.736 (100%) | **0.542 (100%)** | **0.346 (0%)** |
| **Qwen3-4B (base, adapter off)** | Zero-shot LLM (n=5) | **0.784 (100%)** | 0.525 (80%) | 0.345 (0%) |
| **`pid` (classical PID)** | Classical control (n=10) | 0.741 (100%) | 0.527 (60%) | 0.325 (0%) |
| **Qwen2.5-72B-Instruct** | Zero-shot LLM (n=3) | 0.773 (100%) | 0.514 (33%) | 0.289 (0%) |
| **`heuristic`** | Scripted (n=10) | 0.721 (100%) | 0.490 (10%) | 0.238 (0%) |
| **Qwen2.5-7B-Instruct** | Zero-shot LLM (n=3) | 0.718 (100%) | 0.255 (0%) | 0.019 (0%) |
| **`const_mid` (0.8 mA)** | Constant baseline (n=10) | 0.576 (100%) | 0.262 (0%) | 0.086 (0%) |

**What the committed results actually show:**

- **Easy is a smoke test, medium separates adaptive controllers, and `hard` is still unsolved.** Every deployable controller on the leaderboard currently scores **0% pass rate on `hard`** (threshold `0.42`).
- **A 20-line classical PID controller (`pid`) beats zero-shot Qwen2.5-72B** on both `medium` (`0.527` vs `0.514`) and `hard` (`0.325` vs `0.289`) without using any neural network parameters or reading task IDs.
- **Zero-shot 7B models actively regress:** `Qwen2.5-7B-Instruct` slams stimulation to 1.5–2.2 mA and collapses the safety budget (`0.255` on medium, `0.019` on hard — worse than holding a constant 0.8 mA).
- **Honest adapter audit:** On paired full-length episodes (`outputs/eval/adapter/summary.json`), the released GRPO LoRA slightly improves `medium` over its own Qwen3-4B base (`0.542` vs `0.525`, 5/5 vs 4/5 passes), ties on `hard` (`0.346` vs `0.345`), and trails on `easy` (`0.736` vs `0.784`) because it occasionally emits invalid JSON actions ([#290](https://github.com/VirusHacks/parkinson-disease/issues/290)).

![Amplitude Traces](./plots/benchmark/14_amplitude_traces.png)

*Why zero-shot 7B fails: it pins stimulation high and blows the safety budget early, whereas adaptive control modulates amplitude dynamically in response to biomarkers and side-effect load.*

> **Note on archived figures ([#60](https://github.com/VirusHacks/parkinson-disease/issues/60)):** Earlier training write-ups and some legacy plots in `plots/` included unverified placeholder/projected entries. The table above and [LEADERBOARD.md](./docs/LEADERBOARD.md) report **only verified, committed runs**; see [LIMITATIONS.md](./docs/LIMITATIONS.md) and [RESULTS.md](./docs/RESULTS.md) for the full history.

---

## Installation

**From PyPI (fastest — bundles calibration data, no Git LFS required; Python ≥ 3.11):**

```bash
pip install openenv-parkinsons-motor          # core environment + OpenEnv server
pip install "openenv-parkinsons-motor[rl]"    # + Gymnasium interface (MotorAssist/*-v0)
```

Or run the containerized server directly from GHCR:

```bash
docker run -p 8000:8000 ghcr.io/virushacks/parkinson-disease:latest
# → http://localhost:8000  |  /docs  |  /viewer (3D)
```

**Zero local setup (GitHub Codespaces):** click **Code → Codespaces → Create codespace on `main`**. The [dev container](./.devcontainer/devcontainer.json) installs Git LFS, `uv`, Python 3.12, and runs the smoke tests automatically.

**From a source checkout** (for contributing — requires Python ≥ 3.11, [uv](https://docs.astral.sh/uv/) and [Git LFS](https://git-lfs.com); the calibration data is stored in LFS, and without it the environment can't load):

```bash
git lfs install
git clone https://github.com/VirusHacks/parkinson-disease.git
cd parkinson-disease
git lfs pull
cd parkinsons_Motor
uv sync --extra dev        # environment, server and test dependencies
uv run pytest              # optional: run the test suite
```

Add `--extra analysis` for the plotting scripts and `--extra rl` for the Gymnasium interface
([docs/RL.md](docs/RL.md)). GRPO training needs a GPU stack (torch, TRL,
Unsloth), which the training notebook installs.

## Quick Start

**Run the environment** (from the repository root)

```bash
uv run --project parkinsons_Motor server
# → http://localhost:8000  |  /docs  |  /viewer (3D)
```

**Use it from Python**

```python
from parkinsons_Motor.server.parkinsons_Motor_environment import ParkinsonsMotorEnvironment
from parkinsons_Motor.core.models import ParkinsonsMotorAction

env = ParkinsonsMotorEnvironment()
obs = env.reset(task_id="hard", seed=42)

for _ in range(obs.metadata["episode_steps"]):
    action = ParkinsonsMotorAction(
        dbs_amplitude=1.2,
        dbs_pulse_width=0.13,   # ms (130 µs); valid range 0.06–0.20
        dbs_frequency=130.0,
        motor_command=obs.target_output,
    )
    obs = env.step(action)
    if obs.done:
        print(f"score={obs.grader_score:.3f}  pass={obs.episode_success}")
        break
```

**Train with GRPO on Colab/Kaggle**

Open the training notebook - TRL GRPOTrainer + Unsloth 4-bit + LoRA on Qwen3-4B. Runs end-to-end in under 2 hours on a free T4.

**[▶ Open Training Notebook in Colab](https://colab.research.google.com/drive/1zJTiyyTcD_BahARPGa_2xlzH9MGCb8ye?usp=sharing)**

**Load the trained model directly:**

```python
from unsloth import FastLanguageModel
model, tokenizer = FastLanguageModel.from_pretrained(
    "virustechhacks/dbs-grpo-qwen3-4b",
    max_seq_length=2048, load_in_4bit=True, fast_inference=True,
)
```

---

## Why It Matters

More than 10 million people live with Parkinson's disease worldwide. More than 50,000 have a DBS implant. The hardware works. The settings are suboptimal - almost universally - and patients spend months in the gap between programming visits paying for that.

Clinical studies of adaptive DBS report that it can reduce side effects and improve outcomes. The policy that makes it work - the intelligence that decides how much to stimulate, when, and in response to what - does not yet exist outside of research labs. Training it on real patients is dangerous and slow. MotorAssistEnv is the simulation-first benchmark that makes it trainable at scale: peer-reviewed biophysics, 10-task curriculum, 9-component clinical grader, empirically falsifiable difficulty ladder.

MotorAssistEnv gives such policies a safe, seed-deterministic place to be developed and compared before any question of clinical use arises. The simulation is calibrated to a published biophysical model and the grader is deterministic. Moving from a simulated benchmark to real patients would require validation far beyond what this project provides; see [Intended use](#intended-use-and-medical-disclaimer).

---

## Docs

Full index: [`docs/README.md`](./docs/README.md).

| Document | What's inside |
|---|---|
| [PROBLEM.md](./docs/PROBLEM.md) | The clinical problem and why adaptive DBS needs a learned controller |
| [TASKS.md](./docs/TASKS.md) | All 10 tasks: parameters, amplitude ceilings, difficulty evidence |
| [STATE_ACTION_SPACE.md](./docs/STATE_ACTION_SPACE.md) | All 33 observation fields, the 4 action parameters, patient profiles |
| [REWARD_DESIGN.md](./docs/REWARD_DESIGN.md) | Every reward term with clinical citations, exploit-block audit |
| [CALIBRATION.md](./docs/CALIBRATION.md) | How the Fleming simulation becomes the environment's ground truth |
| [EXTENDING.md](./docs/EXTENDING.md) | Add a policy, patient profile or task, and put a policy on the leaderboard |
| [RL.md](./docs/RL.md) | Train PPO/SAC and other standard RL algorithms through the Gymnasium interface |
| [LIMITATIONS.md](./docs/LIMITATIONS.md) | What the simulator and the reported results do **not** establish |
| [LEADERBOARD.md](./docs/LEADERBOARD.md) | Every policy and model with a committed result, generated from the files in `outputs/` |
| [RESULTS.md](./docs/RESULTS.md) | Training narrative: baselines, SFT, GRPO runs (see the status note on unverified numbers) |
| [RESEARCH_AND_REFERENCES.md](./docs/RESEARCH_AND_REFERENCES.md) | Annotated bibliography ([BibTeX](./docs/references.bib)) |
| [outputs/README.md](./outputs/README.md) | Every saved result, the command that produced it, and its status |
| [BLOG.md](./docs/BLOG.md) | Non-technical write-up |
| [CONTRIBUTOR_START.md](./docs/CONTRIBUTOR_START.md) | First-time contributor guide: starter routes, `/take` workflow, focused tests |
| [PROJECT_IDEAS.md](./docs/PROJECT_IDEAS.md) | Larger RL, control, neuroscience and viewer project ideas |
| [notebooks/quickstart_gym_controller.ipynb](./notebooks/quickstart_gym_controller.ipynb) | 5-minute CPU Gymnasium + PPO starter notebook |
| [notebooks/colab_train_parkinson_assist.ipynb](./notebooks/colab_train_parkinson_assist.ipynb) | Runnable GRPO training notebook (T4 GPU) |

New contributors: [choose your first task](./docs/CONTRIBUTOR_START.md), browse
[open good first issues](https://github.com/VirusHacks/parkinson-disease/issues?q=is%3Aissue+is%3Aopen+no%3Aassignee+label%3A%22good+first+issue%22),
or introduce yourself in the [welcome Discussion](https://github.com/VirusHacks/parkinson-disease/discussions/257).
Documentation, tooling and scripted-policy tasks need no GPU or paid API.

Contributing: [CONTRIBUTING.md](./CONTRIBUTING.md) · Roadmap: [ROADMAP.md](./ROADMAP.md) · Changes: [CHANGELOG.md](./CHANGELOG.md) ·
Security: [SECURITY.md](./SECURITY.md) · Third-party material: [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md)

---

## How to cite

If you use MotorAssistEnv in your research, please cite it, together with the Fleming et al. (2023)
model it is calibrated on. GitHub's **"Cite this repository"** button gives the same metadata
from [`CITATION.cff`](./CITATION.cff); all references are in [`docs/references.bib`](./docs/references.bib).

```bibtex
@software{motorassistenv,
  author  = {Jain, Daksh and {The MotorAssistEnv contributors}},
  title   = {{MotorAssistEnv}: an {OpenEnv} reinforcement-learning environment for adaptive
             closed-loop Deep Brain Stimulation},
  version = {0.2.1},
  year    = {2026},
  url     = {https://github.com/VirusHacks/parkinson-disease},
  license = {MIT}
}

@article{fleming2023multivariable,
  author  = {Fleming, John E and Senneff, Sageanne and Lowery, Madeleine M},
  title   = {Multivariable closed-loop control of deep brain stimulation for Parkinson's disease},
  journal = {Journal of Neural Engineering},
  volume  = {20},
  number  = {5},
  pages   = {056029},
  year    = {2023},
  doi     = {10.1088/1741-2552/acfbfa}
}
```

---

## Acknowledgements

MotorAssistEnv's biophysical calibration builds on the Parkinson's motor network model of Fleming et al. (2023); see [RESEARCH_AND_REFERENCES.md](./docs/RESEARCH_AND_REFERENCES.md).

Thanks to everyone who has contributed code, tests, documentation, benchmark runs and scientific critiques — see the [contributors graph](https://github.com/VirusHacks/parkinson-disease/graphs/contributors).

---

*MIT License*
