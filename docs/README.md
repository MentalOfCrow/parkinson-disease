# MotorAssistEnv documentation

![MotorAssistEnv — Closed-Loop Deep Brain Stimulation RL Benchmark for Parkinson's Disease](./images/social-preview.jpg)

Start with the [project README](../README.md) for an overview, installation and a quick start.

## How the environment works

| Document | What it covers |
|---|---|
| [PROBLEM.md](./PROBLEM.md) | The clinical problem: why adaptive, closed-loop DBS needs a learned controller |
| [ARCHITECTURE.md](./ARCHITECTURE.md) | How the code is organised: calibration, dynamics, events, tasks, graders, server, and [3D viewer guide](./ARCHITECTURE.md#running-and-inspecting-the-3d-viewer) |
| [CALIBRATION.md](./CALIBRATION.md) | How the Fleming et al. (2023) simulation outputs become the environment's ground truth |
| [STATE_ACTION_SPACE.md](./STATE_ACTION_SPACE.md) | Every observation field and action parameter, with units and ranges |
| [TASKS.md](./TASKS.md) | The ten tasks: patient profiles, events, episode lengths, success thresholds |
| [REWARD_DESIGN.md](./REWARD_DESIGN.md) | Reward terms, their clinical motivation, and the reward-hacking audit |

## Evaluation and research context

| Document | What it covers |
|---|---|
| [BENCHMARK_GRADE.md](./BENCHMARK_GRADE.md) | Why the environment is designed as a benchmark: held-out cases, difficulty ladder, baselines |
| [RESEARCH_AND_REFERENCES.md](./RESEARCH_AND_REFERENCES.md) | Annotated bibliography: source models, clinical literature, related RL-for-DBS work |
| [references.bib](./references.bib) | BibTeX for the verified references, for use in papers |
| [GLOSSARY.md](./GLOSSARY.md) | Clinical and machine-learning terms used across the docs |
| [LIMITATIONS.md](./LIMITATIONS.md) | What the simulator and the reported results do **not** establish: read before citing results |

## Results and write-ups

| Document | What it covers |
|---|---|
| [RESULTS.md](./RESULTS.md) | Training narrative: zero-shot baselines, SFT, GRPO runs, plots and scores |
| [LEADERBOARD.md](./LEADERBOARD.md) | Every policy and model with a committed result, with 95% confidence intervals (generated) |
| [EXTENDING.md](./EXTENDING.md) | Adding a policy (and putting it on the leaderboard), a patient profile or a task |
| [RL.md](./RL.md) | Training with standard RL libraries: the Gymnasium interface, spaces, reward modes, seeds |
| [CONTRIBUTOR_START.md](./CONTRIBUTOR_START.md) | Newcomer guide: choosing a first task, claiming issues, running focused tests |
| [CI_TROUBLESHOOTING.md](./CI_TROUBLESHOOTING.md) | Reading failing GitHub Actions logs, mapping CI jobs to local commands, and asking for help |
| [PROJECT_IDEAS.md](./PROJECT_IDEAS.md) | Larger RL, control, neuroscience and tooling projects built on MotorAssistEnv |
| [EVALUATING_THE_ADAPTER.md](./EVALUATING_THE_ADAPTER.md) | How to measure the adapter against its base model: protocol, commands, cost, partial results |
| [MODEL.md](./MODEL.md) | Copy of the model card for the released LoRA adapter (`virustechhacks/dbs-grpo-qwen3-4b`) |
| [BLOG.md](./BLOG.md) | Non-technical write-up of the project |

## Scripts

Every script in [`scripts/`](../scripts/) and whether it runs offline on CPU:

| Script | Purpose | Runs Offline on CPU |
|---|---|---|
| [`benchmark_speed.py`](../scripts/benchmark_speed.py) | Measure environment throughput (steps/s and episodes/s) directly and via the Gymnasium wrapper | Yes — requires `rl` extra (`gymnasium`) |
| [`check_setup.py`](../scripts/check_setup.py) | Read-only doctor checking Python version, required/optional packages, and Git LFS calibration CSVs | Yes (stdlib only) |
| [`compare_eval_csv.py`](../scripts/compare_eval_csv.py) | Compare episode scores between two saved evaluator CSVs without running the simulator | Yes (stdlib only) |
| [`dry_run_replay_grpo.py`](../scripts/dry_run_replay_grpo.py) | Dry-run the replay-based GRPO training surface (`LocalEnvFactory`, `collect_prompt_dataset`, `make_replay_reward_fn`) with a stub tokenizer | Yes |
| [`dry_run_rollout_eventloop.py`](../scripts/dry_run_rollout_eventloop.py) | Dry-run `rollout_episode_async` keepalive behavior during slow generation with mocked model, tokenizer, and env | Yes |
| [`fetch_stats.py`](../scripts/fetch_stats.py) | Fetch live PyPI, Hugging Face, and GitHub stats for MotorAssistEnv | No — requires network (and optional `gh` CLI) |
| [`list_cells.py`](../scripts/list_cells.py) | Print a one-line summary per cell of a Jupyter notebook | Yes (stdlib only) |
| [`local_benchmark.py`](../scripts/local_benchmark.py) | Run built-in heuristic baseline policies directly against `ParkinsonsMotorEnvironment` | Yes |
| [`mkdocs_hooks.py`](../scripts/mkdocs_hooks.py) | MkDocs hooks rewriting `../` repo links to GitHub `main` URLs and setting page `description` metadata | Yes (stdlib only; invoked by MkDocs) |
| [`plot_model_benchmark.py`](../scripts/plot_model_benchmark.py) | Generate 8 comparison plots in `plots/benchmark/` from `outputs/benchmark/summary.json` (or `--mock` data) | Yes — requires `analysis` extra (`matplotlib`) |
| [`plot_trained_vs_baseline.py`](../scripts/plot_trained_vs_baseline.py) | Generate `plots/trained_vs_baseline.png` comparing trained scores against zero-shot baselines | Yes — requires `analysis` extra (`matplotlib`) |
| [`plot_trajectory.py`](../scripts/plot_trajectory.py) | Plot beta, tremor, and applied DBS amplitude from a saved JSONL trajectory (or a synthetic demo episode) | Yes — requires `analysis` extra (`matplotlib`) |
| [`run_local_inference.py`](../scripts/run_local_inference.py) | Run a live LLM agent against the local FastAPI server (`localhost:8000`) across all 3 tasks | No — requires local server and OpenAI/HF Router API (unless a local LLM endpoint is configured) |
| [`run_model_benchmark.py`](../scripts/run_model_benchmark.py) | Run Qwen2.5-7B, Qwen2.5-72B, and Mistral-7B zero-shot baselines via the HF Router API and an env server | No — requires network, `HF_TOKEN`, and env server |
| [`setup-mac.sh`](../scripts/setup-mac.sh) | macOS/Linux setup script to install `uv`, sync `parkinsons_Motor`, and install frontend npm dependencies | No — requires network to install `uv` / sync packages |
| [`setup-windows.bat`](../scripts/setup-windows.bat) | Windows batch wrapper invoking `setup-windows.ps1` with `ExecutionPolicy Bypass` | No — delegates to `setup-windows.ps1` (requires network) |
| [`setup-windows.ps1`](../scripts/setup-windows.ps1) | Windows PowerShell setup script to install `uv`, sync `parkinsons_Motor`, and install frontend npm dependencies | No — requires network to install `uv` / sync packages |
| [`summarize_eval_csv.py`](../scripts/summarize_eval_csv.py) | Summarize evaluator CSV episodes by policy and task (run count, mean score, success rate) | Yes (stdlib only) |
| [`data/downsample_fleming_outputs.py`](../scripts/data/downsample_fleming_outputs.py) | Downsample raw Fleming et al. (2023) force and sEMG CSVs (every 100th row by default) | Yes (stdlib only) |

Evaluation helper CLI example:
[`parkinsons_Motor/evaluation/tremor_policy_search.py`](../parkinsons_Motor/evaluation/tremor_policy_search.py)
accepts `--output-dir` (for example, `uv run python -m parkinsons_Motor.evaluation.tremor_policy_search --output-dir outputs/search_custom`).

Saved results and how each was produced: [`outputs/README.md`](../outputs/README.md).
Figures and how each was produced: [`plots/README.md`](../plots/README.md).
Data provenance and licensing of the Fleming model data:
[`parkinsons_Motor/fleming-model-based-brain/README.md`](../parkinsons_Motor/fleming-model-based-brain/README.md).
