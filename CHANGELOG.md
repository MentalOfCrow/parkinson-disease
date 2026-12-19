# Changelog

All notable changes to this project are documented here.
The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project
aims to follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html). Before 1.0, minor
versions may contain breaking changes. Any change that alters environment dynamics, rewards,
graders or reported results is called out explicitly.

## [Unreleased]

### Fixed

- `scripts/fetch_stats.py` now reports HTTP failures from the PyPI metadata and overall-download
  endpoints in the section status (`partial (HTTP 503: ...)`) instead of saying `ok`, while keeping
  the recent-download counts and zero values that did arrive. The recent-404 indexing status is
  unchanged (#557).

- The MkDocs link hook now leaves relative links inside fenced code examples unchanged (#391).

- `scripts/fetch_stats.py` no longer stops the whole report when a provider answers 200 with
  unexpected data: a missing or wrongly typed field, invalid JSON or invalid UTF-8, or `gh`
  traffic JSON of another shape. That field is left empty and the section says
  `partial (malformed: ...)`, or `unavailable (malformed response)` when nothing in it is usable.
  Zero counts are kept, and a PyPI total with an unreadable row is left empty instead of too low
  (#427).

- `get_window_idx` in `brain_calibrator.py` raises `ValueError("CalibratedBrainState.timeline is
  empty")` for an empty timeline, where it raised a bare `IndexError`. An index outside a non-empty
  timeline is still clamped to its first or last window, and `get_window_at` still falls back to a
  zeroed window. Environment dynamics, graders and published results are not changed (#506).

## [0.2.2] - 2026-12-14

A community release with **47 pull requests from 18 contributors** (`@amirplop`, `@Beehtrix`, `@charanreddy0006`, `@Dash10107`, `@Dheirav`, `@DYYKARE`, `@Eric-Kambire`, `@exitliqllm`, `@flaviomartil`, `@Furox-Art`, `@gulshairdev`, `@Max-WX-Chen`, `@MentalOfCrow`, `@priyanshiranawat15`, `@rishav-raj-genx`, `@veeda241`, `@VirusHacks`, `@YJuDeAd`).

### Added
- Classical PID feedback baseline (`pid`, `parkinsons_Motor/policies/pid.py`) tuned on held-out dev
  seeds `100-105`, added to the leaderboard (`easy 0.741`, `medium 0.527`, `hard 0.325`), alongside
  the weekly read-only PyPI/HF/GitHub stats dashboard (`scripts/fetch_stats.py`,
  `.github/workflows/stats.yml`) and verified committed results in `README.md` (#406 @Dash10107,
  #457 @Max-WX-Chen).
- `python scripts/check_setup.py --json` writes the setup checks as one JSON document on
  stdout (fields `python`, `required`, `optional`, `calibration`, `ok`) with the same exit
  code, so CI jobs and bug reports can capture them. The default report is unchanged (#360, #367 @Beehtrix).
- `motorassist-eval --version` (and `python -m parkinsons_Motor.evaluation.evaluate --version`)
  prints the installed package version and exits without running an evaluation, for bug
  reports (#390, #414 @DYYKARE).
- `motorassist-eval --list-patient-profiles` lists available patient profiles (#498 @Eric-Kambire),
  and evaluation provenance now records Python, NumPy, and SciPy versions (#419 @YJuDeAd).
- Offline evaluator CSV utilities: `scripts/summarize_eval_csv.py` (#497 @exitliqllm) and
  `scripts/compare_eval_csv.py` (#495 @exitliqllm).
- `DOCS_ADDR` override for local MkDocs preview (#446 @flaviomartil), per-page MkDocs meta
  descriptions for SEO (#413 @amirplop), social preview banner (#368 @Dash10107), and OpenEnv
  Space discovery tags (#456 @VirusHacks).

### Changed
- Leaderboard groups baseline episodes in one pass (#470 @gulshairdev), breaks equal hard scores
  deterministically by policy name (#452 @gulshairdev), reflects recorded hard-task successes
  (#448 @flaviomartil), and distinguishes missing measurements from zero scores (#453 @gulshairdev).
- Evaluator keeps the first occurrence of repeated seeds (#474 @veeda241) and refuses unreadable
  `--seeds` values with exit status 2 (#500 @Beehtrix).

### Fixed
- `DBSTrajectory.add_step()` stores snapshots of the action and observation, nested
  dictionaries and lists included. Before, it copied only the outer dictionaries, so changing a
  caller's nested list after recording, or reusing the same containers for the next step,
  rewrote an earlier step before it was saved. The file schema is unchanged (#460).
- `make doctor` reports unreadable calibration CSVs instead of aborting (#499 @exitliqllm).
- Trajectory directories are validated before loading (#477 @priyanshiranawat15).
- Training dashboards validate required episode-log columns (#418 @YJuDeAd).
- Live 3D viewer prevents delayed auto-start from restarting a manually used session (#447 @flaviomartil).
- Throughput benchmarks close Gymnasium environments cleanly (#449 @flaviomartil), and tremor
  policy search reports the configured `PUBLIC_SEEDS` length (#445 @flaviomartil).
- `DBSTrajectoryDataset.save_dir()` refuses an episode ID that a file system would read as a
  path (empty, containing `/` or `\`, or absolute or drive-qualified such as `C:\x`) with a
  `ValueError` naming the ID, before it creates the directory or writes any file. Before, an ID
  such as `../outside` wrote `outside.json` above the export directory. Ordinary IDs such as
  `easy-0-heuristic` are written as before (#461).
- The Markdown link test decodes percent-encoded local links, so a link to
  `first%20guide.md` finds `first guide.md` instead of being reported missing. The fragment is cut off before
  decoding, so `%23` in a filename is not read as an anchor (#468).
- `python scripts/check_setup.py --help` (and `-h`, in any position, also next to `--json`)
  prints the usage without running the setup checks. Before, the checks ran first, and help
  was only recognised as the first argument (#374).
- `motorassist-eval --out run --trajectories run.json` (or `run.csv`) stops with a usage error
  before any episode runs, instead of overwriting the trajectories with the report. Relative
  and absolute spellings of the same path are compared after normalization (#431).
- The same check now also stops `--out Run --trajectories run.json` when `Run.json` already
  exists on a case-insensitive file system (macOS, Windows), and a `--trajectories` file that is
  a hard link to a report file. Both paths must exist for this; two new names that differ only
  in case are still compared as text (#467).
- `PIDPolicy` checks its structural bounds in the constructor: a non-finite or negative
  `max_step`, `integral_limit`, `min_amp` or `max_amp`, or `min_amp > max_amp`, now raises a
  `ValueError` naming the parameter instead of silently reversing the slew-rate or amplitude
  clamp. Zero `max_step`/`integral_limit` and equal amplitude bounds stay allowed; defaults and
  baseline results are unchanged (#432).
- `make_policy()` reports "Unknown policy" only for a name that is not registered. A `KeyError`
  raised inside a registered policy factory now reaches the caller unchanged instead of being
  turned into "Unknown policy" for a name that exists (#430).
- The plotting helpers (`training/plots.py`) close their matplotlib figure in a `finally`, so a
  save that raises (a full disk, a bad path) no longer leaves a figure alive in a notebook or a
  long training process (#397).
- The Gymnasium wrapper rejects an action that is not four finite real numbers, with an error that
  names the problem. Before, a scalar or one-element action was silently broadcast to all four
  controls, an infinite component was clipped to the bound, and `NaN` or a wrong length failed with
  an unrelated NumPy or pydantic message. Valid actions and finite out-of-range clipping are
  unchanged, so no scores move (#351).
- `training/rollout_collection.py` takes its default `--max-steps-<task>` caps from the task registry
  (easy 36, medium 60, hard 150) instead of typed-in numbers. The old hard default was 30 steps, so
  a default hard collection stopped a fifth of the way through its 150-step episode and never
  reached the terminal grader. Trajectories collected earlier with the defaults, and any metric
  computed from them, cover only the first 30 steps of hard episodes. Environment dynamics, graders
  and published results are not changed, and passing `--max-steps-hard` still truncates as before
  (#350, #370 @Dheirav).

### Documentation & Tests
- Added PyPI and evaluator quickstarts (#478 @priyanshiranawat15), 3D viewer & demo API guide
  (#416 @YJuDeAd), CI check troubleshooting guide (#415 @YJuDeAd), browser-first Codespaces
  walkthrough (#451 @flaviomartil), and CSV summarization recipe (#475 @charanreddy0006).
- Added tests for scenario grader weight sums (#412 @Furox-Art), `quickstart_gym_controller.ipynb`
  (#479 @priyanshiranawat15), Gymnasium observation order/scaling (#473 @flaviomartil) and
  consecutive task/profile overrides (#472 @flaviomartil), `run_episode` policy resets (#496
  @Beehtrix), trajectory bookkeeping (#493 @DYYKARE), JSON episode summary serialization (#494
  @rishav-raj-genx), and NUL-delimited Markdown file discovery (#417 @YJuDeAd).

## [0.2.1] - 2026-12-10

### Results and reproducibility
- First full measurement of the released adapter against its base model: 3 tasks × 5 seeds, full
  episode length, on a Kaggle T4. Results are in `outputs/eval/adapter/` and on the leaderboard.
  The adapter scores below its base model on easy (0.736 vs 0.784), about the same on medium
  (0.542 vs 0.525) and hard (0.346 vs 0.345), and below the projected † scores
  ([docs/EVALUATING_THE_ADAPTER.md](docs/EVALUATING_THE_ADAPTER.md)) (#281, @Dash10107).

### Added
- PyPI Trusted Publishing (`openenv-parkinsons-motor`) and GHCR container publishing on release,
  plus `motorassist-server` and `motorassist-eval` console scripts (#355, @Dash10107).
- Dev Container (`.devcontainer/devcontainer.json`) for 1-click GitHub Codespaces setup,
  5-minute CPU Gymnasium starter notebook (`notebooks/quickstart_gym_controller.ipynb`),
  `docs/PROJECT_IDEAS.md`, `/untake` support (#346), stale-claim check-ins, and a leaderboard
  submission issue form (#355, @Dash10107).
- `docs/CONTRIBUTOR_START.md` and newcomer onboarding guidance (#352, @Dash10107).
- Gymnasium `render_mode="ansi"` one-line step telemetry (#327, @Dash10107) and task-group
  support in `evaluation/evaluate.py --tasks` (#328, @Dash10107).
- `make doctor` (`scripts/check_setup.py`) checks a local setup without changing it: the Python
  version, required and optional packages, and whether the calibration data is real or Git LFS
  pointer files. Each failed check prints the command that fixes it (#353, @Chiron-R).
- `docs/TUTORIAL.md`, a 10-minute tutorial: write a first controller, register it, score it on
  seeds 0–9 and compare it with the leaderboard (#309, @Boarreto).
- Measured environment throughput. `scripts/benchmark_speed.py` reports steps/s and episodes/s on
  easy, medium and hard, and `docs/RL.md` has a Throughput section with the numbers and the
  machine they came from (#307, @Boarreto).
- Pyright static type checking for the core packages, in CI and through `make` (#298,
  @vrishank-na).
- Offline tests for the demo agent's helpers, including fenced and empty JSON actions (#294,
  @diversfn).
- Smoke tests for the rollout-collection CLI (#305, @Boarreto), and tests for the
  `clinical_benchmark` helpers and `compare_to_literature` (#303, @Boarreto).
- CI also tests on Python 3.14 and fails when total coverage drops below 63% (#276, @Dash10107).
- Each release has the built package and signed build provenance attached (#280, @Dash10107).
- An OpenSSF Scorecard is published and shown in the README (#272, @Dash10107).
- Repository automation: issue claiming, notices on duplicate pull requests, welcome messages for
  new contributors and merging of Dependabot updates (#297, @Dash10107).

### Changed
- Python 3.11 or newer is required, and dependencies with known vulnerabilities were updated
  (#278, @Dash10107).
- Importing `parkinsons_Motor.inference` no longer loads `.env`, edits `sys.path` or requires
  `HF_TOKEN`. `main()` resolves the LLM configuration, so the module can be imported in CI, docs
  builds and tests without credentials (#296, @Daronely).
- The test suite fails on warnings (#274, @Dash10107).
- The Docker image builds from a pinned base, `ghcr.io/meta-pytorch/openenv-base` at digest
  `sha256:7a72511dd24b…` (tag `sha-d2099e0`, what `latest` pointed to on 2026-12-07), instead of
  whatever `:latest` is at build time, so Space rebuilds are reproducible. Dependabot proposes
  digest updates (#304, @Boarreto).
- The README and docs describe MotorAssistEnv as a research project and link the leaderboard
  (#249, @Dash10107).
- Questions go to GitHub Discussions, linked from the new-issue page, and the package's
  Documentation URL points to the documentation site (#260, @Dash10107).
- `openai` updated from 2.x to 3.x (#212). Other dependencies and CI actions received routine
  Dependabot updates (#211, #250–#256, #261–#269, #306, #308).

### Fixed
- The rollout-collection CLI failed every episode with `ModuleNotFoundError` because of a stale
  import (#305, @Boarreto).
- The evaluation CLIs crashed under `python -OO`, where docstrings are stripped; found by pyright
  (#298, @vrishank-na).
- The test suite passes on Windows. Markdown and JSON files are read and written as UTF-8, and the
  leaderboard stores POSIX paths, so regenerating it on Windows does not change the committed
  files (#301, @Boarreto).
- The server prewarms calibration in a lifespan handler instead of the deprecated
  `@app.on_event("startup")` (#302, @Boarreto).

## [0.2.0] - 2026-12-05

Open-source release: readiness work, evaluation tooling and a Gymnasium interface.

### Results and reproducibility

These entries change or qualify published numbers.

- `outputs/benchmark/benchmark_eval.*` regenerated with the current environment. The previous
  report came from an earlier version of the tasks and graders and used legacy task ids. Every
  policy's score changed (e.g. `hard`/`no_dbs` 0.512 → 0.047; `easy`/`safety_aware` now 0/4
  successes instead of 4/4). Reports record the commit they were generated from and give 95%
  confidence intervals.
- Published LLM results that no committed run backs are marked † in the README, RESULTS, BLOG and
  the model card. These are the trained model's projected scores, Qwen2.5-72B on medium/hard and
  all Mistral-7B scores (#60).
- `docs/TASKS.md`: the constant-policy table names its seeds and is recomputed by a test. Its
  `hard` row and the LLM column were corrected to the current environment and committed runs.
- WandB training logs and trainer configurations for both GRPO runs are committed in
  `outputs/training/`.
- Golden scores pin a fixed policy's results on every task. Tests now cover determinism,
  calibration against the raw Fleming data, grader invariants, and leakage of privileged data.
- Evaluation played 30 turns by default, and the notebook's evaluation capped hard at 30 of its
  150 steps. Episodes are graded only at the end, so those evaluations scored 0.0 whatever the
  policy did, and the published hard score can't have come from them (#213). Episodes now run to
  the end by default, and a truncated episode is flagged.
- The released adapter's logs show it was trained on the replay path: early-episode states and a
  one-step reward, not the grader (`docs/LIMITATIONS.md`). On easy seeds 101 and 202 the base model
  with the adapter disabled scored higher than the adapter (`docs/EVALUATING_THE_ADAPTER.md`).
- `docs/LEADERBOARD.md` is generated from committed results only. The zero-shot Qwen2.5 runs were
  checked by replay: 15 of 18 rollouts reproduce exactly, and the other three differ only by an
  easy penalty that switches on at exactly their 1.2 mA dose (#229).
- The reward-hacking audit is now measured: six shortcuts the docs rated as blocked pass easy
  (for example ignoring the motor command, 0.720), and one passes surgical_followup. None passes
  medium, hard or the other expert tasks.

### Added
- `THIRD_PARTY_NOTICES.md`, plus a GPL-3.0 licence and provenance for the Fleming model data.
- CC-BY-4.0 attribution for the brain model in the viewer.
- Code of conduct, security policy, `CITATION.cff`, issue forms, pull request template,
  `CODEOWNERS`, `MAINTAINERS.md` and `ROADMAP.md`.
- Docs: limitations and threats to validity, a glossary, `references.bib` (DOI-verified), indexes
  of `outputs/` and `plots/`, a docs index, README sections on installation and citation, and an
  intended-use and medical disclaimer.
- CI:
  - lint (ruff), tests on Python 3.10–3.13 with coverage
  - a Docker build and health check of the Space image
  - CodeQL scanning
  - Dependabot, and pre-commit hooks with secret scanning
- `ruff.toml`, `.editorconfig` and a `Makefile` (`make help`).
- Package metadata, an `analysis` extra (matplotlib, pandas) and `parkinsons_Motor.__version__`.
- `/metadata` reports the environment's real name, description and version.
- A clear error when the calibration data is a Git LFS pointer file.
- Evaluation (Phase 7):
  - `parkinsons_Motor.policies`: every baseline behind one `Policy` interface, with oracles
    marked `privileged`, a registry and an in-process runner
  - `python -m parkinsons_Motor.evaluation.evaluate`: any policies across tasks and seeds, with
    95% confidence intervals and provenance, plus JSONL trajectories (`--trajectories`)
  - `python -m parkinsons_Motor.training.adapter_eval`: the adapter against its base model,
    paired by seed, batched across concurrent episodes, resumable, multi-GPU
  - `python -m parkinsons_Motor.evaluation.leaderboard` and `outputs/eval/baselines.*`
  - exploit-policy and property-based (hypothesis) test suites

- A Gymnasium interface (`parkinsons_Motor.gym_env`, `MotorAssist/<task>-v0` for all ten
  tasks) for standard RL libraries, with an `rl` extra and [docs/RL.md](docs/RL.md).
  Observations leave out the hidden ground truth and the future-event schedule.
- [docs/EXTENDING.md](docs/EXTENDING.md): adding a policy (and putting it on the leaderboard),
  a patient profile or a task.
- A documentation site built from `docs/` and published to GitHub Pages (`make docs` previews it).

### Changed
- Documentation moved into `docs/`. The original project brief and self-assessment were removed. The
  README, Space card, notebook, model card and architecture docs were corrected.
- The Fleming downsampling tool moved to `scripts/data/` and no longer overwrites its input.
- Scripts read success thresholds from the task registry. `local_benchmark.py` used different
  values.
- `plot_model_benchmark.py` no longer falls back to synthetic data silently. Mock figures are
  labelled and kept separate.
- The calibrator reports through `logging` instead of printing.
- The viewer demo resolves legacy task ids in one place, and the viewer identifies itself as
  MotorAssistEnv.
- Code formatted with ruff. Import sorting, modern type annotations and more lint rule families
  are applied.

### Fixed
- GRPO training crashed with `NameError` when an episode failed before its first step.
- `inference.py` reported a genuine 0.0 grader score as the episode's mean reward.
- `inference.py` blocked the event loop with `time.sleep` inside coroutines.
- Scripts resolved the repository root to `scripts/`.
- The README quick-start example failed validation: the pulse width was given in µs.
- The client docstring used a non-existent `from_url`.
- Broken links in the notebook and the model card.

- `reset()` kept the previous episode's stimulation frequency, so the first step of an episode in
  a reused environment differed from a fresh one. Evaluators that create a fresh environment per
  episode, including the committed baselines, are unaffected.
- The built wheel couldn't reset the environment (the calibration data wasn't packaged) or
  import `parkinsons_Motor.training`, and carried the 67 MB viewer. The wheel now contains the
  data and leaves the viewer out; the server starts without it.

### Removed
- Duplicate root copy of the training notebook. Use `notebooks/colab_train_parkinson_assist.ipynb`.
- Unused modules: `parkinsons_Motor/eval_suite.py` and `parkinsons_Motor/tremor_policy_search.py`
  (use `python -m parkinsons_Motor.evaluation.…`), and `parkinsons_Motor.tasks.dbs_tasks` (import
  from `parkinsons_Motor.tasks`).
- Dead legacy viewer sources and an inert nested workflow.

### Security
- Repository history was rewritten before the public release to remove a leaked API key (since
  revoked), machine-specific tool settings, event-specific material and unused simulation
  outputs. Contributors with older clones should re-clone.
- Workflows use least-privilege tokens and SHA-pinned actions.

## [0.1.0] - 2026-04-30

Initial version: environment, ten tasks,
graders, GRPO training pipeline, evaluation scripts and 3D viewer.

[Unreleased]: https://github.com/VirusHacks/parkinson-disease/compare/v0.2.2...HEAD
[0.2.2]: https://github.com/VirusHacks/parkinson-disease/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/VirusHacks/parkinson-disease/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/VirusHacks/parkinson-disease/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/VirusHacks/parkinson-disease/releases/tag/v0.1.0
