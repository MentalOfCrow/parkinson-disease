# Contributing to MotorAssistEnv

Thanks for your interest! Contributions of all sizes are welcome: bug reports, fixes, tests,
docs, new tasks and patient profiles, baselines, and critiques of the modelling itself.

By taking part you agree to follow the [Code of Conduct](./CODE_OF_CONDUCT.md).

New here? [Your first contribution](./docs/CONTRIBUTOR_START.md) helps you choose a task,
run the relevant checks and ask for help. Most documentation and Python testing tasks need
neither a GPU nor medical background.

## Ways to contribute

- **Report a bug** or **propose a feature** with the issue forms.
- **Question the science.** If a modelling assumption, reward term or reported number looks
  wrong, open a *Research question or validity concern*. These are among the most valuable
  contributions to a research benchmark.
- **Pick up an issue** labelled `good first issue` or `help wanted`, or one of the priorities in
  [ROADMAP.md](./ROADMAP.md). Comment first so nobody
  duplicates work.
- **Security problems** go through [SECURITY.md](./SECURITY.md), never public issues.

## Development setup

Requirements: Python ≥ 3.11, [uv](https://docs.astral.sh/uv/), and
[Git LFS](https://git-lfs.com). The calibration data is stored in LFS. Without it you get
pointer files, and the environment fails to load.

```bash
git lfs install
git clone https://github.com/<your-username>/parkinson-disease.git   # your fork
cd parkinson-disease
git lfs pull

cd parkinsons_Motor
uv sync --extra dev        # creates parkinsons_Motor/.venv
# add --extra analysis for the plotting scripts and training dashboards
cd ..
```

Check that everything works:

```bash
make doctor                              # read-only: Python, packages, LFS data, with fixes
cd parkinsons_Motor && uv run pytest     # runs every public task end to end
```

Without `make`, run `python scripts/check_setup.py` from the repository root. It works with any
Python, even before `uv sync`. If a calibration CSV cannot be read, the doctor names the file
and exits with status 1. Check its path and read permissions. In `--json` mode,
`calibration.unreadable` maps each affected filename to its error and is omitted otherwise.

Common tasks are also available through `make` (run `make help`: `make install`, `make test`,
`make lint`, `make serve`, …).

Install the git hooks (ruff, YAML/TOML checks, large-file and secret scanning) so problems are
caught before you commit:

```bash
uvx pre-commit install
```

Run the environment server (OpenEnv HTTP/WebSocket API on port 8000):

```bash
cd parkinsons_Motor && uv run server
curl localhost:8000/health    # {"status":"healthy"}
```

Tests marked `network` talk to the live Hugging Face Space. They're skipped unless you pass
`--run-network`.

## Making a change

Docs live in `docs/` and are published as a site; preview it with `make docs`. The docs preview
binds to loopback on port 8000 by default. To run it alongside the environment server, use
`make docs DOCS_ADDR=127.0.0.1:8001`.
Adding a policy, a patient profile or a task? [docs/EXTENDING.md](docs/EXTENDING.md) walks
through each, including how to put a policy on the leaderboard.

1. **Open or find an issue** describing the problem, unless it's a typo-sized fix. To work on an existing
   issue, comment `/take` on it first: it's assigned to you, so nobody else writes the same
   change. If you need to step away, comment `/untake` to release it for someone else.
2. **Branch from `main`** in your fork. Name it `<type>/<short-description>`, e.g.
   `fix/grader-nan-on-empty-episode`.
3. **Keep the change focused.** One logical change per pull request makes review fast and
   history readable.
4. **Write commits in [Conventional Commits](https://www.conventionalcommits.org/) style:**
   `fix:`, `feat:`, `docs:`, `test:`, `refactor:`, `chore:`, `ci:`. Add an optional scope,
   e.g. `fix(graders): …`. In the body, explain *why*.
5. **Open a pull request** against `main`, fill in the template and link the issue
   (`Fixes #123`). Code owners are requested for review automatically.
6. Pull requests are **squash-merged** once checks pass and a maintainer approves (see
   [MAINTAINERS.md](./MAINTAINERS.md) for who maintains what and how changes are accepted).

## The test suite

`cd parkinsons_Motor && uv run pytest` (or `make test`) runs the offline test suite.
From the repository root, pass extra pytest arguments to `make test` with `PYTEST_ARGS`
(paths are relative to `parkinsons_Motor/`):

```bash
make test PYTEST_ARGS="tests/test_version.py"
make test PYTEST_ARGS="-k version -rs"
```

If a check fails in CI, see the [CI Check Troubleshooting Guide](./docs/CI_TROUBLESHOOTING.md).
If one fails, this table says what it protects:

| Test file | Protects |
|---|---|
| `test_golden_scores.py` | **Results.** A fixed policy's scores on every task are pinned. A failure means dynamics, rewards or graders changed; see "Changes that affect results" |
| `test_determinism.py` | The same task and seed always give an identical episode |
| `test_calibration_validation.py`, `test_calibrator_data.py` | The calibration reproduces the Fleming model data; clear errors for Git LFS pointer files |
| `test_grader_invariants.py` | Grader rules: component ranges, engagement formula, gates, penalties |
| `test_action_bounds.py` | Action validation and the amplitude ceiling |
| `test_events.py`, `test_patient_profiles.py`, `test_task_registry.py`, `test_manifest.py`, `test_smoke.py` | Events, profiles, task ids and aliases, `openenv.yaml`, every task running end to end |
| `test_no_privileged_leak.py` | Ground-truth controller data never reaches agents |
| `test_server_api.py`, `test_client_roundtrip.py`, `test_viewer_demo_api.py` | The HTTP/WebSocket API, the Python client and the viewer demo |
| `test_eval_suite.py` | The benchmark report: provenance, confidence intervals, a full run |
| `test_train_*.py`, `test_inference_scoring.py` | Training-time helpers that don't need a GPU, and episode scoring |
| `test_docs_*.py`, `test_readme_examples.py`, `test_client_docstring.py` | The docs stay true: links resolve, documented fields and tables match the code, examples run |
| `test_downsample_script.py`, `test_version.py` | Data provenance tooling and the package version |
| `test_remote.py` | The live Hugging Face Space. Skipped unless you pass `--run-network` |

When you add behaviour, add a test next to the closest existing one. Keep tests offline and fast:
use the in-process environment, or a local server as in `test_client_roundtrip.py`.

## Changes that affect results

MotorAssistEnv backs published benchmark and training numbers. If your change alters
environment dynamics, calibration, events, rewards, graders or task definitions:

- say so in the pull request and give before/after numbers for the affected tasks and seeds,
- update or regenerate the affected files in `outputs/` and any doc that quotes them
  (see [`outputs/README.md`](./outputs/README.md)),
- regenerate the golden scores with `python -m parkinsons_Motor.tests.golden` (the
  `test_golden_scores` test fails until you do) and explain the change,
- add a line to the `Unreleased` section of [CHANGELOG.md](./CHANGELOG.md).

The environment is deterministic for a given task and seed, so before/after comparisons are
exact.

## Research contributions

New tasks, patient profiles, clinical events or reward terms should cite their source:
a paper, clinical guideline or dataset, in the pull request and in the relevant doc.
Parameter ranges should stay within clinically reported values. Remember that this is a
research simulator, not a medical device (see the README's intended-use section).

## Third-party material and licensing

Contributions are accepted under the project's [MIT License](./LICENSE). If you add code,
data or assets from elsewhere, check that the licence allows it and add it to
[THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md). Never commit secrets: API keys belong
in a local `.env`, which is gitignored.

## Use of AI assistants

AI coding assistants are fine to use. You're responsible for every line you submit:
understand it, test it, and make sure it doesn't reproduce licensed code. If an assistant
did a substantial part of a change, mention it in the pull request description.

## Questions

Ask in [GitHub Discussions](https://github.com/VirusHacks/parkinson-disease/discussions) (Q&A for questions, Ideas for proposals) or open an issue for a bug. The [documentation site](https://virushacks.github.io/parkinson-disease/) covers the environment in detail.
