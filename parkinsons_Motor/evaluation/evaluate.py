"""Evaluate any registered policies across tasks and seeds.

    python -m parkinsons_Motor.evaluation.evaluate \\
        --policies safety_aware heuristic --tasks easy medium hard --seeds 0-9 \\
        --out outputs/eval/baselines

writes ``<out>.json`` (provenance, configuration, per-task summaries with 95%
confidence intervals, every episode) and ``<out>.csv`` (one row per episode),
and prints a Markdown table. Privileged policies are marked as oracles.
``--trajectories run.jsonl`` also keeps every step of every episode.
``--tasks`` also takes the groups ``public`` (easy, medium, hard), ``expert`` and ``all``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

from parkinsons_Motor import __version__
from parkinsons_Motor.evaluation.eval_suite import provenance, summarize_scores
from parkinsons_Motor.patient_profiles import PROFILE_REGISTRY
from parkinsons_Motor.policies import EpisodeResult, list_policies, make_policy, run_episode
from parkinsons_Motor.tasks.registry import TASK_REGISTRY

CSV_FIELDS = [
    "policy", "privileged", "task_id", "seed", "patient_profile_id",
    "score", "success", "n_steps", "total_reward",
]  # fmt: skip


# Each task's canonical id, in registry order; the other registry keys are legacy aliases.
CANONICAL_TASKS: list[str] = [key for key, task in TASK_REGISTRY.items() if key == task.task_id]
# Task groups accepted by --tasks, built from each task's difficulty in the registry.
TASK_GROUPS: dict[str, list[str]] = {
    "public": [t for t in CANONICAL_TASKS if TASK_REGISTRY[t].difficulty != "expert"],
    "expert": [t for t in CANONICAL_TASKS if TASK_REGISTRY[t].difficulty == "expert"],
    "all": list(CANONICAL_TASKS),
}


def task_spec(value: str) -> str:
    """argparse type for ``--tasks``: a task id, a legacy alias or a group name."""
    if value in TASK_GROUPS or value in TASK_REGISTRY:
        return value
    choices = ", ".join([*TASK_GROUPS, *CANONICAL_TASKS])
    raise argparse.ArgumentTypeError(f"unknown task {value!r} (choose from {choices})")


def expand_tasks(specs: Iterable[str]) -> list[str]:
    """Expand group names into their task ids, keeping order and dropping repeats.

    ``["public", "fragile_patient"]`` -> ``["easy", "medium", "hard", "fragile_patient"]``.
    Task ids and aliases are kept as given.
    """
    tasks: list[str] = []
    for spec in specs:
        for task_id in TASK_GROUPS.get(spec, [spec]):
            if task_id not in tasks:
                tasks.append(task_id)
    return tasks


class SeedSpecError(ValueError):
    """A ``--seeds`` value the evaluator cannot read."""


def parse_seeds(specs: Iterable[str]) -> list[int]:
    """Expand ranges and keep each seed once, in first-seen order.

    A seed is a whole number, or a range ``low-high`` of whole numbers where
    ``low`` is not larger than ``high``. Anything else raises ``SeedSpecError``
    with the offending value, so the CLI can refuse it instead of printing a
    traceback or evaluating an empty run.
    """
    seeds: list[int] = []
    for spec in specs:
        lo, sep, hi = spec.partition("-")
        try:
            low = int(lo)
            high = int(hi) if sep else low
        except ValueError:
            raise SeedSpecError(
                f"seed {spec!r} is not a whole number or a range like 0-9"
            ) from None
        if high < low:
            raise SeedSpecError(f"seed range {spec!r} runs backwards: {low} is larger than {high}")
        seeds.extend(range(low, high + 1))
    return list(dict.fromkeys(seeds))


def evaluate(
    policies: Sequence[str],
    tasks: Sequence[str],
    seeds: Sequence[int],
    *,
    patient_profile_id: str | None = None,
    trajectories: Path | None = None,
) -> dict[str, Any]:
    """Run every (policy, task, seed) episode and summarise per policy and task.

    With ``trajectories``, every step of every episode is also written there as
    JSONL, one trajectory per line (see ``DBSTrajectoryDataset.load_jsonl``).
    """
    if trajectories is not None:
        Path(trajectories).unlink(missing_ok=True)
    episodes: list[EpisodeResult] = []
    results: dict[str, dict[str, Any]] = {}
    for name in policies:
        privileged = make_policy(name).privileged
        results[name] = {"privileged": privileged, "tasks": {}}
        for task_id in tasks:
            runs = [
                run_episode(
                    make_policy(name),
                    task_id,
                    seed,
                    patient_profile_id=patient_profile_id,
                    record=trajectories is not None,
                )
                for seed in seeds
            ]
            episodes.extend(runs)
            if trajectories is not None:
                from parkinsons_Motor.training.trajectory import DBSTrajectoryDataset

                # run_episode(record=True) always attaches a trajectory.
                DBSTrajectoryDataset(
                    [r.trajectory for r in runs if r.trajectory is not None]
                ).save_jsonl(trajectories, append=True)
            summary = summarize_scores(r.score for r in runs)
            summary["success_rate"] = sum(r.success for r in runs) / len(runs)
            summary["threshold"] = TASK_REGISTRY[task_id].success_threshold
            results[name]["tasks"][task_id] = summary
    return {
        "provenance": provenance(),
        "config": {
            "policies": list(policies),
            "tasks": list(tasks),
            "seeds": list(seeds),
            "patient_profile_id": patient_profile_id,
        },
        "results": results,
        "episodes": [e.to_dict() for e in episodes],
    }


def to_markdown(report: dict[str, Any]) -> str:
    tasks = report["config"]["tasks"]
    lines = [
        f"Seeds: {report['config']['seeds']}. Mean score [95% CI], success rate.",
        "",
        "| Policy | " + " | ".join(tasks) + " |",
        "|---" * (len(tasks) + 1) + "|",
    ]
    for name, res in report["results"].items():
        label = f"{name} (oracle)" if res["privileged"] else name
        cells = [
            f"{s['mean']:.3f} [{s['ci95_low']:.3f}, {s['ci95_high']:.3f}], {s['success_rate']:.0%}"
            for s in (res["tasks"][t] for t in tasks)
        ]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


def report_paths(out: Path) -> tuple[Path, Path]:
    """The JSON and CSV files that ``write_report`` writes for ``out``."""
    return out.with_suffix(".json"), out.with_suffix(".csv")


def same_output_file(a: Path, b: Path) -> bool:
    """Whether writing ``a`` and then ``b`` would write the same file.

    Paths are first compared after resolving and normalizing them, so ``sub/../run.csv`` and
    an absolute ``run.csv`` match. When both paths already exist, ``os.path.samefile`` also
    catches names the text comparison can't see: another letter case on a case-insensitive
    file system (``Run.json`` and ``run.json`` on macOS and Windows) or a hard link. For a
    path that doesn't exist yet only the text comparison applies, so two new names that
    differ only in case on a case-insensitive file system are not caught.
    """
    if os.path.normcase(a.resolve()) == os.path.normcase(b.resolve()):
        return True
    try:
        return os.path.samefile(a, b)
    except OSError:  # at least one of them doesn't exist yet
        return False


def write_report(report: dict[str, Any], out: Path) -> tuple[Path, Path]:
    out.parent.mkdir(parents=True, exist_ok=True)
    json_path, csv_path = report_paths(out)
    json_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    with csv_path.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(report["episodes"])
    return json_path, csv_path


def main(argv: Sequence[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    ap.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    ap.add_argument("--policies", nargs="+", default=list_policies(), choices=list_policies())
    ap.add_argument(
        "--tasks",
        nargs="+",
        default=["public"],
        type=task_spec,
        metavar="TASK",
        help=(
            f"task ids or groups (default: public). public: {' '.join(TASK_GROUPS['public'])}. "
            f"expert: {' '.join(TASK_GROUPS['expert'])}. all: both groups. "
            "Legacy task aliases are still accepted."
        ),
    )
    ap.add_argument("--seeds", nargs="+", default=["0-9"], help="seeds or ranges, e.g. 0-9 42")
    ap.add_argument(
        "--patient-profile", default=None, help="patient profile id (default: the task's)"
    )
    ap.add_argument(
        "--list-profiles", action="store_true", help="list patient profile IDs and exit"
    )
    ap.add_argument("--out", type=Path, default=None, help="write <out>.json and <out>.csv")
    ap.add_argument(
        "--trajectories", type=Path, default=None, help="write every episode's steps as JSONL"
    )
    args = ap.parse_args(argv)
    if args.list_profiles:
        print("\n".join(PROFILE_REGISTRY))
        return

    # The trajectories are written first, so a report on the same file would replace them.
    # Checked before any episode runs or any file is touched.
    if args.out and args.trajectories:
        for path in report_paths(args.out):
            if same_output_file(path, args.trajectories):
                ap.error(
                    f"--trajectories {args.trajectories} is the report file {path} that "
                    f"--out {args.out} writes; choose another --trajectories path or --out name"
                )

    try:
        seeds = parse_seeds(args.seeds)
    except SeedSpecError as exc:
        ap.error(str(exc))

    report = evaluate(
        args.policies,
        expand_tasks(args.tasks),
        seeds,
        patient_profile_id=args.patient_profile,
        trajectories=args.trajectories,
    )
    print(to_markdown(report))
    if args.out:
        for path in write_report(report, args.out):
            print(f"wrote {path}")
    if args.trajectories:
        print(f"wrote {args.trajectories}")


if __name__ == "__main__":
    main()
