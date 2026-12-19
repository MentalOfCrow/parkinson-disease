"""DBS trajectory serialisation and dataset utilities.

A ``DBSTrajectory`` stores the full history of one closed-loop DBS episode
(task_id, seed, per-step DBS action, observation, reward, grader components)
in a format that supports:

  - offline analysis of policy behaviour
  - replay against the deterministic grader
  - simulator calibration (compare simulated traces to clinical Little et al.
    2016 traces of adaptive DBS)
  - clinical-literature benchmarking (see
    :mod:`parkinsons_Motor.training.clinical_benchmark`)

Follows the layout of a comparable OpenEnv training setup
([mhtruong1031/OpenENV-Hackathon] ``training/trajectory.py``), a
familiar shape - but specialised for our continuous-control DBS setting
(amplitude / pulse-width / frequency triple per step) instead of the
discrete experiment-action enum the bio-env used.
"""

from __future__ import annotations

import copy
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any


def _snapshot(value: Any) -> Any:
    """Copy of a JSON-compatible value that shares no mutable container with ``value``.

    Dictionaries, lists and tuples are rebuilt at every level; strings, numbers,
    booleans and ``None`` are immutable and kept as they are. Anything else (an
    array, say) is deep-copied, so a recorded step never changes when the caller
    later mutates or reuses what it passed in.
    """
    if value is None or isinstance(value, str | int | float | bool):
        return value
    if not isinstance(value, dict | list | tuple):
        return copy.deepcopy(value)

    # Build nested JSON containers iteratively: valid saved data can be deeper
    # than Python's recursion limit. JSON-compatible input is acyclic.
    memo: dict[int, Any] = {}
    stack = [(value, False)]
    while stack:
        current, ready = stack.pop()
        identity = id(current)
        if identity in memo:
            continue
        if not ready:
            stack.append((current, True))
            children = current.values() if isinstance(current, dict) else current
            for child in children:
                if isinstance(child, dict | list | tuple) and id(child) not in memo:
                    stack.append((child, False))
            continue
        if isinstance(current, dict):
            memo[identity] = {
                key: memo[id(item)] if isinstance(item, dict | list | tuple) else item
                for key, item in current.items()
            }
        elif isinstance(current, list):
            memo[identity] = [
                memo[id(item)] if isinstance(item, dict | list | tuple) else item
                for item in current
            ]
        else:
            memo[identity] = tuple(
                memo[id(item)] if isinstance(item, dict | list | tuple) else item
                for item in current
            )
    return memo[id(value)]


def _snapshot_mapping(mapping: Mapping[str, Any]) -> dict[str, Any]:
    """A plain ``dict`` snapshot of a step's action or observation mapping."""
    return {key: _snapshot(item) for key, item in mapping.items()}


@dataclass
class DBSTrajectoryStep:
    """One simulator step: action emitted by the agent + the env's response."""

    step_index: int
    action: dict[str, Any]  # dbs_amplitude / dbs_pulse_width / dbs_frequency / motor_command
    observation: dict[str, Any]  # full ParkinsonsMotorObservation.model_dump()
    reward: float  # env step reward
    done: bool
    parsed: bool = True  # did parse_action succeed for this turn
    completion_text: str | None = None  # raw LLM completion (optional, for debug)


@dataclass
class DBSTrajectory:
    """Complete record of one Parkinson's-Motor episode.

    Compared to the lightweight :class:`parkinsons_Motor.train.Trajectory`
    used by the GRPO rollout (which only carries token IDs + rewards because
    that's all GRPO needs), this version is a **fully serialisable, JSON-safe
    artifact** suitable for replay, evaluation, calibration, and
    inspection.
    """

    episode_id: str  # uuid or composite "task-seed-policy"
    task_id: str  # e.g. "easy" / "medium" / "hard"
    seed: int | None = None
    policy: str = "llm"  # "llm" | "heuristic" | "constant" | ...
    steps: list[DBSTrajectoryStep] = field(default_factory=list)
    total_reward: float = 0.0  # sum of step rewards
    grader_score: float = 0.0  # final deterministic grader score in [0, 1]
    grader_components: dict[str, float] = field(default_factory=dict)
    success: bool = False  # grader_score >= task threshold
    invalid_count: int = 0  # turns with unparseable LLM output
    env_error: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    # ── construction helpers ────────────────────────────────────────────

    def add_step(
        self,
        action: dict[str, Any],
        observation: dict[str, Any],
        reward: float,
        done: bool,
        *,
        parsed: bool = True,
        completion_text: str | None = None,
    ) -> None:
        """Append one step. Updates ``total_reward`` and finalises grader state on done.

        The step stores snapshots of ``action`` and ``observation``, nested
        dictionaries and lists included: changing or reusing them after this
        call does not change the recorded step.
        """
        self.steps.append(
            DBSTrajectoryStep(
                step_index=len(self.steps),
                action=_snapshot_mapping(action),
                observation=_snapshot_mapping(observation),
                reward=float(reward),
                done=bool(done),
                parsed=bool(parsed),
                completion_text=completion_text,
            )
        )
        self.total_reward += float(reward)
        if not parsed:
            self.invalid_count += 1
        if done:
            self.grader_score = max(0.0, float(observation.get("grader_score", 0.0)))
            self.success = bool(observation.get("episode_success", False))
            gc = observation.get("grader_components") or {}
            if isinstance(gc, dict):
                self.grader_components = {str(k): float(v) for k, v in gc.items()}

    # ── dunder ──────────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self.steps)

    @property
    def n_steps(self) -> int:
        return len(self.steps)

    @property
    def mean_reward(self) -> float:
        return self.total_reward / max(1, len(self.steps))

    # ── serialisation ───────────────────────────────────────────────────

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "task_id": self.task_id,
            "seed": self.seed,
            "policy": self.policy,
            "steps": [
                {
                    "step_index": s.step_index,
                    "action": s.action,
                    "observation": s.observation,
                    "reward": s.reward,
                    "done": s.done,
                    "parsed": s.parsed,
                    "completion_text": s.completion_text,
                }
                for s in self.steps
            ],
            "total_reward": self.total_reward,
            "grader_score": self.grader_score,
            "grader_components": self.grader_components,
            "success": self.success,
            "invalid_count": self.invalid_count,
            "env_error": self.env_error,
            "metadata": self.metadata,
        }

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, default=str)

    @classmethod
    def load(cls, path: str | Path) -> DBSTrajectory:
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> DBSTrajectory:
        traj = cls(
            episode_id=d["episode_id"],
            task_id=d["task_id"],
            seed=d.get("seed"),
            policy=d.get("policy", "llm"),
            total_reward=d.get("total_reward", 0.0),
            grader_score=d.get("grader_score", 0.0),
            grader_components=d.get("grader_components", {}) or {},
            success=d.get("success", False),
            invalid_count=d.get("invalid_count", 0),
            env_error=d.get("env_error"),
            metadata=d.get("metadata", {}) or {},
        )
        for s in d.get("steps", []):
            traj.steps.append(
                DBSTrajectoryStep(
                    step_index=s["step_index"],
                    action=s["action"],
                    observation=s["observation"],
                    reward=s["reward"],
                    done=s["done"],
                    parsed=s.get("parsed", True),
                    completion_text=s.get("completion_text"),
                )
            )
        return traj

    # ── physiology helpers (used by eval / clinical-benchmark) ───────────

    def amplitudes(self) -> list[float]:
        return [float(s.action.get("dbs_amplitude", 0.0)) for s in self.steps]

    def beta_arvs(self) -> list[float]:
        return [float(s.observation.get("beta_arv", 0.0)) for s in self.steps]

    def tremor_arvs(self) -> list[float]:
        return [float(s.observation.get("tremor_arv", 0.0)) for s in self.steps]

    def side_effect_load_series(self) -> list[float]:
        return [float(s.observation.get("side_effect_load", 0.0)) for s in self.steps]


def export_filename(episode_id: str) -> str:
    """The file name :meth:`DBSTrajectoryDataset.save_dir` writes an episode to.

    Episode IDs are record names, not paths, so one is used as a file name only
    as it stands: ``<episode_id>.json``, never rewritten. An ID that a file
    system would read as a path is refused with a :class:`ValueError`: an
    empty ID, one containing ``/`` or ``\\``, and an absolute or
    drive-qualified spelling on POSIX or Windows (``/tmp/x``, ``C:\\x``,
    ``C:x``, ``\\\\server\\share``).
    """
    if not isinstance(episode_id, str) or not episode_id:
        raise ValueError(
            f"episode_id {episode_id!r} can't be a file name: it must be a non-empty string"
        )
    if "/" in episode_id or "\\" in episode_id:
        raise ValueError(
            f"episode_id {episode_id!r} contains a path separator ('/' or '\\'), "
            "so it would be written outside the export directory or into a subdirectory"
        )
    if PurePosixPath(episode_id).is_absolute() or PureWindowsPath(episode_id).drive:
        raise ValueError(
            f"episode_id {episode_id!r} is an absolute or drive-qualified path, not a file name"
        )
    return f"{episode_id}.json"


class DBSTrajectoryDataset:
    """In-memory collection of trajectories with convenience accessors.

    Lets anyone replay any rollout from disk, with the same surface as
    comparable OpenEnv training setups.
    """

    def __init__(self, trajectories: Sequence[DBSTrajectory] | None = None):
        self.trajectories: list[DBSTrajectory] = list(trajectories or [])

    def __len__(self) -> int:
        return len(self.trajectories)

    def __getitem__(self, idx: int) -> DBSTrajectory:
        return self.trajectories[idx]

    def __iter__(self):
        return iter(self.trajectories)

    def add(self, traj: DBSTrajectory) -> None:
        self.trajectories.append(traj)

    def filter_successful(self) -> DBSTrajectoryDataset:
        return DBSTrajectoryDataset([t for t in self.trajectories if t.success])

    def filter_by_task(self, task_id: str) -> DBSTrajectoryDataset:
        return DBSTrajectoryDataset([t for t in self.trajectories if t.task_id == task_id])

    def filter_by_policy(self, policy: str) -> DBSTrajectoryDataset:
        return DBSTrajectoryDataset([t for t in self.trajectories if t.policy == policy])

    def save_dir(self, directory: str | Path) -> None:
        """Write each trajectory to ``<directory>/<episode_id>.json``.

        Every episode ID is checked with :func:`export_filename` before the
        directory is created or any file is written, so an ID that reads as a
        path raises :class:`ValueError` and leaves no partial export.
        """
        names = [export_filename(t.episode_id) for t in self.trajectories]
        d = Path(directory)
        d.mkdir(parents=True, exist_ok=True)
        for t, name in zip(self.trajectories, names, strict=True):
            t.save(d / name)

    @classmethod
    def load_dir(cls, directory: str | Path) -> DBSTrajectoryDataset:
        d = Path(directory)
        if not d.exists():
            raise FileNotFoundError(f"Trajectory directory does not exist: {d}")
        if not d.is_dir():
            raise NotADirectoryError(f"Trajectory path is not a directory: {d}")
        return cls([DBSTrajectory.load(p) for p in sorted(d.glob("*.json"))])

    def save_jsonl(self, path: str | Path, *, append: bool = False) -> None:
        """Write one trajectory per line (compact, appendable, streamable)."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a" if append else "w", encoding="utf-8") as f:
            for t in self.trajectories:
                f.write(json.dumps(t.to_dict(), default=str) + "\n")

    @classmethod
    def load_jsonl(cls, path: str | Path) -> DBSTrajectoryDataset:
        with open(path, encoding="utf-8") as f:
            return cls([DBSTrajectory.from_dict(json.loads(line)) for line in f if line.strip()])

    def summary(self) -> dict[str, Any]:
        if not self.trajectories:
            return {"n": 0}
        rewards = [t.total_reward for t in self.trajectories]
        graders = [t.grader_score for t in self.trajectories]
        lengths = [t.n_steps for t in self.trajectories]
        success = [t.success for t in self.trajectories]
        return {
            "n": len(self.trajectories),
            "success_rate": sum(success) / len(self.trajectories),
            "mean_total_reward": sum(rewards) / len(rewards),
            "mean_grader_score": sum(graders) / len(graders),
            "mean_episode_len": sum(lengths) / len(lengths),
            "max_grader_score": max(graders),
            "min_grader_score": min(graders),
            "tasks": sorted({t.task_id for t in self.trajectories}),
            "policies": sorted({t.policy for t in self.trajectories}),
        }


__all__ = [
    "DBSTrajectory",
    "DBSTrajectoryDataset",
    "DBSTrajectoryStep",
]
