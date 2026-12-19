"""Smoke tests for the training plots in training/plots.py.

Each plot is drawn from small synthetic inputs and must write a non-empty PNG.
matplotlib and pandas come from the ``analysis`` extra, so the module is skipped
cleanly when they are not installed.
"""

from pathlib import Path

import pytest

matplotlib = pytest.importorskip("matplotlib")
pd = pytest.importorskip("pandas")
matplotlib.use("Agg")

from parkinsons_Motor.train import Trajectory, make_episode_logger  # noqa: E402
from parkinsons_Motor.training import plots  # noqa: E402

PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def _assert_png(path: Path) -> None:
    assert path.is_file()
    data = path.read_bytes()
    assert data.startswith(PNG_SIGNATURE)
    assert len(data) > len(PNG_SIGNATURE)


def _breakdown(score: float, success: bool) -> dict[str, float]:
    return {
        "reward_total": score - 0.1,
        "reward_grader": score,
        "reward_dense": 0.2,
        "reward_format": 0.05,
        "reward_invalid_penalty": -0.1,
        "reward_env_error": 0.0,
        "grader_score": score,
        "dense_reward_mean": 0.4,
        "n_steps": 36,
        "invalid_count": 1,
        "episode_success": success,
    }


@pytest.fixture
def episode_csv(tmp_path: Path) -> Path:
    """A short per-episode log, written by the same logger training uses."""
    csv_path = tmp_path / "episodes.csv"
    log_episode = make_episode_logger(csv_path)
    for i, task_id in enumerate(["easy", "medium", "easy", "hard", "medium", "easy"]):
        log_episode(task_id, i, _breakdown(0.3 + 0.05 * i, success=i % 2 == 0))
    return csv_path


LOG_HISTORY = [
    {"step": 1, "loss": 0.9, "reward": 0.1, "kl": 0.00, "grad_norm": 2.0, "learning_rate": 1e-5},
    {"step": 2, "loss": 0.7, "reward": 0.2, "kl": 0.01, "grad_norm": 1.5},
    {"step": 3, "loss": 0.6, "reward": 0.3, "kl": 0.02, "grad_norm": 1.1},
]

BASELINE_RESULTS = [
    {"task_id": "easy", "mean_score": 0.55, "std_score": 0.02, "pass_rate": 0.6},
    {"task_id": "medium", "mean_score": 0.40, "std_score": 0.05, "pass_rate": 0.0},
]
TRAINED_RESULTS = [
    {"task_id": "easy", "mean_score": 0.62, "std_score": 0.03, "pass_rate": 1.0},
    {"task_id": "medium", "mean_score": 0.38, "std_score": 0.04, "pass_rate": 0.0},
    {"task_id": "hard", "mean_score": 0.20, "std_score": 0.06, "pass_rate": 0.0},
]


def _history(amps: list[float]) -> list[str]:
    # The format rollout_episode_async writes into Trajectory.history.
    return [
        f"step={i} amp={amp:.2f} => beta=0.{60 - i:02d}0 tremor=0.100 se=0.0{i}0 r=+0.50"
        for i, amp in enumerate(amps)
    ]


def test_plot_training_dashboard(episode_csv: Path, tmp_path: Path) -> None:
    out = plots.plot_training_dashboard(episode_csv, tmp_path / "nested" / "dashboard.png")
    _assert_png(out)


def test_plot_training_dashboard_with_explicit_tasks(episode_csv: Path, tmp_path: Path) -> None:
    out = plots.plot_training_dashboard(
        episode_csv, tmp_path / "dashboard.png", train_tasks=["easy", "hard"]
    )
    _assert_png(out)


def test_plot_training_dashboard_rejects_one_missing_column(
    episode_csv: Path, tmp_path: Path
) -> None:
    import matplotlib.pyplot as plt

    bad_csv = tmp_path / "missing_one.csv"
    pd.read_csv(episode_csv).drop(columns=["grader_score"]).to_csv(bad_csv, index=False)

    before = set(plt.get_fignums())
    with pytest.raises(ValueError) as exc_info:
        plots.plot_training_dashboard(bad_csv, tmp_path / "dashboard.png")

    msg = str(exc_info.value)
    assert "training episode-log" in msg
    assert "grader_score" in msg
    assert set(plt.get_fignums()) == before


def test_plot_training_dashboard_rejects_multiple_missing_columns_in_order(
    episode_csv: Path, tmp_path: Path
) -> None:
    bad_csv = tmp_path / "missing_many.csv"
    pd.read_csv(episode_csv).drop(columns=["reward_dense", "task_id", "step"]).to_csv(
        bad_csv, index=False
    )

    with pytest.raises(ValueError) as exc_info:
        plots.plot_training_dashboard(bad_csv, tmp_path / "dashboard.png")

    msg = str(exc_info.value)
    assert "training episode-log" in msg
    assert "step, task_id, reward_dense" in msg


def test_plot_training_dashboard_accepts_extra_columns(episode_csv: Path, tmp_path: Path) -> None:
    extra_csv = tmp_path / "extra_cols.csv"
    df = pd.read_csv(episode_csv)
    df["extra_note"] = "ok"
    df["custom_metric"] = 42.0
    df.to_csv(extra_csv, index=False)

    out = plots.plot_training_dashboard(extra_csv, tmp_path / "dashboard.png")
    _assert_png(out)


def test_plot_training_loss(tmp_path: Path) -> None:
    _assert_png(plots.plot_training_loss(LOG_HISTORY, tmp_path / "loss.png"))


def test_plot_training_loss_tolerates_missing_and_bad_values(tmp_path: Path) -> None:
    # No "kl" or "grad_norm" values at all, a non-numeric loss, and a non-mapping row.
    history = [{"loss": 0.5}, {"loss": "nan?"}, "not a row", {"step": 4, "reward": 0.2}]
    _assert_png(plots.plot_training_loss(history, tmp_path / "loss.png"))


def test_plot_training_loss_skips_row_with_invalid_step(tmp_path: Path) -> None:
    # A valid loss with an unconvertible step must not leave the value
    # series longer than the step series. The valid rows still plot.
    history = [
        {"step": 1, "loss": 0.9, "reward": 0.1},
        {"step": "not-a-step", "loss": 0.8, "reward": 0.15},
        {"step": 3, "loss": 0.6, "reward": 0.3},
    ]
    _assert_png(plots.plot_training_loss(history, tmp_path / "loss.png"))


def test_plot_baseline_vs_trained(tmp_path: Path) -> None:
    out = plots.plot_baseline_vs_trained(BASELINE_RESULTS, TRAINED_RESULTS, tmp_path / "cmp.png")
    _assert_png(out)


def test_compare_trajectories_from_mappings(tmp_path: Path) -> None:
    base = {
        "task_id": "easy",
        "seed": 0,
        "grader_score": 0.55,
        "episode_success": True,
        "history": [*_history([0.8, 0.8, 0.8]), "malformed line", "amp=1.0 without a step"],
    }
    trained = {
        "task_id": "easy",
        "seed": 0,
        "grader_score": 0.61,
        "episode_success": True,
        "history": _history([0.5, 1.0, 1.2]),
    }
    _assert_png(plots.compare_trajectories(base, trained, tmp_path / "traj.png"))


def test_compare_trajectories_skips_line_with_invalid_amplitude(tmp_path: Path) -> None:
    # A valid step with an unconvertible amplitude must not leave the step
    # series longer than the amplitude series. The valid lines still plot.
    base = {
        "task_id": "easy",
        "seed": 0,
        "grader_score": 0.55,
        "episode_success": True,
        "history": [
            *_history([0.8, 0.8]),
            "step=2 amp=not-a-number => beta=0.500 tremor=0.100 se=0.020 r=+0.50",
            "step=3 amp=0.90 => beta=0.500 tremor=0.100 se=0.030 r=+0.50",
        ],
    }
    trained = {
        "task_id": "easy",
        "seed": 0,
        "grader_score": 0.61,
        "episode_success": True,
        "history": _history([0.5, 1.0, 1.2]),
    }
    _assert_png(plots.compare_trajectories(base, trained, tmp_path / "traj.png"))


def test_compare_trajectories_from_trajectory_objects(tmp_path: Path) -> None:
    base = Trajectory(task_id="medium", seed=3, history=_history([0.8, 0.8]), grader_score=0.4)
    trained = Trajectory(
        task_id="medium",
        seed=3,
        history=_history([0.6, 1.1]),
        grader_score=0.5,
        episode_success=True,
    )
    out = plots.compare_trajectories(base, trained, tmp_path / "traj.png", title="custom title")
    _assert_png(out)


def test_save_training_plots_writes_every_plot(episode_csv: Path, tmp_path: Path) -> None:
    base = {"task_id": "easy", "seed": 0, "grader_score": 0.5, "history": _history([0.8])}
    trained = {"task_id": "easy", "seed": 0, "grader_score": 0.6, "history": _history([1.0])}

    paths = plots.save_training_plots(
        episode_csv,
        tmp_path / "plots",
        log_history=LOG_HISTORY,
        baseline_results=BASELINE_RESULTS,
        trained_results=TRAINED_RESULTS,
        base_trajectory=base,
        trained_trajectory=trained,
    )

    assert set(paths) == {"dashboard", "loss", "comparison", "trajectory"}
    for path in paths.values():
        _assert_png(path)


def test_save_training_plots_draws_only_the_dashboard_by_default(
    episode_csv: Path, tmp_path: Path
) -> None:
    paths = plots.save_training_plots(episode_csv, tmp_path / "plots")

    assert set(paths) == {"dashboard"}
    _assert_png(paths["dashboard"])


def test_plots_close_the_figure_when_saving_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A failed save raised out of the helper before plt.close, so a long-running
    # notebook or training process kept the figure (and its memory) alive.
    def boom(*_args, **_kwargs):
        raise OSError("disk full")

    import matplotlib.pyplot as plt
    from matplotlib.figure import Figure

    monkeypatch.setattr(Figure, "savefig", boom)
    before = set(plt.get_fignums())
    for draw in (
        lambda p: plots.plot_training_loss(LOG_HISTORY, p),
        lambda p: plots.plot_baseline_vs_trained(BASELINE_RESULTS, TRAINED_RESULTS, p),
    ):
        with pytest.raises(OSError):
            draw(tmp_path / "unused.png")
        assert set(plt.get_fignums()) == before, "the figure stayed open after a failed save"
