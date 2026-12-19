"""Tests for the clinical-literature comparison in training/clinical_benchmark.py."""

import math

import pytest

from parkinsons_Motor.policies import make_policy, run_episode
from parkinsons_Motor.training import clinical_benchmark as cb
from parkinsons_Motor.training.trajectory import DBSTrajectory, DBSTrajectoryDataset


def _trajectory(policy: str) -> DBSTrajectory:
    trajectory = run_episode(make_policy(policy), "easy", seed=0, record=True).trajectory
    assert trajectory is not None
    return trajectory


@pytest.fixture(scope="module")
def trajectories() -> dict[str, DBSTrajectory]:
    # const_mid: 0.8 mA, 0.10 ms; const_high: 3.0 mA, 0.20 ms; no_dbs: 0 mA. All at 130 Hz.
    return {policy: _trajectory(policy) for policy in ("const_mid", "const_high", "no_dbs")}


def _dataset(trajectories: dict[str, DBSTrajectory], *policies: str) -> DBSTrajectoryDataset:
    return DBSTrajectoryDataset([trajectories[policy] for policy in policies])


def test_helpers_on_a_constant_policy(trajectories) -> None:
    dataset = _dataset(trajectories, "const_mid")
    assert cb._stim_on_fraction(dataset) == 1.0
    assert cb._median_amplitude(dataset) == pytest.approx(0.8)
    assert cb._mean_frequency(dataset) == pytest.approx(130.0)
    assert cb._mean_pulse_width(dataset) == pytest.approx(0.10)
    assert cb._energy_proxy(dataset) == pytest.approx(0.8 * 0.10 * 130.0)


def test_helpers_with_stimulation_off(trajectories) -> None:
    dataset = _dataset(trajectories, "no_dbs")
    assert cb._stim_on_fraction(dataset) == 0.0
    assert cb._median_amplitude(dataset) == 0.0
    assert cb._energy_proxy(dataset) == 0.0


def test_stim_on_fraction_counts_steps_across_trajectories(trajectories) -> None:
    # Two episodes of equal length, one stimulating and one not.
    assert cb._stim_on_fraction(_dataset(trajectories, "const_mid", "no_dbs")) == 0.5
    # The threshold is strict: 0.8 mA is not "on" above 0.8 mA.
    assert cb._stim_on_fraction(_dataset(trajectories, "const_mid"), on_thresh_mA=0.8) == 0.0


def test_median_amplitude_averages_the_middle_pair_for_an_even_count(trajectories) -> None:
    # 36 steps at 0.8 mA and 36 at 3.0 mA: the two middle values are 0.8 and 3.0.
    dataset = _dataset(trajectories, "const_mid", "const_high")
    assert cb._median_amplitude(dataset) == pytest.approx(1.9)


def test_helpers_on_an_empty_dataset() -> None:
    empty = DBSTrajectoryDataset()
    assert cb._stim_on_fraction(empty) == 0.0
    assert cb._median_amplitude(empty) == 0.0
    assert cb._mean_frequency(empty) == 0.0
    assert cb._mean_pulse_width(empty) == 0.0
    assert cb._energy_proxy(empty) == 0.0


def test_compare_to_literature_returns_one_entry_per_target(trajectories) -> None:
    results = cb.compare_to_literature(_dataset(trajectories, "const_mid"))
    assert len(results) == len(cb.CLINICAL_TARGETS)
    by_name = {result.name: result for result in results}
    assert set(by_name) == {
        "median_amplitude",
        "mean_frequency",
        "mean_pulse_width",
        "stim_on_fraction",
        "mean_energy_proxy",
    }
    assert by_name["median_amplitude"].details["in_window_2.0_3.0"] is False
    assert by_name["mean_frequency"].details["abs_deviation"] == pytest.approx(0.0)
    assert by_name["stim_on_fraction"].value == 1.0


def test_compare_to_literature_with_a_baseline_reports_reductions(trajectories) -> None:
    results = cb.compare_to_literature(
        _dataset(trajectories, "const_mid"), baseline=_dataset(trajectories, "const_high")
    )
    assert len(results) == len(cb.CLINICAL_TARGETS)
    by_name = {result.name: result for result in results}
    # Both policies stimulate on every step, so on-time is not reduced.
    assert by_name["stimulation_time_reduction_vs_baseline"].value == 0.0
    # Energy proxy 0.8 * 0.10 * 130 vs 3.0 * 0.20 * 130.
    assert by_name["energy_reduction_vs_baseline"].value == pytest.approx(1 - 10.4 / 78.0)


def test_compare_to_literature_flags_an_amplitude_in_the_clinical_window(trajectories) -> None:
    results = cb.compare_to_literature(_dataset(trajectories, "const_high"))
    median = next(result for result in results if result.name == "median_amplitude")
    assert median.value == pytest.approx(3.0)
    assert median.details["in_window_2.0_3.0"] is True


def test_reductions_are_clamped_at_zero_when_the_dataset_stimulates_more(trajectories) -> None:
    results = cb.compare_to_literature(
        _dataset(trajectories, "const_mid"), baseline=_dataset(trajectories, "no_dbs")
    )
    by_name = {result.name: result for result in results}
    assert by_name["stimulation_time_reduction_vs_baseline"].value == 0.0
    assert by_name["energy_reduction_vs_baseline"].value == 0.0


def test_clinical_targets_have_valid_and_unique_fields() -> None:
    assert cb.CLINICAL_TARGETS
    names: list[str] = []
    for target in cb.CLINICAL_TARGETS:
        assert isinstance(target, cb.LiteratureTarget)
        assert isinstance(target.name, str) and target.name.strip()
        assert math.isfinite(target.value) and target.value > 0
        assert isinstance(target.unit, str) and target.unit.strip()
        assert isinstance(target.citation, str) and target.citation.strip()
        names.append(target.name)
    assert len(names) == len(set(names))


def test_energy_proxy_handles_empty_dataset_and_empty_trajectory() -> None:
    empty_dataset = DBSTrajectoryDataset()
    empty_energy = cb._energy_proxy(empty_dataset)
    assert math.isfinite(empty_energy)
    assert empty_energy == 0.0

    zero_step_dataset = DBSTrajectoryDataset([DBSTrajectory(episode_id="empty", task_id="easy")])
    zero_step_energy = cb._energy_proxy(zero_step_dataset)
    assert math.isfinite(zero_step_energy)
    assert zero_step_energy == 0.0


def test_energy_proxy_handles_zero_stimulation_trajectory(trajectories) -> None:
    no_dbs_energy = cb._energy_proxy(_dataset(trajectories, "no_dbs"))
    assert math.isfinite(no_dbs_energy)
    assert no_dbs_energy == 0.0

    zero_traj = DBSTrajectory(episode_id="zero-stim", task_id="easy")
    zero_traj.add_step(
        action={"dbs_amplitude": 0.0, "dbs_pulse_width": 0.0, "dbs_frequency": 0.0},
        observation={},
        reward=0.0,
        done=True,
    )
    zero_energy = cb._energy_proxy(DBSTrajectoryDataset([zero_traj]))
    assert math.isfinite(zero_energy)
    assert zero_energy == 0.0
