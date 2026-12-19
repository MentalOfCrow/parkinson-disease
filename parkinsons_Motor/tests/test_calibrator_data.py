"""Tests for loading the Fleming calibration data."""

import dataclasses

import pytest

import parkinsons_Motor.brain_calibrator as calibrator

LFS_POINTER = (
    "version https://git-lfs.github.com/spec/v1\n"
    "oid sha256:1ca40573a0aa580c4809000d43417768bf2ab35be35c318b61bf3ff0c94bd2ad\n"
    "size 1742026\n"
)


def test_lfs_pointer_raises_clear_error(tmp_path, monkeypatch):
    (tmp_path / "Force_times.csv").write_text(LFS_POINTER)
    monkeypatch.setattr(calibrator, "_RESULTS", tmp_path)

    with pytest.raises(calibrator.CalibrationDataError, match="git lfs pull"):
        calibrator._csv("Force_times")


def test_real_csv_loads(tmp_path, monkeypatch):
    (tmp_path / "Force_times.csv").write_text("8.0e+03\n8.001e+03\n")
    monkeypatch.setattr(calibrator, "_RESULTS", tmp_path)

    data = calibrator._csv("Force_times")

    assert data is not None
    assert data.tolist() == pytest.approx([8000.0, 8001.0])


def test_shipped_data_is_not_lfs_pointers():
    # Guards against running the test suite on a checkout without LFS data.
    for path in sorted(calibrator._RESULTS.glob("*.csv")):
        calibrator._raise_if_lfs_pointer(path)


def _state_with_windows(n):
    # Windows differ only in t_s, so a test can tell which one came back.
    empty = calibrator.CalibratedBrainState()
    base = calibrator.get_window_at(empty, 0.0)
    state = calibrator.CalibratedBrainState()
    state.timeline = [dataclasses.replace(base, t_s=float(i)) for i in range(n)]
    return state


@pytest.mark.parametrize("idx", [0, 5, -1])
def test_get_window_idx_on_empty_timeline_raises_clear_error(idx):
    state = calibrator.CalibratedBrainState()

    with pytest.raises(ValueError, match="timeline is empty"):
        calibrator.get_window_idx(state, idx)


def test_get_window_at_on_empty_timeline_still_gives_a_default_window():
    # The two helpers differ on purpose: only the index lookup refuses an empty timeline.
    window = calibrator.get_window_at(calibrator.CalibratedBrainState(), 3.0)

    assert window.t_s == 3.0
    assert window.beta_arv == 0


@pytest.mark.parametrize("idx, expected_t_s", [(0, 0.0), (1, 1.0), (2, 2.0), (-4, 0.0), (99, 2.0)])
def test_get_window_idx_clamps_to_the_timeline(idx, expected_t_s):
    state = _state_with_windows(3)

    assert calibrator.get_window_idx(state, idx).t_s == expected_t_s
