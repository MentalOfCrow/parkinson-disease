"""Episode trajectories: recording, JSONL round trip, and consistency with the grade."""

import pytest

from parkinsons_Motor.evaluation.evaluate import evaluate
from parkinsons_Motor.policies import make_policy, run_episode
from parkinsons_Motor.tasks.registry import TASK_REGISTRY
from parkinsons_Motor.training.trajectory import DBSTrajectory, DBSTrajectoryDataset


@pytest.fixture(scope="module")
def recorded():
    return run_episode(make_policy("heuristic"), "easy", seed=4, record=True)


def test_recording_keeps_every_step_and_the_final_grade(recorded):
    traj = recorded.trajectory
    assert traj.n_steps == recorded.n_steps == TASK_REGISTRY["easy"].n_steps
    assert traj.grader_score == pytest.approx(recorded.score)
    assert traj.success == recorded.success
    assert traj.total_reward == pytest.approx(recorded.total_reward)
    assert traj.steps[-1].done and not any(s.done for s in traj.steps[:-1])
    assert traj.amplitudes()[0] == pytest.approx(traj.steps[0].action["dbs_amplitude"])


def test_episode_constant_fields_are_stored_once():
    """They really are constant over an episode, so storing them once loses nothing."""
    from parkinsons_Motor.policies.rollout import (
        EPISODE_CONSTANT_FIELDS,
        EPISODE_CONSTANT_METADATA,
    )
    from parkinsons_Motor.server.parkinsons_Motor_environment import ParkinsonsMotorEnvironment

    env, policy = ParkinsonsMotorEnvironment(), make_policy("heuristic")
    obs = env.reset(task_id="hard", seed=4)
    policy.reset("hard", 4)
    first = obs
    while not obs.done:
        obs = env.step(policy.act(obs))
        for key in EPISODE_CONSTANT_FIELDS:
            assert getattr(obs, key) == getattr(first, key)
        for key in EPISODE_CONSTANT_METADATA:
            assert obs.metadata.get(key) == first.metadata.get(key)

    traj = run_episode(make_policy("heuristic"), "hard", seed=4, record=True).trajectory
    assert traj.metadata["task_description"] == first.metadata["task_description"]
    assert all("task_description" not in s.observation["metadata"] for s in traj.steps)


def test_not_recording_by_default():
    assert run_episode(make_policy("no_dbs"), "easy", seed=0).trajectory is None


def test_summary_dict_leaves_the_trajectory_out(recorded):
    assert "trajectory" not in recorded.to_dict()


def test_jsonl_round_trip(recorded, tmp_path):
    path = tmp_path / "t.jsonl"
    DBSTrajectoryDataset([recorded.trajectory]).save_jsonl(path)
    DBSTrajectoryDataset([recorded.trajectory]).save_jsonl(path, append=True)
    loaded = DBSTrajectoryDataset.load_jsonl(path)
    assert len(loaded) == 2
    assert loaded[0].to_dict() == loaded[1].to_dict()
    assert loaded[0].grader_score == pytest.approx(recorded.trajectory.grader_score)
    assert loaded[0].amplitudes() == pytest.approx(recorded.trajectory.amplitudes())


def test_load_dir_rejects_missing_directory(tmp_path):
    missing = tmp_path / "missing"

    with pytest.raises(FileNotFoundError, match="Trajectory directory does not exist"):
        DBSTrajectoryDataset.load_dir(missing)


def test_load_dir_rejects_regular_file(tmp_path):
    file_path = tmp_path / "trajectory.json"
    file_path.write_text("{}", encoding="utf-8")

    with pytest.raises(NotADirectoryError, match="Trajectory path is not a directory"):
        DBSTrajectoryDataset.load_dir(file_path)


def test_load_dir_accepts_empty_directory(tmp_path):
    empty = tmp_path / "empty"
    empty.mkdir()

    assert len(DBSTrajectoryDataset.load_dir(empty)) == 0


def test_load_dir_loads_json_files_in_filename_order(tmp_path):
    trajectories = tmp_path / "trajectories"
    trajectories.mkdir()
    DBSTrajectory(episode_id="second", task_id="easy").save(trajectories / "b.json")
    DBSTrajectory(episode_id="first", task_id="easy").save(trajectories / "a.json")
    (trajectories / "notes.txt").write_text("not a trajectory", encoding="utf-8")

    loaded = DBSTrajectoryDataset.load_dir(trajectories)

    assert [trajectory.episode_id for trajectory in loaded] == ["first", "second"]


def test_evaluator_writes_one_line_per_episode(tmp_path):
    path = tmp_path / "eval.jsonl"
    path.write_text("stale line\n")  # a previous run must not leak into this one
    report = evaluate(["const_mid", "heuristic"], ["easy"], [0, 1], trajectories=path)
    loaded = DBSTrajectoryDataset.load_jsonl(path)
    assert len(loaded) == len(report["episodes"]) == 4
    scores = {(t.policy, t.seed): t.grader_score for t in loaded}
    for e in report["episodes"]:
        assert scores[(e["policy"], e["seed"])] == pytest.approx(e["score"])


def test_save_dir_writes_ordinary_ids_as_file_names(tmp_path):
    out = tmp_path / "export"
    DBSTrajectoryDataset(
        [
            DBSTrajectory(episode_id="easy-0-heuristic", task_id="easy"),
            DBSTrajectory(episode_id="hard.4.llm", task_id="hard"),
        ]
    ).save_dir(out)

    assert sorted(p.name for p in out.iterdir()) == ["easy-0-heuristic.json", "hard.4.llm.json"]
    assert [t.episode_id for t in DBSTrajectoryDataset.load_dir(out)] == [
        "easy-0-heuristic",
        "hard.4.llm",
    ]


@pytest.mark.parametrize(
    "episode_id",
    [
        "../outside",
        "..\\outside",
        "nested/episode",
        "nested\\episode",
        "/tmp/outside",
        "\\outside",
        "C:\\outside",
        "C:/outside",
        "C:outside",
        "\\\\server\\share\\outside",
        "",
    ],
)
def test_save_dir_refuses_an_id_that_reads_as_a_path(tmp_path, episode_id):
    # A valid episode first: the bad one must stop the export before anything is written.
    out = tmp_path / "export"
    sentinel = tmp_path / "outside.json"
    sentinel.write_text("sentinel", encoding="utf-8")
    dataset = DBSTrajectoryDataset(
        [
            DBSTrajectory(episode_id="easy-0-heuristic", task_id="easy"),
            DBSTrajectory(episode_id=episode_id, task_id="easy"),
        ]
    )

    with pytest.raises(ValueError, match="episode_id"):
        dataset.save_dir(out)

    assert not out.exists(), "no partial export"
    assert sentinel.read_text(encoding="utf-8") == "sentinel"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["outside.json"]


def test_save_dir_names_the_invalid_id(tmp_path):
    dataset = DBSTrajectoryDataset([DBSTrajectory(episode_id="../outside", task_id="easy")])

    with pytest.raises(ValueError, match=r"'\.\./outside' contains a path separator"):
        dataset.save_dir(tmp_path / "export")


def test_save_dir_into_an_existing_directory_leaves_it_untouched_on_a_bad_id(tmp_path):
    out = tmp_path / "export"
    out.mkdir()
    (out / "keep.json").write_text("existing", encoding="utf-8")
    dataset = DBSTrajectoryDataset(
        [
            DBSTrajectory(episode_id="easy-0-heuristic", task_id="easy"),
            DBSTrajectory(episode_id="sub/dir", task_id="easy"),
        ]
    )

    with pytest.raises(ValueError):
        dataset.save_dir(out)

    assert sorted(p.name for p in out.iterdir()) == ["keep.json"]
    assert (out / "keep.json").read_text(encoding="utf-8") == "existing"
