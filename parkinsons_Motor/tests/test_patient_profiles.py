"""Patient profiles: the registry, and which profiles each task draws."""

import dataclasses
from pathlib import Path

import pytest
import yaml

from parkinsons_Motor.core.patient_profiles import PatientProfile, get_profile, get_profiles
from parkinsons_Motor.patient_profiles import PROFILE_REGISTRY
from parkinsons_Motor.server.parkinsons_Motor_environment import ParkinsonsMotorEnvironment
from parkinsons_Motor.tasks.registry import TASK_REGISTRY

MANIFEST = Path(__file__).resolve().parents[1] / "openenv.yaml"
PUBLIC_TASKS = [task["id"] for task in yaml.safe_load(MANIFEST.read_text())["tasks"]]
SCALE_FIELDS = [
    f.name
    for f in dataclasses.fields(PatientProfile)
    if f.name not in ("profile_id", "description")
]


def test_the_four_documented_profiles_exist() -> None:
    assert set(PROFILE_REGISTRY) == {"balanced", "responsive", "fragile", "refractory"}


def test_balanced_is_the_nominal_patient() -> None:
    balanced = get_profile("balanced")
    for name in ("beta_scale", "tremor_scale", "force_scale", "entrainment_scale", "max_amp_scale"):
        assert getattr(balanced, name) == 1.0, name


@pytest.mark.parametrize("profile_id", sorted(PROFILE_REGISTRY))
def test_coefficients_are_positive_and_moderate(profile_id: str) -> None:
    profile = get_profile(profile_id)
    for name in SCALE_FIELDS:
        value = getattr(profile, name)
        assert 0.0 < value <= 3.0, f"{profile_id}.{name} = {value}"


def test_unknown_profile_raises_a_helpful_error() -> None:
    with pytest.raises(ValueError, match="Available"):
        get_profile("nonexistent")


def test_get_profiles_preserves_order() -> None:
    ids = ["refractory", "balanced"]
    assert [p.profile_id for p in get_profiles(ids)] == ids


def test_get_profile_returns_registered_profile_for_all_ids() -> None:
    for profile_id, expected in PROFILE_REGISTRY.items():
        assert get_profile(profile_id) == expected


def test_unknown_profile_error_names_id_and_available_profiles() -> None:
    with pytest.raises(ValueError) as exc_info:
        get_profile("missing_profile")

    message = str(exc_info.value)
    assert "missing_profile" in message
    for available_id in PROFILE_REGISTRY:
        assert available_id in message


def test_get_profiles_preserves_reversed_order() -> None:
    reversed_ids = list(reversed(list(PROFILE_REGISTRY)))
    result = get_profiles(reversed_ids)
    assert [p.profile_id for p in result] == reversed_ids
    assert result == [PROFILE_REGISTRY[pid] for pid in reversed_ids]


def test_get_profiles_preserves_repeated_ids() -> None:
    ids = ["balanced", "fragile", "balanced", "refractory", "balanced"]
    result = get_profiles(ids)
    assert [p.profile_id for p in result] == ids
    assert result == [PROFILE_REGISTRY[pid] for pid in ids]


@pytest.mark.parametrize(
    "empty_input",
    [
        [],
        (),
        (pid for pid in ()),
    ],
)
def test_get_profiles_handles_empty_iterables(empty_input) -> None:
    assert get_profiles(empty_input) == []


def test_get_profiles_accepts_generator_of_valid_ids() -> None:
    ids = ("responsive", "fragile")
    result = get_profiles(pid for pid in ids)
    assert [p.profile_id for p in result] == list(ids)


def test_get_profiles_raises_on_any_unknown_id() -> None:
    with pytest.raises(ValueError) as exc_info:
        get_profiles(["balanced", "unknown_profile", "fragile"])

    message = str(exc_info.value)
    assert "unknown_profile" in message
    for available_id in PROFILE_REGISTRY:
        assert available_id in message


@pytest.mark.parametrize("task_id", PUBLIC_TASKS)
def test_every_task_draws_only_its_allowed_profiles(task_id: str) -> None:
    allowed = set(TASK_REGISTRY[task_id].patient_profile_ids)
    assert allowed <= set(PROFILE_REGISTRY)
    env = ParkinsonsMotorEnvironment()
    drawn = {env.reset(task_id=task_id, seed=s).metadata["patient_profile_id"] for s in range(12)}
    assert drawn <= allowed


def test_personalization_task_covers_all_profiles() -> None:
    env = ParkinsonsMotorEnvironment()
    drawn = {
        env.reset(task_id="personalization_generalization", seed=s).metadata["patient_profile_id"]
        for s in range(40)
    }
    assert drawn == set(PROFILE_REGISTRY)
