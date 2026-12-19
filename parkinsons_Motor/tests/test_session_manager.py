"""Tests for the live viewer's in-memory session registry (demo/session_manager.py)."""

from uuid import UUID

from parkinsons_Motor.demo.agent_runner import DemoConfig
from parkinsons_Motor.demo.session_manager import DemoSession, DemoSessionManager

# The manager only stores the config; nothing here starts an agent or an LLM.
CONFIG = DemoConfig(task_id="easy", agent_type="heuristic")


def test_create_returns_a_session_that_get_finds_by_id() -> None:
    manager = DemoSessionManager()
    session = manager.create(CONFIG)

    assert isinstance(session, DemoSession)
    assert UUID(session.session_id)
    assert session.config is CONFIG
    assert session.stopped is False
    assert session.events_sent == 0
    assert manager.get(session.session_id) is session


def test_separate_managers_do_not_share_sessions() -> None:
    first_manager = DemoSessionManager()
    second_manager = DemoSessionManager()

    assert first_manager.sessions == {}
    session = first_manager.create(CONFIG)

    assert second_manager.get(session.session_id) is None
    assert second_manager.sessions == {}


def test_each_session_gets_its_own_id() -> None:
    manager = DemoSessionManager()
    first = manager.create(CONFIG)
    second = manager.create(DemoConfig(task_id="hard", agent_type="heuristic"))

    assert first.session_id != second.session_id
    assert manager.get(first.session_id) is first
    assert manager.get(second.session_id) is second


def test_get_returns_none_for_an_unknown_id() -> None:
    manager = DemoSessionManager()
    manager.create(CONFIG)

    assert manager.get("no-such-session") is None


def test_stop_marks_a_running_session_stopped() -> None:
    manager = DemoSessionManager()
    session = manager.create(CONFIG)
    other = manager.create(CONFIG)

    assert manager.stop(session.session_id) is True
    assert session.stopped is True
    assert other.stopped is False
    # Calling stop again on an already-stopped session is idempotent.
    assert manager.stop(session.session_id) is True
    assert session.stopped is True
    # A stopped session stays registered until it is removed.
    assert manager.get(session.session_id) is session


def test_stop_returns_false_for_an_unknown_id() -> None:
    manager = DemoSessionManager()

    assert manager.stop("no-such-session") is False


def test_remove_makes_the_session_disappear() -> None:
    manager = DemoSessionManager()
    kept = manager.create(CONFIG)
    removed = manager.create(CONFIG)

    manager.remove(removed.session_id)

    assert manager.get(removed.session_id) is None
    assert manager.stop(removed.session_id) is False
    assert manager.get(kept.session_id) is kept


def test_remove_ignores_an_unknown_id() -> None:
    manager = DemoSessionManager()
    session = manager.create(CONFIG)

    manager.remove("no-such-session")

    assert manager.get(session.session_id) is session


def test_remove_twice_is_a_noop_and_keeps_other_sessions() -> None:
    manager = DemoSessionManager()
    kept = manager.create(CONFIG)
    removed = manager.create(CONFIG)

    manager.remove(removed.session_id)
    manager.remove(removed.session_id)

    assert manager.get(removed.session_id) is None
    assert manager.get(kept.session_id) is kept
