
from backend.research.cancellation import CancellationManager


def test_register_creates_independent_event():
    manager = CancellationManager()

    event = manager.register(1)

    assert event is not None
    assert not event.is_set()
    assert manager.get(1) is event


def test_request_cancel_sets_event():
    manager = CancellationManager()
    manager.register(1)

    assert manager.request_cancel(1) is True
    assert manager.is_cancelled(1) is True


def test_cancelling_one_session_does_not_cancel_another():
    manager = CancellationManager()

    manager.register(1)
    manager.register(2)

    manager.request_cancel(1)

    assert manager.is_cancelled(1) is True
    assert manager.is_cancelled(2) is False


def test_request_cancel_returns_false_for_unregistered_session():
    manager = CancellationManager()

    assert manager.request_cancel(999) is False


def test_clear_removes_session_signal():
    manager = CancellationManager()
    manager.register(1)

    manager.clear(1)

    assert manager.get(1) is None
    assert manager.is_cancelled(1) is False


def test_reregister_creates_fresh_event():
    manager = CancellationManager()

    old_event = manager.register(1)
    old_event.set()

    new_event = manager.register(1)

    assert new_event is not old_event
    assert not new_event.is_set()
