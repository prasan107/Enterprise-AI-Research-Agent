
import threading

import pytest

from backend.research.cancellation import ResearchCancelled
from backend.services.rate_limiter import RateLimiter


def test_acquire_allows_request_when_capacity_is_available():
    limiter = RateLimiter(max_requests=2, window_seconds=60)

    limiter.acquire()

    assert len(limiter.timestamps) == 1


def test_acquire_rejects_invalid_configuration():
    with pytest.raises(ValueError):
        RateLimiter(max_requests=0)

    with pytest.raises(ValueError):
        RateLimiter(window_seconds=0)


def test_acquire_raises_when_already_cancelled():
    limiter = RateLimiter(max_requests=1, window_seconds=60)
    event = threading.Event()
    event.set()

    with pytest.raises(ResearchCancelled):
        limiter.acquire(cancellation_event=event)

    assert len(limiter.timestamps) == 0


def test_acquire_interrupts_rate_limit_wait_on_cancellation():
    limiter = RateLimiter(max_requests=1, window_seconds=60)

    # Consume the only available request slot.
    limiter.acquire()

    event = threading.Event()
    result = {}

    def worker():
        try:
            limiter.acquire(cancellation_event=event)
            result["status"] = "acquired"
        except ResearchCancelled:
            result["status"] = "cancelled"

    thread = threading.Thread(target=worker)
    thread.start()

    # Signal cancellation while the worker is waiting.
    event.set()

    thread.join(timeout=2)

    assert not thread.is_alive()
    assert result["status"] == "cancelled"


def test_acquire_without_event_remains_backward_compatible():
    limiter = RateLimiter(max_requests=2, window_seconds=60)

    limiter.acquire()

    assert len(limiter.timestamps) == 1
