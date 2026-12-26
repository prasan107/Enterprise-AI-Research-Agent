
import time
import threading
from collections import deque

from backend.research.cancellation import ResearchCancelled


class RateLimiter:
    """
    Simple rolling-window request limiter.

    max_requests:
        Maximum number of requests allowed within the window.

    Example:
        max_requests=28, window_seconds=60
        keeps us slightly below a 30 RPM provider limit.
    """

    def __init__(self, max_requests: int = 28, window_seconds: int = 60):
        if max_requests < 1:
            raise ValueError("max_requests must be at least 1")

        if window_seconds <= 0:
            raise ValueError("window_seconds must be greater than zero")

        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.timestamps = deque()
        self.lock = threading.Lock()

    @staticmethod
    def _check_cancelled(cancellation_event=None) -> None:
        if cancellation_event is not None and cancellation_event.is_set():
            raise ResearchCancelled("Research session was cancelled.")

    def acquire(self, cancellation_event=None) -> None:
        """
        Wait until a request slot becomes available.

        If a cancellation event is supplied, waiting is interruptible.
        Existing callers can continue using acquire() without arguments.
        """

        while True:
            self._check_cancelled(cancellation_event)

            with self.lock:
                now = time.monotonic()

                # Remove timestamps outside the rolling window.
                while (
                    self.timestamps
                    and now - self.timestamps[0] >= self.window_seconds
                ):
                    self.timestamps.popleft()

                if len(self.timestamps) < self.max_requests:
                    self._check_cancelled(cancellation_event)
                    self.timestamps.append(now)
                    return

                wait_time = self.window_seconds - (
                    now - self.timestamps[0]
                )

            if wait_time > 0:
                if cancellation_event is not None:
                    if cancellation_event.wait(wait_time):
                        raise ResearchCancelled(
                            "Research session was cancelled while "
                            "waiting for rate-limit capacity."
                        )
                else:
                    time.sleep(wait_time)
