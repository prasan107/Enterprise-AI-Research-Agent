import time
import threading
from collections import deque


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
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.timestamps = deque()
        self.lock = threading.Lock()

    def acquire(self) -> None:
        """Wait only when the request limit has been reached."""

        while True:
            with self.lock:
                now = time.monotonic()

                # Remove timestamps outside the rolling window.
                while (
                    self.timestamps
                    and now - self.timestamps[0] >= self.window_seconds
                ):
                    self.timestamps.popleft()

                if len(self.timestamps) < self.max_requests:
                    self.timestamps.append(now)
                    return

                wait_time = self.window_seconds - (
                    now - self.timestamps[0]
                )

            if wait_time > 0:
                time.sleep(wait_time)