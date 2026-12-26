
"""
Thread-safe cancellation signals for research sessions.
"""

import threading


class ResearchCancelled(Exception):
    """Raised when a research pipeline receives a cancellation request."""


class CancellationManager:
    def __init__(self):
        self._events: dict[int, threading.Event] = {}
        self._lock = threading.Lock()

    def register(self, session_id: int) -> threading.Event:
        with self._lock:
            event = threading.Event()
            self._events[session_id] = event
            return event

    def get(self, session_id: int) -> threading.Event | None:
        with self._lock:
            return self._events.get(session_id)

    def request_cancel(self, session_id: int) -> bool:
        with self._lock:
            event = self._events.get(session_id)

            if event is None:
                return False

            event.set()
            return True

    def is_cancelled(self, session_id: int) -> bool:
        event = self.get(session_id)
        return event.is_set() if event else False

    def clear(self, session_id: int) -> None:
        with self._lock:
            self._events.pop(session_id, None)


cancellation_manager = CancellationManager()
