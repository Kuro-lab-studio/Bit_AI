"""Small per-process request limiter for the public chat endpoint."""

from collections import defaultdict, deque
from math import ceil
from threading import Lock
from time import monotonic


class InMemoryRateLimiter:
    """Limit requests per caller within a rolling time window."""

    def __init__(self, *, requests: int = 20, window_seconds: int = 60) -> None:
        if requests < 1 or window_seconds < 1:
            raise ValueError("Rate-limit values must be positive.")
        self.requests = requests
        self.window_seconds = window_seconds
        self._timestamps: dict[str, deque[float]] = defaultdict(deque)
        self._lock = Lock()

    def check(self, key: str) -> int | None:
        """Return retry-after seconds when limited; otherwise record the request."""
        now = monotonic()
        with self._lock:
            timestamps = self._timestamps[key]
            while timestamps and now - timestamps[0] >= self.window_seconds:
                timestamps.popleft()

            if len(timestamps) >= self.requests:
                remaining = self.window_seconds - (now - timestamps[0])
                return max(1, ceil(remaining))

            timestamps.append(now)
            return None

    def reset(self) -> None:
        """Clear recorded requests; intended for isolated tests."""
        with self._lock:
            self._timestamps.clear()


chat_rate_limiter = InMemoryRateLimiter(requests=20, window_seconds=60)
