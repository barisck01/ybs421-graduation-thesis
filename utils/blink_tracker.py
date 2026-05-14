import time
from collections import deque
from dataclasses import dataclass
from enum import Enum
from typing import Optional


class EyeState(Enum):
    OPEN = "open"
    CLOSING = "closing"
    CLOSED = "closed"
    OPENING = "opening"


@dataclass
class BlinkEvent:
    timestamp: float
    duration_ms: float
    blink_type: str

    @property
    def is_micro_sleep(self) -> bool:
        return self.blink_type == "micro_sleep"


class BlinkTracker:

    NORMAL_MAX_S = 0.4
    SLOW_MAX_S = 1.0
    MICRO_SLEEP_MIN_S = 1.5

    CLOSE_RATIO = 0.85
    OPEN_RATIO = 1.1

    RATE_WINDOW_S = 60.0

    def __init__(self, ear_threshold: float = 0.25):
        self._ear_threshold = ear_threshold
        self._state = EyeState.OPEN
        self._close_start: Optional[float] = None
        self._blink_history: deque[BlinkEvent] = deque()
        self._last_blink: Optional[BlinkEvent] = None

    def set_threshold(self, threshold: float):
        self._ear_threshold = threshold

    def update(self, ear: float, timestamp: Optional[float] = None) -> Optional[BlinkEvent]:
        if timestamp is None:
            timestamp = time.time()

        close_threshold = self._ear_threshold * self.CLOSE_RATIO
        open_threshold = self._ear_threshold * self.OPEN_RATIO
        event = None

        if self._state == EyeState.OPEN:
            if ear < close_threshold:
                self._state = EyeState.CLOSING
                self._close_start = timestamp

        elif self._state == EyeState.CLOSING:
            if ear < close_threshold:
                self._state = EyeState.CLOSED
            elif ear > open_threshold:
                self._state = EyeState.OPEN
                self._close_start = None

        elif self._state == EyeState.CLOSED:
            if ear > open_threshold:
                self._state = EyeState.OPENING
                if self._close_start is not None:
                    duration_s = timestamp - self._close_start
                    duration_ms = duration_s * 1000
                    blink_type = self._classify_blink(duration_s)
                    event = BlinkEvent(
                        timestamp=timestamp,
                        duration_ms=round(duration_ms, 1),
                        blink_type=blink_type,
                    )
                    self._blink_history.append(event)
                    self._last_blink = event
                    self._close_start = None

        elif self._state == EyeState.OPENING:
            if ear > open_threshold:
                self._state = EyeState.OPEN
            elif ear < close_threshold:
                self._state = EyeState.CLOSING
                self._close_start = timestamp

        cutoff = timestamp - self.RATE_WINDOW_S
        while self._blink_history and self._blink_history[0].timestamp < cutoff:
            self._blink_history.popleft()

        return event

    def _classify_blink(self, duration_s: float) -> str:
        if duration_s >= self.MICRO_SLEEP_MIN_S:
            return "micro_sleep"
        if duration_s >= self.NORMAL_MAX_S:
            return "slow"
        return "normal"

    def get_blink_rate(self) -> float:
        if not self._blink_history:
            return 0.0
        now = time.time()
        cutoff = now - self.RATE_WINDOW_S
        recent = [b for b in self._blink_history if b.timestamp >= cutoff]
        window = min(now - (recent[0].timestamp if recent else now), self.RATE_WINDOW_S)
        if window < 5.0:
            return 0.0
        return (len(recent) / window) * 60.0

    def get_current_close_duration_ms(self) -> float:
        if self._state in (EyeState.CLOSED, EyeState.CLOSING) and self._close_start is not None:
            return (time.time() - self._close_start) * 1000
        return 0.0

    def is_micro_sleep(self) -> bool:
        if self._state in (EyeState.CLOSED, EyeState.CLOSING) and self._close_start is not None:
            return (time.time() - self._close_start) >= self.MICRO_SLEEP_MIN_S
        return False

    @property
    def last_blink(self) -> Optional[BlinkEvent]:
        return self._last_blink

    @property
    def state(self) -> EyeState:
        return self._state
