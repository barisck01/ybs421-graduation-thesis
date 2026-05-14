import logging
import time
import threading
from collections import deque
from typing import List, Optional

import numpy as np

logger = logging.getLogger(__name__)

_LEFT_BROW = [70, 63, 105, 66, 107]
_RIGHT_BROW = [336, 296, 334, 293, 300]
_LEFT_EYE = [362, 385, 387, 263, 373, 380]
_RIGHT_EYE = [33, 160, 158, 133, 153, 144]
_MOUTH = [61, 291, 39, 181, 0, 17, 13, 14, 78, 308]
_NOSE_TIP = 1

_HISTORY_SECONDS = 60
_SMOOTHING_WINDOW = 5


class EmotionDetector:

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._current_emotion: str = "neutral"
        self._history: deque = deque()
        self._recent_labels: deque = deque(maxlen=_SMOOTHING_WINDOW)

    def update(self, landmarks: list, ear_value: float, mar_value: float) -> str:
        try:
            pts = {i: np.array([landmarks[i].x, landmarks[i].y]) for i in
                   set(_LEFT_BROW + _RIGHT_BROW + _LEFT_EYE + _RIGHT_EYE + _MOUTH + [_NOSE_TIP])}
        except (IndexError, AttributeError):
            logger.debug("Landmark extraction failed; defaulting to neutral")
            return self._current_emotion

        brow_eye_dist = self._brow_eye_distance(pts)
        brow_furrow = self._brow_convergence(pts)
        mouth_frown = self._mouth_frown_ratio(pts)
        mouth_open = mar_value

        raw = self._classify(ear_value, mouth_open, brow_eye_dist, brow_furrow, mouth_frown)
        self._recent_labels.append(raw)
        smoothed = self._smooth()

        now = time.monotonic()
        with self._lock:
            self._current_emotion = smoothed
            self._history.append((now, smoothed))
            self._prune_history(now)

        return smoothed

    def get_emotion(self) -> str:
        with self._lock:
            return self._current_emotion

    def get_emotion_history(self) -> List[str]:
        now = time.monotonic()
        with self._lock:
            self._prune_history(now)
            return [e for _, e in self._history]

    def get_fatigue_indicator(self) -> float:
        history = self.get_emotion_history()
        if not history:
            return 0.0
        bad = sum(1 for e in history if e in ("fatigued", "stressed"))
        return round(min(bad / max(len(history), 1), 1.0), 3)

    @staticmethod
    def _dist(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.linalg.norm(a - b))

    def _brow_eye_distance(self, pts: dict) -> float:
        l_brow_y = np.mean([pts[i][1] for i in _LEFT_BROW])
        r_brow_y = np.mean([pts[i][1] for i in _RIGHT_BROW])
        l_eye_y = np.mean([pts[i][1] for i in _LEFT_EYE])
        r_eye_y = np.mean([pts[i][1] for i in _RIGHT_EYE])
        face_h = self._dist(pts[_NOSE_TIP], pts[_MOUTH[5]])
        if face_h < 1e-6:
            return 0.0
        return ((l_eye_y - l_brow_y) + (r_eye_y - r_brow_y)) / (2.0 * face_h)

    def _brow_convergence(self, pts: dict) -> float:
        inner_dist = self._dist(pts[_LEFT_BROW[0]], pts[_RIGHT_BROW[0]])
        face_w = self._dist(pts[_LEFT_EYE[3]], pts[_RIGHT_EYE[3]])
        if face_w < 1e-6:
            return 0.0
        return inner_dist / face_w

    def _mouth_frown_ratio(self, pts: dict) -> float:
        corner_y = (pts[_MOUTH[0]][1] + pts[_MOUTH[1]][1]) / 2.0
        centre_y = (pts[_MOUTH[6]][1] + pts[_MOUTH[7]][1]) / 2.0
        face_h = self._dist(pts[_NOSE_TIP], pts[_MOUTH[5]])
        if face_h < 1e-6:
            return 0.0
        return (centre_y - corner_y) / face_h

    @staticmethod
    def _classify(ear: float, mar: float, brow_eye: float,
                  brow_furrow: float, mouth_frown: float) -> str:
        if ear < 0.22 and mar > 0.45:
            return "fatigued"
        if ear < 0.20:
            return "fatigued"
        if brow_furrow < 0.28 and mouth_frown < -0.02:
            return "angry"
        if brow_eye > 0.38 and mouth_frown < 0.0:
            return "stressed"
        if ear > 0.32 and mar > 0.25:
            return "distracted"
        return "neutral"

    def _smooth(self) -> str:
        counts: dict = {}
        for label in self._recent_labels:
            counts[label] = counts.get(label, 0) + 1
        return max(counts, key=counts.get)  # type: ignore[arg-type]

    def _prune_history(self, now: float) -> None:
        cutoff = now - _HISTORY_SECONDS
        while self._history and self._history[0][0] < cutoff:
            self._history.popleft()
