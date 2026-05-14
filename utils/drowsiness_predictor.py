import logging
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class PredictionResult:

    drowsiness_probability: float
    risk_level: str
    time_to_drowsiness_s: Optional[float]
    contributing_factors: List[str]
    recommendation: str


class DrowsinessPredictor:

    EAR_DROWSY_THRESHOLD = 0.21
    PERCLOS_DANGER_THRESHOLD = 0.15
    BLINK_RATE_FATIGUE_RATIO = 1.4
    ATTENTION_DECLINE_SLOPE = -0.005
    YAWN_WINDOW_S = 300
    YAWN_COUNT_THRESHOLD = 2
    HEAD_PITCH_DRIFT_THRESHOLD = 0.03

    def __init__(self, window_seconds: int = 60, prediction_horizon: int = 15):
        self._window_seconds = window_seconds
        self._prediction_horizon = prediction_horizon

        self._ear_history: deque = deque()
        self._blink_rate_history: deque = deque()
        self._head_pitch_history: deque = deque()
        self._attention_history: deque = deque()
        self._yawn_history: deque = deque()

        self._last_prediction: Optional[PredictionResult] = None
        self._smoothed_probability: float = 0.0
        self._lock = threading.Lock()

    def update(
        self,
        timestamp: float,
        ear: float,
        blink_rate: float,
        head_pitch: float,
        attention_score: float,
        yawn_detected: bool,
    ) -> PredictionResult:
        with self._lock:
            self._push(timestamp, ear, blink_rate, head_pitch, attention_score, yawn_detected)
            self._prune(timestamp)
            result = self._predict(timestamp)
            self._last_prediction = result
            return result

    def get_prediction(self) -> Optional[PredictionResult]:
        with self._lock:
            return self._last_prediction

    def get_trend_summary(self) -> Dict:
        with self._lock:
            now = time.time()
            return {
                "ear_slope": self._linear_slope(self._ear_history),
                "blink_rate_slope": self._linear_slope(self._blink_rate_history),
                "head_pitch_slope": self._linear_slope(self._head_pitch_history),
                "attention_slope": self._linear_slope(self._attention_history),
                "yawn_count_5min": self._yawn_count(now),
                "window_seconds": self._window_seconds,
                "prediction_horizon": self._prediction_horizon,
            }

    def set_ear_threshold(self, threshold: float) -> None:
        """Update the EAR drowsy threshold with a calibrated value."""
        with self._lock:
            self.EAR_DROWSY_THRESHOLD = threshold
            logger.info("Predictor EAR threshold updated to %.4f", threshold)

    def reset(self) -> None:
        with self._lock:
            self._ear_history.clear()
            self._blink_rate_history.clear()
            self._head_pitch_history.clear()
            self._attention_history.clear()
            self._yawn_history.clear()
            self._last_prediction = None
            self._smoothed_probability = 0.0

    def _push(
        self,
        ts: float,
        ear: float,
        blink_rate: float,
        head_pitch: float,
        attention_score: float,
        yawn_detected: bool,
    ) -> None:
        self._ear_history.append((ts, ear))
        self._blink_rate_history.append((ts, blink_rate))
        self._head_pitch_history.append((ts, head_pitch))
        self._attention_history.append((ts, attention_score))
        if yawn_detected:
            self._yawn_history.append((ts, True))

    def _prune(self, now: float) -> None:
        cutoff = now - self._window_seconds
        yawn_cutoff = now - self.YAWN_WINDOW_S

        for buf in (
            self._ear_history,
            self._blink_rate_history,
            self._head_pitch_history,
            self._attention_history,
        ):
            while buf and buf[0][0] < cutoff:
                buf.popleft()

        while self._yawn_history and self._yawn_history[0][0] < yawn_cutoff:
            self._yawn_history.popleft()

    def _predict(self, now: float) -> PredictionResult:
        # Warmup: require at least 1 second of data (~30 frames) before predicting
        if len(self._ear_history) < 30:
            return PredictionResult(
                drowsiness_probability=0.0,
                risk_level="safe",
                time_to_drowsiness_s=None,
                contributing_factors=[],
                recommendation="Calibrating prediction model...",
            )

        factors: List[str] = []
        scores: List[float] = []

        ear_slope = self._linear_slope(self._ear_history)
        if ear_slope is not None and ear_slope < -0.001:
            last_ear = self._ear_history[-1][1] if self._ear_history else 0.3
            if ear_slope != 0:
                time_to_cross = (self.EAR_DROWSY_THRESHOLD - last_ear) / ear_slope
            else:
                time_to_cross = float("inf")

            if 0 < time_to_cross <= self._prediction_horizon:
                score = np.clip(1.0 - time_to_cross / self._prediction_horizon, 0.0, 1.0)
                scores.append(float(score))
                factors.append(f"EAR declining (slope={ear_slope:.4f}, crosses threshold in ~{time_to_cross:.0f}s)")
            elif time_to_cross <= 60:
                scores.append(0.3)
                factors.append(f"EAR gradually declining (slope={ear_slope:.4f})")

        br_ratio = self._half_window_ratio(self._blink_rate_history, now, half=15)
        if br_ratio is not None and br_ratio > self.BLINK_RATE_FATIGUE_RATIO:
            score = np.clip((br_ratio - 1.0) / 1.0, 0.0, 1.0)
            scores.append(float(score))
            factors.append(f"Blink rate increasing ({br_ratio:.1f}x recent vs prior)")

        att_slope = self._linear_slope(self._attention_history)
        if att_slope is not None and att_slope < self.ATTENTION_DECLINE_SLOPE:
            score = np.clip(abs(att_slope) / 0.02, 0.0, 1.0)
            scores.append(float(score))
            factors.append(f"Attention declining (slope={att_slope:.4f}/s)")

        yawn_count = self._yawn_count(now)
        if yawn_count > self.YAWN_COUNT_THRESHOLD:
            score = np.clip(yawn_count / 6.0, 0.0, 1.0)
            scores.append(float(score))
            factors.append(f"Frequent yawning ({yawn_count} in last 5 min)")

        pitch_slope = self._linear_slope(self._head_pitch_history)
        if pitch_slope is not None and pitch_slope > self.HEAD_PITCH_DRIFT_THRESHOLD:
            score = np.clip(pitch_slope / 0.04, 0.0, 1.0)
            scores.append(float(score))
            factors.append(f"Head nodding tendency (pitch slope={pitch_slope:.4f} rad/s)")

        perclos = self._estimate_perclos()
        if perclos is not None and perclos > 0.05:
            perclos_slope = self._perclos_slope(now)
            if perclos_slope is not None and perclos_slope > 0:
                time_to_danger = (
                    (self.PERCLOS_DANGER_THRESHOLD - perclos) / perclos_slope
                    if perclos_slope > 0
                    else float("inf")
                )
                if 0 < time_to_danger <= 60:
                    score = np.clip(1.0 - time_to_danger / 60.0, 0.0, 1.0)
                    scores.append(float(score))
                    factors.append(f"PERCLOS rising ({perclos:.1%}, danger in ~{time_to_danger:.0f}s)")
            elif perclos > self.PERCLOS_DANGER_THRESHOLD:
                scores.append(0.8)
                factors.append(f"PERCLOS already high ({perclos:.1%})")

        if scores:
            max_score = max(scores)
            mean_score = float(np.mean(scores))
            raw_probability = 0.6 * max_score + 0.4 * mean_score
        else:
            raw_probability = 0.0

        raw_probability = float(np.clip(raw_probability, 0.0, 1.0))

        # Dampen large jumps: if probability jumped more than 0.3 in one update,
        # use exponential moving average against previous prediction
        prev_prob = self._last_prediction.drowsiness_probability if self._last_prediction else 0.0
        if abs(raw_probability - prev_prob) > 0.3:
            raw_probability = 0.3 * raw_probability + 0.7 * prev_prob

        # Temporal smoothing with exponential moving average (alpha=0.15)
        alpha = 0.15
        self._smoothed_probability = alpha * raw_probability + (1.0 - alpha) * self._smoothed_probability
        probability = float(np.clip(self._smoothed_probability, 0.0, 1.0))

        time_to_drowsiness: Optional[float] = None
        if ear_slope is not None and ear_slope < -0.001 and self._ear_history:
            last_ear = self._ear_history[-1][1]
            t = (self.EAR_DROWSY_THRESHOLD - last_ear) / ear_slope if ear_slope != 0 else None
            if t is not None and t > 0:
                time_to_drowsiness = round(t, 1)

        risk_level, recommendation = self._classify(probability)

        return PredictionResult(
            drowsiness_probability=round(probability, 3),
            risk_level=risk_level,
            time_to_drowsiness_s=time_to_drowsiness,
            contributing_factors=factors,
            recommendation=recommendation,
        )

    @staticmethod
    def _linear_slope(data: deque) -> Optional[float]:
        if len(data) < 3:
            return None
        times = np.array([p[0] for p in data])
        values = np.array([p[1] for p in data])
        times = times - times[0]
        if times[-1] == 0:
            return None
        n = len(times)
        sum_t = np.sum(times)
        sum_v = np.sum(values)
        sum_tv = np.sum(times * values)
        sum_tt = np.sum(times * times)
        denom = n * sum_tt - sum_t * sum_t
        if abs(denom) < 1e-12:
            return None
        slope = (n * sum_tv - sum_t * sum_v) / denom
        return float(slope)

    def _half_window_ratio(
        self, data: deque, now: float, half: float = 15.0
    ) -> Optional[float]:
        if len(data) < 4:
            return None
        mid = now - half
        recent = [v for t, v in data if t >= mid]
        prior = [v for t, v in data if t < mid]
        if not recent or not prior:
            return None
        mean_prior = float(np.mean(prior))
        if mean_prior < 1e-6:
            return None
        return float(np.mean(recent)) / mean_prior

    def _yawn_count(self, now: float) -> int:
        return len(self._yawn_history)

    def _estimate_perclos(self) -> Optional[float]:
        if len(self._ear_history) < 5:
            return None
        values = [v for _, v in self._ear_history]
        below = sum(1 for v in values if v < self.EAR_DROWSY_THRESHOLD)
        return below / len(values)

    def _perclos_slope(self, now: float) -> Optional[float]:
        if len(self._ear_history) < 10:
            return None
        items = list(self._ear_history)
        mid = len(items) // 2
        first_half = items[:mid]
        second_half = items[mid:]

        perclos_first = sum(1 for _, v in first_half if v < self.EAR_DROWSY_THRESHOLD) / len(first_half)
        perclos_second = sum(1 for _, v in second_half if v < self.EAR_DROWSY_THRESHOLD) / len(second_half)

        dt = second_half[-1][0] - first_half[0][0]
        if dt < 1e-6:
            return None
        return (perclos_second - perclos_first) / dt

    @staticmethod
    def _classify(probability: float) -> Tuple[str, str]:
        if probability >= 0.75:
            return "imminent", "High drowsiness risk! Pull over at the next safe opportunity."
        if probability >= 0.5:
            return "warning", "Fatigue increasing. Take a break within 10 minutes."
        if probability >= 0.2:
            return "watch", "Early fatigue signs detected. Consider a break in 15-20 minutes."
        return "safe", "All clear, stay hydrated."
