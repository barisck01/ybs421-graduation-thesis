"""Blink velocity analyzer for pre-drowsiness detection.

Analyzes blink closing/opening velocity from EAR time series.
Slower blink velocities are the earliest drowsiness marker — appearing
5-15 minutes before PERCLOS degrades (Schleicher et al. 2008).

Normal closing velocity: ~2.0 EAR-units/sec
Drowsy closing velocity: ~0.5 EAR-units/sec (40-60% reduction)
"""

import threading
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import List, Optional


class _Phase(Enum):
    WATCHING = "watching"
    IN_BLINK = "in_blink"


@dataclass
class BlinkVelocityResult:
    """Rolling statistics from recent blink velocity analysis."""

    avg_closing_velocity: float = 0.0   # EAR-units/sec
    avg_opening_velocity: float = 0.0   # EAR-units/sec
    velocity_ratio: float = 0.0         # closing / opening (rises with fatigue)
    blink_amplitude: float = 0.0        # mean EAR drop during blink
    slow_blink_ratio: float = 0.0       # fraction of blinks > slow threshold in window
    blink_duration_cv: float = 0.0      # coefficient of variation of durations
    blink_velocity_fatigue: float = 0.0  # composite 0-1 score


@dataclass
class _BlinkWaveform:
    """Internal record of a single completed blink."""

    closing_velocity: float
    opening_velocity: float
    amplitude: float
    duration_s: float
    timestamp: float  # when the blink completed


class BlinkVelocityAnalyzer:
    """Captures per-blink EAR waveforms and derives velocity-based fatigue metrics.

    This analyzer is independent of :class:`BlinkTracker` and can run in
    parallel without interfering with existing blink counting / PERCLOS logic.

    Parameters
    ----------
    window_seconds : float
        Rolling time window (seconds) for aggregate statistics.
    slow_blink_threshold_ms : float
        Blinks longer than this (ms) count as "slow" for *slow_blink_ratio*.
    """

    _MAX_EAR_BUFFER_S = 2.0
    _MAX_COMPLETED_BLINKS = 30
    _MIN_WAVEFORM_POINTS = 3

    # Fatigue score weights
    _W_VELOCITY = 0.40
    _W_SLOW_RATIO = 0.35
    _W_CV = 0.25

    def __init__(
        self,
        window_seconds: float = 60.0,
        slow_blink_threshold_ms: float = 300.0,
    ) -> None:
        self._window_s = window_seconds
        self._slow_threshold_s = slow_blink_threshold_ms / 1000.0

        # EAR ring-buffer for waveform capture (last ~2 s)
        self._ear_buffer: deque = deque()

        # Completed blink records (capped at _MAX_COMPLETED_BLINKS)
        self._completed_blinks: deque[_BlinkWaveform] = deque(
            maxlen=self._MAX_COMPLETED_BLINKS,
        )

        # Simple two-state machine
        self._phase = _Phase.WATCHING
        self._blink_waveform: List[tuple] = []  # [(timestamp, ear), ...]

        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(
        self,
        timestamp: float,
        ear: float,
        ear_threshold: float,
    ) -> BlinkVelocityResult:
        """Feed a new EAR sample and return updated rolling statistics.

        Parameters
        ----------
        timestamp : float
            Monotonic or wall-clock time in seconds.
        ear : float
            Current average Eye Aspect Ratio.
        ear_threshold : float
            The adaptive (or fixed) EAR threshold used by the system to
            distinguish open vs. closed eyes.

        Returns
        -------
        BlinkVelocityResult
        """
        with self._lock:
            self._append_ear(timestamp, ear)
            self._step_state_machine(timestamp, ear, ear_threshold)
            return self._compute_result(timestamp)

    def reset(self) -> None:
        """Clear all internal state."""
        with self._lock:
            self._ear_buffer.clear()
            self._completed_blinks.clear()
            self._blink_waveform.clear()
            self._phase = _Phase.WATCHING

    # ------------------------------------------------------------------
    # EAR buffer management
    # ------------------------------------------------------------------

    def _append_ear(self, timestamp: float, ear: float) -> None:
        self._ear_buffer.append((timestamp, ear))
        cutoff = timestamp - self._MAX_EAR_BUFFER_S
        while self._ear_buffer and self._ear_buffer[0][0] < cutoff:
            self._ear_buffer.popleft()

    # ------------------------------------------------------------------
    # State machine
    # ------------------------------------------------------------------

    def _step_state_machine(
        self,
        timestamp: float,
        ear: float,
        ear_threshold: float,
    ) -> None:
        if self._phase == _Phase.WATCHING:
            if ear < ear_threshold:
                # Blink started — seed waveform with the last above-threshold
                # sample (if available) so we capture the closing edge.
                self._blink_waveform = []
                self._seed_pre_blink_sample(ear_threshold)
                self._blink_waveform.append((timestamp, ear))
                self._phase = _Phase.IN_BLINK

        elif self._phase == _Phase.IN_BLINK:
            self._blink_waveform.append((timestamp, ear))
            if ear >= ear_threshold:
                # Eyes re-opened — attempt to finalise this blink.
                self._finalise_blink(timestamp)
                self._phase = _Phase.WATCHING

    def _seed_pre_blink_sample(self, ear_threshold: float) -> None:
        """Grab the most recent above-threshold sample from the ear buffer."""
        for ts, val in reversed(self._ear_buffer):
            if val >= ear_threshold:
                self._blink_waveform.append((ts, val))
                return

    def _finalise_blink(self, end_timestamp: float) -> None:
        wf = self._blink_waveform
        if len(wf) < self._MIN_WAVEFORM_POINTS:
            return

        # Find the minimum EAR point (trough of the blink)
        min_idx = 0
        min_ear = wf[0][1]
        for i, (_, e) in enumerate(wf):
            if e < min_ear:
                min_ear = e
                min_idx = i

        # Need at least one sample on each side of the trough
        if min_idx == 0 or min_idx == len(wf) - 1:
            return

        # --- Closing phase (first sample → trough) ---
        t_start, ear_start = wf[0]
        t_min, ear_min = wf[min_idx]
        closing_dt = t_min - t_start
        closing_amplitude = ear_start - ear_min

        # --- Opening phase (trough → last sample) ---
        t_end, ear_end = wf[-1]
        opening_dt = t_end - t_min
        opening_amplitude = ear_end - ear_min

        # Guard against zero-duration phases (duplicate timestamps, etc.)
        if closing_dt <= 0 or opening_dt <= 0:
            return
        if closing_amplitude <= 0 or opening_amplitude <= 0:
            return

        closing_velocity = closing_amplitude / closing_dt
        opening_velocity = opening_amplitude / opening_dt
        amplitude = closing_amplitude  # how far EAR dropped
        duration_s = t_end - t_start

        self._completed_blinks.append(
            _BlinkWaveform(
                closing_velocity=closing_velocity,
                opening_velocity=opening_velocity,
                amplitude=amplitude,
                duration_s=duration_s,
                timestamp=end_timestamp,
            )
        )

    # ------------------------------------------------------------------
    # Rolling statistics
    # ------------------------------------------------------------------

    def _compute_result(self, now: float) -> BlinkVelocityResult:
        cutoff = now - self._window_s
        recent = [b for b in self._completed_blinks if b.timestamp >= cutoff]

        if not recent:
            return BlinkVelocityResult()

        closing_vels = [b.closing_velocity for b in recent]
        opening_vels = [b.opening_velocity for b in recent]
        amplitudes = [b.amplitude for b in recent]
        durations = [b.duration_s for b in recent]

        avg_closing = sum(closing_vels) / len(closing_vels)
        avg_opening = sum(opening_vels) / len(opening_vels)

        velocity_ratio = avg_closing / avg_opening if avg_opening > 0 else 0.0
        avg_amplitude = sum(amplitudes) / len(amplitudes)

        # Slow blink ratio
        slow_count = sum(1 for d in durations if d > self._slow_threshold_s)
        slow_blink_ratio = slow_count / len(durations)

        # Coefficient of variation of blink durations
        blink_duration_cv = self._cv(durations)

        # Composite fatigue score
        fatigue = self._compute_fatigue(avg_closing, slow_blink_ratio, blink_duration_cv)

        return BlinkVelocityResult(
            avg_closing_velocity=round(avg_closing, 4),
            avg_opening_velocity=round(avg_opening, 4),
            velocity_ratio=round(velocity_ratio, 4),
            blink_amplitude=round(avg_amplitude, 4),
            slow_blink_ratio=round(slow_blink_ratio, 4),
            blink_duration_cv=round(blink_duration_cv, 4),
            blink_velocity_fatigue=round(fatigue, 4),
        )

    # ------------------------------------------------------------------
    # Fatigue composite
    # ------------------------------------------------------------------

    def _compute_fatigue(
        self,
        avg_closing_velocity: float,
        slow_blink_ratio: float,
        blink_duration_cv: float,
    ) -> float:
        """Compute composite blink-velocity fatigue score in [0, 1].

        Components
        ----------
        velocity_score : float
            Maps avg closing velocity from a ~2.0 (alert) – 0.5 (drowsy)
            range onto 0-1.  Below 0.5 → 1.0, above 2.0 → 0.0.
        slow_ratio_score : float
            Directly the slow_blink_ratio (already 0-1).
        cv_score : float
            Maps coefficient of variation: >0.5 indicates increasing
            irregularity.  CV 0 → 0, CV >=1.0 → 1.0.
        """
        # Velocity score: linear remap [2.0 .. 0.5] → [0 .. 1]
        if avg_closing_velocity >= 2.0:
            velocity_score = 0.0
        elif avg_closing_velocity <= 0.5:
            velocity_score = 1.0
        else:
            velocity_score = (2.0 - avg_closing_velocity) / 1.5

        slow_ratio_score = max(0.0, min(1.0, slow_blink_ratio))

        # CV score: linear remap [0 .. 1.0] → [0 .. 1]
        cv_score = max(0.0, min(1.0, blink_duration_cv))

        raw = (
            self._W_VELOCITY * velocity_score
            + self._W_SLOW_RATIO * slow_ratio_score
            + self._W_CV * cv_score
        )
        return max(0.0, min(1.0, raw))

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _cv(values: List[float]) -> float:
        """Coefficient of variation (std / mean).  Returns 0 for <= 1 value."""
        n = len(values)
        if n <= 1:
            return 0.0
        mean = sum(values) / n
        if mean <= 0:
            return 0.0
        variance = sum((v - mean) ** 2 for v in values) / n
        return (variance ** 0.5) / mean
