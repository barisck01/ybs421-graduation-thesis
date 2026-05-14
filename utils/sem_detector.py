"""Slow Eye Movement (SEM) detector for pre-drowsiness prediction.

SEM is a hallmark pre-sleep biomarker — slow, rolling eye movements at 0.1-0.5 Hz
with 5-15 degree amplitude. It appears before microsleep onset and while eyes are
still open, making it a powerful early warning signal.

Reference: PMMCT (MDPI Sensors 2025) — CNN-Transformer for SEM detection.
"""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class SEMResult:
    """Result of SEM analysis for a single update cycle."""

    sem_power: float = 0.0          # 0-1, SEM band power / total power
    sem_detected: bool = False      # sem_power > threshold
    gaze_entropy: float = 0.0       # gaze dispersion measure (h_std * v_std)
    saccade_rate: float = 0.0       # saccades per minute
    avg_saccade_velocity: float = 0.0  # degrees/sec
    fixation_duration_ms: float = 0.0  # average fixation duration
    sem_fatigue_score: float = 0.0  # 0-1 composite score


_DEFAULT_RESULT = SEMResult()

# Minimum number of samples required for analysis (roughly 3 seconds at 30 fps).
_MIN_SAMPLES = 90


class SEMDetector:
    """Detects Slow Eye Movements from a stream of gaze angle estimates.

    Feed ``update()`` with every frame's gaze angles (in degrees) and the
    corresponding timestamp (seconds).  The detector maintains a sliding
    window and returns a :class:`SEMResult` on each call.
    """

    def __init__(
        self,
        window_seconds: int = 10,
        fps: float = 30.0,
        sem_threshold: float = 0.3,
    ) -> None:
        self._window_seconds = window_seconds
        self._fps = fps
        self._sem_threshold = sem_threshold

        maxlen = int(window_seconds * fps)
        # Each entry: (timestamp, gaze_h, gaze_v)
        self._gaze_history: deque[tuple[float, float, float]] = deque(maxlen=maxlen)

        # Saccade detection parameters
        self._saccade_velocity_threshold: float = 30.0  # deg/s
        self._saccade_min_amplitude: float = 2.0        # degrees

        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(self, timestamp: float, gaze_h: float, gaze_v: float) -> SEMResult:
        """Append a new gaze sample and return the current SEM analysis.

        Parameters
        ----------
        timestamp : float
            Monotonic time in seconds (e.g. ``time.monotonic()``).
        gaze_h : float
            Horizontal gaze angle in degrees (from :class:`GazeTracker`).
        gaze_v : float
            Vertical gaze angle in degrees.

        Returns
        -------
        SEMResult
        """
        with self._lock:
            self._gaze_history.append((timestamp, float(gaze_h), float(gaze_v)))

            if len(self._gaze_history) < _MIN_SAMPLES:
                return _DEFAULT_RESULT

            # Materialise the window once.
            data = np.array(self._gaze_history)  # shape (N, 3)
            timestamps = data[:, 0]
            h_angles = data[:, 1]
            v_angles = data[:, 2]

            # Effective sampling rate from timestamps.
            duration = timestamps[-1] - timestamps[0]
            if duration <= 0:
                return _DEFAULT_RESULT
            effective_fps = (len(timestamps) - 1) / duration

            sem_power = self._compute_sem_power(h_angles, v_angles, effective_fps)
            velocities, dt_arr = self._compute_velocities(h_angles, v_angles, timestamps)
            saccade_rate, avg_saccade_vel = self._detect_saccades(
                h_angles, v_angles, velocities, duration,
            )
            fixation_duration_ms = self._compute_fixation_duration(velocities, dt_arr)
            gaze_entropy = self._compute_gaze_entropy(h_angles, v_angles)

            sem_fatigue_score = self._composite_score(
                sem_power, saccade_rate, fixation_duration_ms,
            )

            return SEMResult(
                sem_power=sem_power,
                sem_detected=sem_power > self._sem_threshold,
                gaze_entropy=gaze_entropy,
                saccade_rate=saccade_rate,
                avg_saccade_velocity=avg_saccade_vel,
                fixation_duration_ms=fixation_duration_ms,
                sem_fatigue_score=sem_fatigue_score,
            )

    def reset(self) -> None:
        """Clear all accumulated gaze history."""
        with self._lock:
            self._gaze_history.clear()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _compute_sem_power(
        h_angles: np.ndarray,
        v_angles: np.ndarray,
        fps: float,
    ) -> float:
        """Return the ratio of power in the SEM band (0.1-0.5 Hz) to total power (>0.01 Hz)."""
        magnitude = np.sqrt(h_angles ** 2 + v_angles ** 2)
        magnitude = magnitude - np.mean(magnitude)  # detrend

        n = len(magnitude)
        window = np.hanning(n)
        windowed = magnitude * window

        spectrum = np.fft.rfft(windowed)
        power = np.abs(spectrum) ** 2
        freqs = np.fft.rfftfreq(n, d=1.0 / fps)

        # Total power above 0.01 Hz (exclude DC-ish).
        total_mask = freqs > 0.01
        total_power = np.sum(power[total_mask])
        if total_power <= 0:
            return 0.0

        # SEM band: 0.1 – 0.5 Hz.
        sem_mask = (freqs >= 0.1) & (freqs <= 0.5)
        sem_band_power = np.sum(power[sem_mask])

        ratio = float(sem_band_power / total_power)
        return float(np.clip(ratio, 0.0, 1.0))

    @staticmethod
    def _compute_velocities(
        h_angles: np.ndarray,
        v_angles: np.ndarray,
        timestamps: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return per-frame gaze velocity (deg/s) and the dt array."""
        dt = np.diff(timestamps)
        # Guard against zero or negative dt.
        dt = np.maximum(dt, 1e-6)

        dh = np.diff(h_angles)
        dv = np.diff(v_angles)
        displacement = np.sqrt(dh ** 2 + dv ** 2)
        velocity = displacement / dt  # deg/s
        return velocity, dt

    def _detect_saccades(
        self,
        h_angles: np.ndarray,
        v_angles: np.ndarray,
        velocities: np.ndarray,
        duration: float,
    ) -> tuple[float, float]:
        """Return (saccade_rate_per_min, avg_peak_velocity)."""
        if len(velocities) == 0 or duration <= 0:
            return 0.0, 0.0

        # Find saccade onsets: velocity exceeds threshold.
        above = velocities > self._saccade_velocity_threshold

        saccade_count = 0
        peak_velocities: list[float] = []
        in_saccade = False
        saccade_start_idx = 0
        peak_vel = 0.0

        for i, is_above in enumerate(above):
            if is_above and not in_saccade:
                in_saccade = True
                saccade_start_idx = i
                peak_vel = velocities[i]
            elif is_above and in_saccade:
                peak_vel = max(peak_vel, velocities[i])
            elif not is_above and in_saccade:
                in_saccade = False
                # Check amplitude of the saccade (displacement from start to end).
                dh = h_angles[i + 1] - h_angles[saccade_start_idx]
                dv = v_angles[i + 1] - v_angles[saccade_start_idx]
                amplitude = np.sqrt(dh ** 2 + dv ** 2)
                if amplitude >= self._saccade_min_amplitude:
                    saccade_count += 1
                    peak_velocities.append(peak_vel)

        # Handle saccade that extends to the end of the window.
        if in_saccade:
            dh = h_angles[-1] - h_angles[saccade_start_idx]
            dv = v_angles[-1] - v_angles[saccade_start_idx]
            amplitude = np.sqrt(dh ** 2 + dv ** 2)
            if amplitude >= self._saccade_min_amplitude:
                saccade_count += 1
                peak_velocities.append(peak_vel)

        saccade_rate = saccade_count * 60.0 / duration  # per minute
        avg_peak = float(np.mean(peak_velocities)) if peak_velocities else 0.0
        return float(saccade_rate), avg_peak

    @staticmethod
    def _compute_fixation_duration(
        velocities: np.ndarray,
        dt: np.ndarray,
    ) -> float:
        """Return average fixation duration in milliseconds.

        A fixation is a contiguous run of frames where gaze velocity < 10 deg/s.
        """
        if len(velocities) == 0:
            return 0.0

        fixation_threshold = 10.0  # deg/s
        is_fixation = velocities < fixation_threshold

        durations: list[float] = []
        current_dur = 0.0

        for i, fixing in enumerate(is_fixation):
            if fixing:
                current_dur += dt[i]
            else:
                if current_dur > 0:
                    durations.append(current_dur)
                current_dur = 0.0

        # Tail fixation.
        if current_dur > 0:
            durations.append(current_dur)

        if not durations:
            return 0.0

        return float(np.mean(durations) * 1000.0)  # convert to ms

    @staticmethod
    def _compute_gaze_entropy(h_angles: np.ndarray, v_angles: np.ndarray) -> float:
        """Simple gaze dispersion proxy: h_std * v_std.

        Low entropy indicates narrowed attention, a pre-drowsiness indicator.
        """
        h_std = float(np.std(h_angles))
        v_std = float(np.std(v_angles))
        return h_std * v_std

    @staticmethod
    def _composite_score(
        sem_power: float,
        saccade_rate: float,
        fixation_duration_ms: float,
    ) -> float:
        """Compute a 0-1 fatigue score from SEM sub-metrics.

        Weights:
            0.4 * sem_score      — SEM power (already 0-1)
            0.3 * saccade_score  — fewer saccades = more fatigued
            0.3 * fixation_score — longer fixations = more drowsy
        """
        sem_score = float(np.clip(sem_power, 0.0, 1.0))
        saccade_score = 1.0 - min(saccade_rate / 20.0, 1.0)
        fixation_score = min(fixation_duration_ms / 1000.0, 1.0)

        composite = 0.4 * sem_score + 0.3 * saccade_score + 0.3 * fixation_score
        return float(np.clip(composite, 0.0, 1.0))
