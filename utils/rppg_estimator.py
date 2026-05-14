import logging
import threading
from collections import deque
from typing import Optional

import cv2
import numpy as np
from scipy.signal import butter, filtfilt

logger = logging.getLogger(__name__)

_FOREHEAD_LANDMARKS = [10, 338, 297, 67]

_BUFFER_SIZE = 150
_MIN_FRAMES = 45
_FS = 30.0
_BPM_LOW = 42.0
_BPM_HIGH = 240.0
_FREQ_LOW = _BPM_LOW / 60.0
_FREQ_HIGH = _BPM_HIGH / 60.0
_FILTER_ORDER = 3


def _bandpass_coefficients(fs: float):
    nyq = fs / 2.0
    low = _FREQ_LOW / nyq
    high = _FREQ_HIGH / nyq
    return butter(_FILTER_ORDER, [low, high], btype="band")


class RPPGEstimator:

    def __init__(self, buffer_size: int = _BUFFER_SIZE, fps: float = _FS) -> None:
        self._buffer_size = buffer_size
        self._fps = fps
        self._lock = threading.Lock()

        self._rgb_buffer: deque[np.ndarray] = deque(maxlen=buffer_size)
        self._timestamps: deque[float] = deque(maxlen=buffer_size)
        self._bpm: float = 0.0
        self._ibi_values: deque[float] = deque(maxlen=128)

        self._b, self._a = _bandpass_coefficients(fps)
        logger.info("RPPGEstimator initialised (buffer=%d, fps=%.1f)", buffer_size, fps)

    @staticmethod
    def _extract_forehead_roi(landmarks, frame_rgb: np.ndarray) -> Optional[np.ndarray]:
        h, w, _ = frame_rgb.shape
        pts = np.array(
            [(int(landmarks[i].x * w), int(landmarks[i].y * h)) for i in _FOREHEAD_LANDMARKS],
            dtype=np.int32,
        )

        mask = np.zeros((h, w), dtype=np.uint8)
        cv2.fillConvexPoly(mask, pts, 255)

        pixels = frame_rgb[mask == 255]
        if pixels.size == 0:
            return None
        return pixels.mean(axis=0)

    def _chrom_bpm(self) -> float:
        rgb = np.array(self._rgb_buffer)

        means = rgb.mean(axis=0)
        means[means == 0] = 1.0
        rgb_norm = rgb / means

        r, g, b = rgb_norm[:, 0], rgb_norm[:, 1], rgb_norm[:, 2]

        s1 = r - g
        s2 = r + g - 2.0 * b

        std_s1 = np.std(s1)
        std_s2 = np.std(s2)
        if std_s2 < 1e-8:
            return self._bpm

        signal = s1 - (std_s1 / std_s2) * s2

        try:
            filtered = filtfilt(self._b, self._a, signal)
        except ValueError:
            logger.debug("Bandpass filter failed — buffer too short")
            return self._bpm

        n = len(filtered)
        fft_vals = np.fft.rfft(filtered * np.hanning(n))
        freqs = np.fft.rfftfreq(n, d=1.0 / self._fps)
        magnitudes = np.abs(fft_vals)

        valid = (freqs >= _FREQ_LOW) & (freqs <= _FREQ_HIGH)
        if not np.any(valid):
            return self._bpm

        magnitudes_valid = magnitudes[valid]
        freqs_valid = freqs[valid]

        dominant_freq = freqs_valid[np.argmax(magnitudes_valid)]
        bpm = dominant_freq * 60.0

        ibi = 60.0 / dominant_freq if dominant_freq > 0 else 0.0
        if ibi > 0:
            self._ibi_values.append(ibi)

        return float(bpm)

    def update(self, landmarks, frame_rgb: np.ndarray, timestamp: float) -> Optional[float]:
        mean_rgb = self._extract_forehead_roi(landmarks, frame_rgb)
        if mean_rgb is None:
            return None

        with self._lock:
            self._rgb_buffer.append(mean_rgb)
            self._timestamps.append(timestamp)

            if len(self._rgb_buffer) < _MIN_FRAMES:
                return None

            self._bpm = self._chrom_bpm()
            return self._bpm

    def get_bpm(self) -> float:
        with self._lock:
            return self._bpm

    def get_ibi_values(self) -> list[float]:
        """Return a thread-safe copy of current IBI values."""
        with self._lock:
            return list(self._ibi_values)

    def get_heart_rate_status(self) -> str:
        with self._lock:
            bpm = self._bpm
        if bpm <= 0:
            return "unknown"
        if bpm < 60:
            return "low"
        if bpm > 100:
            return "high"
        return "normal"

    def get_stress_level(self) -> float:
        with self._lock:
            if len(self._ibi_values) < 4:
                return 0.0
            ibis = np.array(self._ibi_values)

        mean_ibi = ibis.mean()
        if mean_ibi < 1e-8:
            return 0.0

        diffs = np.diff(ibis)
        rmssd = np.sqrt(np.mean(diffs ** 2))

        rmssd_ms = rmssd * 1000.0
        stress = 1.0 - min(rmssd_ms / 80.0, 1.0)
        return float(np.clip(stress, 0.0, 1.0))
