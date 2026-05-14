"""Heart Rate Variability extractor from rPPG inter-beat intervals.

Extracts time-domain (SDNN, RMSSD, pNN50) and frequency-domain (LF, HF, LF/HF ratio)
HRV features. These are early pre-drowsiness indicators --- HRV changes 5-10 minutes
before visible drowsiness onset (Vicente et al. 2016, Jiao et al. 2023).
"""

import logging
import threading
from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

logger = logging.getLogger(__name__)

try:
    from scipy.signal import lombscargle

    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False
    logger.warning("scipy not available -- frequency-domain HRV features disabled")

# ---------------------------------------------------------------------------
# Frequency bands (Hz)
# ---------------------------------------------------------------------------
_LF_LOW = 0.04
_LF_HIGH = 0.15
_HF_LOW = 0.15
_HF_HIGH = 0.40

# ---------------------------------------------------------------------------
# Fatigue-score normalisation thresholds
# ---------------------------------------------------------------------------
_RMSSD_LOW_THRESHOLD_MS = 30.0  # RMSSD below this -> high fatigue
_LFHF_HIGH_THRESHOLD = 2.0  # LF/HF above this -> high fatigue

_MIN_INTERVALS = 10


@dataclass(frozen=True)
class HRVResult:
    """Container for HRV metrics."""

    sdnn: float  # ms
    rmssd: float  # ms
    pnn50: float  # ratio [0, 1]
    lf_power: float  # normalised spectral power
    hf_power: float  # normalised spectral power
    lf_hf_ratio: float
    hrv_fatigue_score: float  # composite [0, 1]


class HRVExtractor:
    """Accumulates RR intervals and computes HRV features on demand.

    Parameters
    ----------
    window_seconds : int
        Sliding window duration for analysis. Default 120 s.
    """

    def __init__(self, window_seconds: int = 120) -> None:
        self._window_seconds = window_seconds
        self._lock = threading.Lock()

        # Estimate max intervals: window * max plausible HR (240 bpm) / 60
        max_intervals = int(window_seconds * 240.0 / 60.0)
        self._rr_ms: deque[float] = deque(maxlen=max_intervals)
        self._timestamps: deque[float] = deque(maxlen=max_intervals)

        logger.info(
            "HRVExtractor initialised (window=%ds, max_intervals=%d)",
            window_seconds,
            max_intervals,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def update(self, timestamp: float, bpm: float) -> Optional[HRVResult]:
        """Derive an RR interval from *bpm*, store it, and compute HRV.

        Returns ``None`` when fewer than ``_MIN_INTERVALS`` intervals have
        been accumulated.
        """
        if bpm <= 0:
            return None

        rr_ms = 60_000.0 / bpm  # milliseconds

        with self._lock:
            self._rr_ms.append(rr_ms)
            self._timestamps.append(timestamp)
            self._prune_window(timestamp)

            if len(self._rr_ms) < _MIN_INTERVALS:
                return None

            rr = np.array(self._rr_ms)
            ts = np.array(self._timestamps)

        return self._compute(rr, ts)

    def reset(self) -> None:
        """Clear all accumulated intervals."""
        with self._lock:
            self._rr_ms.clear()
            self._timestamps.clear()

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _prune_window(self, now: float) -> None:
        """Remove intervals older than the analysis window."""
        cutoff = now - self._window_seconds
        while self._timestamps and self._timestamps[0] < cutoff:
            self._timestamps.popleft()
            self._rr_ms.popleft()

    def _compute(self, rr: np.ndarray, ts: np.ndarray) -> HRVResult:
        # -- Time-domain -------------------------------------------------
        sdnn = float(np.std(rr, ddof=0))
        diffs = np.diff(rr)
        rmssd = float(np.sqrt(np.mean(diffs**2))) if len(diffs) > 0 else 0.0
        pnn50 = (
            float(np.sum(np.abs(diffs) > 50.0) / len(diffs))
            if len(diffs) > 0
            else 0.0
        )

        # -- Frequency-domain --------------------------------------------
        lf_power, hf_power, lf_hf_ratio = self._frequency_domain(rr, ts)

        # -- Composite fatigue score -------------------------------------
        fatigue = self._fatigue_score(rmssd, lf_hf_ratio)

        return HRVResult(
            sdnn=sdnn,
            rmssd=rmssd,
            pnn50=pnn50,
            lf_power=lf_power,
            hf_power=hf_power,
            lf_hf_ratio=lf_hf_ratio,
            hrv_fatigue_score=fatigue,
        )

    # ------------------------------------------------------------------
    # Frequency-domain via Lomb-Scargle
    # ------------------------------------------------------------------

    @staticmethod
    def _frequency_domain(
        rr: np.ndarray, ts: np.ndarray
    ) -> tuple[float, float, float]:
        """Compute LF and HF power from unevenly-spaced RR intervals.

        Falls back to (0, 0, 0) when scipy is unavailable or data is
        insufficient for meaningful spectral estimation.
        """
        if not _HAS_SCIPY or len(rr) < _MIN_INTERVALS:
            return 0.0, 0.0, 0.0

        # Build cumulative time axis (seconds) from RR intervals
        cumtime = np.cumsum(rr) / 1000.0  # convert ms -> s
        cumtime -= cumtime[0]

        signal = rr - rr.mean()

        total_duration = cumtime[-1] - cumtime[0]
        if total_duration < 1.0:
            return 0.0, 0.0, 0.0

        # Angular frequencies for evaluation
        freqs = np.linspace(_LF_LOW, _HF_HIGH, 256)
        angular = 2.0 * np.pi * freqs

        try:
            pgram = lombscargle(cumtime, signal, angular, normalize=False)
        except (ValueError, ZeroDivisionError):
            logger.debug("Lomb-Scargle computation failed")
            return 0.0, 0.0, 0.0

        # Integrate power in LF and HF bands
        lf_mask = (freqs >= _LF_LOW) & (freqs < _LF_HIGH)
        hf_mask = (freqs >= _HF_LOW) & (freqs <= _HF_HIGH)

        freq_step = freqs[1] - freqs[0]
        lf_power = float(np.sum(pgram[lf_mask]) * freq_step)
        hf_power = float(np.sum(pgram[hf_mask]) * freq_step)

        total_power = lf_power + hf_power
        if total_power < 1e-12:
            return 0.0, 0.0, 0.0

        # Normalise to total (LF + HF)
        lf_norm = lf_power / total_power
        hf_norm = hf_power / total_power
        lf_hf_ratio = lf_power / hf_power if hf_power > 1e-12 else 0.0

        return lf_norm, hf_norm, lf_hf_ratio

    # ------------------------------------------------------------------
    # Fatigue composite
    # ------------------------------------------------------------------

    @staticmethod
    def _fatigue_score(rmssd: float, lf_hf_ratio: float) -> float:
        """Weighted composite: low RMSSD + high LF/HF -> high fatigue."""
        # RMSSD component: fatigue rises as RMSSD drops below threshold
        if rmssd >= _RMSSD_LOW_THRESHOLD_MS:
            rmssd_fatigue = 0.0
        else:
            rmssd_fatigue = 1.0 - (rmssd / _RMSSD_LOW_THRESHOLD_MS)

        # LF/HF component: fatigue rises as ratio exceeds threshold
        if lf_hf_ratio <= _LFHF_HIGH_THRESHOLD:
            lfhf_fatigue = 0.0
        else:
            # Linearly scale; cap contribution at ratio == 6.0
            lfhf_fatigue = min(
                (lf_hf_ratio - _LFHF_HIGH_THRESHOLD)
                / (6.0 - _LFHF_HIGH_THRESHOLD),
                1.0,
            )

        score = 0.5 * rmssd_fatigue + 0.5 * lfhf_fatigue
        return float(np.clip(score, 0.0, 1.0))
