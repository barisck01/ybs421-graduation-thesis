"""Collects labeled feature sequences for offline TCN model training.

Uses retrospective labeling: the existing detection system provides the
training signal. When a drowsy event is detected, all preceding feature
windows within the prediction horizon are labeled as positive samples.

Data is saved as .npz files containing:
    - features: (N, seq_len, 28) float32 — feature sequences
    - labels: (N, 3) float32 — [p_drowsy_15s, p_drowsy_60s, severity_score]
    - timestamps: (N,) float64 — end timestamp of each sequence
"""

import logging
import os
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

logger = logging.getLogger(__name__)

# Severity string to numeric score
_SEVERITY_SCORES = {
    "low": 0.33,
    "medium": 0.66,
    "high": 1.0,
}


@dataclass
class _DrowsyEvent:
    """A recorded drowsy detection event."""

    timestamp: float
    severity: str
    severity_score: float


@dataclass
class _FeatureSnapshot:
    """A timestamped feature vector."""

    timestamp: float
    features: np.ndarray  # shape: (28,)


class TrainingDataCollector:
    """Collects feature sequences and drowsy events, then retrospectively
    labels windows for supervised training of the TCN model.

    Usage:
        1. Call record_features() periodically (every sample_interval_s).
        2. Call record_drowsy_event() whenever the detection system fires.
        3. Call flush() periodically to label completed windows and save to disk.

    The collector keeps data in memory until flush() is called. Windows are
    only labeled once their full horizon has elapsed (i.e., we know the
    ground truth for the next 60s).
    """

    SEQUENCE_LENGTH = 90  # Must match DLDrowsinessPredictor.SEQUENCE_LENGTH

    def __init__(
        self,
        output_dir: str = "data/training",
        horizon_s: float = 30.0,
        sample_interval_s: float = 5.0,
    ):
        """
        Args:
            output_dir: Directory to save .npz training files.
            horizon_s: How far into the future to look for drowsy events (seconds).
                       This should match the prediction horizon of the DL model.
            sample_interval_s: Minimum interval between recorded feature snapshots.
        """
        self._output_dir = Path(output_dir)
        self._output_dir.mkdir(parents=True, exist_ok=True)

        self._horizon_s = horizon_s
        self._sample_interval_s = sample_interval_s

        # Buffers
        self._feature_snapshots: List[_FeatureSnapshot] = []
        self._drowsy_events: List[_DrowsyEvent] = []

        # Tracking
        self._last_record_time = 0.0
        self._total_samples_saved = 0
        self._total_positive_15s = 0
        self._total_positive_60s = 0
        self._flush_count = 0

    def record_features(self, timestamp: float, feature_vector: np.ndarray) -> None:
        """Record a feature vector snapshot.

        Called periodically (controlled by sample_interval_s).
        Skips if called too frequently.

        Args:
            timestamp: Current time (seconds since epoch or monotonic).
            feature_vector: Shape (28,) float32 array of feature values.
        """
        if timestamp - self._last_record_time < self._sample_interval_s:
            return

        if feature_vector.shape != (28,):
            logger.warning(
                "Feature vector has wrong shape %s, expected (28,) — skipping",
                feature_vector.shape,
            )
            return

        self._feature_snapshots.append(
            _FeatureSnapshot(timestamp=timestamp, features=feature_vector.copy())
        )
        self._last_record_time = timestamp

    def record_drowsy_event(self, timestamp: float, severity: str) -> None:
        """Record a drowsy detection event for retrospective labeling.

        Args:
            timestamp: When the event occurred.
            severity: One of "low", "medium", "high".
        """
        score = _SEVERITY_SCORES.get(severity, 0.33)
        self._drowsy_events.append(
            _DrowsyEvent(timestamp=timestamp, severity=severity, severity_score=score)
        )
        logger.debug(
            "Recorded drowsy event: severity=%s, score=%.2f, t=%.1f",
            severity,
            score,
            timestamp,
        )

    def flush(self) -> int:
        """Label completed windows and save to disk.

        A window is 'completed' when its full 60s horizon has elapsed,
        meaning we have ground truth about whether drowsiness occurred.

        Returns:
            Number of labeled samples saved in this flush.
        """
        now = time.time()
        cutoff = now - 60.0  # Windows older than 60s can be fully labeled

        # Find snapshots that are old enough to label
        ready = []
        remaining = []
        for snap in self._feature_snapshots:
            if snap.timestamp <= cutoff:
                ready.append(snap)
            else:
                remaining.append(snap)

        if not ready:
            return 0

        # Build sequences from consecutive snapshots
        # We need SEQUENCE_LENGTH consecutive feature vectors for each sample
        # Since we record every sample_interval_s, we may not have full sequences.
        # In that case, we save individual snapshots and let the training script
        # handle sequence construction from the raw data.
        features_list = []
        labels_list = []
        timestamps_list = []

        for snap in ready:
            # Label this snapshot
            label = self._compute_label(snap.timestamp)
            features_list.append(snap.features)
            labels_list.append(label)
            timestamps_list.append(snap.timestamp)

        if not features_list:
            self._feature_snapshots = remaining
            return 0

        features_arr = np.array(features_list, dtype=np.float32)  # (N, 28)
        labels_arr = np.array(labels_list, dtype=np.float32)  # (N, 3)
        timestamps_arr = np.array(timestamps_list, dtype=np.float64)  # (N,)

        # Save to .npz
        self._flush_count += 1
        filename = f"training_{int(now)}_{self._flush_count:04d}.npz"
        filepath = self._output_dir / filename

        np.savez_compressed(
            str(filepath),
            features=features_arr,
            labels=labels_arr,
            timestamps=timestamps_arr,
        )

        # Update stats
        n_saved = len(features_list)
        self._total_samples_saved += n_saved
        self._total_positive_15s += int(np.sum(labels_arr[:, 0] > 0.5))
        self._total_positive_60s += int(np.sum(labels_arr[:, 1] > 0.5))

        # Clean up: remove labeled snapshots, prune old events
        self._feature_snapshots = remaining
        self._prune_events(cutoff)

        logger.info(
            "Saved %d training samples to %s (positive_15s=%d, positive_60s=%d)",
            n_saved,
            filepath,
            int(np.sum(labels_arr[:, 0] > 0.5)),
            int(np.sum(labels_arr[:, 1] > 0.5)),
        )

        return n_saved

    def get_stats(self) -> Dict:
        """Return collection statistics.

        Returns:
            Dict with collection metrics.
        """
        return {
            "pending_snapshots": len(self._feature_snapshots),
            "pending_events": len(self._drowsy_events),
            "total_samples_saved": self._total_samples_saved,
            "total_positive_15s": self._total_positive_15s,
            "total_positive_60s": self._total_positive_60s,
            "flush_count": self._flush_count,
            "output_dir": str(self._output_dir),
        }

    def _compute_label(self, snapshot_timestamp: float) -> np.ndarray:
        """Compute the 3-element label vector for a snapshot.

        Labels:
            [0] p_drowsy_15s: 1 if any drowsy event in next 15s, else 0
            [1] p_drowsy_60s: 1 if any drowsy event in next 60s, else 0
            [2] severity_score: max severity score of events in next 60s (0 if none)

        Args:
            snapshot_timestamp: Timestamp of the feature snapshot.

        Returns:
            np.ndarray of shape (3,) float32.
        """
        p_drowsy_15s = 0.0
        p_drowsy_60s = 0.0
        max_severity = 0.0

        for event in self._drowsy_events:
            dt = event.timestamp - snapshot_timestamp
            if dt < 0:
                continue  # event was before this snapshot
            if dt <= 15.0:
                p_drowsy_15s = 1.0
                p_drowsy_60s = 1.0
                max_severity = max(max_severity, event.severity_score)
            elif dt <= 60.0:
                p_drowsy_60s = 1.0
                max_severity = max(max_severity, event.severity_score)

        return np.array([p_drowsy_15s, p_drowsy_60s, max_severity], dtype=np.float32)

    def _prune_events(self, cutoff: float) -> None:
        """Remove drowsy events that are too old to be relevant.

        Keep events up to 60s before the cutoff since they might still be
        needed for labeling remaining snapshots.
        """
        prune_before = cutoff - 60.0
        self._drowsy_events = [
            e for e in self._drowsy_events if e.timestamp >= prune_before
        ]
