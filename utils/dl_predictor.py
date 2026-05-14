"""Deep Learning drowsiness predictor using Temporal Convolutional Network (TCN).

Runs ONNX inference on a sliding window of 28-dimensional feature vectors
to predict drowsiness probability 15s and 60s into the future.
Model: TCN with ~62K parameters, <0.3ms inference on CPU via ONNX Runtime.
"""

import logging
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class DLPredictionResult:
    """Result from the deep learning drowsiness predictor."""

    probability: float  # 0-1, primary drowsiness probability (15s horizon)
    risk_level: str  # safe | watch | warning | imminent
    time_to_drowsiness_s: Optional[float]  # estimated seconds until drowsy, if applicable
    confidence: float  # 0-1, model confidence in its prediction
    contributing_features: List[str]  # top features driving the prediction
    recommendation: str  # human-readable recommendation


# Hardcoded normalization ranges for min-max fallback when stats file is missing.
# Format: (min, max) for each of the 28 features.
_FALLBACK_RANGES: Dict[str, tuple] = {
    "ear_left": (0.10, 0.45),
    "ear_right": (0.10, 0.45),
    "ear_avg": (0.10, 0.45),
    "ear_velocity": (-0.05, 0.05),
    "mar": (0.0, 1.2),
    "perclos_60s": (0.0, 1.0),
    "blink_rate_per_min": (0.0, 60.0),
    "blink_duration_ms": (0.0, 1000.0),
    "mean_blink_interval_s": (0.0, 30.0),
    "blink_rate_variability": (0.0, 30.0),
    "head_pitch_deg": (-45.0, 45.0),
    "head_yaw_deg": (-90.0, 90.0),
    "head_roll_deg": (-45.0, 45.0),
    "head_pitch_velocity": (-10.0, 10.0),
    "head_yaw_velocity": (-10.0, 10.0),
    "head_nod_count_60s": (0.0, 20.0),
    "gaze_h_deg": (-50.0, 50.0),
    "gaze_v_deg": (-40.0, 40.0),
    "gaze_dispersion": (0.0, 50.0),
    "attention_score": (0.0, 100.0),
    "attention_slope_30s": (-5.0, 5.0),
    "heart_rate_bpm": (40.0, 180.0),
    "heart_rate_variability": (0.0, 200.0),
    "stress_level": (0.0, 1.0),
    "fatigue_indicator": (0.0, 1.0),
    "yawn_count_5min": (0.0, 15.0),
    "session_duration_min": (0.0, 480.0),
    "time_since_last_alert_s": (0.0, 3600.0),
}


class DLDrowsinessPredictor:
    """Deep learning predictor that runs TCN inference on a sliding feature window."""

    FEATURE_NAMES: List[str] = [
        "ear_left",
        "ear_right",
        "ear_avg",
        "ear_velocity",
        "mar",
        "perclos_60s",
        "blink_rate_per_min",
        "blink_duration_ms",
        "mean_blink_interval_s",
        "blink_rate_variability",
        "head_pitch_deg",
        "head_yaw_deg",
        "head_roll_deg",
        "head_pitch_velocity",
        "head_yaw_velocity",
        "head_nod_count_60s",
        "gaze_h_deg",
        "gaze_v_deg",
        "gaze_dispersion",
        "attention_score",
        "attention_slope_30s",
        "heart_rate_bpm",
        "heart_rate_variability",
        "stress_level",
        "fatigue_indicator",
        "yawn_count_5min",
        "session_duration_min",
        "time_since_last_alert_s",
    ]

    NUM_FEATURES = 28
    SEQUENCE_LENGTH = 90  # 3 seconds at 30fps

    def __init__(
        self,
        model_path: Optional[str] = None,
        prediction_horizon_s: float = 30.0,
        inference_interval_s: float = 1.0,
    ):
        self._model_path = model_path or "models/drowsiness_tcn.onnx"
        self._prediction_horizon_s = prediction_horizon_s
        self._inference_interval_s = inference_interval_s

        self._model_available = False
        self._session = None
        self._input_name: Optional[str] = None
        self._output_names: List[str] = []

        # Normalization parameters
        self._means: Optional[np.ndarray] = None
        self._stds: Optional[np.ndarray] = None
        self._use_minmax = False

        # Feature buffer: deque of normalized feature vectors
        self._feature_buffer: deque = deque(maxlen=self.SEQUENCE_LENGTH)

        # Inference timing
        self._last_inference_time = 0.0
        self._last_result: Optional[DLPredictionResult] = None

        self._load_model()

    def _load_model(self) -> None:
        """Load ONNX model and normalization stats. Fails gracefully."""
        # Load normalization stats first (useful even without model for training data)
        self._load_normalization_stats()

        try:
            import onnxruntime as ort

            model_file = Path(self._model_path)
            if not model_file.exists():
                logger.warning(
                    "TCN model not found at %s — DL predictor disabled. "
                    "Run scripts/train_tcn.py to train a model.",
                    self._model_path,
                )
                return

            sess_options = ort.SessionOptions()
            sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
            sess_options.intra_op_num_threads = 1  # minimize CPU usage

            self._session = ort.InferenceSession(
                str(model_file), sess_options=sess_options
            )
            self._input_name = self._session.get_inputs()[0].name
            self._output_names = [o.name for o in self._session.get_outputs()]
            self._model_available = True

            logger.info(
                "TCN model loaded from %s — inputs: %s, outputs: %s",
                self._model_path,
                self._input_name,
                self._output_names,
            )
        except ImportError:
            logger.warning(
                "onnxruntime not installed — DL predictor disabled. "
                "Install with: pip install onnxruntime"
            )
        except Exception as exc:
            logger.warning("Failed to load TCN model: %s — DL predictor disabled", exc)

    def _load_normalization_stats(self) -> None:
        """Load mean/std from _stats.npz file, or fall back to min-max ranges."""
        stats_path = Path(self._model_path.replace(".onnx", "_stats.npz"))
        if stats_path.exists():
            try:
                data = np.load(str(stats_path))
                self._means = data["means"].astype(np.float32)
                self._stds = data["stds"].astype(np.float32)
                if len(self._means) == self.NUM_FEATURES and len(self._stds) == self.NUM_FEATURES:
                    self._use_minmax = False
                    logger.info("Loaded normalization stats from %s", stats_path)
                    return
                else:
                    logger.warning(
                        "Stats file dimension mismatch (got %d, expected %d) — using min-max fallback",
                        len(self._means),
                        self.NUM_FEATURES,
                    )
            except Exception as exc:
                logger.warning("Failed to load stats from %s: %s", stats_path, exc)

        # Fall back to min-max normalization from hardcoded ranges
        self._use_minmax = True
        mins = np.array(
            [_FALLBACK_RANGES[name][0] for name in self.FEATURE_NAMES], dtype=np.float32
        )
        maxs = np.array(
            [_FALLBACK_RANGES[name][1] for name in self.FEATURE_NAMES], dtype=np.float32
        )
        self._means = mins
        self._stds = maxs - mins  # range, used as denominator in min-max
        logger.debug("Using min-max normalization fallback for feature normalization")

    def _normalize(self, raw_vector: np.ndarray) -> np.ndarray:
        """Normalize a raw feature vector. <0.01ms."""
        if self._use_minmax:
            # Min-max: (value - min) / (max - min + eps)
            return (raw_vector - self._means) / (self._stds + 1e-8)
        else:
            # Z-score: (value - mean) / (std + eps)
            return (raw_vector - self._means) / (self._stds + 1e-8)

    def push_features(self, features: Dict[str, float]) -> None:
        """Push one frame's features into the sliding window buffer.

        Called every frame. Must complete in <0.1ms.

        Args:
            features: dict mapping feature names to float values.
                      Missing features default to 0.0.
        """
        raw = np.array(
            [features.get(name, 0.0) for name in self.FEATURE_NAMES],
            dtype=np.float32,
        )
        normalized = self._normalize(raw)
        self._feature_buffer.append(normalized)

    def maybe_run_inference(self) -> Optional[DLPredictionResult]:
        """Run inference if enough time has elapsed since last run.

        Returns a new DLPredictionResult if inference ran, otherwise None.
        The latest result is always available via get_prediction().
        """
        now = time.monotonic()
        if now - self._last_inference_time < self._inference_interval_s:
            return None

        self._last_inference_time = now

        if len(self._feature_buffer) < self.SEQUENCE_LENGTH:
            return None

        if not self._model_available:
            # Generate a heuristic-based result from the feature buffer
            result = self._heuristic_prediction()
            self._last_result = result
            return result

        return self._run_onnx_inference()

    def _run_onnx_inference(self) -> Optional[DLPredictionResult]:
        """Execute ONNX model inference on the current feature window."""
        try:
            # Build input tensor: (1, SEQUENCE_LENGTH, NUM_FEATURES)
            sequence = np.array(list(self._feature_buffer), dtype=np.float32)
            # TCN expects (batch, channels, sequence_length) — transpose features and time
            input_tensor = sequence.T[np.newaxis, :, :]  # (1, 28, 90)

            outputs = self._session.run(
                self._output_names,
                {self._input_name: input_tensor},
            )

            # Model outputs: [p_drowsy_15s, p_drowsy_60s, severity_score]
            predictions = outputs[0][0]  # shape: (3,)
            p_15s = float(np.clip(predictions[0], 0.0, 1.0))
            p_60s = float(np.clip(predictions[1], 0.0, 1.0))
            severity = float(np.clip(predictions[2], 0.0, 1.0))

            # Primary probability is the 15s horizon
            probability = p_15s

            # Confidence derived from agreement between horizons and severity
            confidence = self._compute_confidence(p_15s, p_60s, severity)

            # Feature importance via variance analysis
            contributing = self._top_contributing_features()

            # Time-to-drowsiness estimate
            time_to_drowsiness = self._estimate_time_to_drowsiness(p_15s, p_60s)

            risk_level, recommendation = self._classify_risk(probability)

            result = DLPredictionResult(
                probability=round(probability, 4),
                risk_level=risk_level,
                time_to_drowsiness_s=time_to_drowsiness,
                confidence=round(confidence, 3),
                contributing_features=contributing,
                recommendation=recommendation,
            )
            self._last_result = result
            return result

        except Exception as exc:
            logger.error("ONNX inference failed: %s", exc)
            return None

    def _heuristic_prediction(self) -> DLPredictionResult:
        """Generate a prediction from feature statistics when no model is available.

        Uses simple trend analysis on the normalized feature buffer as a fallback.
        """
        sequence = np.array(list(self._feature_buffer), dtype=np.float32)

        # EAR average is feature index 2 — declining EAR signals drowsiness
        ear_avg_col = sequence[:, 2]
        ear_trend = float(np.mean(ear_avg_col[-30:]) - np.mean(ear_avg_col[:30]))

        # PERCLOS is feature index 5
        perclos_col = sequence[:, 5]
        perclos_current = float(perclos_col[-1])

        # Attention score is feature index 19
        attn_col = sequence[:, 19]
        attn_trend = float(np.mean(attn_col[-30:]) - np.mean(attn_col[:30]))

        # Combine signals
        probability = 0.0
        if ear_trend < -0.1:
            probability += min(abs(ear_trend) * 2.0, 0.4)
        if perclos_current > 0.3:
            probability += min(perclos_current, 0.4)
        if attn_trend < -0.15:
            probability += min(abs(attn_trend), 0.3)

        probability = float(np.clip(probability, 0.0, 1.0))
        contributing = self._top_contributing_features()
        risk_level, recommendation = self._classify_risk(probability)

        return DLPredictionResult(
            probability=round(probability, 4),
            risk_level=risk_level,
            time_to_drowsiness_s=None,
            confidence=0.3,  # low confidence for heuristic
            contributing_features=contributing,
            recommendation=recommendation,
        )

    def get_prediction(self) -> Optional[DLPredictionResult]:
        """Non-blocking read of the latest prediction result."""
        return self._last_result

    @property
    def is_available(self) -> bool:
        """Whether the ONNX model is loaded and ready for inference."""
        return self._model_available

    def reset(self) -> None:
        """Clear the feature buffer and cached prediction."""
        self._feature_buffer.clear()
        self._last_result = None
        self._last_inference_time = 0.0

    def get_feature_buffer_as_training_sample(self) -> Optional[np.ndarray]:
        """Return the current feature buffer as a (SEQUENCE_LENGTH, NUM_FEATURES) array.

        Returns None if the buffer is not full yet.
        Useful for collecting training data.
        """
        if len(self._feature_buffer) < self.SEQUENCE_LENGTH:
            return None
        return np.array(list(self._feature_buffer), dtype=np.float32)

    def _compute_confidence(
        self, p_15s: float, p_60s: float, severity: float
    ) -> float:
        """Compute prediction confidence from output agreement.

        Higher confidence when short and long horizon predictions agree,
        and when severity is consistent with probability.
        """
        # Agreement between horizons (15s should be <= 60s in a coherent prediction)
        horizon_agreement = 1.0 - abs(p_15s - p_60s) * 0.5
        if p_15s > 0.5 and p_60s > 0.5:
            horizon_agreement = min(horizon_agreement + 0.2, 1.0)

        # Severity consistency
        expected_severity = p_15s * 0.6 + p_60s * 0.4
        severity_agreement = 1.0 - abs(severity - expected_severity)

        # Buffer fullness bonus
        buffer_ratio = len(self._feature_buffer) / self.SEQUENCE_LENGTH

        confidence = 0.4 * horizon_agreement + 0.3 * severity_agreement + 0.3 * buffer_ratio
        return float(np.clip(confidence, 0.0, 1.0))

    def _top_contributing_features(self, top_k: int = 3) -> List[str]:
        """Identify top contributing features by variance in the recent window.

        Features with high variance in the sliding window are likely driving changes
        in the prediction.
        """
        if len(self._feature_buffer) < 10:
            return []

        sequence = np.array(list(self._feature_buffer), dtype=np.float32)
        variances = np.var(sequence, axis=0)
        top_indices = np.argsort(variances)[-top_k:][::-1]

        return [self.FEATURE_NAMES[i] for i in top_indices if variances[i] > 1e-6]

    def _estimate_time_to_drowsiness(
        self, p_15s: float, p_60s: float
    ) -> Optional[float]:
        """Estimate seconds until drowsiness onset from the two-horizon predictions."""
        if p_15s >= 0.75:
            return 0.0  # already imminent
        if p_15s < 0.1 and p_60s < 0.1:
            return None  # no drowsiness expected

        # Linear interpolation between horizons
        if p_60s > p_15s and p_60s > 0.2:
            # Drowsiness building: estimate when it crosses 0.75
            rate = (p_60s - p_15s) / 45.0  # change per second between 15s and 60s
            if rate > 1e-6:
                time_to_threshold = (0.75 - p_15s) / rate
                return round(min(max(time_to_threshold, 0.0), 120.0), 1)

        if p_15s >= 0.5:
            return round(15.0 * (1.0 - p_15s) / 0.5, 1)

        return None

    @staticmethod
    def _classify_risk(probability: float) -> tuple:
        """Map probability to risk level and recommendation.

        Returns:
            (risk_level, recommendation) tuple.
        """
        if probability >= 0.75:
            return (
                "imminent",
                "High drowsiness risk detected by AI model! Pull over immediately.",
            )
        if probability >= 0.50:
            return (
                "warning",
                "AI model detects increasing fatigue. Take a break within 10 minutes.",
            )
        if probability >= 0.25:
            return (
                "watch",
                "AI model detects early fatigue patterns. Consider a break soon.",
            )
        return ("safe", "AI model indicates normal alertness.")
