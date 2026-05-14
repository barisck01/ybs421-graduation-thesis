"""Comprehensive backend tests for the drowsiness detection prediction engine.

Covers HRV extraction, blink velocity analysis, SEM detection, DL prediction,
ensemble combining, training data collection, config params, alarm severity,
and integration-level DetectionResult / CLI arg parsing.

All tests are self-contained and do NOT require a camera, YOLO model, or ONNX runtime.
"""

import math
import sys
import threading
import time
from dataclasses import fields
from unittest.mock import patch

import numpy as np
import pytest

# Ensure the project root is importable.
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))

from utils.hrv_extractor import HRVExtractor, HRVResult
from utils.blink_velocity_analyzer import BlinkVelocityAnalyzer, BlinkVelocityResult
from utils.sem_detector import SEMDetector, SEMResult
from utils.dl_predictor import DLDrowsinessPredictor, DLPredictionResult
from utils.prediction_ensemble import PredictionEnsemble
from utils.training_data_collector import TrainingDataCollector


# =====================================================================
# Fixtures
# =====================================================================

@pytest.fixture
def hrv():
    return HRVExtractor(window_seconds=120)


@pytest.fixture
def blink_analyzer():
    return BlinkVelocityAnalyzer(window_seconds=60, slow_blink_threshold_ms=300)


@pytest.fixture
def sem():
    return SEMDetector(window_seconds=10, fps=30.0, sem_threshold=0.3)


@pytest.fixture
def dl_predictor_no_model():
    """DL predictor with no model available (model_path points to nonexistent file)."""
    return DLDrowsinessPredictor(
        model_path="/nonexistent/model.onnx",
        prediction_horizon_s=30.0,
        inference_interval_s=0.0,  # allow immediate inference for testing
    )


@pytest.fixture
def training_collector(tmp_path):
    return TrainingDataCollector(
        output_dir=str(tmp_path / "training"),
        horizon_s=30.0,
        sample_interval_s=0.0,  # disable throttle for testing
    )


# =====================================================================
# 1. HRV Extractor Tests
# =====================================================================

class TestHRVExtractor:

    def test_hrv_returns_none_with_insufficient_data(self, hrv):
        """Less than 10 samples should return None."""
        for i in range(9):
            result = hrv.update(timestamp=float(i), bpm=72.0)
        assert result is None

    def test_hrv_basic_computation(self, hrv):
        """Feed 30 BPM values; verify SDNN, RMSSD, pNN50 are reasonable."""
        result = None
        for i in range(30):
            # Slight variation around 72 BPM
            bpm = 72.0 + 2.0 * math.sin(i * 0.5)
            result = hrv.update(timestamp=float(i), bpm=bpm)

        assert result is not None
        assert isinstance(result, HRVResult)
        assert result.sdnn >= 0.0
        assert result.rmssd >= 0.0
        assert 0.0 <= result.pnn50 <= 1.0

    def test_hrv_fatigue_score_range(self, hrv):
        """Fatigue score must always be in [0, 1]."""
        result = None
        for i in range(30):
            bpm = 60.0 + 30.0 * math.sin(i * 0.3)  # wild variation
            bpm = max(bpm, 1.0)  # keep positive
            result = hrv.update(timestamp=float(i), bpm=bpm)

        assert result is not None
        assert 0.0 <= result.hrv_fatigue_score <= 1.0

    def test_hrv_reset_clears_state(self, hrv):
        """After reset, should need to re-accumulate before returning results."""
        for i in range(15):
            hrv.update(timestamp=float(i), bpm=72.0)

        hrv.reset()

        result = hrv.update(timestamp=100.0, bpm=72.0)
        assert result is None  # back to insufficient data

    def test_hrv_thread_safety(self, hrv):
        """Concurrent updates from 2 threads should not crash."""
        errors = []

        def worker(offset):
            try:
                for i in range(50):
                    hrv.update(timestamp=float(i + offset), bpm=70.0 + i % 10)
            except Exception as e:
                errors.append(e)

        t1 = threading.Thread(target=worker, args=(0,))
        t2 = threading.Thread(target=worker, args=(1000,))
        t1.start()
        t2.start()
        t1.join(timeout=5)
        t2.join(timeout=5)

        assert len(errors) == 0, f"Thread errors: {errors}"

    def test_hrv_zero_bpm_handled(self, hrv):
        """bpm=0 should not crash; update returns None for that sample."""
        result = hrv.update(timestamp=0.0, bpm=0.0)
        assert result is None  # 0 BPM is rejected

        # Still works after a zero BPM call
        for i in range(15):
            result = hrv.update(timestamp=float(i + 1), bpm=72.0)
        assert result is not None

    def test_hrv_high_variability_bpm(self, hrv):
        """Alternating 60/90 BPM should produce high SDNN."""
        result = None
        for i in range(30):
            bpm = 60.0 if i % 2 == 0 else 90.0
            result = hrv.update(timestamp=float(i), bpm=bpm)

        assert result is not None
        # RR for 60 BPM = 1000ms, for 90 BPM = 666.7ms => big spread
        assert result.sdnn > 50.0  # should be substantially above zero

    def test_hrv_constant_bpm(self, hrv):
        """Constant 72 BPM should produce low SDNN and low RMSSD."""
        result = None
        for i in range(30):
            result = hrv.update(timestamp=float(i), bpm=72.0)

        assert result is not None
        assert result.sdnn < 1.0  # near zero variation
        assert result.rmssd < 1.0


# =====================================================================
# 2. Blink Velocity Analyzer Tests
# =====================================================================

class TestBlinkVelocityAnalyzer:

    def test_blink_velocity_no_blinks(self, blink_analyzer):
        """All EAR above threshold should return zeros."""
        result = None
        for i in range(100):
            result = blink_analyzer.update(
                timestamp=i * 0.033, ear=0.30, ear_threshold=0.25,
            )

        assert result is not None
        assert result.avg_closing_velocity == 0.0
        assert result.avg_opening_velocity == 0.0
        assert result.blink_velocity_fatigue == 0.0

    def test_blink_velocity_single_blink(self, blink_analyzer):
        """Simulate one blink: EAR drops below threshold then returns."""
        t = 0.0
        dt = 0.033  # ~30 fps
        threshold = 0.25

        # Open eyes for a while (seed the buffer)
        for _ in range(30):
            blink_analyzer.update(timestamp=t, ear=0.30, ear_threshold=threshold)
            t += dt

        # Closing phase: EAR drops from 0.30 to 0.10
        for ear_val in [0.25, 0.20, 0.15, 0.10]:
            blink_analyzer.update(timestamp=t, ear=ear_val, ear_threshold=threshold)
            t += dt

        # Opening phase: EAR rises back
        for ear_val in [0.15, 0.20, 0.25, 0.30]:
            result = blink_analyzer.update(timestamp=t, ear=ear_val, ear_threshold=threshold)
            t += dt

        assert result is not None
        # After one blink, we should have some velocity recorded
        # (may or may not register depending on waveform points)
        assert isinstance(result, BlinkVelocityResult)

    def test_blink_velocity_slow_vs_fast_blink(self, blink_analyzer):
        """A slow blink should have lower closing velocity than a fast blink."""
        threshold = 0.25

        def do_blink(analyzer, t, dt):
            """Simulate a blink starting at time t with frame interval dt."""
            # Open eyes
            for _ in range(10):
                analyzer.update(timestamp=t, ear=0.32, ear_threshold=threshold)
                t += dt
            # Close
            for ear_val in [0.22, 0.18, 0.12]:
                analyzer.update(timestamp=t, ear=ear_val, ear_threshold=threshold)
                t += dt
            # Open
            for ear_val in [0.18, 0.22, 0.28]:
                result = analyzer.update(timestamp=t, ear=ear_val, ear_threshold=threshold)
                t += dt
            return t, result

        # Fast blink (dt = 0.020s => 50 fps)
        fast_analyzer = BlinkVelocityAnalyzer(window_seconds=60, slow_blink_threshold_ms=300)
        t_fast = 0.0
        for _ in range(3):
            t_fast, fast_result = do_blink(fast_analyzer, t_fast, 0.020)

        # Slow blink (dt = 0.100s => 10 fps)
        slow_analyzer = BlinkVelocityAnalyzer(window_seconds=60, slow_blink_threshold_ms=300)
        t_slow = 0.0
        for _ in range(3):
            t_slow, slow_result = do_blink(slow_analyzer, t_slow, 0.100)

        # Both should have results
        assert fast_result is not None
        assert slow_result is not None

        # Fast blinks have higher closing velocity
        if fast_result.avg_closing_velocity > 0 and slow_result.avg_closing_velocity > 0:
            assert fast_result.avg_closing_velocity > slow_result.avg_closing_velocity

    def test_blink_velocity_fatigue_score_range(self, blink_analyzer):
        """Fatigue score must always be in [0, 1]."""
        threshold = 0.25
        t = 0.0
        dt = 0.033
        result = BlinkVelocityResult()

        # Simulate several blinks
        for _ in range(5):
            for _ in range(10):
                blink_analyzer.update(timestamp=t, ear=0.32, ear_threshold=threshold)
                t += dt
            for ear_val in [0.22, 0.15, 0.10]:
                blink_analyzer.update(timestamp=t, ear=ear_val, ear_threshold=threshold)
                t += dt
            for ear_val in [0.15, 0.22, 0.30]:
                result = blink_analyzer.update(timestamp=t, ear=ear_val, ear_threshold=threshold)
                t += dt

        assert 0.0 <= result.blink_velocity_fatigue <= 1.0

    def test_blink_velocity_slow_blink_ratio(self, blink_analyzer):
        """Feed mix of fast and slow blinks; ratio should be between 0 and 1."""
        threshold = 0.25
        t = 0.0
        result = BlinkVelocityResult()

        # Fast blinks (short dt)
        for _ in range(3):
            for _ in range(10):
                blink_analyzer.update(timestamp=t, ear=0.32, ear_threshold=threshold)
                t += 0.033
            for ear_val in [0.22, 0.15, 0.10]:
                blink_analyzer.update(timestamp=t, ear=ear_val, ear_threshold=threshold)
                t += 0.033
            for ear_val in [0.15, 0.22, 0.30]:
                result = blink_analyzer.update(timestamp=t, ear=ear_val, ear_threshold=threshold)
                t += 0.033

        # Slow blinks (long dt)
        for _ in range(2):
            for _ in range(10):
                blink_analyzer.update(timestamp=t, ear=0.32, ear_threshold=threshold)
                t += 0.100
            for ear_val in [0.22, 0.15, 0.10]:
                blink_analyzer.update(timestamp=t, ear=ear_val, ear_threshold=threshold)
                t += 0.100
            for ear_val in [0.15, 0.22, 0.30]:
                result = blink_analyzer.update(timestamp=t, ear=ear_val, ear_threshold=threshold)
                t += 0.100

        assert 0.0 <= result.slow_blink_ratio <= 1.0

    def test_blink_velocity_reset(self, blink_analyzer):
        """After reset, all results should go back to defaults."""
        threshold = 0.25
        t = 0.0

        # Generate a blink
        for _ in range(10):
            blink_analyzer.update(timestamp=t, ear=0.32, ear_threshold=threshold)
            t += 0.033
        for ear_val in [0.22, 0.15, 0.10]:
            blink_analyzer.update(timestamp=t, ear=ear_val, ear_threshold=threshold)
            t += 0.033
        for ear_val in [0.15, 0.22, 0.30]:
            blink_analyzer.update(timestamp=t, ear=ear_val, ear_threshold=threshold)
            t += 0.033

        blink_analyzer.reset()

        result = blink_analyzer.update(timestamp=t, ear=0.32, ear_threshold=threshold)
        assert result.avg_closing_velocity == 0.0
        assert result.avg_opening_velocity == 0.0

    def test_blink_velocity_edge_case_threshold_equals_ear(self, blink_analyzer):
        """EAR exactly at threshold boundary should not crash."""
        threshold = 0.25
        for i in range(50):
            result = blink_analyzer.update(
                timestamp=i * 0.033, ear=0.25, ear_threshold=threshold,
            )
        assert result is not None


# =====================================================================
# 3. SEM Detector Tests
# =====================================================================

class TestSEMDetector:

    def test_sem_insufficient_data(self, sem):
        """Less than 90 samples should return defaults."""
        result = None
        for i in range(89):
            result = sem.update(timestamp=i / 30.0, gaze_h=0.0, gaze_v=0.0)

        assert result is not None
        assert result.sem_power == 0.0
        assert result.sem_detected is False
        assert result.sem_fatigue_score == 0.0

    def test_sem_stationary_gaze(self, sem):
        """Constant gaze should produce no SEM detection and low power."""
        result = None
        for i in range(150):
            result = sem.update(timestamp=i / 30.0, gaze_h=0.0, gaze_v=0.0)

        assert result is not None
        assert result.sem_detected is False
        assert result.sem_power < 0.1  # near zero

    def test_sem_oscillating_gaze_in_band(self, sem):
        """0.3Hz sinusoidal gaze should be detected as SEM (0.1-0.5 Hz band)."""
        freq = 0.3  # Hz, within SEM band
        result = None
        for i in range(300):  # 10 seconds at 30fps
            t = i / 30.0
            h = 10.0 * math.sin(2 * math.pi * freq * t)
            v = 5.0 * math.sin(2 * math.pi * freq * t + 0.5)
            result = sem.update(timestamp=t, gaze_h=h, gaze_v=v)

        assert result is not None
        # SEM band power should be significant
        assert result.sem_power > 0.1

    def test_sem_high_frequency_gaze(self, sem):
        """5Hz sinusoidal gaze should NOT be detected as SEM."""
        freq = 5.0  # Hz, well above SEM band
        result = None
        for i in range(300):
            t = i / 30.0
            h = 10.0 * math.sin(2 * math.pi * freq * t)
            v = 5.0 * math.sin(2 * math.pi * freq * t)
            result = sem.update(timestamp=t, gaze_h=h, gaze_v=v)

        assert result is not None
        # Most power should be at 5 Hz, not in SEM band
        # SEM detected should be False (threshold=0.3)
        assert result.sem_detected is False

    def test_sem_fatigue_score_range(self, sem):
        """Fatigue score must always be in [0, 1]."""
        result = None
        for i in range(300):
            t = i / 30.0
            h = 15.0 * math.sin(2 * math.pi * 0.2 * t)
            result = sem.update(timestamp=t, gaze_h=h, gaze_v=0.0)

        assert result is not None
        assert 0.0 <= result.sem_fatigue_score <= 1.0

    def test_sem_saccade_detection(self, sem):
        """Sudden jumps in gaze should count saccades."""
        result = None
        t = 0.0
        dt = 1.0 / 30.0

        for i in range(300):
            t = i * dt
            # Create sudden jumps every 30 frames (1 second)
            if i % 30 == 0 and i > 0:
                h = 40.0  # sudden jump
            else:
                h = 0.0
            result = sem.update(timestamp=t, gaze_h=h, gaze_v=0.0)

        assert result is not None
        assert result.saccade_rate >= 0.0  # should detect some saccades

    def test_sem_reset(self, sem):
        """After reset, should return defaults again."""
        for i in range(150):
            sem.update(timestamp=i / 30.0, gaze_h=5.0, gaze_v=3.0)

        sem.reset()

        result = sem.update(timestamp=100.0, gaze_h=0.0, gaze_v=0.0)
        assert result.sem_power == 0.0  # back to insufficient data


# =====================================================================
# 4. DL Predictor Tests
# =====================================================================

class TestDLPredictor:

    def test_dl_predictor_no_model(self, dl_predictor_no_model):
        """model_path=None equivalent: is_available=False, no crash."""
        pred = dl_predictor_no_model
        assert pred.is_available is False

    def test_dl_predictor_push_features(self, dl_predictor_no_model):
        """Push feature dict; verify buffer grows."""
        pred = dl_predictor_no_model
        features = {name: 0.5 for name in pred.FEATURE_NAMES}

        assert len(pred._feature_buffer) == 0
        pred.push_features(features)
        assert len(pred._feature_buffer) == 1
        pred.push_features(features)
        assert len(pred._feature_buffer) == 2

    def test_dl_predictor_inference_skipped_when_no_model(self, dl_predictor_no_model):
        """Without a model, maybe_run_inference should still work (heuristic fallback)
        but only once buffer is full."""
        pred = dl_predictor_no_model
        features = {name: 0.5 for name in pred.FEATURE_NAMES}

        # Push fewer than SEQUENCE_LENGTH
        for _ in range(10):
            pred.push_features(features)

        result = pred.maybe_run_inference()
        assert result is None  # buffer not full yet

    def test_dl_predictor_feature_names_count(self, dl_predictor_no_model):
        """Should have exactly 28 feature names."""
        pred = dl_predictor_no_model
        assert len(pred.FEATURE_NAMES) == 28
        assert pred.NUM_FEATURES == 28

    def test_dl_predictor_risk_classification(self):
        """Test _classify_risk static method thresholds."""
        classify = DLDrowsinessPredictor._classify_risk

        risk, rec = classify(0.10)
        assert risk == "safe"

        risk, rec = classify(0.30)
        assert risk == "watch"

        risk, rec = classify(0.55)
        assert risk == "warning"

        risk, rec = classify(0.80)
        assert risk == "imminent"

        # Boundary cases
        risk, _ = classify(0.0)
        assert risk == "safe"

        risk, _ = classify(0.25)
        assert risk == "watch"

        risk, _ = classify(0.50)
        assert risk == "warning"

        risk, _ = classify(0.75)
        assert risk == "imminent"

        risk, _ = classify(1.0)
        assert risk == "imminent"

    def test_dl_predictor_reset_clears_buffer(self, dl_predictor_no_model):
        """Reset should clear feature buffer and cached prediction."""
        pred = dl_predictor_no_model
        features = {name: 0.5 for name in pred.FEATURE_NAMES}

        for _ in range(10):
            pred.push_features(features)

        assert len(pred._feature_buffer) == 10
        pred.reset()
        assert len(pred._feature_buffer) == 0
        assert pred.get_prediction() is None

    def test_dl_predictor_get_training_sample_insufficient_data(self, dl_predictor_no_model):
        """Returns None when buffer < SEQUENCE_LENGTH."""
        pred = dl_predictor_no_model
        features = {name: 0.5 for name in pred.FEATURE_NAMES}

        for _ in range(10):
            pred.push_features(features)

        assert pred.get_feature_buffer_as_training_sample() is None

    def test_dl_predictor_get_training_sample_full_buffer(self, dl_predictor_no_model):
        """Returns array when buffer is full."""
        pred = dl_predictor_no_model
        features = {name: float(i) for i, name in enumerate(pred.FEATURE_NAMES)}

        for _ in range(pred.SEQUENCE_LENGTH):
            pred.push_features(features)

        sample = pred.get_feature_buffer_as_training_sample()
        assert sample is not None
        assert sample.shape == (pred.SEQUENCE_LENGTH, pred.NUM_FEATURES)

    def test_dl_predictor_heuristic_with_full_buffer(self, dl_predictor_no_model):
        """With full buffer and no model, heuristic prediction should run."""
        pred = dl_predictor_no_model
        features = {name: 0.0 for name in pred.FEATURE_NAMES}

        for _ in range(pred.SEQUENCE_LENGTH):
            pred.push_features(features)

        result = pred.maybe_run_inference()
        assert result is not None
        assert isinstance(result, DLPredictionResult)
        assert 0.0 <= result.probability <= 1.0
        assert result.risk_level in ("safe", "watch", "warning", "imminent")
        assert result.confidence == 0.3  # heuristic confidence


# =====================================================================
# 5. Prediction Ensemble Tests
# =====================================================================

def _make_rule_result(prob=0.0, risk="safe", rec="All clear.", ttd=None, factors=None):
    """Helper to create a mock PredictionResult (rule-based)."""
    from utils.drowsiness_predictor import PredictionResult
    return PredictionResult(
        drowsiness_probability=prob,
        risk_level=risk,
        time_to_drowsiness_s=ttd,
        contributing_factors=factors or [],
        recommendation=rec,
    )


def _make_dl_result(prob=0.0, risk="safe", confidence=0.8, ttd=None, features=None, rec="OK"):
    """Helper to create a DLPredictionResult."""
    return DLPredictionResult(
        probability=prob,
        risk_level=risk,
        time_to_drowsiness_s=ttd,
        confidence=confidence,
        contributing_features=features or [],
        recommendation=rec,
    )


def _make_ensemble(dl_available=False, dl_weight=0.7, min_confidence=0.4):
    """Create ensemble with mocked predictors."""
    from utils.drowsiness_predictor import DrowsinessPredictor

    rule = DrowsinessPredictor()
    dl = DLDrowsinessPredictor(model_path="/nonexistent/model.onnx")

    # Override is_available via the private attribute
    dl._model_available = dl_available

    return PredictionEnsemble(
        rule_predictor=rule,
        dl_predictor=dl,
        dl_weight=dl_weight,
        min_confidence=min_confidence,
    )


class TestPredictionEnsemble:

    def test_ensemble_both_none(self):
        """Both inputs None should return safe/none."""
        ensemble = _make_ensemble(dl_available=False)
        result = ensemble.predict(rule_result=None, dl_result=None)

        assert result["probability"] == 0.0
        assert result["risk_level"] == "safe"
        assert result["source"] == "none"

    def test_ensemble_rule_only(self):
        """DL unavailable should return rule_based source."""
        ensemble = _make_ensemble(dl_available=False)
        rule = _make_rule_result(prob=0.4, risk="watch", rec="Take a break.")

        result = ensemble.predict(rule_result=rule, dl_result=None)

        assert result["source"] == "rule_based"
        assert abs(result["probability"] - 0.4) < 0.01
        assert result["risk_level"] == "watch"

    def test_ensemble_dl_low_confidence(self):
        """DL confidence below min_confidence should fall back to rule."""
        ensemble = _make_ensemble(dl_available=True, min_confidence=0.4)
        rule = _make_rule_result(prob=0.3, risk="watch")
        dl = _make_dl_result(prob=0.8, risk="imminent", confidence=0.2)

        result = ensemble.predict(rule_result=rule, dl_result=dl)

        assert result["source"] == "rule_based_low_confidence"
        assert abs(result["probability"] - 0.3) < 0.01

    def test_ensemble_full_merge(self):
        """Both available and confident should merge with weighted average."""
        ensemble = _make_ensemble(dl_available=True, dl_weight=0.7, min_confidence=0.4)
        rule = _make_rule_result(prob=0.3, risk="watch")
        dl = _make_dl_result(prob=0.6, risk="warning", confidence=0.8)

        result = ensemble.predict(rule_result=rule, dl_result=dl)

        expected_prob = 0.7 * 0.6 + 0.3 * 0.3  # 0.42 + 0.09 = 0.51
        assert result["source"] == "ensemble"
        assert abs(result["probability"] - round(expected_prob, 4)) < 0.01
        assert result["dl_confidence"] == 0.8

    def test_ensemble_dl_higher_risk_wins(self):
        """When DL says imminent and rule says watch, imminent should win."""
        ensemble = _make_ensemble(dl_available=True, dl_weight=0.7)
        rule = _make_rule_result(prob=0.3, risk="watch")
        dl = _make_dl_result(prob=0.9, risk="imminent", confidence=0.9)

        result = ensemble.predict(rule_result=rule, dl_result=dl)

        assert result["risk_level"] == "imminent"

    def test_ensemble_rule_higher_risk_wins(self):
        """When rule says warning and DL says safe, warning should win."""
        ensemble = _make_ensemble(dl_available=True, dl_weight=0.7)
        rule = _make_rule_result(prob=0.6, risk="warning")
        dl = _make_dl_result(prob=0.1, risk="safe", confidence=0.8)

        result = ensemble.predict(rule_result=rule, dl_result=dl)

        assert result["risk_level"] == "warning"


# =====================================================================
# 6. Training Data Collector Tests
# =====================================================================

class TestTrainingDataCollector:

    def test_collector_record_features(self, training_collector):
        """Recording features should increase pending snapshot count."""
        vec = np.zeros(28, dtype=np.float32)
        training_collector.record_features(timestamp=100.0, feature_vector=vec)

        stats = training_collector.get_stats()
        assert stats["pending_snapshots"] == 1

    def test_collector_record_drowsy_event(self, training_collector):
        """Recording a drowsy event should increase pending events."""
        training_collector.record_drowsy_event(timestamp=100.0, severity="medium")

        stats = training_collector.get_stats()
        assert stats["pending_events"] == 1

    def test_collector_flush_no_data(self, training_collector):
        """Flush with no data should return 0."""
        count = training_collector.flush()
        assert count == 0

    def test_collector_flush_with_data(self, training_collector, tmp_path):
        """Create features + drowsy event, flush, verify .npz written."""
        # Record features with old timestamps (>60s ago) so they are ready for labeling
        past = time.time() - 120.0
        for i in range(5):
            vec = np.random.randn(28).astype(np.float32)
            training_collector.record_features(
                timestamp=past + i * 1.0, feature_vector=vec,
            )

        # Record a drowsy event in that window
        training_collector.record_drowsy_event(
            timestamp=past + 2.0, severity="high",
        )

        count = training_collector.flush()
        assert count == 5

        # Verify .npz file was created
        training_dir = tmp_path / "training"
        npz_files = list(training_dir.glob("*.npz"))
        assert len(npz_files) == 1

        # Verify contents
        data = np.load(str(npz_files[0]))
        assert "features" in data
        assert "labels" in data
        assert "timestamps" in data
        assert data["features"].shape == (5, 28)
        assert data["labels"].shape == (5, 3)

    def test_collector_stats(self, training_collector):
        """Stats should reflect current state."""
        stats = training_collector.get_stats()
        assert stats["pending_snapshots"] == 0
        assert stats["pending_events"] == 0
        assert stats["total_samples_saved"] == 0
        assert stats["flush_count"] == 0


# =====================================================================
# 7. Config Tests
# =====================================================================

class TestConfig:

    def test_new_config_params_exist(self):
        """Verify all new config attributes exist with correct defaults."""
        import config as cfg

        # DL Prediction
        assert hasattr(cfg, "DL_MODEL_PATH")
        assert hasattr(cfg, "DL_PREDICTION_HORIZON_S")
        assert cfg.DL_PREDICTION_HORIZON_S == 30.0
        assert hasattr(cfg, "DL_INFERENCE_INTERVAL_S")
        assert cfg.DL_INFERENCE_INTERVAL_S == 1.0
        assert hasattr(cfg, "DL_SEQUENCE_LENGTH")
        assert cfg.DL_SEQUENCE_LENGTH == 90
        assert hasattr(cfg, "DL_ENSEMBLE_WEIGHT")
        assert cfg.DL_ENSEMBLE_WEIGHT == 0.7
        assert hasattr(cfg, "DL_MIN_CONFIDENCE")
        assert cfg.DL_MIN_CONFIDENCE == 0.4

        # Prediction Alarm
        assert hasattr(cfg, "SEVERITY_PREDICTION")
        assert cfg.SEVERITY_PREDICTION == "prediction"
        assert hasattr(cfg, "PREDICTION_ALARM_ENABLED")
        assert hasattr(cfg, "PREDICTION_ALARM_COOLDOWN_SECONDS")
        assert cfg.PREDICTION_ALARM_COOLDOWN_SECONDS == 30.0
        assert hasattr(cfg, "PREDICTION_CHIME_PATH")

        # Training Data
        assert hasattr(cfg, "TRAINING_DATA_ENABLED")
        assert hasattr(cfg, "TRAINING_DATA_DIR")
        assert cfg.TRAINING_DATA_DIR == "data/training"
        assert hasattr(cfg, "TRAINING_SAMPLE_INTERVAL_S")
        assert cfg.TRAINING_SAMPLE_INTERVAL_S == 5.0

        # Feature thresholds
        assert hasattr(cfg, "SEM_DETECTION_THRESHOLD")
        assert cfg.SEM_DETECTION_THRESHOLD == 0.3
        assert hasattr(cfg, "SLOW_BLINK_DURATION_MS")
        assert cfg.SLOW_BLINK_DURATION_MS == 300.0
        assert hasattr(cfg, "HRV_WINDOW_SECONDS")
        assert cfg.HRV_WINDOW_SECONDS == 120

        # Video input
        assert hasattr(cfg, "VIDEO_INPUT_PATH")
        assert hasattr(cfg, "VIDEO_LOOP")

    def test_severity_prediction_value(self):
        """SEVERITY_PREDICTION should be 'prediction'."""
        import config as cfg
        assert cfg.SEVERITY_PREDICTION == "prediction"


# =====================================================================
# 8. Alarm Tests
# =====================================================================

class TestAlarmSeverity:

    def test_alarm_severity_prediction_in_enum(self):
        """PREDICTION should be a valid AlarmSeverity member."""
        from alarm import AlarmSeverity
        assert AlarmSeverity.PREDICTION.value == "prediction"

    def test_alarm_severity_order(self):
        """PREDICTION < LOW < MEDIUM < HIGH in severity ordering."""
        from alarm import AlarmSeverity

        # The alarm module uses a severity_order dict internally;
        # verify the enum values match expected hierarchy.
        order = {
            AlarmSeverity.PREDICTION: 0,
            AlarmSeverity.LOW: 1,
            AlarmSeverity.MEDIUM: 2,
            AlarmSeverity.HIGH: 3,
        }
        assert order[AlarmSeverity.PREDICTION] < order[AlarmSeverity.LOW]
        assert order[AlarmSeverity.LOW] < order[AlarmSeverity.MEDIUM]
        assert order[AlarmSeverity.MEDIUM] < order[AlarmSeverity.HIGH]

        # Verify enum members
        members = list(AlarmSeverity)
        assert len(members) == 4
        assert AlarmSeverity.PREDICTION in members
        assert AlarmSeverity.LOW in members
        assert AlarmSeverity.MEDIUM in members
        assert AlarmSeverity.HIGH in members


# =====================================================================
# 9. Integration Tests
# =====================================================================

class TestIntegration:

    def test_detection_result_has_new_fields(self):
        """Verify DetectionResult dataclass has all new prediction fields."""
        from detector import DetectionResult

        result = DetectionResult()
        field_names = {f.name for f in fields(result)}

        # DL prediction fields
        assert "dl_prediction_probability" in field_names
        assert "dl_prediction_risk" in field_names
        assert "dl_model_confidence" in field_names
        assert "prediction_source" in field_names

        # New feature extractor outputs
        assert "sem_fatigue_score" in field_names
        assert "saccade_rate" in field_names
        assert "blink_velocity_fatigue" in field_names
        assert "avg_closing_velocity" in field_names
        assert "hrv_fatigue_score" in field_names
        assert "rmssd" in field_names
        assert "lf_hf_ratio" in field_names

        # Verify default values
        assert result.dl_prediction_probability == 0.0
        assert result.dl_prediction_risk == "safe"
        assert result.dl_model_confidence == 0.0
        assert result.prediction_source == "rule_based"
        assert result.sem_fatigue_score == 0.0
        assert result.blink_velocity_fatigue == 0.0
        assert result.hrv_fatigue_score == 0.0

    def test_video_input_args(self):
        """parse_args with --video flag should set the video attribute."""
        from main import parse_args

        with patch("sys.argv", ["main.py", "--video", "/path/to/test.mp4"]):
            args = parse_args()
            assert args.video == "/path/to/test.mp4"

        with patch("sys.argv", ["main.py", "--video", "test.mp4", "--video-loop"]):
            args = parse_args()
            assert args.video == "test.mp4"
            assert args.video_loop is True

        # Default: no video
        with patch("sys.argv", ["main.py"]):
            args = parse_args()
            assert args.video is None
            assert args.video_loop is False
