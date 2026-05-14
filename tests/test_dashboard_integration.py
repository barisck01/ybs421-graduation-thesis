"""
Integration tests for the drowsiness detection dashboard, main.py,
alarm, config, and DetectionResult.

All tests are self-contained: no camera, no YOLO, no running Flask server.
"""

import sys
import types
import threading
from dataclasses import asdict
from unittest.mock import MagicMock, patch

import pytest


# ---------------------------------------------------------------------------
# Helpers to stub heavy imports that are not needed for unit-level tests
# ---------------------------------------------------------------------------

def _install_mock_module(name):
    """Install a MagicMock as a module so any attribute access / import works."""
    parts = name.split(".")
    for i in range(len(parts)):
        partial = ".".join(parts[: i + 1])
        if partial not in sys.modules:
            mock_mod = MagicMock()
            mock_mod.__name__ = partial
            mock_mod.__path__ = []
            mock_mod.__file__ = f"<mock:{partial}>"
            mock_mod.__spec__ = None
            sys.modules[partial] = mock_mod
        # Wire child onto parent
        if i > 0:
            parent_name = ".".join(parts[:i])
            child_name = parts[i]
            setattr(sys.modules[parent_name], child_name, sys.modules[partial])


_STUB_MODULES = [
    "pygame",
    "pygame.mixer",
    "mediapipe",
    "mediapipe.tasks",
    "mediapipe.tasks.python",
    "mediapipe.tasks.python.vision",
    "mediapipe.python",
    "mediapipe.python.solutions",
    "ultralytics",
    "face_recognition",
    "scipy",
    "scipy.spatial",
    "scipy.spatial.distance",
    "scipy.io",
    "scipy.io.wavfile",
    "scipy.signal",
    "pyttsx3",
    "torch",
    "onnxruntime",
]

for _mod_name in _STUB_MODULES:
    _install_mock_module(_mod_name)

# Now safe to import project modules
import config  # noqa: E402
from detector import DetectionResult  # noqa: E402


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture
def dashboard():
    """Create a DashboardServer without starting any real server."""
    from dashboard import DashboardServer

    ds = DashboardServer(detector=None, alarm=None, host="127.0.0.1", port=0)
    return ds


# =========================================================================
# 1. Dashboard Metric Tests
# =========================================================================

class TestDashboardMetrics:

    def test_dashboard_metrics_initialization(self, dashboard):
        """All DL prediction keys must exist in _metrics with correct defaults."""
        m = dashboard._metrics
        assert "dl_prediction_probability" in m
        assert "dl_prediction_risk" in m
        assert "dl_model_confidence" in m
        assert "prediction_source" in m
        # defaults
        assert m["dl_prediction_probability"] == 0.0
        assert m["dl_prediction_risk"] == "safe"
        assert m["dl_model_confidence"] == 0.0
        assert m["prediction_source"] == "rule_based"

    def test_dashboard_update_metrics_dl_fields(self, dashboard):
        """Calling update_metrics with DL params should update _metrics."""
        dashboard.update_metrics(
            dl_prediction_probability=0.85,
            dl_prediction_risk="high",
            dl_model_confidence=0.92,
            prediction_source="dl_ensemble",
        )
        m = dashboard._metrics
        assert m["dl_prediction_probability"] == 0.85
        assert m["dl_prediction_risk"] == "high"
        assert m["dl_model_confidence"] == 0.92
        assert m["prediction_source"] == "dl_ensemble"

    def test_dashboard_update_metrics_backwards_compatible(self, dashboard):
        """Calling update_metrics WITHOUT new params must not crash;
        old fields should still be updated normally."""
        dashboard.update_metrics(ear=0.28, mar=0.45, is_drowsy=False, fps=29.5)
        m = dashboard._metrics
        assert m["ear"] == 0.28
        assert m["mar"] == 0.45
        assert m["is_drowsy"] is False
        assert m["fps"] == 29.5
        # DL fields untouched from defaults
        assert m["dl_prediction_probability"] == 0.0
        assert m["prediction_source"] == "rule_based"

    def test_dashboard_metrics_include_prediction_source(self, dashboard):
        """prediction_source key exists and is writable."""
        assert dashboard._metrics["prediction_source"] == "rule_based"
        dashboard.update_metrics(prediction_source="dl_ensemble")
        assert dashboard._metrics["prediction_source"] == "dl_ensemble"

    def test_dashboard_metrics_include_dl_confidence(self, dashboard):
        """dl_model_confidence key exists and is writable."""
        assert dashboard._metrics["dl_model_confidence"] == 0.0
        dashboard.update_metrics(dl_model_confidence=0.77)
        assert dashboard._metrics["dl_model_confidence"] == 0.77


# =========================================================================
# 2. Main.py Integration Tests
# =========================================================================

class TestMainIntegration:

    def test_run_detection_returns_dl_fields(self):
        """Mock detector.process_frame to return a DetectionResult with DL
        fields, verify _run_detection dict includes them."""
        from main import DrowsinessApp

        # Build a mock args namespace
        args = MagicMock()
        args.camera = 0
        args.no_alarm = True
        args.no_dashboard = True
        args.port = 0
        args.yolo_model = None
        args.debug = False
        args.video = None
        args.video_loop = False

        app = DrowsinessApp(args)

        # Provide a mock detector
        mock_result = DetectionResult(
            drowsy=True,
            severity="high",
            ear_value=0.18,
            mar_value=0.7,
            face_detected=True,
            dl_prediction_probability=0.91,
            dl_prediction_risk="high",
            dl_model_confidence=0.88,
            prediction_source="dl_ensemble",
        )
        app.detector = MagicMock()
        app.detector.process_frame.return_value = mock_result

        # Create a dummy frame (small black image)
        import numpy as np
        dummy_frame = np.zeros((100, 100, 3), dtype=np.uint8)

        result_dict = app._run_detection(dummy_frame)

        assert result_dict["dl_prediction_probability"] == 0.91
        assert result_dict["dl_prediction_risk"] == "high"
        assert result_dict["dl_model_confidence"] == 0.88
        assert result_dict["prediction_source"] == "dl_ensemble"
        assert result_dict["is_drowsy"] is True

    def test_video_camera_manager_init(self):
        """CameraManager with video_path should set is_video_file=True."""
        from main import CameraManager

        cm = CameraManager(video_path="some_video.mp4")
        assert cm.is_video_file is True
        assert cm.video_path == "some_video.mp4"

    def test_video_camera_manager_no_video(self):
        """CameraManager without video_path should set is_video_file=False."""
        from main import CameraManager

        cm = CameraManager()
        assert cm.is_video_file is False
        assert cm.video_path is None

    def test_parse_args_video(self):
        """parse_args should accept --video flag."""
        original_argv = sys.argv
        try:
            sys.argv = ["main.py", "--video", "test_clip.mp4"]
            from main import parse_args
            args = parse_args()
            assert args.video == "test_clip.mp4"
        finally:
            sys.argv = original_argv

    def test_parse_args_video_loop(self):
        """parse_args should accept --video-loop flag."""
        original_argv = sys.argv
        try:
            sys.argv = ["main.py", "--video", "clip.mp4", "--video-loop"]
            from main import parse_args
            args = parse_args()
            assert args.video_loop is True
        finally:
            sys.argv = original_argv


# =========================================================================
# 3. Alarm Integration Tests
# =========================================================================

class TestAlarmIntegration:

    def _make_alarm_manager(self):
        """Create an AlarmManager with mixer disabled (no audio hardware)."""
        from alarm import AlarmManager

        with patch("alarm.PYGAME_AVAILABLE", False), \
             patch("alarm.SCIPY_AVAILABLE", False):
            am = AlarmManager()
        return am

    def test_alarm_prediction_severity_accepted(self):
        """AlarmManager.trigger with 'prediction' severity should not crash."""
        am = self._make_alarm_manager()
        # Should execute without raising
        am.trigger(config.SEVERITY_PREDICTION)

    def test_alarm_prediction_lower_than_low(self):
        """Prediction severity should not override an active LOW alarm."""
        am = self._make_alarm_manager()

        # Simulate an active LOW alarm
        from alarm import AlarmSeverity
        with am._lock:
            am._playing = True
            am._current_severity = AlarmSeverity.LOW
            am._last_trigger_time = 0  # allow cooldown to pass

        # Trigger prediction -- should be a no-op (prediction < low)
        am.trigger(config.SEVERITY_PREDICTION)
        assert am._current_severity == AlarmSeverity.LOW


# =========================================================================
# 4. Config Integration Tests
# =========================================================================

class TestConfigIntegration:

    def test_all_new_config_params_accessible(self):
        """Every new config param added for DL prediction should be accessible."""
        assert hasattr(config, "DL_MODEL_PATH")
        assert hasattr(config, "DL_PREDICTION_HORIZON_S")
        assert hasattr(config, "DL_INFERENCE_INTERVAL_S")
        assert hasattr(config, "DL_SEQUENCE_LENGTH")
        assert hasattr(config, "DL_ENSEMBLE_WEIGHT")
        assert hasattr(config, "DL_MIN_CONFIDENCE")
        assert hasattr(config, "SEVERITY_PREDICTION")
        assert hasattr(config, "PREDICTION_ALARM_ENABLED")
        assert hasattr(config, "PREDICTION_ALARM_COOLDOWN_SECONDS")
        assert hasattr(config, "PREDICTION_CHIME_PATH")
        assert hasattr(config, "TRAINING_DATA_ENABLED")
        assert hasattr(config, "TRAINING_DATA_DIR")
        assert hasattr(config, "TRAINING_SAMPLE_INTERVAL_S")
        assert hasattr(config, "VIDEO_INPUT_PATH")
        assert hasattr(config, "VIDEO_LOOP")

    def test_config_dl_model_path_default_empty(self):
        assert config.DL_MODEL_PATH == ""

    def test_config_prediction_alarm_enabled_default_true(self):
        assert config.PREDICTION_ALARM_ENABLED is True

    def test_config_training_data_enabled_default_true(self):
        assert config.TRAINING_DATA_ENABLED is True

    def test_config_video_input_path_default_empty(self):
        assert config.VIDEO_INPUT_PATH == ""


# =========================================================================
# 5. DetectionResult Integration Tests
# =========================================================================

class TestDetectionResult:

    def test_detection_result_all_new_fields_present(self):
        """DetectionResult should have all DL prediction fields."""
        r = DetectionResult()
        assert hasattr(r, "dl_prediction_probability")
        assert hasattr(r, "dl_prediction_risk")
        assert hasattr(r, "dl_model_confidence")
        assert hasattr(r, "prediction_source")
        assert hasattr(r, "sem_fatigue_score")
        assert hasattr(r, "blink_velocity_fatigue")
        assert hasattr(r, "hrv_fatigue_score")

    def test_detection_result_default_values(self):
        """Default values should be safe/zero."""
        r = DetectionResult()
        assert r.dl_prediction_probability == 0.0
        assert r.dl_prediction_risk == "safe"
        assert r.dl_model_confidence == 0.0
        assert r.prediction_source == "rule_based"
        assert r.drowsy is False
        assert r.face_detected is False
        assert r.attention_score == 100

    def test_detection_result_serializable(self):
        """DetectionResult dataclass should be convertible to a dict."""
        r = DetectionResult(
            drowsy=True,
            ear_value=0.22,
            dl_prediction_probability=0.65,
            prediction_source="dl_ensemble",
        )
        d = asdict(r)
        assert isinstance(d, dict)
        assert d["drowsy"] is True
        assert d["ear_value"] == 0.22
        assert d["dl_prediction_probability"] == 0.65
        assert d["prediction_source"] == "dl_ensemble"
        # All keys should be JSON-serializable
        import json
        json_str = json.dumps(d)
        assert isinstance(json_str, str)
