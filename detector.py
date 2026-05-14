import time
import logging
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

import config
from utils.ear_calculator import EARCalculator
from utils.head_pose import HeadPoseEstimator
from utils.blink_tracker import BlinkTracker
from utils.gaze_tracker import GazeTracker
from utils.attention_scorer import AttentionScorer
from utils.rppg_estimator import RPPGEstimator
from utils.emotion_detector import EmotionDetector
from utils.distraction_detector import DistractionDetector
from utils.drowsiness_predictor import DrowsinessPredictor
from utils.hrv_extractor import HRVExtractor
from utils.blink_velocity_analyzer import BlinkVelocityAnalyzer
from utils.sem_detector import SEMDetector
from utils.dl_predictor import DLDrowsinessPredictor
from utils.prediction_ensemble import PredictionEnsemble
from utils.training_data_collector import TrainingDataCollector

logger = logging.getLogger(__name__)


@dataclass
class DetectionResult:

    drowsy: bool = False
    severity: Optional[str] = None
    ear_value: Optional[float] = None
    mar_value: Optional[float] = None
    yolo_detections: List[Dict] = field(default_factory=list)
    perclos: float = 0.0
    confidence: float = 0.0
    face_detected: bool = False
    bboxes: List[Dict] = field(default_factory=list)
    head_pitch: float = 0.0
    head_yaw: float = 0.0
    head_roll: float = 0.0
    blink_rate: float = 0.0
    blink_duration_ms: float = 0.0
    is_micro_sleep: bool = False
    gaze_h: float = 0.0
    gaze_v: float = 0.0
    attention_score: int = 100
    heart_rate_bpm: float = 0.0
    heart_rate_status: str = "unknown"
    stress_level: float = 0.0
    emotion: str = "neutral"
    fatigue_indicator: float = 0.0
    distraction_detected: bool = False
    distraction_type: Optional[str] = None
    drowsiness_probability: float = 0.0
    prediction_risk: str = "safe"
    prediction_recommendation: str = ""
    # Pre-drowsiness prediction (DL)
    dl_prediction_probability: float = 0.0
    dl_prediction_risk: str = "safe"
    dl_model_confidence: float = 0.0
    prediction_source: str = "rule_based"
    # New feature extractor outputs
    sem_fatigue_score: float = 0.0
    saccade_rate: float = 0.0
    blink_velocity_fatigue: float = 0.0
    avg_closing_velocity: float = 0.0
    hrv_fatigue_score: float = 0.0
    rmssd: float = 0.0
    lf_hf_ratio: float = 0.0


class DrowsinessDetector:

    CALIBRATION_FRAMES = 30
    CALIBRATION_EAR_RATIO = 0.75

    PERCLOS_WINDOW_SECONDS = 60

    def __init__(self, yolo_model_path: Optional[str] = None):
        self._lock = threading.Lock()

        self._yolo_model = None
        self._yolo_available = False
        self._yolo_class_map: Dict[int, str] = {}
        self._yolo_frame_counter = 0
        self._yolo_skip = config.YOLO_SKIP_FRAMES
        self._yolo_last_result: Tuple[float, List[Dict], List[Dict]] = (0.0, [], [])
        self._yolo_busy = False
        self._yolo_thread: Optional[threading.Thread] = None
        model_path = yolo_model_path or config.YOLO_MODEL_PATH
        self._load_yolo_model(model_path)

        self._ear_calculator = EARCalculator()

        self._head_pose = HeadPoseEstimator()
        self._blink_tracker = BlinkTracker()
        self._gaze_tracker = GazeTracker()
        self._attention_scorer = AttentionScorer()
        self._rppg = RPPGEstimator()
        self._emotion_detector = EmotionDetector()
        self._distraction_detector = DistractionDetector()
        self._predictor = DrowsinessPredictor()

        # Pre-drowsiness prediction feature extractors
        self._hrv_extractor = HRVExtractor(window_seconds=config.HRV_WINDOW_SECONDS)
        self._blink_velocity = BlinkVelocityAnalyzer(
            window_seconds=60,
            slow_blink_threshold_ms=config.SLOW_BLINK_DURATION_MS,
        )
        self._sem_detector = SEMDetector(
            window_seconds=10,
            sem_threshold=config.SEM_DETECTION_THRESHOLD,
        )

        # DL predictor + ensemble
        self._dl_predictor = DLDrowsinessPredictor(
            model_path=config.DL_MODEL_PATH or None,
            prediction_horizon_s=config.DL_PREDICTION_HORIZON_S,
            inference_interval_s=config.DL_INFERENCE_INTERVAL_S,
        )
        self._ensemble = PredictionEnsemble(
            rule_predictor=self._predictor,
            dl_predictor=self._dl_predictor,
            dl_weight=config.DL_ENSEMBLE_WEIGHT,
            min_confidence=config.DL_MIN_CONFIDENCE,
        )

        # Training data collector
        self._training_collector = None
        if config.TRAINING_DATA_ENABLED:
            self._training_collector = TrainingDataCollector(
                output_dir=config.TRAINING_DATA_DIR,
                horizon_s=config.DL_PREDICTION_HORIZON_S,
                sample_interval_s=config.TRAINING_SAMPLE_INTERVAL_S,
            )

        self._prev_ear = None  # for EAR velocity
        self._last_training_flush = time.time()

        self._calibration_ears: List[float] = []
        self._calibrated = False
        self._personal_ear_threshold = config.EAR_THRESHOLD

        self._consec_closed_frames = 0
        self._yawn_active = False
        self._eye_state_history: deque = deque(maxlen=3600)

        self._total_frames = 0
        self._drowsy_frames = 0
        self._yawn_count = 0
        self._alert_count = 0
        self._session_start = time.time()
        self._last_alert_time = 0.0

        self._attention_scores: deque = deque(maxlen=300)
        self._head_drop_count = 0
        self._distraction_count = 0
        self._micro_sleep_count = 0
        self._ear_sum = 0.0
        self._ear_samples = 0

    # Mapping from various model class names to our canonical names
    _CLASS_ALIASES = {
        "close eye": "closed_eye",
        "close_eye": "closed_eye",
        "closed_eye": "closed_eye",
        "closed eye": "closed_eye",
        "open eye": "open_eye",
        "open_eye": "open_eye",
        "opened eye": "open_eye",
        "yawn": "yawn",
        "no yawn": "no_yawn",
        "no_yawn": "no_yawn",
        "phone": "phone",
        "calling": "phone",
        "smoking": "smoking",
        "smoke": "smoking",
        "hand_face": "hand_face",
        "sleep": "closed_eye",
    }

    def _load_yolo_model(self, model_path: str) -> None:
        try:
            from ultralytics import YOLO

            # If ONNX mode is enabled, export and load ONNX model
            if config.YOLO_USE_ONNX:
                import os
                onnx_path = model_path.replace(".pt", ".onnx")
                if not os.path.exists(onnx_path):
                    logger.info("Exporting YOLO model to ONNX: %s", onnx_path)
                    tmp_model = YOLO(model_path)
                    tmp_model.export(format="onnx", imgsz=config.YOLO_IMG_SIZE)
                self._yolo_model = YOLO(onnx_path)
                logger.info("YOLO ONNX model loaded from %s", onnx_path)
            else:
                self._yolo_model = YOLO(model_path)

            self._yolo_available = True
            self._yolo_class_map = {}
            for idx, name in self._yolo_model.names.items():
                canonical = self._CLASS_ALIASES.get(name.lower().strip(), name)
                self._yolo_class_map[idx] = canonical
            logger.info(
                "YOLO model loaded — device=%s, half=%s, classes=%s",
                config.YOLO_DEVICE,
                config.YOLO_HALF,
                self._yolo_class_map,
            )
        except ImportError:
            logger.warning(
                "ultralytics not installed -- running in MediaPipe-only mode"
            )
        except Exception as exc:
            logger.warning(
                "Failed to load YOLO model (%s): %s -- running in MediaPipe-only mode",
                model_path,
                exc,
            )

    def process_frame(self, frame: np.ndarray) -> DetectionResult:
        with self._lock:
            self._total_frames += 1
            result = DetectionResult()

            h, w = frame.shape[:2]

            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

            face_result = self._ear_calculator.process_frame(frame_rgb)
            left_ear = face_result.left_ear
            right_ear = face_result.right_ear
            avg_ear = face_result.avg_ear
            mar = face_result.mar
            face_detected = face_result.face_detected
            landmarks = face_result.landmarks

            result.face_detected = face_detected
            result.ear_value = avg_ear
            result.mar_value = mar

            if avg_ear is not None:
                self._ear_sum += float(avg_ear)
                self._ear_samples += 1

            if not face_detected:
                self._consec_closed_frames = 0
                # Preserve last prediction state when face is temporarily lost
                # (occlusion, head turn, camera glitch) — don't reset to "safe"
                if hasattr(self, '_last_prediction_result'):
                    lp = self._last_prediction_result
                    result.drowsiness_probability = lp.drowsiness_probability
                    result.prediction_risk = lp.prediction_risk
                    result.prediction_recommendation = lp.prediction_recommendation
                    result.dl_prediction_probability = lp.dl_prediction_probability
                    result.dl_prediction_risk = lp.dl_prediction_risk
                    result.dl_model_confidence = lp.dl_model_confidence
                    result.prediction_source = lp.prediction_source
                    result.sem_fatigue_score = lp.sem_fatigue_score
                    result.blink_velocity_fatigue = lp.blink_velocity_fatigue
                    result.hrv_fatigue_score = lp.hrv_fatigue_score
                return result

            _frame_distracted = False

            if landmarks is not None:
                pitch, yaw, roll = self._head_pose.estimate(landmarks, w, h)
                result.head_pitch = round(pitch, 1)
                result.head_yaw = round(yaw, 1)
                result.head_roll = round(roll, 1)

                if self._head_pose.is_head_dropped(pitch):
                    self._head_drop_count += 1
                    result.is_micro_sleep = True

                if self._head_pose.is_distracted(yaw):
                    _frame_distracted = True

            if landmarks is not None:
                gaze_h, gaze_v = self._gaze_tracker.estimate_gaze(landmarks, w, h)
                result.gaze_h = round(gaze_h, 1)
                result.gaze_v = round(gaze_v, 1)

                if self._gaze_tracker.is_distracted(gaze_h, gaze_v):
                    _frame_distracted = True

            if landmarks is not None:
                bpm = self._rppg.update(landmarks, frame_rgb, time.time())
                if bpm is not None:
                    result.heart_rate_bpm = round(bpm, 0)
                else:
                    result.heart_rate_bpm = self._rppg.get_bpm()
                result.heart_rate_status = self._rppg.get_heart_rate_status()
                result.stress_level = round(self._rppg.get_stress_level(), 2)

            if landmarks is not None and avg_ear is not None:
                result.emotion = self._emotion_detector.update(
                    landmarks, avg_ear, mar or 0.0
                )
                result.fatigue_indicator = round(
                    self._emotion_detector.get_fatigue_indicator(), 2
                )

            if landmarks is not None and self._total_frames % 2 == 0:
                dist_result = self._distraction_detector.update(
                    frame, landmarks, w, h, pitch_deg=result.head_pitch
                )
                self._last_distraction = (dist_result.distracted, dist_result.distraction_type)
            if hasattr(self, '_last_distraction') and self._last_distraction[0]:
                result.distraction_detected = self._last_distraction[0]
                result.distraction_type = self._last_distraction[1]
                _frame_distracted = True

            if _frame_distracted:
                self._distraction_count += 1

            if avg_ear is not None:
                blink_event = self._blink_tracker.update(avg_ear)
                result.blink_rate = round(self._blink_tracker.get_blink_rate(), 1)
                result.blink_duration_ms = round(
                    self._blink_tracker.get_current_close_duration_ms(), 0
                )

                if self._blink_tracker.is_micro_sleep():
                    result.is_micro_sleep = True
                    self._micro_sleep_count += 1
                elif blink_event and blink_event.is_micro_sleep:
                    self._micro_sleep_count += 1

            if not self._calibrated:
                self._run_calibration(avg_ear)
                return result

            self._blink_tracker.set_threshold(self._personal_ear_threshold)

            yolo_score = 0.0
            if self._yolo_available:
                self._yolo_frame_counter += 1
                if self._yolo_frame_counter >= self._yolo_skip and not self._yolo_busy:
                    self._yolo_frame_counter = 0
                    self._yolo_busy = True
                    yolo_frame = frame.copy()
                    def _yolo_worker(f):
                        try:
                            self._yolo_last_result = self._run_yolo(f)
                        finally:
                            self._yolo_busy = False
                    self._yolo_thread = threading.Thread(
                        target=_yolo_worker, args=(yolo_frame,), daemon=True
                    )
                    self._yolo_thread.start()
                yolo_score, yolo_dets, bboxes = self._yolo_last_result
                result.yolo_detections = yolo_dets
                result.bboxes = bboxes

            ear_score, eyes_closed, yawn_detected = self._score_ear_mar(
                avg_ear, mar
            )

            if self._yolo_available:
                hybrid_score = (
                    config.YOLO_WEIGHT * yolo_score
                    + config.EAR_WEIGHT * ear_score
                )
            else:
                hybrid_score = ear_score

            result.confidence = round(min(hybrid_score, 1.0), 3)

            head_occluding = abs(result.head_pitch) > 25 or abs(result.head_yaw) > 35

            if head_occluding:
                eyes_closed = False
                ear_score = 0.0
                if self._yolo_available:
                    hybrid_score = config.YOLO_WEIGHT * yolo_score
                else:
                    hybrid_score = 0.0
                result.confidence = round(min(hybrid_score, 1.0), 3)

            if eyes_closed or (
                self._yolo_available and self._yolo_eyes_closed(result.yolo_detections)
            ):
                self._consec_closed_frames += 1
            else:
                self._consec_closed_frames = 0

            is_yawning = yawn_detected or (
                self._yolo_available and self._yolo_yawn_detected(result.yolo_detections)
            )
            if is_yawning and not self._yawn_active:
                self._yawn_count += 1
            self._yawn_active = is_yawning

            now = time.time()
            self._eye_state_history.append((now, eyes_closed))
            cutoff = now - self.PERCLOS_WINDOW_SECONDS
            while self._eye_state_history and self._eye_state_history[0][0] < cutoff:
                self._eye_state_history.popleft()
            if self._eye_state_history:
                closed_count = sum(
                    1 for _, closed in self._eye_state_history if closed
                )
                result.perclos = round(
                    closed_count / len(self._eye_state_history), 3
                )

            elapsed = now - self._session_start
            result.attention_score = self._attention_scorer.compute(
                ear=avg_ear,
                ear_threshold=self._personal_ear_threshold,
                head_pitch=result.head_pitch,
                head_yaw=result.head_yaw,
                perclos=result.perclos,
                yawn_count=self._yawn_count,
                session_duration_s=elapsed,
                blink_rate=result.blink_rate,
            )
            self._attention_scores.append(result.attention_score)

            pred = self._predictor.update(
                timestamp=now,
                ear=avg_ear or 0,
                blink_rate=result.blink_rate,
                head_pitch=result.head_pitch,
                attention_score=result.attention_score,
                yawn_detected=self._yawn_active,
            )
            result.drowsiness_probability = round(pred.drowsiness_probability, 2)
            result.prediction_risk = pred.risk_level
            result.prediction_recommendation = pred.recommendation

            # ── New feature extractors ──────────────────────────
            # Blink velocity
            if avg_ear is not None:
                blink_vel = self._blink_velocity.update(
                    now, avg_ear, self._personal_ear_threshold
                )
                result.blink_velocity_fatigue = round(blink_vel.blink_velocity_fatigue, 3)
                result.avg_closing_velocity = round(blink_vel.avg_closing_velocity, 3)

            # SEM (Slow Eye Movement)
            sem_result = self._sem_detector.update(now, result.gaze_h, result.gaze_v)
            result.sem_fatigue_score = round(sem_result.sem_fatigue_score, 3)
            result.saccade_rate = round(sem_result.saccade_rate, 1)

            # HRV
            bpm = result.heart_rate_bpm
            if bpm and bpm > 30:
                hrv_result = self._hrv_extractor.update(now, bpm)
                if hrv_result is not None:
                    result.hrv_fatigue_score = round(hrv_result.hrv_fatigue_score, 3)
                    result.rmssd = round(hrv_result.rmssd, 2)
                    result.lf_hf_ratio = round(hrv_result.lf_hf_ratio, 3)

            # ── DL prediction + ensemble ────────────────────────
            ear_velocity = 0.0
            if self._prev_ear is not None and avg_ear is not None:
                ear_velocity = avg_ear - self._prev_ear
            self._prev_ear = avg_ear

            feature_dict = {
                "ear": avg_ear or 0,
                "ear_velocity": ear_velocity,
                "mar": mar or 0,
                "perclos": result.perclos,
                "blink_rate": result.blink_rate,
                "blink_duration_ms": result.blink_duration_ms,
                "closing_velocity": result.avg_closing_velocity,
                "opening_velocity": 0.0,
                "blink_amplitude": 0.0,
                "slow_blink_ratio": 0.0,
                "blink_duration_cv": 0.0,
                "head_pitch": result.head_pitch,
                "head_yaw": result.head_yaw,
                "head_roll": result.head_roll,
                "head_pitch_velocity": 0.0,
                "gaze_h": result.gaze_h,
                "gaze_v": result.gaze_v,
                "sem_power": result.sem_fatigue_score,
                "gaze_entropy": 0.0,
                "heart_rate_bpm": result.heart_rate_bpm,
                "sdnn": 0.0,
                "rmssd": result.rmssd,
                "pnn50": 0.0,
                "lf_hf_ratio": result.lf_hf_ratio,
                "attention_score": result.attention_score,
                "fatigue_indicator": result.fatigue_indicator,
                "yawn_active": 1.0 if self._yawn_active else 0.0,
                "session_minutes": elapsed / 60.0,
            }

            self._dl_predictor.push_features(feature_dict)
            dl_pred = self._dl_predictor.maybe_run_inference()

            ensemble_result = self._ensemble.predict(pred, dl_pred)
            result.dl_prediction_probability = round(ensemble_result["probability"], 3)
            result.dl_prediction_risk = ensemble_result["risk_level"]
            result.dl_model_confidence = round(ensemble_result.get("dl_confidence") or 0, 3)
            result.prediction_source = ensemble_result["source"]

            # ── Training data collection ────────────────────────
            if self._training_collector is not None:
                sample = self._dl_predictor.get_feature_buffer_as_training_sample()
                if sample is not None:
                    self._training_collector.record_features(now, sample)
                if result.drowsy:
                    self._training_collector.record_drowsy_event(
                        now, result.severity or "low"
                    )
                if now - self._last_training_flush > 60:
                    self._training_collector.flush()
                    self._last_training_flush = now

            severity = self._determine_severity(is_yawning)

            if result.is_micro_sleep:
                severity = config.SEVERITY_HIGH

            result.severity = severity
            result.drowsy = severity is not None

            if result.drowsy:
                self._drowsy_frames += 1
                if now - self._last_alert_time >= config.ALARM_COOLDOWN_SECONDS:
                    self._alert_count += 1
                    self._last_alert_time = now

            # Cache for face-lost frames
            self._last_prediction_result = result
            return result

    def get_stats(self) -> Dict:
        with self._lock:
            elapsed = time.time() - self._session_start
            avg_attention = 0
            if self._attention_scores:
                avg_attention = round(
                    sum(self._attention_scores) / len(self._attention_scores), 1
                )
            return {
                "total_frames": self._total_frames,
                "drowsy_frames": self._drowsy_frames,
                "drowsy_pct": round(
                    (self._drowsy_frames / max(self._total_frames, 1)) * 100, 1
                ),
                "yawn_count": self._yawn_count,
                "alert_count": self._alert_count,
                "session_duration_s": round(elapsed, 1),
                "calibrated": self._calibrated,
                "personal_ear_threshold": round(self._personal_ear_threshold, 4),
                "yolo_available": self._yolo_available,
                "avg_attention_score": avg_attention,
                "avg_ear": round(self._ear_sum / self._ear_samples, 4)
                if self._ear_samples
                else None,
                "head_drop_count": self._head_drop_count,
                "distraction_count": self._distraction_count,
                "micro_sleep_count": self._micro_sleep_count,
            }

    def reset(self) -> None:
        with self._lock:
            self._calibration_ears.clear()
            self._calibrated = False
            self._personal_ear_threshold = config.EAR_THRESHOLD
            self._consec_closed_frames = 0
            self._yawn_active = False
            self._eye_state_history.clear()
            self._total_frames = 0
            self._drowsy_frames = 0
            self._yawn_count = 0
            self._alert_count = 0
            self._session_start = time.time()
            self._last_alert_time = 0.0
            self._attention_scores.clear()
            self._head_drop_count = 0
            self._distraction_count = 0
            self._micro_sleep_count = 0
            self._ear_sum = 0.0
            self._ear_samples = 0
            self._prev_ear = None
            self._hrv_extractor.reset()
            self._blink_velocity.reset()
            self._sem_detector.reset()
            self._dl_predictor.reset()

    def release(self) -> None:
        self._ear_calculator.release()
        self._yolo_model = None
        self._yolo_available = False

    def set_personal_threshold(
        self, threshold: float, calibrated: bool = True
    ) -> float:
        with self._lock:
            self._personal_ear_threshold = float(threshold)
            self._blink_tracker.set_threshold(self._personal_ear_threshold)
            self._predictor.set_ear_threshold(self._personal_ear_threshold)
            if calibrated:
                self._calibrated = True
            return self._personal_ear_threshold

    def get_personal_threshold(self) -> float:
        with self._lock:
            return float(self._personal_ear_threshold)

    def _run_calibration(self, avg_ear: float) -> None:
        if avg_ear is not None and avg_ear > 0.1:
            self._calibration_ears.append(avg_ear)

        if len(self._calibration_ears) >= self.CALIBRATION_FRAMES:
            baseline = float(np.median(self._calibration_ears))
            self._personal_ear_threshold = baseline * self.CALIBRATION_EAR_RATIO
            self._calibrated = True
            self._blink_tracker.set_threshold(self._personal_ear_threshold)
            self._predictor.set_ear_threshold(self._personal_ear_threshold)
            logger.info(
                "Calibration complete -- baseline EAR=%.4f, threshold=%.4f",
                baseline,
                self._personal_ear_threshold,
            )

    def _run_yolo(
        self, frame: np.ndarray
    ) -> Tuple[float, List[Dict], List[Dict]]:
        detections: List[Dict] = []
        bboxes: List[Dict] = []
        score = 0.0

        try:
            results = self._yolo_model(
                frame,
                conf=config.YOLO_CONFIDENCE_THRESHOLD,
                imgsz=config.YOLO_IMG_SIZE,
                device=config.YOLO_DEVICE,
                half=config.YOLO_HALF,
                verbose=False,
            )
        except Exception as exc:
            logger.error("YOLO inference error: %s", exc)
            return score, detections, bboxes

        if not results or len(results) == 0:
            return score, detections, bboxes

        boxes = results[0].boxes
        if boxes is None or len(boxes) == 0:
            return score, detections, bboxes

        closed_eye_conf = 0.0
        open_eye_conf = 0.0
        yawn_conf = 0.0

        for box in boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            cls_name = self._yolo_class_map.get(cls_id, f"class_{cls_id}")

            x1, y1, x2, y2 = box.xyxy[0].tolist()
            det = {"class": cls_name, "confidence": round(conf, 3)}
            bbox = {
                "class": cls_name,
                "confidence": round(conf, 3),
                "x1": int(x1),
                "y1": int(y1),
                "x2": int(x2),
                "y2": int(y2),
            }
            detections.append(det)
            bboxes.append(bbox)

            if cls_name == "closed_eye":
                closed_eye_conf = max(closed_eye_conf, conf)
            elif cls_name == "open_eye":
                open_eye_conf = max(open_eye_conf, conf)
            elif cls_name == "yawn":
                yawn_conf = max(yawn_conf, conf)

        if closed_eye_conf > 0:
            score += closed_eye_conf * 0.7
        if yawn_conf > 0:
            score += yawn_conf * 0.3
        if open_eye_conf > closed_eye_conf:
            score *= 0.3

        score = min(score, 1.0)
        return score, detections, bboxes

    def _score_ear_mar(
        self, avg_ear: Optional[float], mar: Optional[float]
    ) -> Tuple[float, bool, bool]:
        eyes_closed = False
        yawn_detected = False
        score = 0.0

        if avg_ear is not None:
            if avg_ear < self._personal_ear_threshold:
                eyes_closed = True
                ratio = 1.0 - (avg_ear / self._personal_ear_threshold)
                score += min(ratio, 1.0) * 0.7

        if mar is not None and mar > config.MAR_THRESHOLD:
            yawn_detected = True
            score += 0.3

        score = min(score, 1.0)
        return score, eyes_closed, yawn_detected

    def _determine_severity(self, is_yawning: bool) -> Optional[str]:
        frames = self._consec_closed_frames

        if frames >= 60 or (frames >= config.EAR_CONSEC_FRAMES and is_yawning):
            return config.SEVERITY_HIGH

        if frames >= 30:
            return config.SEVERITY_MEDIUM

        if frames >= config.EAR_CONSEC_FRAMES:
            return config.SEVERITY_LOW

        return None

    @staticmethod
    def _yolo_eyes_closed(detections: List[Dict]) -> bool:
        for det in detections:
            if det["class"] == "closed_eye" and det["confidence"] >= 0.5:
                return True
        return False

    @staticmethod
    def _yolo_yawn_detected(detections: List[Dict]) -> bool:
        for det in detections:
            if det["class"] == "yawn" and det["confidence"] >= 0.5:
                return True
        return False
