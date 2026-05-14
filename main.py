import argparse
import json
import logging
import os
import signal
import sys
import threading
import time
from datetime import datetime
from collections import deque
from typing import Any, Dict, List, Optional

import cv2
import numpy as np

import config

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger("drowsiness-main")

COLOR_GREEN = (0, 200, 0)
COLOR_YELLOW = (0, 220, 255)
COLOR_RED = (0, 0, 255)
COLOR_WHITE = (255, 255, 255)
COLOR_BLACK = (0, 0, 0)
COLOR_ORANGE = (0, 140, 255)
COLOR_DARK_BG = (40, 40, 40)

SEVERITY_COLORS = {
    config.SEVERITY_LOW: COLOR_YELLOW,
    config.SEVERITY_MEDIUM: COLOR_ORANGE,
    config.SEVERITY_HIGH: COLOR_RED,
}

STATUS_LABELS = {
    "awake": ("AWAKE", COLOR_GREEN),
    "drowsy": ("DROWSY", COLOR_YELLOW),
    "alarm": ("ALARM", COLOR_RED),
    "no_face": ("NO FACE", COLOR_ORANGE),
}


class SessionLogger:

    def __init__(self, log_dir: str = "logs", driver_name: str = "unknown"):
        self.log_dir = log_dir
        os.makedirs(self.log_dir, exist_ok=True)

        self.start_time = datetime.now()
        self.driver_name = driver_name
        timestamp = self.start_time.strftime("%Y-%m-%d_%H-%M-%S")
        safe_driver = "".join(
            ch if ch.isalnum() or ch in ("-", "_") else "_"
            for ch in (driver_name or "unknown")
        ) or "unknown"
        self.log_path = os.path.join(
            self.log_dir, f"session_{timestamp}_{safe_driver}.json"
        )

        self.events: List[Dict[str, Any]] = []
        self.artifacts: List[Dict[str, Any]] = []
        self.total_drowsy_count = 0
        self.total_alarm_count = 0
        self.total_frames = 0
        self._ear_sum = 0.0
        self._ear_samples = 0
        self._attention_sum = 0.0
        self._attention_samples = 0

        logger.info("Session log: %s", self.log_path)

    def log_event(
        self,
        event_type: str,
        severity: Optional[str] = None,
        ear: Optional[float] = None,
        mar: Optional[float] = None,
        yolo_detections: Optional[List[Dict]] = None,
        extra: Optional[Dict] = None,
    ):
        event = {
            "timestamp": datetime.now().isoformat(),
            "frame": self.total_frames,
            "type": event_type,
        }
        if severity is not None:
            event["severity"] = severity
        if ear is not None:
            event["ear"] = round(ear, 4)
        if mar is not None:
            event["mar"] = round(mar, 4)
        if yolo_detections:
            event["yolo_detections"] = yolo_detections
        if extra:
            event.update(extra)

        self.events.append(event)

        if event_type == "drowsy":
            self.total_drowsy_count += 1
        elif event_type == "alarm":
            self.total_alarm_count += 1

    def record_metrics(
        self,
        ear: Optional[float] = None,
        attention_score: Optional[float] = None,
    ):
        if ear is not None:
            self._ear_sum += float(ear)
            self._ear_samples += 1
        if attention_score is not None:
            self._attention_sum += float(attention_score)
            self._attention_samples += 1

    def record_artifact(
        self,
        artifact_type: str,
        path: str,
        extra: Optional[Dict[str, Any]] = None,
    ):
        artifact = {
            "timestamp": datetime.now().isoformat(),
            "type": artifact_type,
            "path": path,
        }
        if extra:
            artifact.update(extra)
        self.artifacts.append(artifact)

    def build_summary(self) -> Dict[str, Any]:
        end_time = datetime.now()
        duration = (end_time - self.start_time).total_seconds()
        return {
            "driver_name": self.driver_name,
            "start_time": self.start_time.isoformat(),
            "end_time": end_time.isoformat(),
            "duration_seconds": round(duration, 2),
            "total_frames": self.total_frames,
            "total_drowsy_count": self.total_drowsy_count,
            "total_alarm_count": self.total_alarm_count,
            "avg_ear": round(self._ear_sum / self._ear_samples, 4)
            if self._ear_samples
            else None,
            "avg_attention_score": round(
                self._attention_sum / self._attention_samples, 1
            )
            if self._attention_samples
            else None,
            "artifact_count": len(self.artifacts),
            "artifacts": self.artifacts,
            "events": self.events,
        }

    def save(self):
        session_data = self.build_summary()

        try:
            with open(self.log_path, "w", encoding="utf-8") as f:
                json.dump(session_data, f, indent=2, ensure_ascii=False)
            logger.info(
                "Session saved: %d events, %d drowsy, %d alarms (%.1fs)",
                len(self.events),
                self.total_drowsy_count,
                self.total_alarm_count,
                session_data["duration_seconds"],
            )
            return self.log_path
        except OSError as exc:
            logger.error("Failed to save session log: %s", exc)
            return None


class CameraManager:

    def __init__(
        self,
        camera_index: int = config.CAMERA_INDEX,
        width: int = config.CAMERA_WIDTH,
        height: int = config.CAMERA_HEIGHT,
        fps: int = config.CAMERA_FPS,
        video_path: Optional[str] = None,
    ):
        self.camera_index = camera_index
        self.width = width
        self.height = height
        self.fps = fps
        self.video_path = video_path
        self.is_video_file = video_path is not None
        self.video_loop = False
        self._video_ended = False
        self.cap: Optional[cv2.VideoCapture] = None
        self._lock = threading.Lock()

    @property
    def video_ended(self) -> bool:
        return self._video_ended

    def open(self) -> bool:
        with self._lock:
            if self.cap is not None and self.cap.isOpened():
                self.cap.release()

            if self.video_path:
                logger.info("Opening video file: %s", self.video_path)
                if not os.path.isfile(self.video_path):
                    logger.error("Video file not found: %s", self.video_path)
                    return False
                self.cap = cv2.VideoCapture(self.video_path)
            else:
                logger.info("Opening camera %d ...", self.camera_index)
                self.cap = cv2.VideoCapture(self.camera_index)

            if not self.cap.isOpened():
                logger.error("Cannot open video source")
                return False

            if not self.video_path:
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
                self.cap.set(cv2.CAP_PROP_FPS, self.fps)

            actual_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            actual_fps = self.cap.get(cv2.CAP_PROP_FPS)
            total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
            logger.info("Video source opened: %dx%d @ %.1f fps (total frames: %d)",
                        actual_w, actual_h, actual_fps, total_frames)
            return True

    def read(self) -> tuple:
        with self._lock:
            if self.cap is None or not self.cap.isOpened():
                return False, None
            return self.cap.read()

    def start_threaded(self):
        """Start a background thread that continuously grabs frames."""
        self._latest_frame = None
        self._latest_ret = False
        self._threaded_running = True
        self._new_frame_event = threading.Event()
        self._grab_thread = threading.Thread(target=self._grab_loop, daemon=True)
        self._grab_thread.start()
        logger.info("Threaded camera capture started")

    def _grab_loop(self):
        """Background thread: grab + retrieve frames as fast as the camera allows.
        For video files, throttles to the source FPS to simulate real-time playback."""
        # Calculate per-frame delay for video files
        video_frame_delay = 0.0
        if self.is_video_file:
            with self._lock:
                if self.cap is not None:
                    src_fps = self.cap.get(cv2.CAP_PROP_FPS)
                    if src_fps > 0:
                        video_frame_delay = 1.0 / src_fps

        while self._threaded_running:
            frame_start = time.monotonic()
            with self._lock:
                if self.cap is None or not self.cap.isOpened():
                    time.sleep(0.01)
                    continue
                ret = self.cap.grab()
            if not ret:
                if self.is_video_file:
                    if self.video_loop:
                        with self._lock:
                            if self.cap is not None:
                                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                                logger.info("Video looping: seeking to frame 0")
                        continue
                    else:
                        self._video_ended = True
                        logger.info("Video file reached end of stream")
                        return
                time.sleep(0.001)
                continue
            with self._lock:
                if self.cap is None or not self.cap.isOpened():
                    continue
                ret, frame = self.cap.retrieve()
            if ret and frame is not None:
                self._latest_ret = ret
                self._latest_frame = frame
                self._new_frame_event.set()

            # Throttle video file playback to real-time
            if self.is_video_file and video_frame_delay > 0:
                elapsed = time.monotonic() - frame_start
                sleep_time = video_frame_delay - elapsed
                if sleep_time > 0:
                    time.sleep(sleep_time)

    def read_latest(self, timeout: float = 0.1) -> tuple:
        """Block until a NEW frame is available (up to timeout seconds).

        Returns (ret, frame). If timeout expires without a new frame,
        returns (False, None) so the caller can retry without processing
        a stale frame.
        """
        got_new = self._new_frame_event.wait(timeout=timeout)
        if not got_new:
            return False, None
        self._new_frame_event.clear()
        return self._latest_ret, self._latest_frame

    def stop_threaded(self):
        self._threaded_running = False
        if hasattr(self, '_new_frame_event'):
            self._new_frame_event.set()  # unblock any waiting read_latest
        if hasattr(self, '_grab_thread'):
            self._grab_thread.join(timeout=2.0)
        logger.info("Threaded camera capture stopped")

    def switch(self, new_index: int) -> bool:
        logger.info("Switching camera: %d -> %d", self.camera_index, new_index)
        self.camera_index = new_index
        return self.open()

    def release(self):
        with self._lock:
            if self.cap is not None:
                self.cap.release()
                self.cap = None
                logger.info("Camera released")


class OverlayRenderer:

    FONT = cv2.FONT_HERSHEY_SIMPLEX
    FONT_SMALL = cv2.FONT_HERSHEY_PLAIN
    BAR_HEIGHT = 40

    @staticmethod
    def draw_status_bar(frame: np.ndarray, status: str):
        h, w = frame.shape[:2]
        label, color = STATUS_LABELS.get(status, ("UNKNOWN", COLOR_WHITE))

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, OverlayRenderer.BAR_HEIGHT), color, -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)

        text_size = cv2.getTextSize(label, OverlayRenderer.FONT, 0.9, 2)[0]
        text_x = (w - text_size[0]) // 2
        text_y = (OverlayRenderer.BAR_HEIGHT + text_size[1]) // 2
        cv2.putText(frame, label, (text_x, text_y),
                    OverlayRenderer.FONT, 0.9, COLOR_WHITE, 2, cv2.LINE_AA)

    @staticmethod
    def draw_fps(frame: np.ndarray, fps: float):
        h, w = frame.shape[:2]
        text = f"FPS: {fps:.1f}"
        text_size = cv2.getTextSize(text, OverlayRenderer.FONT_SMALL, 1.2, 1)[0]
        x = w - text_size[0] - 10
        y = OverlayRenderer.BAR_HEIGHT + 25
        cv2.putText(frame, text, (x, y),
                    OverlayRenderer.FONT_SMALL, 1.2, COLOR_GREEN, 1, cv2.LINE_AA)

    @staticmethod
    def draw_ear_mar(frame: np.ndarray, ear: Optional[float], mar: Optional[float]):
        y_offset = OverlayRenderer.BAR_HEIGHT + 25

        if ear is not None:
            ear_color = COLOR_RED if ear < config.EAR_THRESHOLD else COLOR_GREEN
            cv2.putText(frame, f"EAR: {ear:.3f}", (10, y_offset),
                        OverlayRenderer.FONT_SMALL, 1.2, ear_color, 1, cv2.LINE_AA)
            cv2.putText(frame, f"(thr: {config.EAR_THRESHOLD})", (130, y_offset),
                        OverlayRenderer.FONT_SMALL, 1.0, COLOR_WHITE, 1, cv2.LINE_AA)
            y_offset += 22

        if mar is not None:
            mar_color = COLOR_RED if mar > config.MAR_THRESHOLD else COLOR_GREEN
            cv2.putText(frame, f"MAR: {mar:.3f}", (10, y_offset),
                        OverlayRenderer.FONT_SMALL, 1.2, mar_color, 1, cv2.LINE_AA)
            cv2.putText(frame, f"(thr: {config.MAR_THRESHOLD})", (130, y_offset),
                        OverlayRenderer.FONT_SMALL, 1.0, COLOR_WHITE, 1, cv2.LINE_AA)

    @staticmethod
    def draw_yolo_detections(frame: np.ndarray, detections: List[Dict]):
        for det in detections:
            x1 = int(det.get("x1", 0))
            y1 = int(det.get("y1", 0))
            x2 = int(det.get("x2", 0))
            y2 = int(det.get("y2", 0))
            cls_name = det.get("class", "unknown")
            conf = det.get("confidence", 0.0)

            if cls_name in ("closed_eye", "yawn"):
                color = COLOR_RED
            elif cls_name == "open_eye":
                color = COLOR_GREEN
            else:
                color = COLOR_WHITE

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

            label = f"{cls_name} {conf:.2f}"
            label_size = cv2.getTextSize(label, OverlayRenderer.FONT_SMALL, 1.0, 1)[0]
            label_y = max(y1 - 6, 12)

            cv2.rectangle(frame, (x1, label_y - label_size[1] - 4),
                          (x1 + label_size[0] + 4, label_y + 2), color, -1)
            cv2.putText(frame, label, (x1 + 2, label_y),
                        OverlayRenderer.FONT_SMALL, 1.0, COLOR_WHITE, 1, cv2.LINE_AA)

    @staticmethod
    def draw_severity(frame: np.ndarray, severity: Optional[str]):
        if severity is None:
            return
        h, w = frame.shape[:2]
        color = SEVERITY_COLORS.get(severity, COLOR_WHITE)
        label = f"Severity: {severity.upper()}"
        y = h - 15

        cv2.rectangle(frame, (5, y - 18), (220, y + 6), COLOR_DARK_BG, -1)
        cv2.putText(frame, label, (10, y),
                    OverlayRenderer.FONT_SMALL, 1.2, color, 2, cv2.LINE_AA)

    @staticmethod
    def draw_drowsy_counter(frame: np.ndarray, consecutive_frames: int, threshold: int):
        h, w = frame.shape[:2]
        bar_x = 10
        bar_y = h - 45
        bar_w = 200
        bar_h = 14

        progress = min(consecutive_frames / max(threshold, 1), 1.0)

        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h),
                      COLOR_DARK_BG, -1)
        fill_color = COLOR_GREEN if progress < 0.5 else (COLOR_YELLOW if progress < 0.8 else COLOR_RED)
        cv2.rectangle(frame, (bar_x, bar_y),
                      (bar_x + int(bar_w * progress), bar_y + bar_h),
                      fill_color, -1)
        cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h),
                      COLOR_WHITE, 1)
        cv2.putText(frame, f"{consecutive_frames}/{threshold}",
                    (bar_x + bar_w + 8, bar_y + bar_h - 2),
                    OverlayRenderer.FONT_SMALL, 1.0, COLOR_WHITE, 1, cv2.LINE_AA)


class DrowsinessApp:

    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.running = False
        self._shutdown_event = threading.Event()

        self.camera: Optional[CameraManager] = None
        self.detector = None
        self.alarm = None
        self.dashboard = None
        self.renderer = OverlayRenderer()

        self._fps = 0.0
        self._frame_times: List[float] = []
        self._current_status = "awake"
        self._current_severity: Optional[str] = None
        self._consecutive_drowsy_frames = 0
        self._detection_thread: Optional[threading.Thread] = None

        self._current_driver = "unknown"
        self.session = SessionLogger(driver_name=self._current_driver)
        self.face_recognizer = None
        self._driver_check_interval = 30
        self._frame_counter = 0

        self._awake_streak = 0
        self._AWAKE_GRACE_FRAMES = 5

        self.supabase_manager = None
        self.llm_service = None
        self._session_id: Optional[str] = None
        self._attention_scores: deque = deque(maxlen=10800)

        self._last_coaching_time: float = 0.0
        self._coaching_interval: float = 120.0
        self._recent_events: deque = deque(maxlen=20)
        self._micro_sleep_active = False

    def _init_camera(self) -> bool:
        video_path = self.args.video
        self.camera = CameraManager(
            camera_index=self.args.camera,
            width=config.CAMERA_WIDTH,
            height=config.CAMERA_HEIGHT,
            fps=config.CAMERA_FPS,
            video_path=video_path,
        )
        if video_path:
            self.camera.video_loop = self.args.video_loop
        return self.camera.open()

    def _init_detector(self):
        from detector import DrowsinessDetector

        yolo_model = self.args.yolo_model or config.YOLO_MODEL_PATH
        self.detector = DrowsinessDetector(yolo_model_path=yolo_model)
        logger.info("Detector initialized (YOLO model: %s)", yolo_model)

    def _init_alarm(self):
        if self.args.no_alarm:
            logger.info("Alarm disabled via --no-alarm")
            return
        from alarm import AlarmManager

        self.alarm = AlarmManager()
        logger.info("Alarm manager initialized")

    def _init_face_recognizer(self):
        from face_recognizer import FaceRecognizer
        self.face_recognizer = FaceRecognizer()
        logger.info("Face recognizer initialized (%d profiles loaded)", len(self.face_recognizer.list_profiles()))

    def _init_supabase(self):
        from supabase_client import SupabaseManager
        self.supabase_manager = SupabaseManager()
        if self.supabase_manager.is_connected:
            self._start_remote_session(self._current_driver)
        else:
            logger.info("Supabase not connected -- running without cloud sync")

    def _init_llm(self):
        from llm_service import LLMService
        self.llm_service = LLMService()
        if self.llm_service.is_available:
            logger.info("LLM report service initialized")
        else:
            logger.info("LLM API key not set -- running without reports")

    def _init_dashboard(self):
        if self.args.no_dashboard:
            logger.info("Dashboard disabled via --no-dashboard")
            return
        from dashboard import DashboardServer

        port = self.args.port
        self.dashboard = DashboardServer(
            detector=self.detector,
            alarm=self.alarm,
            host=config.STREAM_HOST,
            port=port,
        )
        self.dashboard.start(blocking=False)
        logger.info("Dashboard started on http://%s:%d", config.STREAM_HOST, port)

    def _update_fps(self):
        now = time.monotonic()
        self._frame_times.append(now)
        self._frame_times = self._frame_times[-30:]
        if len(self._frame_times) >= 2:
            elapsed = self._frame_times[-1] - self._frame_times[0]
            if elapsed > 0:
                self._fps = (len(self._frame_times) - 1) / elapsed

    def _apply_personal_threshold(
        self,
        threshold: Optional[float],
        force_calibrated: bool = True,
    ):
        if threshold is None:
            return

        config.EAR_THRESHOLD = float(threshold)
        if self.detector and hasattr(self.detector, "set_personal_threshold"):
            self.detector.set_personal_threshold(
                float(threshold), calibrated=force_calibrated
            )
        if self.dashboard and hasattr(self.dashboard, "set_ear_threshold"):
            self.dashboard.set_ear_threshold(float(threshold))

    def _save_snapshot(
        self,
        frame: np.ndarray,
        event_type: str,
        severity: Optional[str],
    ) -> Optional[str]:
        if not config.SNAPSHOT_ON_ALERT:
            return None

        try:
            os.makedirs(config.SNAPSHOT_DIR, exist_ok=True)
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            severity_part = severity or "none"
            filename = f"{event_type}_{severity_part}_{timestamp}.jpg"
            path = os.path.join(config.SNAPSHOT_DIR, filename)
            if cv2.imwrite(path, frame):
                return path
        except Exception as exc:
            logger.warning("Failed to save snapshot: %s", exc)
        return None

    def _build_session_stats(self) -> Dict[str, Any]:
        stats = self.session.build_summary()
        if self.detector is not None:
            try:
                detector_stats = self.detector.get_stats()
            except Exception as exc:
                logger.debug("Failed to collect detector stats: %s", exc)
            else:
                for key in ("calibrated", "personal_ear_threshold", "yolo_available"):
                    if key in detector_stats:
                        stats[key] = detector_stats[key]
                if stats.get("avg_ear") is None and detector_stats.get("avg_ear") is not None:
                    stats["avg_ear"] = detector_stats["avg_ear"]
        return stats

    def _end_remote_session(self):
        if not self.supabase_manager or not self._session_id:
            return

        stats = self._build_session_stats()
        self.supabase_manager.end_session(
            self._session_id,
            stats=stats,
            summary_text="",
            avg_attention_score=stats.get("avg_attention_score"),
        )
        self._session_id = None

    def _start_remote_session(self, driver_name: str):
        if self.supabase_manager and self.supabase_manager.is_connected:
            self._session_id = self.supabase_manager.create_session(driver_name)
            logger.info("Supabase session: %s", self._session_id)

    def _rotate_driver_session(
        self,
        new_driver: str,
        profile: Optional[Dict[str, Any]] = None,
    ):
        if new_driver == self._current_driver:
            return

        logger.info("Rotating driver session: %s -> %s", self._current_driver, new_driver)
        self.session.save()
        self._end_remote_session()

        self._current_driver = new_driver
        self.session = SessionLogger(driver_name=new_driver)
        self._recent_events.clear()
        self._attention_scores.clear()
        self._micro_sleep_active = False
        self._consecutive_drowsy_frames = 0
        self._awake_streak = 0

        if self.detector is not None:
            self.detector.reset()

        threshold = profile.get("ear_threshold") if profile else None
        if threshold is not None:
            self._apply_personal_threshold(threshold, force_calibrated=True)

        self._start_remote_session(new_driver)

    def _classify_severity(
        self, consecutive_frames: int, yawning: bool
    ) -> Optional[str]:
        if consecutive_frames < config.EAR_CONSEC_FRAMES:
            return None

        if consecutive_frames >= 60 or (yawning and consecutive_frames >= config.EAR_CONSEC_FRAMES):
            return config.SEVERITY_HIGH
        if consecutive_frames >= 30:
            return config.SEVERITY_MEDIUM
        return config.SEVERITY_LOW

    def _detection_loop(self):
        logger.info("Detection loop started")
        self.camera.start_threaded()

        while self.running and not self._shutdown_event.is_set():
            ret, frame = self.camera.read_latest()
            if not ret or frame is None:
                if self.camera.is_video_file and self.camera.video_ended:
                    logger.info("Video file ended. Stopping.")
                    self.running = False
                    break
                continue

            self.session.total_frames += 1
            self._update_fps()

            self._frame_counter += 1
            if self.face_recognizer and self._frame_counter % self._driver_check_interval == 0:
                identified = self.face_recognizer.identify_face(frame)
                if identified != "unknown" and identified != self._current_driver:
                    old_driver = self._current_driver
                    self.session.log_event("driver_changed", extra={"from": old_driver, "to": identified})
                    profile = self.face_recognizer.get_profile(identified)
                    logger.info("Driver changed: %s -> %s", old_driver, identified)
                    self._rotate_driver_session(identified, profile)

            result = self._run_detection(frame)

            ear = result.get("ear")
            mar = result.get("mar")
            is_drowsy = result.get("is_drowsy", False)
            yawning = result.get("yawning", False)
            face_detected = result.get("face_detected", True)
            yolo_detections = result.get("yolo_detections", [])
            attention_score = result.get("attention_score", 100)
            head_pitch = result.get("head_pitch", 0)
            head_yaw = result.get("head_yaw", 0)
            is_micro_sleep = result.get("is_micro_sleep", False)

            if face_detected:
                self._attention_scores.append(attention_score)
                self.session.record_metrics(ear=ear, attention_score=attention_score)

            # Pre-drowsiness prediction alarm
            prediction_risk = result.get("dl_prediction_risk", result.get("prediction_risk", "safe"))
            if (prediction_risk in ("warning", "imminent")
                    and self._current_severity is None
                    and config.PREDICTION_ALARM_ENABLED):
                if self.alarm is not None:
                    self.alarm.trigger(config.SEVERITY_PREDICTION)
                self.session.log_event(
                    "prediction_warning",
                    extra={
                        "dl_prediction_probability": result.get("dl_prediction_probability", 0),
                        "prediction_risk": prediction_risk,
                        "prediction_source": result.get("prediction_source", "rule_based"),
                    },
                )

            if not face_detected:
                self._current_status = "no_face"
                self._current_severity = None
                self._consecutive_drowsy_frames = 0
                self._awake_streak = 0
                self._micro_sleep_active = False
            elif is_drowsy:
                self._consecutive_drowsy_frames += 1
                self._awake_streak = 0
                previous_severity = self._current_severity
                severity = self._classify_severity(
                    self._consecutive_drowsy_frames, yawning
                )
                self._current_severity = severity

                if severity is not None:
                    self._current_status = "alarm"
                    if severity != previous_severity:
                        event_type = (
                            "alarm"
                            if severity in (config.SEVERITY_MEDIUM, config.SEVERITY_HIGH)
                            else "drowsy"
                        )
                        snapshot_path = self._save_snapshot(frame, event_type, severity)
                        extra = {
                            "driver_name": self._current_driver,
                            "perclos": result.get("perclos"),
                            "attention_score": attention_score,
                            "head_pitch": head_pitch,
                            "head_yaw": head_yaw,
                            "snapshot_path": snapshot_path,
                            "dl_prediction_probability": result.get("dl_prediction_probability", 0),
                            "dl_prediction_risk": result.get("dl_prediction_risk", "safe"),
                        }
                        self.session.log_event(
                            event_type,
                            severity=severity,
                            ear=ear,
                            mar=mar,
                            yolo_detections=yolo_detections,
                            extra=extra,
                        )
                        if snapshot_path:
                            self.session.record_artifact(
                                "snapshot",
                                snapshot_path,
                                {"event_type": event_type, "severity": severity},
                            )
                        if self.alarm is not None:
                            self.alarm.trigger(severity)
                        if self.supabase_manager and self._session_id:
                            self.supabase_manager.log_event(
                                session_id=self._session_id,
                                event_type=event_type,
                                severity=severity,
                                ear=ear,
                                mar=mar,
                                perclos=result.get("perclos"),
                                attention_score=attention_score,
                                head_pitch=head_pitch,
                                head_yaw=head_yaw,
                                details={"snapshot_path": snapshot_path},
                            )
                else:
                    self._current_status = "drowsy"
            else:
                self._awake_streak += 1
                self._micro_sleep_active = False
                if self._awake_streak >= self._AWAKE_GRACE_FRAMES:
                    if self._consecutive_drowsy_frames > 0:
                        self.session.log_event(
                            "recovered",
                            extra={
                                "was_drowsy_frames": self._consecutive_drowsy_frames,
                            },
                        )
                        if self.alarm is not None:
                            self.alarm.stop()
                    self._consecutive_drowsy_frames = 0
                    self._current_status = "awake"
                    self._current_severity = None

            if is_micro_sleep and not self._micro_sleep_active:
                self._micro_sleep_active = True
                snapshot_path = self._save_snapshot(frame, "micro_sleep", config.SEVERITY_HIGH)
                self.session.log_event(
                    "micro_sleep",
                    severity=config.SEVERITY_HIGH,
                    ear=ear,
                    extra={
                        "driver_name": self._current_driver,
                        "attention_score": attention_score,
                        "head_pitch": head_pitch,
                        "snapshot_path": snapshot_path,
                    },
                )
                if snapshot_path:
                    self.session.record_artifact(
                        "snapshot",
                        snapshot_path,
                        {"event_type": "micro_sleep", "severity": config.SEVERITY_HIGH},
                    )
                if self.supabase_manager and self._session_id:
                    self.supabase_manager.log_event(
                        session_id=self._session_id,
                        event_type="micro_sleep",
                        severity=config.SEVERITY_HIGH,
                        ear=ear,
                        attention_score=attention_score,
                        head_pitch=head_pitch,
                        details={"snapshot_path": snapshot_path},
                    )
            elif not is_micro_sleep:
                self._micro_sleep_active = False

            self.renderer.draw_status_bar(frame, self._current_status)
            self.renderer.draw_fps(frame, self._fps)
            self.renderer.draw_yolo_detections(frame, yolo_detections)
            self.renderer.draw_drowsy_counter(
                frame, self._consecutive_drowsy_frames, config.EAR_CONSEC_FRAMES
            )

            if self._current_severity is not None:
                self.renderer.draw_severity(frame, self._current_severity)

            if self.args.debug:
                if self.detector and hasattr(self.detector, "get_personal_threshold"):
                    config.EAR_THRESHOLD = self.detector.get_personal_threshold()
                self.renderer.draw_ear_mar(frame, ear, mar)

            if self.dashboard is not None:
                self.dashboard.update_metrics(
                    ear=ear,
                    mar=mar,
                    perclos=result.get("perclos", 0),
                    severity=self._current_severity or "none",
                    is_drowsy=is_drowsy,
                    fps=self._fps,
                    face_detected=face_detected,
                    frame=frame,
                    driver=self._current_driver,
                    attention_score=attention_score,
                    head_pitch=head_pitch,
                    head_yaw=head_yaw,
                    head_roll=result.get("head_roll", 0),
                    blink_rate=result.get("blink_rate", 0),
                    gaze_h=result.get("gaze_h", 0),
                    gaze_v=result.get("gaze_v", 0),
                    is_micro_sleep=is_micro_sleep,
                    heart_rate_bpm=result.get("heart_rate_bpm", 0),
                    stress_level=result.get("stress_level", 0),
                    emotion=result.get("emotion", "neutral"),
                    distraction_detected=result.get("distraction_detected", False),
                    distraction_type=result.get("distraction_type"),
                    drowsiness_probability=result.get("drowsiness_probability", 0),
                    prediction_risk=result.get("prediction_risk", "safe"),
                    prediction_recommendation=result.get("prediction_recommendation", ""),
                    dl_prediction_probability=result.get("dl_prediction_probability", 0),
                    dl_prediction_risk=result.get("dl_prediction_risk", "safe"),
                    dl_model_confidence=result.get("dl_model_confidence", 0),
                    prediction_source=result.get("prediction_source", "rule_based"),
                )

            if (
                self.llm_service
                and self.llm_service.is_available
                and self.dashboard
                and face_detected
            ):
                now = time.monotonic()
                if now - self._last_coaching_time >= self._coaching_interval:
                    self._last_coaching_time = now
                    threading.Thread(
                        target=self._generate_coaching_tip,
                        args=(attention_score,),
                        daemon=True,
                    ).start()

            if is_drowsy and self._current_severity:
                self._recent_events.append(f"drowsy (severity={self._current_severity})")
            elif is_micro_sleep:
                self._recent_events.append("micro_sleep")
            elif yawning:
                self._recent_events.append("yawn")

        logger.info("Detection loop ended")

    def _generate_coaching_tip(self, current_score: int):
        try:
            tip = self.llm_service.generate_coaching_tip(
                current_score, self._recent_events
            )
            if tip and self.dashboard:
                self.dashboard.set_coaching_tip(tip)
                logger.info("Coaching tip generated (%d chars)", len(tip))
        except Exception as exc:
            logger.warning("Coaching tip generation failed: %s", exc)

    def _run_detection(self, frame: np.ndarray) -> Dict[str, Any]:
        try:
            result = self.detector.process_frame(frame)
            yawning = False
            if result.yolo_detections:
                yawning = any(d.get("class") == "yawn" for d in result.yolo_detections)
            elif result.mar_value is not None:
                yawning = result.mar_value > config.MAR_THRESHOLD
            return {
                "is_drowsy": result.drowsy,
                "ear": result.ear_value,
                "mar": result.mar_value,
                "face_detected": result.face_detected,
                "yawning": yawning,
                "yolo_detections": result.bboxes or result.yolo_detections,
                "severity": result.severity,
                "perclos": result.perclos,
                "confidence": result.confidence,
                "attention_score": result.attention_score,
                "head_pitch": result.head_pitch,
                "head_yaw": result.head_yaw,
                "head_roll": result.head_roll,
                "blink_rate": result.blink_rate,
                "blink_duration_ms": result.blink_duration_ms,
                "is_micro_sleep": result.is_micro_sleep,
                "gaze_h": result.gaze_h,
                "gaze_v": result.gaze_v,
                "heart_rate_bpm": result.heart_rate_bpm,
                "heart_rate_status": result.heart_rate_status,
                "stress_level": result.stress_level,
                "emotion": result.emotion,
                "fatigue_indicator": result.fatigue_indicator,
                "distraction_detected": result.distraction_detected,
                "distraction_type": result.distraction_type,
                "drowsiness_probability": result.drowsiness_probability,
                "prediction_risk": result.prediction_risk,
                "prediction_recommendation": result.prediction_recommendation,
                "dl_prediction_probability": getattr(result, "dl_prediction_probability", 0),
                "dl_prediction_risk": getattr(result, "dl_prediction_risk", "safe"),
                "dl_model_confidence": getattr(result, "dl_model_confidence", 0),
                "prediction_source": getattr(result, "prediction_source", "rule_based"),
                "sem_fatigue_score": getattr(result, "sem_fatigue_score", 0),
                "blink_velocity_fatigue": getattr(result, "blink_velocity_fatigue", 0),
                "hrv_fatigue_score": getattr(result, "hrv_fatigue_score", 0),
            }
        except Exception as exc:
            logger.error("Detection error: %s", exc, exc_info=self.args.debug)
            return {
                "is_drowsy": False,
                "ear": None,
                "mar": None,
                "face_detected": False,
                "yawning": False,
                "yolo_detections": [],
            }

    def start(self):
        logger.info("=" * 60)
        logger.info("  Drowsiness Detection System - Starting")
        logger.info("=" * 60)

        if not self._init_camera():
            logger.error("Camera initialization failed. Exiting.")
            sys.exit(1)

        try:
            self._init_detector()
        except ImportError:
            logger.error(
                "Could not import 'detector' module. "
                "Make sure detector.py exists and is importable."
            )
            sys.exit(1)
        except Exception as exc:
            logger.error("Detector initialization failed: %s", exc)
            sys.exit(1)

        try:
            self._init_face_recognizer()
        except ImportError:
            logger.warning("face_recognizer module not found -- running without face recognition")
        except Exception as exc:
            logger.warning("Face recognizer init failed: %s -- continuing without face recognition", exc)

        try:
            self._init_alarm()
        except ImportError:
            logger.warning("alarm module not found -- running without alarm")
        except Exception as exc:
            logger.warning("Alarm init failed: %s -- continuing without alarm", exc)

        try:
            self._init_dashboard()
        except ImportError:
            logger.warning("dashboard module not found -- running without dashboard")
        except Exception as exc:
            logger.warning("Dashboard init failed: %s -- continuing without dashboard", exc)

        try:
            self._init_supabase()
        except Exception as exc:
            logger.warning("Supabase init failed: %s -- continuing without cloud sync", exc)

        try:
            self._init_llm()
        except Exception as exc:
            logger.warning("LLM service init failed: %s -- continuing without reports", exc)

        if self.dashboard:
            if self.face_recognizer:
                self.dashboard.set_face_recognizer(self.face_recognizer)
            if self.supabase_manager:
                self.dashboard.supabase_manager = self.supabase_manager
            if self.llm_service:
                self.dashboard.llm_service = self.llm_service

        self.running = True
        self._detection_thread = threading.Thread(
            target=self._detection_loop, name="detection-loop", daemon=True
        )
        self._detection_thread.start()

        logger.info("System ready. Press 'q' to quit, 'c' to switch camera, "
                     "'d' to toggle debug, 'a' to toggle alarm.")

        try:
            while self.running and not self._shutdown_event.is_set():
                self._shutdown_event.wait(timeout=0.5)
        except KeyboardInterrupt:
            pass
        finally:
            self.shutdown()

    def shutdown(self):
        if not self.running and self._shutdown_event.is_set():
            return

        logger.info("Shutting down...")
        self.running = False
        self._shutdown_event.set()

        if self._detection_thread is not None and self._detection_thread.is_alive():
            self._detection_thread.join(timeout=3.0)

        if self.camera is not None:
            self.camera.stop_threaded()
            self.camera.release()

        if self.alarm is not None:
            try:
                self.alarm.stop()
            except Exception:
                pass

        stats = {}
        if self.detector is not None:
            try:
                stats = self.detector.get_stats()
            except Exception as exc:
                logger.warning("Failed to get detector stats: %s", exc)
        stats["driver_name"] = self._current_driver
        if self._attention_scores:
            stats["avg_attention_score"] = round(
                sum(self._attention_scores) / len(self._attention_scores), 1
            )

        self.session.save()

        if self.supabase_manager and self._session_id:
            self._end_remote_session()

        if self.dashboard is not None:
            try:
                self.dashboard.stop()
            except Exception:
                pass

        if self.detector is not None:
            try:
                self.detector.release()
            except Exception:
                pass

        if self.face_recognizer is not None:
            try:
                self.face_recognizer.close()
            except Exception:
                pass

        cv2.destroyAllWindows()

        logger.info("Shutdown complete.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Drowsiness Detection System - Real-time driver monitoring "
                    "using YOLO object detection and MediaPipe face mesh.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Runtime keyboard shortcuts:
  q  - Quit the application
  c  - Cycle to the next camera (0 -> 1 -> 2 -> 0)
  d  - Toggle debug overlay (EAR/MAR values)
  a  - Toggle alarm on/off
""",
    )
    parser.add_argument(
        "--camera", type=int, default=config.CAMERA_INDEX,
        help=f"Camera index (default: {config.CAMERA_INDEX})",
    )
    parser.add_argument(
        "--no-alarm", action="store_true",
        help="Disable the alarm sound",
    )
    parser.add_argument(
        "--no-dashboard", action="store_true",
        help="Run without the web dashboard",
    )
    parser.add_argument(
        "--port", type=int, default=config.STREAM_PORT,
        help=f"Dashboard server port (default: {config.STREAM_PORT})",
    )
    parser.add_argument(
        "--yolo-model", type=str, default=None,
        help=f"Path to YOLO model weights (default: {config.YOLO_MODEL_PATH})",
    )
    parser.add_argument(
        "--debug", action="store_true",
        help="Enable debug mode (show EAR/MAR values on frame)",
    )
    parser.add_argument(
        "--video", type=str, default=None,
        help="Path to video file for testing (instead of webcam)",
    )
    parser.add_argument(
        "--video-loop", action="store_true",
        help="Loop the video file when it ends",
    )
    return parser.parse_args()


def main():
    args = parse_args()

    if args.debug:
        logging.getLogger().setLevel(logging.DEBUG)
        logger.debug("Debug mode enabled")

    app = DrowsinessApp(args)

    def _signal_handler(signum, frame):
        sig_name = signal.Signals(signum).name
        logger.info("Received %s -- initiating shutdown", sig_name)
        app.running = False
        app._shutdown_event.set()

    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    app.start()


if __name__ == "__main__":
    main()
