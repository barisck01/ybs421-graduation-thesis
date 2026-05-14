import sys
import time
import threading
import logging
import os
import json
from datetime import datetime, timedelta
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, render_template, Response, jsonify, request
from flask_socketio import SocketIO

import config

logger = logging.getLogger(__name__)


class SessionStats:

    def __init__(self):
        self.reset()

    def reset(self):
        self.start_time = time.time()
        self.total_frames = 0
        self.drowsy_frames = 0
        self.total_alerts = 0
        self.total_drowsy_events = 0
        self.ear_history = deque(maxlen=3600)
        self.perclos_history = deque(maxlen=300)
        self.event_log = deque(maxlen=200)
        self.last_perclos_time = time.time()
        self._current_drowsy = False

    @property
    def duration_seconds(self):
        return time.time() - self.start_time

    @property
    def duration_str(self):
        s = int(self.duration_seconds)
        h, remainder = divmod(s, 3600)
        m, sec = divmod(remainder, 60)
        return f"{h:02d}:{m:02d}:{sec:02d}"

    @property
    def avg_ear(self):
        if not self.ear_history:
            return 0.0
        return sum(self.ear_history) / len(self.ear_history)

    def record_frame(self, ear, is_drowsy):
        self.total_frames += 1
        if ear is not None:
            self.ear_history.append(ear)
        if is_drowsy:
            self.drowsy_frames += 1
            if not self._current_drowsy:
                self._current_drowsy = True
                self.total_drowsy_events += 1
                self.add_event("DROWSINESS_DETECTED", "Drowsy state entered")
        else:
            if self._current_drowsy:
                self._current_drowsy = False
                self.add_event("DROWSINESS_CLEARED", "Returned to alert state")

    def record_alert(self):
        self.total_alerts += 1
        self.add_event("ALARM_TRIGGERED", "Alarm sounded")

    def add_event(self, event_type, message):
        self.event_log.appendleft({
            "time": datetime.now().strftime("%H:%M:%S"),
            "type": event_type,
            "message": message,
        })

    def compute_perclos(self, ear_threshold):
        if not self.ear_history:
            return 0.0
        recent = list(self.ear_history)[-300:]
        if not recent:
            return 0.0
        closed = sum(1 for e in recent if e < ear_threshold)
        perclos = (closed / len(recent)) * 100.0
        now = time.time()
        if now - self.last_perclos_time >= 1.0:
            self.perclos_history.append({
                "time": datetime.now().strftime("%H:%M:%S"),
                "value": round(perclos, 1),
            })
            self.last_perclos_time = now
        return perclos

    def get_stats_dict(self):
        return {
            "duration": self.duration_str,
            "total_frames": self.total_frames,
            "total_drowsy_events": self.total_drowsy_events,
            "total_alerts": self.total_alerts,
            "avg_ear": round(self.avg_ear, 4),
            "perclos_history": list(self.perclos_history)[-60:],
            "event_log": list(self.event_log)[:50],
        }


class DashboardServer:

    def __init__(self, detector=None, alarm=None, host=None, port=None):
        self.detector = detector
        self.alarm = alarm
        self.host = host or config.STREAM_HOST
        self.port = port or config.STREAM_PORT
        self.stats = SessionStats()
        self.face_recognizer = None
        self._current_driver = "unknown"

        self._running = False
        self._camera_index = config.CAMERA_INDEX
        self._cap = None
        self._lock = threading.Lock()
        self._latest_frame = None
        self._fps = 0.0

        self._config = {
            "ear_threshold": config.EAR_THRESHOLD,
            "mar_threshold": config.MAR_THRESHOLD,
            "ear_consec_frames": config.EAR_CONSEC_FRAMES,
            "yolo_confidence": config.YOLO_CONFIDENCE_THRESHOLD,
            "yolo_weight": config.YOLO_WEIGHT,
            "ear_weight": config.EAR_WEIGHT,
            "alarm_enabled": True,
            "alarm_volume": 0.7,
            "camera_index": config.CAMERA_INDEX,
        }

        self._metrics = {
            "ear": 0.0,
            "mar": 0.0,
            "perclos": 0.0,
            "severity": "none",
            "is_drowsy": False,
            "fps": 0.0,
            "face_detected": False,
            "driver": "unknown",
            "status": "stopped",
            "attention_score": 100,
            "head_pitch": 0.0,
            "head_yaw": 0.0,
            "head_roll": 0.0,
            "blink_rate": 0.0,
            "gaze_h": 0.0,
            "gaze_v": 0.0,
            "is_micro_sleep": False,
            "heart_rate_bpm": 0.0,
            "stress_level": 0.0,
            "emotion": "neutral",
            "distraction_detected": False,
            "distraction_type": None,
            "drowsiness_probability": 0.0,
            "prediction_risk": "safe",
            "prediction_recommendation": "",
            "dl_prediction_probability": 0.0,
            "dl_prediction_risk": "safe",
            "dl_model_confidence": 0.0,
            "prediction_source": "rule_based",
        }

        self.supabase_manager = None
        self.llm_service = None

        self._coaching_tip = ""
        self._coaching_tip_time = 0.0

        self._base_dir = Path(__file__).resolve().parent
        self._logs_dir = self._base_dir / config.LOG_DIR
        self._snapshot_dir = self._base_dir / config.SNAPSHOT_DIR

        self.app = Flask(__name__)
        self.app.config["SECRET_KEY"] = os.urandom(24).hex()
        self.socketio = SocketIO(self.app, cors_allowed_origins="*", async_mode="threading")

        self._register_routes()
        self._register_socketio_events()

        self._emitter_thread = None
        self._server_thread = None

    @staticmethod
    def _sanitize_profile_name(name: str) -> str:
        return "".join(c for c in (name or "").strip() if c.isalnum() or c in " _-")

    @staticmethod
    def _safe_session_id(path: Path) -> str:
        return path.stem

    def _is_cloud_mode(self) -> bool:
        return bool(self.supabase_manager and self.supabase_manager.is_connected)

    def _list_local_session_paths(self) -> list[Path]:
        if not self._logs_dir.exists():
            return []
        return sorted(
            self._logs_dir.glob("session_*.json"),
            key=lambda p: p.stat().st_mtime,
            reverse=True,
        )

    def _read_local_session(self, session_id: str) -> dict | None:
        for path in self._list_local_session_paths():
            if self._safe_session_id(path) != session_id:
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("Failed to read local session %s: %s", path, exc)
                return None
            data["id"] = session_id
            data["source"] = "local"
            data["has_report"] = bool(data.get("summary_text"))
            return data
        return None

    def _summarize_local_session(self, data: dict, session_id: str) -> dict:
        return {
            "id": session_id,
            "source": "local",
            "driver_name": data.get("driver_name", "unknown"),
            "start_time": data.get("start_time"),
            "end_time": data.get("end_time"),
            "duration_seconds": data.get("duration_seconds", 0),
            "total_drowsy_count": data.get("total_drowsy_count", 0),
            "total_alarm_count": data.get("total_alarm_count", 0),
            "avg_ear": data.get("avg_ear"),
            "avg_attention_score": data.get("avg_attention_score"),
            "artifact_count": data.get("artifact_count", len(data.get("artifacts", []))),
            "has_report": bool(data.get("summary_text")),
        }

    def _get_local_sessions(self, limit: int = 20, driver_name: str | None = None) -> list[dict]:
        sessions: list[dict] = []
        for path in self._list_local_session_paths():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                continue
            if driver_name and data.get("driver_name") != driver_name:
                continue
            sessions.append(self._summarize_local_session(data, self._safe_session_id(path)))
            if len(sessions) >= limit:
                break
        return sessions

    def _persist_local_session_report(self, session_id: str, report: str) -> bool:
        for path in self._list_local_session_paths():
            if self._safe_session_id(path) != session_id:
                continue
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                data["summary_text"] = report
                path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")
                return True
            except (OSError, json.JSONDecodeError) as exc:
                logger.warning("Failed to persist local report %s: %s", session_id, exc)
                return False
        return False

    def _face_dir(self) -> Path:
        return self._base_dir / "data" / "faces"

    def _face_thumbnail_path(self, name: str) -> Path:
        safe_name = self._sanitize_profile_name(name)
        return self._face_dir() / f"{safe_name}.jpg"

    def _build_fallback_session_report(self, session: dict) -> str:
        driver = session.get("driver_name", "unknown")
        duration_min = round((session.get("duration_seconds", 0) or 0) / 60, 1)
        avg_attention = session.get("avg_attention_score")
        alarms = int(session.get("total_alarm_count", 0) or 0)
        drowsy = int(session.get("total_drowsy_count", 0) or 0)
        avg_ear = session.get("avg_ear")
        artifact_count = int(session.get("artifact_count", len(session.get("artifacts", []))) or 0)

        if avg_attention is None:
            general = f"{driver} icin bu oturumda yeterli dikkat verisi olusmadi, ancak olay sayilari kaydedildi."
        elif avg_attention >= 80:
            general = f"{driver} genel olarak dikkatliydi. Ortalama dikkat skoru guvenli aralikta kaldi."
        elif avg_attention >= 55:
            general = f"{driver} oturum boyunca dalgalanan bir dikkat seviyesi sergiledi. Hafif yorgunluk belirtileri mevcut."
        else:
            general = f"{driver} icin dikkat seviyesi belirgin sekilde dustu. Bu oturum riskli kabul edilmeli."

        risks: list[str] = []
        if alarms:
            risks.append(f"{alarms} alarm tetiklendi")
        if drowsy:
            risks.append(f"{drowsy} uyuklama olayi kaydedildi")
        if avg_ear is not None and avg_ear < 0.23:
            risks.append(f"ortalama EAR dusuk ({avg_ear:.3f})")
        if artifact_count:
            risks.append(f"{artifact_count} snapshot/artifact kaydedildi")
        if not risks:
            risks.append("kritik olay kaydi yok")

        recs: list[str] = []
        if avg_attention is not None and avg_attention < 55:
            recs.append("20-30 dakikalik mola planla")
        if alarms:
            recs.append("alarm tetiklenen zamanlarin snapshotlarini incele")
        if avg_ear is not None and avg_ear < 0.23:
            recs.append("kamera acisi ve kisiel EAR esigini yeniden kalibre et")
        if not recs:
            recs.append("mevcut esiklerle kisa bir dogrulama surusu daha yap")

        attention_line = (
            f"Ortalama dikkat skoru: {avg_attention:.1f}/100."
            if avg_attention is not None
            else "Ortalama dikkat skoru olusmadi."
        )

        return "\n".join(
            [
                f"Genel Degerlendirme: {general}",
                f"Oturum Ozeti: sure {duration_min} dk, alarm {alarms}, uyuklama {drowsy}.",
                f"Risk Faktorleri: {', '.join(risks)}.",
                f"Oneriler: {'; '.join(recs)}.",
                attention_line,
            ]
        )

    def _build_fallback_driver_insights(self, sessions: list[dict], driver_name: str) -> str:
        if not sessions:
            return f"{driver_name} icin yerel oturum verisi yok."

        avg_attention_values = [
            s["avg_attention_score"] for s in sessions if s.get("avg_attention_score") is not None
        ]
        avg_attention = (
            round(sum(avg_attention_values) / len(avg_attention_values), 1)
            if avg_attention_values
            else None
        )
        total_alarms = sum(int(s.get("total_alarm_count", 0) or 0) for s in sessions)
        total_drowsy = sum(int(s.get("total_drowsy_count", 0) or 0) for s in sessions)

        lines = [
            f"{driver_name} icin son {len(sessions)} yerel oturum incelendi.",
            f"Toplam alarm: {total_alarms}, toplam uyuklama olayi: {total_drowsy}.",
        ]
        if avg_attention is not None:
            lines.append(f"Ortalama dikkat skoru {avg_attention}/100.")
            if avg_attention < 55:
                lines.append("Genel trend riskli; threshold, kamera acisi ve mola disiplini tekrar gozden gecirilmeli.")
            elif avg_attention < 80:
                lines.append("Genel trend orta seviyede; uzun oturumlarda yorgunluk birikiyor olabilir.")
            else:
                lines.append("Genel trend guvenli; mevcut ayarlar buyuk olcude stabil.")
        else:
            lines.append("Yeterli dikkat skoru verisi yok; daha uzun dogrulama oturumlari gerekli.")
        return "\n".join(lines)

    def _register_routes(self):
        app = self.app

        @app.route("/")
        def index():
            return render_template("index.html")

        @app.route("/video_feed")
        def video_feed():
            return Response(
                self._generate_frames(),
                mimetype="multipart/x-mixed-replace; boundary=frame",
            )

        @app.route("/api/status", methods=["GET"])
        def api_status():
            yolo_available = False
            if self.detector and hasattr(self.detector, "get_stats"):
                try:
                    yolo_available = bool(self.detector.get_stats().get("yolo_available"))
                except Exception:
                    yolo_available = False
            return jsonify({
                "running": self._is_running(),
                "camera_index": self._camera_index,
                "model_loaded": self.detector is not None,
                "yolo_available": yolo_available,
                "storage_mode": "cloud" if self._is_cloud_mode() else "local",
                "python_version": sys.version,
                "uptime": self.stats.duration_str,
                "fps": round(self._metrics["fps"], 1),
            })

        @app.route("/api/config", methods=["GET", "POST"])
        def api_config():
            if request.method == "GET":
                return jsonify(self._config)
            data = request.get_json(silent=True) or {}
            updated = {}
            for key in self._config:
                if key in data:
                    val = data[key]
                    if isinstance(self._config[key], float):
                        val = float(val)
                    elif isinstance(self._config[key], int):
                        val = int(val)
                    elif isinstance(self._config[key], bool):
                        if isinstance(val, str):
                            val = val.strip().lower() in {"1", "true", "yes", "on"}
                        else:
                            val = bool(val)
                    self._config[key] = val
                    updated[key] = val
            self._apply_config()
            self.stats.add_event("CONFIG_CHANGED", f"Updated: {', '.join(updated.keys())}")
            self.socketio.emit("config_update", self._config)
            return jsonify({"ok": True, "updated": updated})

        @app.route("/api/alarm/toggle", methods=["POST"])
        def api_alarm_toggle():
            self._config["alarm_enabled"] = not self._config["alarm_enabled"]
            self._set_alarm_enabled(self._config["alarm_enabled"])
            self.stats.add_event(
                "ALARM_TOGGLED",
                f"Alarm {'enabled' if self._config['alarm_enabled'] else 'disabled'}",
            )
            self.socketio.emit("config_update", self._config)
            return jsonify({"alarm_enabled": self._config["alarm_enabled"]})

        @app.route("/api/alarm/test", methods=["POST"])
        def api_alarm_test():
            if self.alarm:
                try:
                    self.alarm.play()
                    self.stats.add_event("ALARM_TEST", "Test alarm triggered")
                except Exception as e:
                    return jsonify({"ok": False, "error": str(e)}), 500
            else:
                self.stats.add_event("ALARM_TEST", "No alarm instance (test skipped)")
            return jsonify({"ok": True})

        @app.route("/api/detection/start", methods=["POST"])
        def api_detection_start():
            if self._is_running():
                return jsonify({"ok": False, "error": "Already running"}), 400
            try:
                self._start_detection()
                return jsonify({"ok": True})
            except Exception as e:
                return jsonify({"ok": False, "error": str(e)}), 500

        @app.route("/api/detection/stop", methods=["POST"])
        def api_detection_stop():
            if not self._is_running():
                return jsonify({"ok": False, "error": "Not running"}), 400
            self._stop_detection()
            return jsonify({"ok": True})

        @app.route("/api/camera/switch", methods=["POST"])
        def api_camera_switch():
            data = request.get_json(silent=True) or {}
            try:
                idx = int(data.get("index", 0))
            except (TypeError, ValueError):
                return jsonify({"ok": False, "error": "Invalid camera index"}), 400
            was_running = self._is_running()
            if was_running:
                self._stop_detection()
                time.sleep(0.3)
            self._camera_index = idx
            self._config["camera_index"] = idx
            config.CAMERA_INDEX = idx
            self.stats.add_event("CAMERA_SWITCHED", f"Camera index set to {idx}")
            if was_running:
                self._start_detection()
            return jsonify({"ok": True, "camera_index": idx})

        @app.route("/api/logs", methods=["GET"])
        def api_logs():
            return jsonify({"logs": list(self.stats.event_log)[:50]})

        @app.route("/api/session/stats", methods=["GET"])
        def api_session_stats():
            return jsonify(self.stats.get_stats_dict())

        @app.route("/api/session/reset", methods=["POST"])
        def api_session_reset():
            self.stats.reset()
            self.stats.add_event("SESSION_RESET", "Session statistics cleared")
            return jsonify({"ok": True})

        @app.route("/api/faces", methods=["GET"])
        def api_faces():
            if not self.face_recognizer:
                return jsonify({"profiles": []})
            profiles = []
            for name in self.face_recognizer.list_profiles():
                p = self.face_recognizer.get_profile(name)
                if p:
                    profiles.append(p)
            return jsonify({"profiles": profiles, "current_driver": self._current_driver})

        @app.route("/api/faces/register", methods=["POST"])
        def api_face_register():
            data = request.get_json(silent=True) or {}
            name = self._sanitize_profile_name(data.get("name", ""))
            if not name:
                return jsonify({"ok": False, "error": "Name is required"}), 400
            if not self.face_recognizer:
                return jsonify({"ok": False, "error": "Face recognizer not available"}), 500
            with self._lock:
                frame = self._latest_frame.copy() if self._latest_frame is not None else None
            if frame is None:
                return jsonify({"ok": False, "error": "No video frame available"}), 400

            ear_threshold = data.get("ear_threshold")
            if ear_threshold is not None:
                try:
                    ear_threshold = float(ear_threshold)
                except (ValueError, TypeError):
                    ear_threshold = None

            success = self.face_recognizer.register_face(name, frame, ear_threshold)
            if success:
                self.stats.add_event("FACE_REGISTERED", f"Registered face: {name}")
                self._save_face_thumbnail(name, frame)
                return jsonify({"ok": True, "name": name})
            else:
                return jsonify({"ok": False, "error": "No face detected in current frame"}), 400

        @app.route("/api/faces/register-photo", methods=["POST"])
        def api_face_register_photo():
            if not self.face_recognizer:
                return jsonify({"ok": False, "error": "Face recognizer not available"}), 500

            name = self._sanitize_profile_name(request.form.get("name", ""))
            if not name:
                return jsonify({"ok": False, "error": "Name is required"}), 400

            if "photo" not in request.files:
                return jsonify({"ok": False, "error": "No photo uploaded"}), 400

            file = request.files["photo"]
            if file.filename == "":
                return jsonify({"ok": False, "error": "No file selected"}), 400

            file_bytes = np.frombuffer(file.read(), np.uint8)
            frame = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
            if frame is None:
                return jsonify({"ok": False, "error": "Invalid image file"}), 400

            ear_threshold = request.form.get("ear_threshold")
            if ear_threshold:
                try:
                    ear_threshold = float(ear_threshold)
                except (ValueError, TypeError):
                    ear_threshold = None
            else:
                ear_threshold = None

            success = self.face_recognizer.register_face(name, frame, ear_threshold)
            if success:
                self.stats.add_event("FACE_REGISTERED", f"Registered via photo: {name}")
                self._save_face_thumbnail(name, frame)
                return jsonify({"ok": True, "name": name})
            else:
                return jsonify({"ok": False, "error": "No face detected in uploaded photo"}), 400

        @app.route("/api/faces/delete", methods=["POST"])
        def api_face_delete():
            data = request.get_json(silent=True) or {}
            name = self._sanitize_profile_name(data.get("name", ""))
            if not name:
                return jsonify({"ok": False, "error": "Name is required"}), 400
            if not self.face_recognizer:
                return jsonify({"ok": False, "error": "Face recognizer not available"}), 500
            success = self.face_recognizer.delete_profile(name)
            thumb_path = self._face_thumbnail_path(name)
            if thumb_path.exists():
                thumb_path.unlink()
            if success:
                self.stats.add_event("FACE_DELETED", f"Deleted face: {name}")
                return jsonify({"ok": True})
            return jsonify({"ok": False, "error": "Profile not found"}), 404

        @app.route("/api/faces/identify", methods=["POST"])
        def api_face_identify():
            if not self.face_recognizer:
                return jsonify({"ok": False, "error": "Face recognizer not available"}), 500
            with self._lock:
                frame = self._latest_frame.copy() if self._latest_frame is not None else None
            if frame is None:
                return jsonify({"ok": False, "error": "No frame available"}), 400
            name = self.face_recognizer.identify_face(frame)
            return jsonify({"ok": True, "name": name})

        @app.route("/api/faces/thumbnail/<name>", methods=["GET"])
        def api_face_thumbnail(name):
            from flask import send_file
            thumb_path = self._face_thumbnail_path(name)
            if thumb_path.exists():
                return send_file(thumb_path, mimetype="image/jpeg")
            return Response(status=404)

        @app.route("/api/calibrate", methods=["POST"])
        def api_calibrate():
            self._metrics["status"] = "calibrating"
            self.socketio.emit("detection_update", self._metrics)
            self.stats.add_event("CALIBRATION_START", "Auto-calibration started")

            def _calibrate():
                samples = []
                start = time.time()
                while time.time() - start < 3.0:
                    ear = self._metrics.get("ear", 0)
                    if ear and ear > 0:
                        samples.append(ear)
                    time.sleep(0.05)
                if samples:
                    avg = sum(samples) / len(samples)
                    new_thresh = round(avg * 0.75, 3)
                    self._config["ear_threshold"] = new_thresh
                    self._apply_config()
                    self.stats.add_event(
                        "CALIBRATION_DONE",
                        f"EAR threshold set to {new_thresh} (avg resting: {round(avg, 3)})",
                    )
                else:
                    self.stats.add_event("CALIBRATION_FAIL", "No face detected during calibration")
                self._metrics["status"] = "running" if self._is_running() else "stopped"
                self.socketio.emit("detection_update", self._metrics)
                self.socketio.emit("config_update", self._config)

            threading.Thread(target=_calibrate, daemon=True).start()
            return jsonify({"ok": True, "message": "Calibration started (3 seconds)"})

        @app.route("/api/sessions", methods=["GET"])
        def api_sessions():
            limit = request.args.get("limit", 20, type=int)
            if self._is_cloud_mode():
                sessions = self.supabase_manager.get_recent_sessions(limit=limit)
                return jsonify({"sessions": sessions, "source": "cloud"})

            sessions = self._get_local_sessions(limit=limit)
            return jsonify({"sessions": sessions, "source": "local"})

        @app.route("/api/sessions/<session_id>", methods=["GET"])
        def api_session_detail(session_id):
            if self._is_cloud_mode():
                events = self.supabase_manager.get_session_events(session_id)
                return jsonify({"session_id": session_id, "events": events, "source": "cloud"})

            session = self._read_local_session(session_id)
            if not session:
                return jsonify({"error": "Session not found"}), 404
            return jsonify({
                "session_id": session_id,
                "events": session.get("events", []),
                "artifacts": session.get("artifacts", []),
                "session": session,
                "source": "local",
            })

        @app.route("/api/sessions/<session_id>/report", methods=["GET"])
        def api_session_report(session_id):
            generate = request.args.get("generate", "false").lower() == "true"
            if self._is_cloud_mode():
                session = self.supabase_manager.get_session_by_id(session_id)
                if not session:
                    return jsonify({"error": "Session not found"}), 404

                if session.get("summary_text"):
                    return jsonify({"report": session["summary_text"], "session": session, "source": "cloud"})

                if generate and self.llm_service and self.llm_service.is_available:
                    stats = {
                        "session_duration_s": session.get("duration_seconds", 0),
                        "drowsy_frames": session.get("total_drowsy_count", 0),
                        "alert_count": session.get("total_alarm_count", 0),
                        "avg_ear": session.get("avg_ear"),
                        "avg_attention_score": session.get("avg_attention_score"),
                        "driver_name": session.get("driver_name", "unknown"),
                    }
                    try:
                        report = self.llm_service.generate_session_report(stats)
                        if report:
                            self.supabase_manager._client.table("drowsiness_sessions").update(
                                {"summary_text": report}
                            ).eq("id", session_id).execute()
                            return jsonify({"report": report, "session": session, "generated": True, "source": "cloud"})
                    except Exception as exc:
                        logger.error("On-demand report generation failed: %s", exc)
                        return jsonify({"report": None, "error": "Report generation failed"}), 500

                return jsonify({
                    "report": None,
                    "session": session,
                    "message": "No report generated for this session",
                    "can_generate": bool(self.llm_service and self.llm_service.is_available),
                    "source": "cloud",
                })

            session = self._read_local_session(session_id)
            if not session:
                return jsonify({"error": "Session not found"}), 404

            report = session.get("summary_text")
            generated = False
            if generate and self.llm_service and self.llm_service.is_available:
                stats = {
                    "session_duration_s": session.get("duration_seconds", 0),
                    "drowsy_frames": session.get("total_drowsy_count", 0),
                    "alert_count": session.get("total_alarm_count", 0),
                    "avg_ear": session.get("avg_ear"),
                    "avg_attention_score": session.get("avg_attention_score"),
                    "driver_name": session.get("driver_name", "unknown"),
                }
                try:
                    report = self.llm_service.generate_session_report(stats) or report
                    generated = bool(report)
                except Exception as exc:
                    logger.error("Local LLM report generation failed: %s", exc)

            if not report:
                report = self._build_fallback_session_report(session)
                generated = True

            if report and not session.get("summary_text"):
                self._persist_local_session_report(session_id, report)
                session["summary_text"] = report

            return jsonify({
                "report": report,
                "session": session,
                "generated": generated,
                "can_generate": bool(self.llm_service and self.llm_service.is_available),
                "source": "local",
            })

        @app.route("/api/coaching/tip", methods=["GET"])
        def api_coaching_tip():
            return jsonify({
                "tip": self._coaching_tip,
                "timestamp": self._coaching_tip_time,
            })

        @app.route("/api/drivers/<name>/stats", methods=["GET"])
        def api_driver_stats(name):
            if self._is_cloud_mode():
                stats = self.supabase_manager.get_driver_stats(name)
                sessions = self.supabase_manager.get_driver_sessions(name, limit=20)
                return jsonify({"stats": stats, "sessions": sessions, "source": "cloud"})

            sessions = self._get_local_sessions(limit=20, driver_name=name)
            if not sessions:
                return jsonify({"stats": None, "sessions": [], "source": "local"})
            avg_attention_values = [
                s["avg_attention_score"] for s in sessions if s.get("avg_attention_score") is not None
            ]
            stats = {
                "name": name,
                "total_sessions": len(sessions),
                "total_alarms": sum(int(s.get("total_alarm_count", 0) or 0) for s in sessions),
                "total_drowsy_count": sum(int(s.get("total_drowsy_count", 0) or 0) for s in sessions),
                "avg_attention_score": round(sum(avg_attention_values) / len(avg_attention_values), 1)
                if avg_attention_values
                else None,
            }
            return jsonify({"stats": stats, "sessions": sessions, "source": "local"})

        @app.route("/api/drivers/<name>/insights", methods=["GET"])
        def api_driver_insights(name):
            if self._is_cloud_mode():
                if not self.llm_service or not self.llm_service.is_available:
                    return jsonify({"error": "LLM service not available"}), 503
                sessions = self.supabase_manager.get_driver_sessions(name, limit=20)
                if not sessions:
                    return jsonify({"error": "No sessions found"}), 404
                analysis = self.llm_service.analyze_patterns(sessions)
                return jsonify({"insights": analysis, "source": "cloud"})

            sessions = self._get_local_sessions(limit=20, driver_name=name)
            if not sessions:
                return jsonify({"error": "No sessions found"}), 404

            if self.llm_service and self.llm_service.is_available:
                analysis = self.llm_service.analyze_patterns(sessions)
            else:
                analysis = self._build_fallback_driver_insights(sessions, name)
            return jsonify({"insights": analysis, "source": "local"})

        @app.route("/api/reports/daily", methods=["GET"])
        def api_reports_daily():
            today = datetime.now().strftime("%Y-%m-%d")
            if self._is_cloud_mode():
                sessions = self.supabase_manager.get_recent_sessions(limit=50)
                today_sessions = [
                    s for s in sessions
                    if s.get("start_time", "").startswith(today)
                ]
                return jsonify({"date": today, "sessions": today_sessions, "source": "cloud"})

            sessions = self._get_local_sessions(limit=50)
            today_sessions = [
                s for s in sessions if (s.get("start_time") or "").startswith(today)
            ]
            return jsonify({"date": today, "sessions": today_sessions, "source": "local"})

        @app.route("/api/snapshot", methods=["POST"])
        def api_snapshot():
            with self._lock:
                frame = self._latest_frame.copy() if self._latest_frame is not None else None
            if frame is None:
                return jsonify({"ok": False, "error": "No frame available"}), 400
            self._snapshot_dir.mkdir(parents=True, exist_ok=True)
            filename = self._snapshot_dir / f"snapshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.jpg"
            cv2.imwrite(str(filename), frame)
            rel_filename = str(filename.relative_to(self._base_dir))
            self.stats.add_event("SNAPSHOT", f"Saved: {rel_filename}")
            return jsonify({"ok": True, "filename": rel_filename})

    def _register_socketio_events(self):
        @self.socketio.on("connect")
        def on_connect():
            logger.info("Dashboard client connected")
            self.socketio.emit("config_update", self._config)
            self.socketio.emit("detection_update", self._metrics)
            self.socketio.emit("stats_update", self.stats.get_stats_dict())

        @self.socketio.on("disconnect")
        def on_disconnect():
            logger.info("Dashboard client disconnected")

    def _is_running(self):
        if self.detector and hasattr(self.detector, "running"):
            return self.detector.running
        return self._running

    def _start_detection(self):
        if self.detector and hasattr(self.detector, "start"):
            self.detector.start()
        else:
            self._running = True
            self._cap = cv2.VideoCapture(self._camera_index)
            if self._cap and self._cap.isOpened():
                self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, config.CAMERA_WIDTH)
                self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, config.CAMERA_HEIGHT)
                self._cap.set(cv2.CAP_PROP_FPS, config.CAMERA_FPS)
            else:
                self._running = False
                raise RuntimeError(f"Cannot open camera {self._camera_index}")
            threading.Thread(target=self._standalone_capture_loop, daemon=True).start()
        self._metrics["status"] = "running"
        self.stats.add_event("DETECTION_STARTED", f"Camera {self._camera_index}")
        self.socketio.emit("detection_update", self._metrics)

    def _stop_detection(self):
        if self.detector and hasattr(self.detector, "stop"):
            self.detector.stop()
        else:
            self._running = False
            if self._cap:
                self._cap.release()
                self._cap = None
        self._metrics["status"] = "stopped"
        self.stats.add_event("DETECTION_STOPPED", "Detection stopped")
        self.socketio.emit("detection_update", self._metrics)

    def _apply_config(self):
        config.EAR_THRESHOLD = self._config["ear_threshold"]
        config.MAR_THRESHOLD = self._config["mar_threshold"]
        config.EAR_CONSEC_FRAMES = self._config["ear_consec_frames"]
        config.YOLO_CONFIDENCE_THRESHOLD = self._config["yolo_confidence"]
        config.YOLO_WEIGHT = self._config["yolo_weight"]
        config.EAR_WEIGHT = self._config["ear_weight"]
        if self.detector and hasattr(self.detector, "set_personal_threshold"):
            self.detector.set_personal_threshold(
                self._config["ear_threshold"], calibrated=True
            )
        self._set_alarm_enabled(self._config["alarm_enabled"])
        if self.alarm:
            if hasattr(self.alarm, "set_volume"):
                self.alarm.set_volume(self._config["alarm_volume"])

    def _set_alarm_enabled(self, enabled: bool):
        if not self.alarm:
            return
        if hasattr(self.alarm, "set_enabled"):
            self.alarm.set_enabled(enabled)
            return
        if hasattr(self.alarm, "enabled"):
            try:
                setattr(self.alarm, "enabled", enabled)
            except AttributeError:
                logger.debug("Alarm enabled flag is read-only on %s", type(self.alarm).__name__)

    def _standalone_capture_loop(self):
        from utils.ear_calculator import EARCalculator

        ear_calc = EARCalculator()
        consec_counter = 0
        prev_time = time.time()
        frame_count = 0

        while self._running and self._cap and self._cap.isOpened():
            ret, frame = self._cap.read()
            if not ret:
                time.sleep(0.01)
                continue

            frame_count += 1
            now = time.time()
            if now - prev_time >= 1.0:
                self._fps = frame_count / (now - prev_time)
                frame_count = 0
                prev_time = now

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            face_result = ear_calc.process_frame(rgb)
            left_ear, right_ear, avg_ear, mar, face_detected = face_result.as_tuple()

            if face_detected and avg_ear is not None:
                is_drowsy = avg_ear < self._config["ear_threshold"]
                if is_drowsy:
                    consec_counter += 1
                else:
                    consec_counter = 0

                severity = "none"
                if consec_counter >= 60:
                    severity = config.SEVERITY_HIGH
                elif consec_counter >= 30:
                    severity = config.SEVERITY_MEDIUM
                elif consec_counter >= self._config["ear_consec_frames"]:
                    severity = config.SEVERITY_LOW

                triggered = consec_counter >= self._config["ear_consec_frames"]
                perclos = self.stats.compute_perclos(self._config["ear_threshold"])

                if self.face_recognizer and self.stats.total_frames % 30 == 0:
                    identified = self.face_recognizer.identify_face(frame)
                    if identified != self._current_driver:
                        old = self._current_driver
                        self._current_driver = identified
                        self.stats.add_event("DRIVER_CHANGED", f"{old} -> {identified}")
                    self._metrics["driver"] = self._current_driver

                color = (0, 255, 0) if not triggered else (0, 0, 255)
                cv2.putText(frame, f"EAR: {avg_ear:.3f}", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
                cv2.putText(frame, f"MAR: {mar:.3f}", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 0), 2)
                if triggered:
                    cv2.putText(frame, "DROWSY!", (10, 100),
                                cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 0, 255), 3)

                self._metrics.update({
                    "ear": round(avg_ear, 4),
                    "mar": round(mar, 4),
                    "perclos": round(perclos, 1),
                    "severity": severity,
                    "is_drowsy": triggered,
                    "fps": round(self._fps, 1),
                    "face_detected": True,
                    "status": "running",
                })
                self.stats.record_frame(avg_ear, triggered)

                if triggered and self._config["alarm_enabled"] and self.alarm:
                    try:
                        self.alarm.play()
                        self.stats.record_alert()
                    except Exception:
                        pass
            else:
                cv2.putText(frame, "No face detected", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 165, 255), 2)
                self._metrics.update({
                    "face_detected": False,
                    "fps": round(self._fps, 1),
                    "status": "running",
                })
                consec_counter = 0

            with self._lock:
                self._latest_frame = frame.copy()

            time.sleep(0.01)

        ear_calc.release()

    def _generate_frames(self):
        while True:
            frame = None

            if self.detector and hasattr(self.detector, "get_frame"):
                try:
                    frame = self.detector.get_frame()
                except Exception:
                    pass

            if frame is None:
                with self._lock:
                    frame = self._latest_frame

            if frame is not None:
                ret, buffer = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 80])
                if ret:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
                    )
            else:
                blank = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(blank, "No Video Feed", (180, 240),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (100, 100, 100), 2)
                cv2.putText(blank, "Click 'Start Detection' to begin", (120, 280),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 80, 80), 1)
                ret, buffer = cv2.imencode(".jpg", blank)
                if ret:
                    yield (
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n" + buffer.tobytes() + b"\r\n"
                    )
            time.sleep(1 / 30)

    def _emit_loop(self):
        while True:
            try:
                if self.detector:
                    self._sync_from_detector()

                self.socketio.emit("detection_update", self._metrics)
                self.socketio.emit("stats_update", self.stats.get_stats_dict())
            except Exception as e:
                logger.debug(f"Emit error: {e}")
            time.sleep(0.5)

    def _sync_from_detector(self):
        d = self.detector
        try:
            if hasattr(d, "current_ear") and d.current_ear is not None:
                self._metrics["ear"] = round(d.current_ear, 4)
                self.stats.record_frame(d.current_ear, getattr(d, "is_drowsy", False))
            if hasattr(d, "current_mar") and d.current_mar is not None:
                self._metrics["mar"] = round(d.current_mar, 4)
            if hasattr(d, "current_severity"):
                self._metrics["severity"] = d.current_severity or "none"
            if hasattr(d, "is_drowsy"):
                self._metrics["is_drowsy"] = d.is_drowsy
            if hasattr(d, "fps"):
                self._metrics["fps"] = round(d.fps, 1)
            if hasattr(d, "face_detected"):
                self._metrics["face_detected"] = d.face_detected

            perclos = self.stats.compute_perclos(self._config["ear_threshold"])
            self._metrics["perclos"] = round(perclos, 1)
            self._metrics["status"] = "running" if self._is_running() else "stopped"

            if hasattr(d, "get_frame"):
                f = d.get_frame()
                if f is not None:
                    with self._lock:
                        self._latest_frame = f
        except Exception as e:
            logger.debug(f"Sync error: {e}")

    def _save_face_thumbnail(self, name, frame):
        try:
            face_dir = self._face_dir()
            face_dir.mkdir(parents=True, exist_ok=True)
            h, w = frame.shape[:2]

            crop = None
            if self.face_recognizer:
                bbox = self.face_recognizer._detect_face_bbox(frame)
                if bbox is not None:
                    x, y, bw, bh = bbox
                    margin_x = int(bw * 0.4)
                    margin_y = int(bh * 0.4)
                    x1 = max(x - margin_x, 0)
                    y1 = max(y - margin_y, 0)
                    x2 = min(x + bw + margin_x, w)
                    y2 = min(y + bh + margin_y, h)
                    cx = (x1 + x2) // 2
                    cy = (y1 + y2) // 2
                    half = max(x2 - x1, y2 - y1) // 2
                    sx1 = max(cx - half, 0)
                    sy1 = max(cy - half, 0)
                    sx2 = min(cx + half, w)
                    sy2 = min(cy + half, h)
                    face_crop = frame[sy1:sy2, sx1:sx2]
                    if face_crop.size > 0:
                        crop = face_crop

            if crop is None:
                size = min(h, w)
                y1 = (h - size) // 2
                x1 = (w - size) // 2
                crop = frame[y1:y1+size, x1:x1+size]

            thumb = cv2.resize(crop, (150, 150))
            cv2.imwrite(str(self._face_thumbnail_path(name)), thumb)
        except Exception as e:
            logger.warning("Failed to save face thumbnail: %s", e)

    def set_face_recognizer(self, fr):
        self.face_recognizer = fr

    def set_ear_threshold(self, threshold: float):
        self._config["ear_threshold"] = float(threshold)
        self._apply_config()
        try:
            self.socketio.emit("config_update", self._config)
        except Exception:
            pass

    def set_coaching_tip(self, tip: str):
        self._coaching_tip = tip
        self._coaching_tip_time = time.time()
        try:
            self.socketio.emit("coaching_tip", {
                "tip": tip,
                "timestamp": self._coaching_tip_time,
            })
        except Exception:
            pass

    def update_metrics(self, ear=None, mar=None, perclos=None, severity=None,
                       is_drowsy=None, fps=None, face_detected=None, frame=None, driver=None,
                       attention_score=None, head_pitch=None, head_yaw=None, head_roll=None,
                       blink_rate=None, gaze_h=None, gaze_v=None, is_micro_sleep=None,
                       heart_rate_bpm=None, stress_level=None, emotion=None,
                       distraction_detected=None, distraction_type=None,
                       drowsiness_probability=None, prediction_risk=None,
                       prediction_recommendation=None,
                       dl_prediction_probability=None, dl_prediction_risk=None,
                       dl_model_confidence=None, prediction_source=None):
        if ear is not None:
            self._metrics["ear"] = round(ear, 4)
        if mar is not None:
            self._metrics["mar"] = round(mar, 4)
        if perclos is not None:
            self._metrics["perclos"] = round(perclos, 1)
        if severity is not None:
            self._metrics["severity"] = severity
        if is_drowsy is not None:
            self._metrics["is_drowsy"] = is_drowsy
        if fps is not None:
            self._metrics["fps"] = round(fps, 1)
        if face_detected is not None:
            self._metrics["face_detected"] = face_detected
        if frame is not None:
            with self._lock:
                self._latest_frame = frame.copy()
        if driver is not None:
            self._metrics["driver"] = driver
            self._current_driver = driver
        if attention_score is not None:
            self._metrics["attention_score"] = attention_score
        if head_pitch is not None:
            self._metrics["head_pitch"] = round(head_pitch, 1)
        if head_yaw is not None:
            self._metrics["head_yaw"] = round(head_yaw, 1)
        if head_roll is not None:
            self._metrics["head_roll"] = round(head_roll, 1)
        if blink_rate is not None:
            self._metrics["blink_rate"] = round(blink_rate, 1)
        if gaze_h is not None:
            self._metrics["gaze_h"] = round(gaze_h, 1)
        if gaze_v is not None:
            self._metrics["gaze_v"] = round(gaze_v, 1)
        if is_micro_sleep is not None:
            self._metrics["is_micro_sleep"] = is_micro_sleep
        if heart_rate_bpm is not None:
            self._metrics["heart_rate_bpm"] = round(heart_rate_bpm, 0)
        if stress_level is not None:
            self._metrics["stress_level"] = round(stress_level, 2)
        if emotion is not None:
            self._metrics["emotion"] = emotion
        if distraction_detected is not None:
            self._metrics["distraction_detected"] = distraction_detected
        if distraction_type is not None:
            self._metrics["distraction_type"] = distraction_type
        if drowsiness_probability is not None:
            self._metrics["drowsiness_probability"] = round(drowsiness_probability, 2)
        if prediction_risk is not None:
            self._metrics["prediction_risk"] = prediction_risk
        if prediction_recommendation is not None:
            self._metrics["prediction_recommendation"] = prediction_recommendation
        if dl_prediction_probability is not None:
            self._metrics["dl_prediction_probability"] = round(dl_prediction_probability, 4)
        if dl_prediction_risk is not None:
            self._metrics["dl_prediction_risk"] = dl_prediction_risk
        if dl_model_confidence is not None:
            self._metrics["dl_model_confidence"] = round(dl_model_confidence, 4)
        if prediction_source is not None:
            self._metrics["prediction_source"] = prediction_source

        if ear is not None:
            self.stats.record_frame(ear, is_drowsy or False)
            self.stats.compute_perclos(self._config["ear_threshold"])

    def start(self, blocking=False):
        self._emitter_thread = threading.Thread(target=self._emit_loop, daemon=True)
        self._emitter_thread.start()

        if blocking:
            logger.info(f"Dashboard running at http://{self.host}:{self.port}")
            self.socketio.run(
                self.app,
                host=self.host,
                port=self.port,
                debug=False,
                allow_unsafe_werkzeug=True,
            )
        else:
            self._server_thread = threading.Thread(
                target=lambda: self.socketio.run(
                    self.app,
                    host=self.host,
                    port=self.port,
                    debug=False,
                    allow_unsafe_werkzeug=True,
                ),
                daemon=True,
            )
            self._server_thread.start()
            logger.info(f"Dashboard started at http://{self.host}:{self.port}")

    def stop(self):
        if self._is_running():
            self._stop_detection()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("=" * 60)
    print("  Drowsiness Detection Dashboard")
    print(f"  Open http://localhost:{config.STREAM_PORT} in your browser")
    print("=" * 60)

    try:
        from face_recognizer import FaceRecognizer
        fr = FaceRecognizer()
        print(f"  Face recognizer: {len(fr.list_profiles())} profiles loaded")
    except Exception as e:
        fr = None
        print(f"  Face recognizer: not available ({e})")

    try:
        from alarm import AlarmManager
        alm = AlarmManager()
        print("  Alarm: ready")
    except Exception:
        alm = None

    dashboard = DashboardServer(alarm=alm)
    dashboard.face_recognizer = fr
    dashboard.start(blocking=True)
