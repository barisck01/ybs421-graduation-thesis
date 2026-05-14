import logging
import threading
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import config

logger = logging.getLogger(__name__)


class SupabaseManager:

    BATCH_INTERVAL = 10

    def __init__(self):
        self._client = None
        self._event_buffer: List[Dict[str, Any]] = []
        self._buffer_lock = threading.Lock()
        self._flush_thread: Optional[threading.Thread] = None
        self._running = False
        self._init_client()

    def _init_client(self):
        url = getattr(config, "SUPABASE_URL", "") or ""
        key = getattr(config, "SUPABASE_SERVICE_ROLE_KEY", "") or getattr(config, "SUPABASE_KEY", "") or ""

        if not url or not key:
            logger.warning("Supabase credentials not configured — cloud sync disabled")
            return

        try:
            from supabase import create_client
            self._client = create_client(url, key)
            logger.info("Supabase client initialized")
        except Exception as exc:
            logger.warning("Failed to initialize Supabase client: %s", exc)
            self._client = None

    @property
    def is_connected(self) -> bool:
        return self._client is not None

    def create_session(self, driver_name: str = "unknown") -> Optional[str]:
        if not self._client:
            return None
        try:
            session_id = str(uuid.uuid4())
            data = {
                "id": session_id,
                "driver_name": driver_name,
                "start_time": datetime.now(timezone.utc).isoformat(),
            }
            self._client.table("drowsiness_sessions").insert(data).execute()
            logger.info("Session created: %s (driver: %s)", session_id, driver_name)

            self._running = True
            self._flush_thread = threading.Thread(
                target=self._flush_loop, daemon=True, name="supabase-flush"
            )
            self._flush_thread.start()

            return session_id
        except Exception as exc:
            logger.error("Failed to create session: %s", exc)
            return None

    def end_session(
        self,
        session_id: str,
        stats: Optional[Dict] = None,
        summary_text: str = "",
        avg_attention_score: Optional[float] = None,
    ) -> bool:
        if not self._client or not session_id:
            return False

        self._running = False
        self._flush_events()

        try:
            update_data: Dict[str, Any] = {
                "end_time": datetime.now(timezone.utc).isoformat(),
            }
            if stats:
                update_data["duration_seconds"] = stats.get("session_duration_s", 0)
                update_data["total_drowsy_count"] = stats.get("drowsy_frames", 0)
                update_data["total_alarm_count"] = stats.get("alert_count", 0)
                update_data["avg_ear"] = stats.get("avg_ear")
            if avg_attention_score is not None:
                update_data["avg_attention_score"] = avg_attention_score
            if summary_text:
                update_data["summary_text"] = summary_text

            self._client.table("drowsiness_sessions").update(update_data).eq(
                "id", session_id
            ).execute()
            logger.info("Session ended: %s", session_id)

            if stats:
                driver = stats.get("driver_name", "unknown")
                if driver and driver != "unknown":
                    self._update_driver_stats(driver)

            return True
        except Exception as exc:
            logger.error("Failed to end session: %s", exc)
            return False

    def log_event(
        self,
        session_id: str,
        event_type: str,
        severity: str = "none",
        ear: Optional[float] = None,
        mar: Optional[float] = None,
        perclos: Optional[float] = None,
        attention_score: Optional[int] = None,
        head_pitch: Optional[float] = None,
        head_yaw: Optional[float] = None,
        details: Optional[Dict] = None,
    ):
        if not self._client or not session_id:
            return

        event = {
            "session_id": session_id,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "event_type": event_type,
            "severity": severity,
        }
        if ear is not None:
            event["ear"] = round(ear, 4)
        if mar is not None:
            event["mar"] = round(mar, 4)
        if perclos is not None:
            event["perclos"] = round(perclos, 4)
        if attention_score is not None:
            event["attention_score"] = attention_score
        if head_pitch is not None:
            event["head_pitch"] = round(head_pitch, 2)
        if head_yaw is not None:
            event["head_yaw"] = round(head_yaw, 2)
        if details:
            event["details_json"] = details

        with self._buffer_lock:
            self._event_buffer.append(event)

    def _flush_events(self):
        with self._buffer_lock:
            if not self._event_buffer:
                return
            events = self._event_buffer.copy()
            self._event_buffer.clear()

        if not self._client:
            return

        try:
            self._client.table("drowsiness_events").insert(events).execute()
            logger.debug("Flushed %d events to Supabase", len(events))
        except Exception as exc:
            logger.error("Failed to flush events: %s", exc)
            with self._buffer_lock:
                self._event_buffer = events + self._event_buffer

    def _flush_loop(self):
        while self._running:
            time.sleep(self.BATCH_INTERVAL)
            self._flush_events()

    def upsert_driver(self, name: str, ear_threshold: Optional[float] = None) -> bool:
        if not self._client or not name:
            return False
        try:
            data: Dict[str, Any] = {"name": name}
            if ear_threshold is not None:
                data["personalized_ear_threshold"] = ear_threshold

            self._client.table("drowsiness_drivers").upsert(
                data, on_conflict="name"
            ).execute()
            return True
        except Exception as exc:
            logger.error("Failed to upsert driver %s: %s", name, exc)
            return False

    def get_driver_sessions(self, name: str, limit: int = 20) -> List[Dict]:
        if not self._client:
            return []
        try:
            result = (
                self._client.table("drowsiness_sessions")
                .select("*")
                .eq("driver_name", name)
                .order("start_time", desc=True)
                .limit(limit)
                .execute()
            )
            return result.data or []
        except Exception as exc:
            logger.error("Failed to get sessions for %s: %s", name, exc)
            return []

    def get_driver_stats(self, name: str) -> Optional[Dict]:
        if not self._client:
            return None
        try:
            result = (
                self._client.table("drowsiness_drivers")
                .select("*")
                .eq("name", name)
                .single()
                .execute()
            )
            return result.data
        except Exception as exc:
            logger.error("Failed to get driver stats for %s: %s", name, exc)
            return None

    def get_session_by_id(self, session_id: str) -> Optional[Dict]:
        if not self._client or not session_id:
            return None
        try:
            result = (
                self._client.table("drowsiness_sessions")
                .select("*")
                .eq("id", session_id)
                .execute()
            )
            data = result.data or []
            return data[0] if data else None
        except Exception as exc:
            logger.error("Failed to get session %s: %s", session_id, exc)
            return None

    def get_recent_sessions(self, limit: int = 20) -> List[Dict]:
        if not self._client:
            return []
        try:
            result = (
                self._client.table("drowsiness_sessions")
                .select("*")
                .order("start_time", desc=True)
                .limit(limit)
                .execute()
            )
            return result.data or []
        except Exception as exc:
            logger.error("Failed to get recent sessions: %s", exc)
            return []

    def get_session_events(self, session_id: str) -> List[Dict]:
        if not self._client:
            return []
        try:
            result = (
                self._client.table("drowsiness_events")
                .select("*")
                .eq("session_id", session_id)
                .order("timestamp")
                .execute()
            )
            return result.data or []
        except Exception as exc:
            logger.error("Failed to get events for session %s: %s", session_id, exc)
            return []

    def _update_driver_stats(self, name: str):
        try:
            sessions = self.get_driver_sessions(name, limit=100)
            if sessions:
                total = len(sessions)
                avg_attn = None
                scores = [s.get("avg_attention_score") for s in sessions if s.get("avg_attention_score") is not None]
                if scores:
                    avg_attn = sum(scores) / len(scores)

                update: Dict[str, Any] = {"total_sessions": total}
                if avg_attn is not None:
                    update["avg_attention_score"] = round(avg_attn, 1)

                self._client.table("drowsiness_drivers").update(update).eq(
                    "name", name
                ).execute()
        except Exception as exc:
            logger.debug("Failed to update driver stats: %s", exc)
