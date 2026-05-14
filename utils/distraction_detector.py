import cv2
import numpy as np
import logging
import time
import threading
from dataclasses import dataclass, field
from typing import Optional, Dict, Tuple, List

logger = logging.getLogger(__name__)


@dataclass
class DistractionResult:
    distracted: bool = False
    distraction_type: Optional[str] = None
    confidence: float = 0.0


class DistractionDetector:

    SKIN_LOWER_1 = np.array([0, 30, 60], dtype=np.uint8)
    SKIN_UPPER_1 = np.array([20, 180, 255], dtype=np.uint8)
    SKIN_LOWER_2 = np.array([160, 30, 60], dtype=np.uint8)
    SKIN_UPPER_2 = np.array([180, 180, 255], dtype=np.uint8)

    MIN_HAND_BLOB_RATIO = 0.08
    MAX_HAND_BLOB_RATIO = 1.2

    MIN_OBJECT_AREA_RATIO = 0.04
    OBJECT_ASPECT_RANGE = (0.2, 5.0)

    FACE_EXPAND = (0.6, 0.3, 0.6, 0.5)

    EAR_ZONE_X_RANGE = (0.0, 0.2, 0.8, 1.0)
    MOUTH_ZONE_Y_RANGE = (0.55, 0.85)
    MOUTH_ZONE_X_RANGE = (0.25, 0.75)

    PHONE_LOOK_DOWN_PITCH = 25.0

    CONFIRM_FRAMES = 3
    COOLDOWN_S = 1.0

    _FACE_BBOX_LANDMARKS = [10, 152, 234, 454]

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stats: Dict[str, int] = {}
        self._consecutive_count = 0
        self._pending_type: Optional[str] = None
        self._pending_confidence = 0.0
        self._confirmed = False
        self._confirmed_type: Optional[str] = None
        self._confirmed_confidence = 0.0
        self._last_change_t = 0.0
        logger.info("DistractionDetector initialised (OpenCV-based)")

    def update(
        self,
        frame_bgr: np.ndarray,
        landmarks,
        frame_w: int,
        frame_h: int,
        pitch_deg: float = 0.0,
    ) -> DistractionResult:
        face_bbox = self._face_bbox(landmarks, frame_w, frame_h)
        if face_bbox is None:
            return DistractionResult()

        det_type: Optional[str] = None
        det_conf: float = 0.0

        t, c = self._check_head_orientation(pitch_deg, landmarks, frame_w, frame_h)
        if c > det_conf:
            det_type, det_conf = t, c

        t2, c2 = self._check_skin_blobs(frame_bgr, face_bbox, frame_w, frame_h)
        if c2 > det_conf:
            det_type, det_conf = t2, c2

        t3, c3 = self._check_object_near_face(frame_bgr, face_bbox, frame_w, frame_h)
        if c3 > det_conf:
            det_type, det_conf = t3, c3

        return self._apply_temporal_smoothing(det_type, det_conf)

    def is_distracted(self) -> bool:
        with self._lock:
            return self._confirmed

    def get_last_distraction(self) -> Optional[str]:
        with self._lock:
            return self._confirmed_type

    def get_distraction_stats(self) -> Dict[str, int]:
        with self._lock:
            return dict(self._stats)

    def _face_bbox(
        self, landmarks, frame_w: int, frame_h: int
    ) -> Optional[Tuple[int, int, int, int]]:
        if landmarks is None:
            return None
        try:
            xs = [landmarks[i].x * frame_w for i in self._FACE_BBOX_LANDMARKS]
            ys = [landmarks[i].y * frame_h for i in self._FACE_BBOX_LANDMARKS]
        except (IndexError, AttributeError):
            return None

        x1, x2 = int(min(xs)), int(max(xs))
        y1, y2 = int(min(ys)), int(max(ys))
        w, h = x2 - x1, y2 - y1
        if w < 10 or h < 10:
            return None

        el, et, er, eb = self.FACE_EXPAND
        x1 = max(0, int(x1 - w * el))
        y1 = max(0, int(y1 - h * et))
        x2 = min(frame_w, int(x2 + w * er))
        y2 = min(frame_h, int(y2 + h * eb))
        return (x1, y1, x2, y2)

    def _check_head_orientation(
        self, pitch_deg: float, landmarks, frame_w: int, frame_h: int
    ) -> Tuple[Optional[str], float]:
        if pitch_deg > self.PHONE_LOOK_DOWN_PITCH:
            conf = min(1.0, 0.5 + (pitch_deg - self.PHONE_LOOK_DOWN_PITCH) / 30.0)
            return "looking_down_phone", conf
        return None, 0.0

    def _skin_mask(self, roi_bgr: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
        mask1 = cv2.inRange(hsv, self.SKIN_LOWER_1, self.SKIN_UPPER_1)
        mask2 = cv2.inRange(hsv, self.SKIN_LOWER_2, self.SKIN_UPPER_2)
        mask = cv2.bitwise_or(mask1, mask2)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
        return mask

    def _check_skin_blobs(
        self,
        frame_bgr: np.ndarray,
        face_bbox: Tuple[int, int, int, int],
        frame_w: int,
        frame_h: int,
    ) -> Tuple[Optional[str], float]:
        x1, y1, x2, y2 = face_bbox
        roi = frame_bgr[y1:y2, x1:x2]
        if roi.size == 0:
            return None, 0.0

        mask = self._skin_mask(roi)

        roi_h, roi_w = mask.shape[:2]
        face_core = mask.copy()
        cx1 = int(roi_w * 0.25)
        cx2 = int(roi_w * 0.75)
        cy1 = int(roi_h * 0.1)
        cy2 = int(roi_h * 0.65)
        face_core[cy1:cy2, cx1:cx2] = 0
        mask = face_core

        face_area = (x2 - x1) * (y2 - y1)
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

        best_type: Optional[str] = None
        best_conf: float = 0.0

        for cnt in contours:
            area = cv2.contourArea(cnt)
            ratio = area / face_area if face_area > 0 else 0
            if ratio < self.MIN_HAND_BLOB_RATIO or ratio > self.MAX_HAND_BLOB_RATIO:
                continue

            M = cv2.moments(cnt)
            if M["m00"] == 0:
                continue
            cx = M["m10"] / M["m00"]
            cy = M["m01"] / M["m00"]
            rx = cx / roi_w
            ry = cy / roi_h

            d_type, conf = self._classify_blob_position(rx, ry, ratio)
            if conf > best_conf:
                best_type, best_conf = d_type, conf

        return best_type, best_conf

    def _classify_blob_position(
        self, rx: float, ry: float, area_ratio: float
    ) -> Tuple[Optional[str], float]:
        ear_l_lo, ear_l_hi, ear_r_lo, ear_r_hi = self.EAR_ZONE_X_RANGE
        mouth_y_lo, mouth_y_hi = self.MOUTH_ZONE_Y_RANGE
        mouth_x_lo, mouth_x_hi = self.MOUTH_ZONE_X_RANGE

        if (rx < ear_l_hi or rx > ear_r_lo) and 0.15 < ry < 0.65:
            conf = min(1.0, 0.55 + area_ratio * 0.8)
            return "phone_call", conf

        if mouth_x_lo < rx < mouth_x_hi and mouth_y_lo < ry < mouth_y_hi:
            conf = min(1.0, 0.45 + area_ratio * 0.6)
            return "eating_or_smoking", conf

        return None, 0.0

    def _check_object_near_face(
        self,
        frame_bgr: np.ndarray,
        face_bbox: Tuple[int, int, int, int],
        frame_w: int,
        frame_h: int,
    ) -> Tuple[Optional[str], float]:
        x1, y1, x2, y2 = face_bbox
        roi = frame_bgr[y1:y2, x1:x2]
        if roi.size == 0:
            return None, 0.0

        skin = self._skin_mask(roi)
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        edges = cv2.Canny(gray, 50, 150)

        non_skin_edges = cv2.bitwise_and(edges, cv2.bitwise_not(skin))
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
        non_skin_edges = cv2.dilate(non_skin_edges, kernel, iterations=1)

        contours, _ = cv2.findContours(
            non_skin_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )

        face_area = (x2 - x1) * (y2 - y1)
        lo, hi = self.OBJECT_ASPECT_RANGE

        for cnt in contours:
            area = cv2.contourArea(cnt)
            ratio = area / face_area if face_area > 0 else 0
            if ratio < self.MIN_OBJECT_AREA_RATIO:
                continue

            _, _, bw, bh = cv2.boundingRect(cnt)
            if bh == 0:
                continue
            aspect = bw / bh
            if lo < aspect < hi:
                conf = min(1.0, 0.40 + ratio * 1.5)
                return "holding_object", conf

        return None, 0.0

    def _apply_temporal_smoothing(
        self, det_type: Optional[str], det_conf: float
    ) -> DistractionResult:
        now = time.monotonic()

        with self._lock:
            if det_type is not None and det_conf > 0.0:
                if det_type == self._pending_type:
                    self._consecutive_count += 1
                    self._pending_confidence = max(self._pending_confidence, det_conf)
                else:
                    self._pending_type = det_type
                    self._pending_confidence = det_conf
                    self._consecutive_count = 1

                if (
                    self._consecutive_count >= self.CONFIRM_FRAMES
                    and (now - self._last_change_t) >= self.COOLDOWN_S
                ):
                    self._confirmed = True
                    self._confirmed_type = self._pending_type
                    self._confirmed_confidence = self._pending_confidence
                    self._last_change_t = now
                    key = self._confirmed_type or "unknown"
                    self._stats[key] = self._stats.get(key, 0) + 1
            else:
                self._consecutive_count = max(0, self._consecutive_count - 1)
                if self._consecutive_count == 0:
                    if self._confirmed and (now - self._last_change_t) >= self.COOLDOWN_S:
                        self._confirmed = False
                        self._confirmed_type = None
                        self._confirmed_confidence = 0.0
                        self._last_change_t = now
                    self._pending_type = None
                    self._pending_confidence = 0.0

            return DistractionResult(
                distracted=self._confirmed,
                distraction_type=self._confirmed_type,
                confidence=self._confirmed_confidence,
            )
