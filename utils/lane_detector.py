import logging
import time
import threading
from collections import deque
from dataclasses import dataclass, field
from typing import Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass
class LaneResult:

    lanes_detected: bool = False
    left_lane: Optional[Tuple[int, int, int, int]] = None
    right_lane: Optional[Tuple[int, int, int, int]] = None
    lane_offset: float = 0.0
    is_departing: bool = False


class LaneDetector:

    _CANNY_LOW = 50
    _CANNY_HIGH = 150
    _HOUGH_RHO = 2
    _HOUGH_THETA = np.pi / 180
    _HOUGH_THRESHOLD = 50
    _HOUGH_MIN_LINE = 40
    _HOUGH_MAX_GAP = 100

    _MIN_ANGLE_DEG = 25.0
    _MAX_ANGLE_DEG = 75.0

    def __init__(self, departure_threshold: float = 0.3) -> None:
        self._departure_threshold = departure_threshold
        self._departure_count = 0
        self._departure_start: Optional[float] = None
        self._lock = threading.Lock()
        self._history: deque = deque(maxlen=30)

    def process_frame(self, frame_bgr: np.ndarray) -> LaneResult:
        h, w = frame_bgr.shape[:2]

        roi_top = int(h * 0.4)
        roi = frame_bgr[roi_top:, :]

        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        blurred = cv2.GaussianBlur(gray, (5, 5), 0)
        edges = cv2.Canny(blurred, self._CANNY_LOW, self._CANNY_HIGH)

        lines = cv2.HoughLinesP(
            edges,
            self._HOUGH_RHO,
            self._HOUGH_THETA,
            self._HOUGH_THRESHOLD,
            minLineLength=self._HOUGH_MIN_LINE,
            maxLineGap=self._HOUGH_MAX_GAP,
        )

        if lines is None:
            result = LaneResult()
            self._update_state(result)
            return result

        left_segments, right_segments = self._classify_lines(lines, w)

        left_lane = self._fit_line(left_segments, h - roi_top)
        right_lane = self._fit_line(right_segments, h - roi_top)

        if left_lane is not None:
            left_lane = (left_lane[0], left_lane[1] + roi_top,
                         left_lane[2], left_lane[3] + roi_top)
        if right_lane is not None:
            right_lane = (right_lane[0], right_lane[1] + roi_top,
                          right_lane[2], right_lane[3] + roi_top)

        detected = left_lane is not None or right_lane is not None

        offset = self._compute_offset(left_lane, right_lane, w)

        is_departing = self._check_departure(offset)

        result = LaneResult(
            lanes_detected=detected,
            left_lane=left_lane,
            right_lane=right_lane,
            lane_offset=offset,
            is_departing=is_departing,
        )
        self._update_state(result)
        return result

    def get_departure_count(self) -> int:
        with self._lock:
            return self._departure_count

    def get_lane_confidence(self) -> float:
        with self._lock:
            if not self._history:
                return 0.0
            return sum(self._history) / len(self._history)

    def _classify_lines(self, lines: np.ndarray, frame_w: int):
        left, right = [], []
        mid_x = frame_w / 2

        for line in lines:
            x1, y1, x2, y2 = line[0]
            dx = x2 - x1
            dy = y2 - y1
            if dx == 0:
                continue

            angle = abs(np.degrees(np.arctan2(abs(dy), abs(dx))))
            if angle < self._MIN_ANGLE_DEG or angle > self._MAX_ANGLE_DEG:
                continue

            slope = dy / dx
            cx = (x1 + x2) / 2

            if slope < 0 and cx < mid_x:
                left.append((x1, y1, x2, y2, slope, (y1 - slope * x1)))
            elif slope > 0 and cx > mid_x:
                right.append((x1, y1, x2, y2, slope, (y1 - slope * x1)))

        return left, right

    @staticmethod
    def _fit_line(segments, roi_height: int) -> Optional[Tuple[int, int, int, int]]:
        if not segments:
            return None

        slopes = [s[4] for s in segments]
        intercepts = [s[5] for s in segments]
        avg_slope = np.mean(slopes)
        avg_intercept = np.mean(intercepts)

        if abs(avg_slope) < 1e-6:
            return None

        y1 = roi_height
        y2 = int(roi_height * 0.4)
        x1 = int((y1 - avg_intercept) / avg_slope)
        x2 = int((y2 - avg_intercept) / avg_slope)
        return (x1, y1, x2, y2)

    @staticmethod
    def _compute_offset(
        left: Optional[Tuple[int, int, int, int]],
        right: Optional[Tuple[int, int, int, int]],
        frame_w: int,
    ) -> float:
        if left is not None and right is not None:
            lane_center = (left[0] + right[0]) / 2
            frame_center = frame_w / 2
            half_lane = abs(right[0] - left[0]) / 2
            if half_lane < 1:
                return 0.0
            return float(np.clip((frame_center - lane_center) / half_lane, -1.0, 1.0))

        if left is not None:
            return 0.3
        if right is not None:
            return -0.3
        return 0.0

    def _check_departure(self, offset: float) -> bool:
        now = time.monotonic()
        departing = abs(offset) > self._departure_threshold

        with self._lock:
            if departing:
                if self._departure_start is None:
                    self._departure_start = now
                elif now - self._departure_start > 1.0:
                    return True
            else:
                if self._departure_start is not None:
                    elapsed = now - self._departure_start
                    if elapsed > 1.0:
                        self._departure_count += 1
                self._departure_start = None
        return False

    def _update_state(self, result: LaneResult) -> None:
        with self._lock:
            self._history.append(1.0 if result.lanes_detected else 0.0)
