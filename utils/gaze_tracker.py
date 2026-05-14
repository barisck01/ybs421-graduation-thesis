import time
import numpy as np
from typing import Optional


class GazeTracker:

    LEFT_IRIS_CENTER = 468
    RIGHT_IRIS_CENTER = 473

    LEFT_EYE_INNER = 362
    LEFT_EYE_OUTER = 263
    LEFT_EYE_TOP = 386
    LEFT_EYE_BOTTOM = 374

    RIGHT_EYE_INNER = 133
    RIGHT_EYE_OUTER = 33
    RIGHT_EYE_TOP = 159
    RIGHT_EYE_BOTTOM = 145

    DISTRACTION_H_ANGLE = 35.0
    DISTRACTION_V_ANGLE = 30.0
    DISTRACTION_DURATION_S = 2.0

    def __init__(self):
        self._distraction_start: Optional[float] = None
        self._last_h_angle = 0.0
        self._last_v_angle = 0.0

    def estimate_gaze(self, landmarks, frame_w: int, frame_h: int) -> tuple[float, float]:
        try:
            l_h, l_v = self._eye_gaze(
                landmarks,
                self.LEFT_IRIS_CENTER,
                self.LEFT_EYE_INNER, self.LEFT_EYE_OUTER,
                self.LEFT_EYE_TOP, self.LEFT_EYE_BOTTOM,
                frame_w, frame_h,
            )

            r_h, r_v = self._eye_gaze(
                landmarks,
                self.RIGHT_IRIS_CENTER,
                self.RIGHT_EYE_INNER, self.RIGHT_EYE_OUTER,
                self.RIGHT_EYE_TOP, self.RIGHT_EYE_BOTTOM,
                frame_w, frame_h,
            )

            h_angle = (l_h + r_h) / 2.0
            v_angle = (l_v + r_v) / 2.0

            self._last_h_angle = h_angle
            self._last_v_angle = v_angle

            return h_angle, v_angle

        except (IndexError, ValueError):
            return self._last_h_angle, self._last_v_angle

    def _eye_gaze(
        self, landmarks, iris_idx: int,
        inner_idx: int, outer_idx: int,
        top_idx: int, bottom_idx: int,
        frame_w: int, frame_h: int,
    ) -> tuple[float, float]:
        def pt(idx):
            return np.array([landmarks[idx].x * frame_w, landmarks[idx].y * frame_h])

        iris = pt(iris_idx)
        inner = pt(inner_idx)
        outer = pt(outer_idx)
        top = pt(top_idx)
        bottom = pt(bottom_idx)

        eye_w = np.linalg.norm(outer - inner)
        if eye_w < 1:
            return 0.0, 0.0

        eye_center_h = (inner + outer) / 2.0
        h_offset = iris[0] - eye_center_h[0]
        h_ratio = h_offset / (eye_w / 2.0)
        h_angle = float(np.clip(h_ratio * 45.0, -60, 60))

        eye_h = np.linalg.norm(bottom - top)
        if eye_h < 1:
            return h_angle, 0.0

        eye_center_v = (top + bottom) / 2.0
        v_offset = iris[1] - eye_center_v[1]
        v_ratio = v_offset / (eye_h / 2.0)
        v_angle = float(np.clip(v_ratio * 35.0, -45, 45))

        return h_angle, v_angle

    def is_distracted(self, h_angle: float, v_angle: float) -> bool:
        now = time.time()
        looking_away = (
            abs(h_angle) > self.DISTRACTION_H_ANGLE
            or abs(v_angle) > self.DISTRACTION_V_ANGLE
        )

        if looking_away:
            if self._distraction_start is None:
                self._distraction_start = now
            elif now - self._distraction_start >= self.DISTRACTION_DURATION_S:
                return True
        else:
            self._distraction_start = None

        return False

    def get_last_angles(self) -> tuple[float, float]:
        return self._last_h_angle, self._last_v_angle
