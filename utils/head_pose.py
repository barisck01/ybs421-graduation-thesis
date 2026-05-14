import time
import numpy as np
import cv2


class HeadPoseEstimator:

    NOSE_TIP = 1
    CHIN = 152
    LEFT_EYE_OUTER = 263
    RIGHT_EYE_OUTER = 33
    LEFT_MOUTH = 287
    RIGHT_MOUTH = 57

    MODEL_POINTS = np.array([
        (0.0, 0.0, 0.0),
        (0.0, -63.6, -12.5),
        (-43.3, 32.7, -26.0),
        (43.3, 32.7, -26.0),
        (-28.9, -28.9, -24.1),
        (28.9, -28.9, -24.1),
    ], dtype=np.float64)

    LANDMARK_INDICES = [NOSE_TIP, CHIN, LEFT_EYE_OUTER, RIGHT_EYE_OUTER, LEFT_MOUTH, RIGHT_MOUTH]

    HEAD_DROP_PITCH_DEG = 20.0
    HEAD_DROP_DURATION_S = 2.0
    DISTRACTION_YAW_DEG = 40.0

    def __init__(self):
        self._head_drop_start: float | None = None
        self._last_pitch = 0.0
        self._last_yaw = 0.0
        self._last_roll = 0.0
        self._camera_matrix: np.ndarray | None = None
        self._dist_coeffs = np.zeros((4, 1), dtype=np.float64)

    def _get_camera_matrix(self, frame_w: int, frame_h: int) -> np.ndarray:
        if self._camera_matrix is None:
            focal_length = frame_w
            center = (frame_w / 2, frame_h / 2)
            self._camera_matrix = np.array([
                [focal_length, 0, center[0]],
                [0, focal_length, center[1]],
                [0, 0, 1],
            ], dtype=np.float64)
        return self._camera_matrix

    def estimate(self, landmarks, frame_w: int, frame_h: int) -> tuple[float, float, float]:
        image_points = np.array([
            (landmarks[idx].x * frame_w, landmarks[idx].y * frame_h)
            for idx in self.LANDMARK_INDICES
        ], dtype=np.float64)

        camera_matrix = self._get_camera_matrix(frame_w, frame_h)

        success, rotation_vec, translation_vec = cv2.solvePnP(
            self.MODEL_POINTS,
            image_points,
            camera_matrix,
            self._dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )

        if not success:
            return self._last_pitch, self._last_yaw, self._last_roll

        rotation_mat, _ = cv2.Rodrigues(rotation_vec)

        proj_matrix = np.hstack((rotation_mat, translation_vec))
        _, _, _, _, _, _, euler = cv2.decomposeProjectionMatrix(proj_matrix)

        pitch = float(euler[0, 0])
        yaw = float(euler[1, 0])
        roll = float(euler[2, 0])

        if pitch > 180:
            pitch -= 360
        if yaw > 180:
            yaw -= 360
        if roll > 180:
            roll -= 360

        pitch = max(-90, min(90, pitch))
        yaw = max(-90, min(90, yaw))
        roll = max(-90, min(90, roll))

        self._last_pitch = pitch
        self._last_yaw = yaw
        self._last_roll = roll

        return pitch, yaw, roll

    def is_head_dropped(self, pitch: float) -> bool:
        now = time.time()

        if pitch > self.HEAD_DROP_PITCH_DEG:
            if self._head_drop_start is None:
                self._head_drop_start = now
            elif now - self._head_drop_start >= self.HEAD_DROP_DURATION_S:
                return True
        else:
            self._head_drop_start = None

        return False

    def is_distracted(self, yaw: float) -> bool:
        return abs(yaw) > self.DISTRACTION_YAW_DEG

    def get_last_angles(self) -> tuple[float, float, float]:
        return self._last_pitch, self._last_yaw, self._last_roll
