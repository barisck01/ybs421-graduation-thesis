import os
from dataclasses import dataclass
from typing import Optional

import numpy as np
from scipy.spatial import distance as dist
import mediapipe as mp

import config

_MODEL_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models", "face_landmarker.task")


@dataclass
class FaceAnalysisResult:
    left_ear: Optional[float] = None
    right_ear: Optional[float] = None
    avg_ear: Optional[float] = None
    mar: Optional[float] = None
    face_detected: bool = False
    landmarks: Optional[object] = None

    def as_tuple(self):
        return (self.left_ear, self.right_ear, self.avg_ear, self.mar, self.face_detected)


class _LandmarkProxy:
    __slots__ = ('x', 'y', 'z')
    def __init__(self, lm):
        self.x = lm.x
        self.y = lm.y
        self.z = lm.z


class EARCalculator:

    def __init__(self):
        base_options = mp.tasks.BaseOptions(model_asset_path=_MODEL_PATH)

        # VIDEO mode enables inter-frame tracking, avoiding full detection every frame
        use_video = getattr(config, "MEDIAPIPE_RUNNING_MODE", "VIDEO").upper() == "VIDEO"
        running_mode = (
            mp.tasks.vision.RunningMode.VIDEO if use_video
            else mp.tasks.vision.RunningMode.IMAGE
        )

        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=running_mode,
            num_faces=getattr(config, "MEDIAPIPE_MAX_FACES", 1),
            min_face_detection_confidence=getattr(config, "MEDIAPIPE_MIN_DETECTION_CONFIDENCE", 0.4),
            min_face_presence_confidence=getattr(config, "MEDIAPIPE_MIN_PRESENCE_CONFIDENCE", 0.4),
            min_tracking_confidence=getattr(config, "MEDIAPIPE_MIN_TRACKING_CONFIDENCE", 0.4),
        )
        self._landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        self._use_video = use_video
        self._frame_ts_ms = 0

    def calculate_ear(self, landmarks, eye_indices):
        coords = np.array([(landmarks[i].x, landmarks[i].y) for i in eye_indices])
        v1 = dist.euclidean(coords[1], coords[5])
        v2 = dist.euclidean(coords[2], coords[4])
        h = dist.euclidean(coords[0], coords[3])
        if h == 0:
            return 0.0
        ear = (v1 + v2) / (2.0 * h)
        return ear

    def calculate_mar(self, landmarks):
        mouth_indices = config.MOUTH_IDX
        coords = np.array([(landmarks[i].x, landmarks[i].y) for i in mouth_indices])
        v1 = dist.euclidean(coords[2], coords[3])
        v2 = dist.euclidean(coords[4], coords[5])
        h = dist.euclidean(coords[0], coords[1])
        if h == 0:
            return 0.0
        mar = (v1 + v2) / (2.0 * h)
        return mar

    def process_frame(self, frame_rgb) -> FaceAnalysisResult:
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        if self._use_video:
            # VIDEO mode requires monotonically increasing timestamps
            self._frame_ts_ms += 33  # ~30 FPS
            result = self._landmarker.detect_for_video(mp_image, self._frame_ts_ms)
        else:
            result = self._landmarker.detect(mp_image)

        if not result.face_landmarks or len(result.face_landmarks) == 0:
            return FaceAnalysisResult()

        raw_landmarks = result.face_landmarks[0]
        landmarks = [_LandmarkProxy(lm) for lm in raw_landmarks]

        left_ear = self.calculate_ear(landmarks, config.LEFT_EYE_IDX)
        right_ear = self.calculate_ear(landmarks, config.RIGHT_EYE_IDX)
        avg_ear = (left_ear + right_ear) / 2.0
        mar = self.calculate_mar(landmarks)

        return FaceAnalysisResult(
            left_ear=left_ear,
            right_ear=right_ear,
            avg_ear=avg_ear,
            mar=mar,
            face_detected=True,
            landmarks=landmarks,
        )

    def release(self):
        if self._landmarker:
            self._landmarker.close()
