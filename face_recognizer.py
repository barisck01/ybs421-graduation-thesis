import logging
import os
import pickle
import threading
from datetime import datetime, timezone
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np

from config import (
    EAR_THRESHOLD,
    FACE_ENCODINGS_PATH,
    FACE_RECOGNITION_TOLERANCE,
)

logger = logging.getLogger(__name__)

_FACE_EMBED_SIZE = (160, 160)


class FaceProfile:

    __slots__ = ("name", "embedding", "personalized_ear_threshold", "registration_date")

    def __init__(
        self,
        name: str,
        embedding: np.ndarray,
        personalized_ear_threshold: float = EAR_THRESHOLD,
        registration_date: Optional[str] = None,
    ):
        self.name = name
        self.embedding = embedding
        self.personalized_ear_threshold = personalized_ear_threshold
        self.registration_date = registration_date or datetime.now(timezone.utc).isoformat()

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "embedding": self.embedding,
            "personalized_ear_threshold": self.personalized_ear_threshold,
            "registration_date": self.registration_date,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "FaceProfile":
        return cls(
            name=data["name"],
            embedding=data["embedding"],
            personalized_ear_threshold=data.get("personalized_ear_threshold", EAR_THRESHOLD),
            registration_date=data.get("registration_date"),
        )


class FaceRecognizer:

    def __init__(self, encodings_path: str = FACE_ENCODINGS_PATH):
        self._lock = threading.Lock()
        self._encodings_path = encodings_path
        self._profiles: dict[str, FaceProfile] = {}

        _model_path = os.path.join(os.path.dirname(__file__), "models", "face_landmarker.task")
        base_options = mp.tasks.BaseOptions(model_asset_path=_model_path)
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.IMAGE,
            num_faces=1,
            min_face_detection_confidence=0.5,
        )
        self._detector = mp.tasks.vision.FaceLandmarker.create_from_options(options)

        self.load_profiles()

    def _detect_face_bbox(self, frame: np.ndarray) -> Optional[tuple[int, int, int, int]]:
        fh, fw, _ = frame.shape
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        results = self._detector.detect(mp_image)
        if not results.face_landmarks or len(results.face_landmarks) == 0:
            return None

        landmarks = results.face_landmarks[0]
        xs = [lm.x * fw for lm in landmarks]
        ys = [lm.y * fh for lm in landmarks]
        x = max(int(min(xs)), 0)
        y = max(int(min(ys)), 0)
        bw = min(int(max(xs)) - x, fw - x)
        bh = min(int(max(ys)) - y, fh - y)

        if bw < 20 or bh < 20:
            return None

        return (x, y, bw, bh)

    def _extract_embedding(self, frame: np.ndarray) -> Optional[np.ndarray]:
        bbox = self._detect_face_bbox(frame)
        if bbox is None:
            return None

        x, y, bw, bh = bbox
        h, w = frame.shape[:2]

        margin_x = int(bw * 0.15)
        margin_y = int(bh * 0.15)
        x1 = max(x - margin_x, 0)
        y1 = max(y - margin_y, 0)
        x2 = min(x + bw + margin_x, w)
        y2 = min(y + bh + margin_y, h)

        face_crop = frame[y1:y2, x1:x2]
        if face_crop.size == 0:
            return None

        face_resized = cv2.resize(face_crop, _FACE_EMBED_SIZE, interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(face_resized, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        embedding_parts: list[np.ndarray] = []

        grid_sizes = [(4, 4), (8, 8)]
        n_bins = 32

        for rows, cols in grid_sizes:
            cell_h = gray.shape[0] // rows
            cell_w = gray.shape[1] // cols
            for r in range(rows):
                for c in range(cols):
                    cell = gray[r * cell_h : (r + 1) * cell_h, c * cell_w : (c + 1) * cell_w]
                    hist = cv2.calcHist([cell], [0], None, [n_bins], [0, 256]).flatten()
                    embedding_parts.append(hist)

        embedding = np.concatenate(embedding_parts).astype(np.float32)

        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding /= norm

        return embedding

    @staticmethod
    def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b))

    def register_face(
        self,
        name: str,
        frame: np.ndarray,
        ear_threshold: Optional[float] = None,
    ) -> bool:
        embedding = self._extract_embedding(frame)
        if embedding is None:
            logger.warning("register_face: no face detected for '%s'", name)
            return False

        profile = FaceProfile(
            name=name,
            embedding=embedding,
            personalized_ear_threshold=ear_threshold if ear_threshold is not None else EAR_THRESHOLD,
        )

        with self._lock:
            self._profiles[name] = profile

        self.save_profiles()
        logger.info("Registered face profile for '%s'", name)
        return True

    def identify_face(self, frame: np.ndarray) -> str:
        embedding = self._extract_embedding(frame)
        if embedding is None:
            return "unknown"

        with self._lock:
            if not self._profiles:
                return "unknown"

            best_name = "unknown"
            best_score = -1.0
            threshold = 1.0 - FACE_RECOGNITION_TOLERANCE

            for profile in self._profiles.values():
                score = self._cosine_similarity(embedding, profile.embedding)
                if score > best_score:
                    best_score = score
                    best_name = profile.name

            if best_score < threshold:
                return "unknown"

            return best_name

    def get_profile(self, name: str) -> Optional[dict]:
        with self._lock:
            profile = self._profiles.get(name)
            if profile is None:
                return None
            return {
                "name": profile.name,
                "ear_threshold": profile.personalized_ear_threshold,
                "registration_date": profile.registration_date,
            }

    def save_profiles(self) -> None:
        with self._lock:
            data = {name: p.to_dict() for name, p in self._profiles.items()}

        os.makedirs(os.path.dirname(self._encodings_path) or ".", exist_ok=True)

        try:
            with open(self._encodings_path, "wb") as f:
                pickle.dump(data, f, protocol=pickle.HIGHEST_PROTOCOL)
            logger.info("Saved %d face profile(s) to %s", len(data), self._encodings_path)
        except OSError:
            logger.exception("Failed to save face profiles")

    def load_profiles(self) -> None:
        if not os.path.isfile(self._encodings_path):
            logger.info("No saved face profiles found at %s", self._encodings_path)
            return

        try:
            with open(self._encodings_path, "rb") as f:
                data: dict = pickle.load(f)  # noqa: S301

            with self._lock:
                self._profiles = {
                    name: FaceProfile.from_dict(entry) for name, entry in data.items()
                }
            logger.info("Loaded %d face profile(s) from %s", len(data), self._encodings_path)
        except (OSError, pickle.UnpicklingError, KeyError):
            logger.exception("Failed to load face profiles")

    def delete_profile(self, name: str) -> bool:
        with self._lock:
            removed = self._profiles.pop(name, None) is not None

        if removed:
            self.save_profiles()
            logger.info("Deleted face profile for '%s'", name)
        else:
            logger.warning("delete_profile: '%s' not found", name)

        return removed

    def list_profiles(self) -> list[str]:
        with self._lock:
            return sorted(self._profiles.keys())

    def close(self) -> None:
        self._detector.close()
