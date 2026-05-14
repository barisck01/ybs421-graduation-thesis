import os
from dotenv import load_dotenv

load_dotenv()

YOLO_MODEL_PATH = os.getenv("YOLO_MODEL_PATH", "models/best.pt")
YOLO_CONFIDENCE_THRESHOLD = 0.5
YOLO_CLASSES = [
    "closed_eye",
    "open_eye",
    "yawn",
    "no_yawn",
    "phone",
    "smoking",
    "hand_face",
]

EAR_THRESHOLD = 0.25
MAR_THRESHOLD = 0.6
EAR_CONSEC_FRAMES = 15

LEFT_EYE_IDX = [362, 385, 387, 263, 373, 380]
RIGHT_EYE_IDX = [33, 160, 158, 133, 153, 144]
MOUTH_IDX = [61, 291, 39, 181, 0, 17]

CAMERA_INDEX = 0
CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 30

ALARM_SOUND_PATH = "sounds/alarm.wav"
ALARM_COOLDOWN_SECONDS = 5

YOLO_WEIGHT = 0.7
EAR_WEIGHT = 0.3

# Run YOLO every N frames (1 = every frame, 3 = every 3rd frame)
# Reduces CPU load significantly while keeping detection accurate
YOLO_SKIP_FRAMES = int(os.getenv("YOLO_SKIP_FRAMES", "5"))

# YOLO input size (smaller = faster, less accurate)
YOLO_IMG_SIZE = int(os.getenv("YOLO_IMG_SIZE", "320"))

# Device for YOLO inference: "mps" (Apple Metal GPU), "cuda", or "cpu"
# NOTE: MPS causes NMS timeouts with small YOLO models (tested 2026-03-25).
# Default to "cpu". Set YOLO_DEVICE=mps to try Metal GPU if your model works.
def _detect_device() -> str:
    device = os.getenv("YOLO_DEVICE", "").lower()
    if device:
        return device
    try:
        import torch
        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"

YOLO_DEVICE = _detect_device()
YOLO_HALF = os.getenv("YOLO_HALF", "true" if YOLO_DEVICE in ("mps", "cuda") else "false").lower() == "true"

# Use ONNX export for faster CPU inference (2-3x speedup on CPU)
YOLO_USE_ONNX = os.getenv("YOLO_USE_ONNX", "false").lower() == "true"

SEVERITY_LOW = "low"
SEVERITY_MEDIUM = "medium"
SEVERITY_HIGH = "high"

FACE_RECOGNITION_TOLERANCE = 0.6
FACE_ENCODINGS_PATH = "data/face_encodings.pkl"

SUPABASE_URL = os.getenv("SUPABASE_URL", "")
SUPABASE_KEY = os.getenv("SUPABASE_KEY", "")

STREAM_HOST = "0.0.0.0"
STREAM_PORT = 8765

DATASET_PATH = "data/drowsiness_dataset"
TRAIN_EPOCHS = 50
TRAIN_BATCH_SIZE = 16
TRAIN_IMG_SIZE = 640

DASHBOARD_HOST = "0.0.0.0"
DASHBOARD_PORT = 8765
DASHBOARD_DEBUG = False

LOG_DIR = "logs"
LOG_EVENTS = True
SNAPSHOT_DIR = os.getenv("SNAPSHOT_DIR", "snapshots")
SNAPSHOT_ON_ALERT = os.getenv("SNAPSHOT_ON_ALERT", "true").lower() == "true"

PERCLOS_WINDOW_SECONDS = 60
PERCLOS_THRESHOLD = 0.15

CALIBRATION_FRAMES = 30
CALIBRATION_RATIO = 0.75

SUPABASE_SERVICE_ROLE_KEY = os.getenv("SUPABASE_SERVICE_ROLE_KEY", "")
SUPABASE_BATCH_INTERVAL = 10

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")

HEAD_DROP_PITCH_DEG = 20.0
HEAD_DROP_DURATION_S = 2.0
DISTRACTION_YAW_DEG = 40.0

GAZE_DISTRACTION_H_DEG = 35.0
GAZE_DISTRACTION_V_DEG = 30.0
GAZE_DISTRACTION_DURATION_S = 2.0

TTS_ENABLED = False
TTS_LANGUAGE = "en"
TTS_RATE = 180
TTS_COOLDOWN_SECONDS = 10

OBD_PORT = os.getenv("OBD_PORT", "")
OBD_POLL_INTERVAL = 1.0

LANE_CAMERA_INDEX = -1
LANE_DEPARTURE_THRESHOLD = 0.3

# MediaPipe FaceLandmarker settings
# VIDEO mode enables tracking between frames (much faster than IMAGE mode)
MEDIAPIPE_RUNNING_MODE = "VIDEO"  # "IMAGE" or "VIDEO"
MEDIAPIPE_MAX_FACES = 1
MEDIAPIPE_MIN_DETECTION_CONFIDENCE = 0.4
MEDIAPIPE_MIN_PRESENCE_CONFIDENCE = 0.4
MEDIAPIPE_MIN_TRACKING_CONFIDENCE = 0.4

# ─── Deep Learning Prediction ──────────────────────────────────────
DL_MODEL_PATH = os.getenv("DL_MODEL_PATH", "")  # empty = disabled
DL_PREDICTION_HORIZON_S = float(os.getenv("DL_PREDICTION_HORIZON_S", "30"))
DL_INFERENCE_INTERVAL_S = float(os.getenv("DL_INFERENCE_INTERVAL_S", "1.0"))
DL_SEQUENCE_LENGTH = int(os.getenv("DL_SEQUENCE_LENGTH", "90"))
DL_ENSEMBLE_WEIGHT = float(os.getenv("DL_ENSEMBLE_WEIGHT", "0.7"))
DL_MIN_CONFIDENCE = float(os.getenv("DL_MIN_CONFIDENCE", "0.4"))

# ─── Prediction Alarm ──────────────────────────────────────────────
SEVERITY_PREDICTION = "prediction"
PREDICTION_ALARM_ENABLED = os.getenv("PREDICTION_ALARM_ENABLED", "true").lower() == "true"
PREDICTION_ALARM_COOLDOWN_SECONDS = float(os.getenv("PREDICTION_ALARM_COOLDOWN_S", "30"))
PREDICTION_CHIME_PATH = "sounds/prediction_chime.wav"

# ─── Training Data Collection ──────────────────────────────────────
TRAINING_DATA_ENABLED = os.getenv("TRAINING_DATA_ENABLED", "true").lower() == "true"
TRAINING_DATA_DIR = os.getenv("TRAINING_DATA_DIR", "data/training")
TRAINING_SAMPLE_INTERVAL_S = float(os.getenv("TRAINING_SAMPLE_INTERVAL_S", "5.0"))

# ─── New Feature Thresholds ───────────────────────────────────────
SEM_DETECTION_THRESHOLD = float(os.getenv("SEM_DETECTION_THRESHOLD", "0.3"))
SLOW_BLINK_DURATION_MS = float(os.getenv("SLOW_BLINK_DURATION_MS", "300"))
HRV_WINDOW_SECONDS = int(os.getenv("HRV_WINDOW_SECONDS", "120"))

# ─── Video Input ──────────────────────────────────────────────────
VIDEO_INPUT_PATH = os.getenv("VIDEO_INPUT_PATH", "")  # empty = use camera
VIDEO_LOOP = os.getenv("VIDEO_LOOP", "false").lower() == "true"
