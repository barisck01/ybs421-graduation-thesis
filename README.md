# Real-Time Driver Drowsiness Detection System

Local-first computer vision system that monitors a driver's face from a single webcam
and warns them before a micro-sleep event. Combines MediaPipe Face Landmarker for
geometric features (EAR, MAR, head pose, gaze), a YOLO11 detector for distraction
cues (closed eye, yawn, phone, smoking, hand-on-face), and a small temporal model
for pre-drowsiness prediction. Runs fully on-device - no cloud dependency required.

This repository is the system component of my undergraduate graduation thesis for the
Management Information Systems department (YBS421) at Piri Reis University.

- **Student:** Baris Cem Karakas
- **Student no:** 20220305065
- **Advisor:** Prof. Dr. Batuhan Kocaoglu
- **Course:** YBS421 - Graduation Thesis

## What it does

When you sit in front of the camera, the system continuously measures:

- **Eye Aspect Ratio (EAR)** from MediaPipe landmarks for blink and eye-closure detection.
- **Mouth Aspect Ratio (MAR)** for yawning.
- **PERCLOS** (percentage of time eyes are at least 80% closed over a 60-second window).
- **Head pose** (pitch, yaw, roll) for head-drop and head-turn distraction.
- **Gaze direction** for off-road glance detection.
- **Heart rate (rPPG)** and HRV indices recovered from the face's skin pixels.
- **YOLO11 detections** for phone use, smoking, and hand-on-face gestures.

A risk-fusion module combines these signals into a single drowsiness probability,
and a three-tier alarm system (LOW chime, MEDIUM siren, HIGH siren + voice alert)
plays when the driver is at risk.

A small Flask-based dashboard runs on `http://localhost:8765` so the driver or a
passenger can see live metrics, snapshots, and session statistics.

## Quick start

This repo contains only source code. Model weights and large media are not committed.

### 1. Clone and install

```bash
git clone https://github.com/barisck01/ybs421-graduation-thesis.git
cd ybs421-graduation-thesis
python3.11 -m venv venv
source venv/bin/activate         # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Download required model files

You need two model files in the `models/` directory:

- `models/best.pt` - YOLO11 weights trained on the seven-class driver dataset
  (`closed_eye`, `open_eye`, `yawn`, `no_yawn`, `phone`, `smoking`, `hand_face`).
  Train one yourself with `yolo detect train model=yolo11n.pt data=data/drowsiness_yolo11.yaml`,
  or place your own compatible weights at this path.
- `models/face_landmarker.task` - MediaPipe Face Landmarker model bundle.
  Download from <https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task>.

### 3. Run

```bash
python main.py
```

Then open <http://localhost:8765> in your browser to see the live dashboard.
A camera window also opens; press `q` to quit, `c` to cycle cameras, `d` for debug overlay, `a` to toggle the alarm.

### Command-line flags

```text
--camera N            camera index (default 0)
--no-alarm            disable the alarm sound
--no-dashboard        skip the Flask dashboard
--port N              dashboard port (default 8765)
--yolo-model PATH     custom YOLO weights path
--debug               show EAR/MAR overlay
--video PATH          run on a video file instead of a webcam
--video-loop          loop the video file
```

## Architecture

```text
+----------------+   +------------------+   +------------------+
|  Webcam frame  |-->| Threaded capture |-->| Frame processor  |
+----------------+   +------------------+   +--------+---------+
                                                     |
                  +----------------------------------+----------------------------------+
                  |                                  |                                  |
        +---------v---------+              +---------v---------+              +---------v---------+
        | MediaPipe Face    |              | YOLO11 detector   |              | rPPG/HRV stack    |
        | Landmarker (468)  |              | (every 5 frames)  |              | (60s buffer)      |
        +---------+---------+              +---------+---------+              +---------+---------+
                  |                                  |                                  |
                  v                                  v                                  v
              EAR, MAR,                         class boxes:                       heart rate,
              head pose,                        closed_eye/yawn/                   RMSSD,
              gaze, blinks                      phone/smoking/...                  LF-HF ratio
                  |                                  |                                  |
                  +-------------+--------------------+-------------+--------------------+
                                                  |
                                          +-------v--------+
                                          | Risk fusion +  |
                                          | severity tier  |
                                          +-------+--------+
                                                  |
                                          +-------v--------+
                                          | Alarm + voice  |
                                          | TTS + Flask    |
                                          | dashboard      |
                                          +----------------+
```

## Project layout

```text
.
- main.py                 entry point, owns the camera loop
- detector.py             DrowsinessDetector: fuses all signals
- dashboard.py            Flask dashboard (live MJPEG + stats)
- alarm.py                severity-tiered alarms + TTS
- face_recognizer.py      optional per-driver thresholds
- llm_service.py          optional OpenRouter post-session reports
- supabase_client.py      optional cloud sync (events, alerts, artifacts)
- config.py               all thresholds and tunables
- utils/                  21 feature-extractor modules
- migrations-recovered/   Supabase schema (7 tables, RLS)
- scripts/train_tcn.py    train the temporal pre-drowsiness model
- tools/                  smoke tests
- tests/                  pytest + sample test videos
- templates/index.html    dashboard HTML
- data/drowsiness_yolo11.yaml
- sounds/                 alarm + prediction chime
- requirements.txt
```

## Optional environment variables

Create a `.env` in the project root to opt in to cloud sync or the LLM report module.
All keys are optional - the system runs fully offline without them.

```text
SUPABASE_URL=...
SUPABASE_KEY=...
SUPABASE_SERVICE_ROLE_KEY=...
OPENROUTER_API_KEY=...
YOLO_MODEL_PATH=models/best.pt
YOLO_DEVICE=cpu                    # cpu | cuda | mps
YOLO_SKIP_FRAMES=5
DL_MODEL_PATH=models/drowsiness_tcn.onnx
PREDICTION_ALARM_ENABLED=true
TTS_ENABLED=false
```

## License

This project is released under the MIT License (see LICENSE). It is provided as
academic work for the YBS421 Graduation Thesis at Piri Reis University and is not
warranted for production use in a vehicle.
