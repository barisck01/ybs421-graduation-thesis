#!/usr/bin/env python3
"""Generate a synthetic test video with a face for drowsiness detection testing.

Creates a ~30 second video with 3 phases:
  1. Alert phase (0-10s): Eyes open, normal behavior
  2. Pre-drowsy phase (10-20s): Increasing blink frequency, yawning
  3. Drowsy phase (20-30s): Eyes closing, head dropping

This uses a real-looking face image drawn with OpenCV primitives
plus MediaPipe-compatible face proportions so the detection pipeline
can process it meaningfully.
"""

import os
import sys
import math

import cv2
import numpy as np


def draw_face(
    frame: np.ndarray,
    cx: int,
    cy: int,
    ear: float = 0.35,
    mar: float = 0.1,
    head_pitch: float = 0.0,
    head_yaw: float = 0.0,
) -> np.ndarray:
    """Draw a simple but recognizable face on the frame.

    Parameters
    ----------
    frame : numpy array (BGR)
    cx, cy : face center
    ear : eye aspect ratio proxy (0=closed, 0.35=open)
    mar : mouth aspect ratio proxy (0=closed, 0.7=yawn)
    head_pitch : degrees, positive = looking down
    head_yaw : degrees, positive = looking right
    """
    # Face oval
    face_w = 120
    face_h = 150
    pitch_offset = int(head_pitch * 1.5)
    yaw_offset = int(head_yaw * 1.0)
    fcx = cx + yaw_offset
    fcy = cy + pitch_offset

    # Skin color
    skin = (180, 200, 230)  # BGR light skin tone
    cv2.ellipse(frame, (fcx, fcy), (face_w, face_h), 0, 0, 360, skin, -1)
    cv2.ellipse(frame, (fcx, fcy), (face_w, face_h), 0, 0, 360, (120, 140, 160), 2)

    # Eyes
    eye_y = fcy - 25 + pitch_offset // 2
    left_eye_x = fcx - 45 + yaw_offset // 3
    right_eye_x = fcx + 45 + yaw_offset // 3

    eye_w = 22
    eye_h_open = max(int(ear * 40), 1)  # proportional to EAR
    eye_h = max(eye_h_open, 2)

    # Eye whites
    cv2.ellipse(frame, (left_eye_x, eye_y), (eye_w, eye_h), 0, 0, 360, (255, 255, 255), -1)
    cv2.ellipse(frame, (right_eye_x, eye_y), (eye_w, eye_h), 0, 0, 360, (255, 255, 255), -1)

    # Iris (only visible when eyes are open enough)
    if eye_h > 4:
        iris_r = min(eye_h - 2, 10)
        cv2.circle(frame, (left_eye_x, eye_y), iris_r, (80, 60, 30), -1)
        cv2.circle(frame, (right_eye_x, eye_y), iris_r, (80, 60, 30), -1)
        # Pupil
        pupil_r = max(iris_r // 2, 2)
        cv2.circle(frame, (left_eye_x, eye_y), pupil_r, (0, 0, 0), -1)
        cv2.circle(frame, (right_eye_x, eye_y), pupil_r, (0, 0, 0), -1)

    # Eyebrows
    brow_y = eye_y - eye_h - 10
    cv2.line(frame, (left_eye_x - 25, brow_y), (left_eye_x + 25, brow_y - 3), (80, 60, 40), 3)
    cv2.line(frame, (right_eye_x - 25, brow_y - 3), (right_eye_x + 25, brow_y), (80, 60, 40), 3)

    # Nose
    nose_y = fcy + 15 + pitch_offset // 3
    pts = np.array([
        [fcx - 8, nose_y],
        [fcx, nose_y + 12],
        [fcx + 8, nose_y],
    ], np.int32)
    cv2.polylines(frame, [pts], False, (140, 120, 100), 2)

    # Mouth
    mouth_y = fcy + 50 + pitch_offset // 2
    mouth_w = 30
    mouth_h = max(int(mar * 30), 2)

    if mar > 0.3:
        # Yawning - open mouth
        cv2.ellipse(frame, (fcx, mouth_y), (mouth_w, mouth_h), 0, 0, 360, (80, 80, 120), -1)
        cv2.ellipse(frame, (fcx, mouth_y), (mouth_w, mouth_h), 0, 0, 360, (100, 80, 80), 2)
    else:
        # Closed/slightly open mouth
        cv2.ellipse(frame, (fcx, mouth_y), (mouth_w, mouth_h), 0, 0, 180, (120, 100, 100), 2)

    # Ears (simple)
    cv2.ellipse(frame, (fcx - face_w - 5, fcy), (12, 25), 0, 0, 360, skin, -1)
    cv2.ellipse(frame, (fcx + face_w + 5, fcy), (12, 25), 0, 0, 360, skin, -1)

    return frame


def generate_test_video(
    output_path: str = "tests/test_drowsy_driver.mp4",
    fps: int = 30,
    duration_s: int = 30,
    width: int = 640,
    height: int = 480,
) -> str:
    """Generate a test video with alert → pre-drowsy → drowsy phases."""
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    if not writer.isOpened():
        print(f"ERROR: Cannot create video writer for {output_path}")
        sys.exit(1)

    total_frames = fps * duration_s
    cx, cy = width // 2, height // 2

    print(f"Generating {duration_s}s test video at {fps}fps ({total_frames} frames)...")
    print(f"  Phase 1 (0-10s):  Alert - eyes open, normal")
    print(f"  Phase 2 (10-20s): Pre-drowsy - blinks increase, yawning")
    print(f"  Phase 3 (20-30s): Drowsy - eyes closing, head dropping")

    for i in range(total_frames):
        t = i / fps  # time in seconds
        phase = t / duration_s  # 0.0 to 1.0

        frame = np.full((height, width, 3), (60, 50, 40), dtype=np.uint8)

        # Add some dashboard/interior background
        cv2.rectangle(frame, (0, height - 60), (width, height), (30, 30, 30), -1)
        cv2.putText(frame, "DASHBOARD", (width // 2 - 60, height - 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (80, 80, 80), 1)

        # Phase parameters
        if t < 10:
            # Phase 1: Alert
            ear = 0.32 + 0.03 * math.sin(t * 2)  # slight natural variation
            mar = 0.05
            pitch = 2 * math.sin(t * 0.5)  # subtle head movement
            yaw = 3 * math.sin(t * 0.3)

            # Normal blinks (every ~4 seconds, 150ms duration)
            blink_cycle = t % 4.0
            if 0 < blink_cycle < 0.15:
                ear = 0.05

            phase_label = "ALERT"
            phase_color = (0, 200, 0)

        elif t < 20:
            # Phase 2: Pre-drowsy (gradual transition)
            progress = (t - 10) / 10  # 0 to 1 within this phase

            # EAR gradually decreases, more frequent blinks
            base_ear = 0.30 - 0.05 * progress
            ear = base_ear + 0.02 * math.sin(t * 1.5)

            # More frequent blinks (every ~2s), getting slower
            blink_interval = 3.0 - 1.5 * progress  # 3s -> 1.5s
            blink_duration = 0.15 + 0.25 * progress  # 150ms -> 400ms (slow blinks!)
            blink_cycle = t % blink_interval
            if 0 < blink_cycle < blink_duration:
                ear = 0.05 + 0.05 * (blink_cycle / blink_duration)  # slow closing

            # Occasional yawning
            yawn_cycle = (t - 10) % 7
            if 2 < yawn_cycle < 4:
                mar = 0.5 + 0.2 * math.sin((yawn_cycle - 2) * math.pi / 2)
            else:
                mar = 0.08

            # Head starting to drift
            pitch = 3 + 5 * progress + 2 * math.sin(t * 0.4)
            yaw = 3 * math.sin(t * 0.2) * (1 - 0.5 * progress)

            phase_label = "PRE-DROWSY"
            phase_color = (0, 200, 255)

        else:
            # Phase 3: Drowsy
            progress = (t - 20) / 10  # 0 to 1

            # Eyes mostly closed
            base_ear = 0.20 - 0.15 * progress
            ear = max(base_ear + 0.03 * math.sin(t * 0.8), 0.02)

            # Brief eye openings (micro-awakenings)
            if 22 < t < 22.5 or 26 < t < 26.3:
                ear = 0.25

            # Head dropping significantly
            pitch = 10 + 12 * progress + 3 * math.sin(t * 0.3)

            # Occasional yawning
            if 23 < t < 25:
                mar = 0.6
            else:
                mar = 0.1

            yaw = 2 * math.sin(t * 0.15)

            phase_label = "DROWSY"
            phase_color = (0, 0, 255)

        # Draw face
        draw_face(frame, cx, cy, ear=ear, mar=mar, head_pitch=pitch, head_yaw=yaw)

        # Phase label overlay
        cv2.putText(frame, f"Phase: {phase_label}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, phase_color, 2)
        cv2.putText(frame, f"t={t:.1f}s  EAR={ear:.2f}  MAR={mar:.2f}  Pitch={pitch:.1f}",
                    (10, height - 70),
                    cv2.FONT_HERSHEY_PLAIN, 1.2, (200, 200, 200), 1)

        writer.write(frame)

    writer.release()
    file_size = os.path.getsize(output_path) / (1024 * 1024)
    print(f"\nVideo saved: {output_path} ({file_size:.1f} MB, {total_frames} frames)")
    return output_path


if __name__ == "__main__":
    output = sys.argv[1] if len(sys.argv) > 1 else "tests/test_drowsy_driver.mp4"
    generate_test_video(output)
