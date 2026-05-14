from typing import Optional

import cv2
import numpy as np

from config import (
    EAR_THRESHOLD,
    MAR_THRESHOLD,
    SEVERITY_HIGH,
    SEVERITY_LOW,
    SEVERITY_MEDIUM,
)

_CLR_GREEN = (0, 200, 0)
_CLR_YELLOW = (0, 220, 255)
_CLR_ORANGE = (0, 140, 255)
_CLR_RED = (0, 0, 230)
_CLR_WHITE = (255, 255, 255)
_CLR_BLACK = (0, 0, 0)
_CLR_GRAY = (180, 180, 180)
_CLR_DARK_BG = (30, 30, 30)
_CLR_GRAPH_LINE = (0, 255, 200)
_CLR_GRAPH_THRESH = (0, 0, 200)

_FONT = cv2.FONT_HERSHEY_SIMPLEX
_FONT_SMALL = cv2.FONT_HERSHEY_PLAIN


def _severity_color(severity: Optional[str]) -> tuple[int, int, int]:
    if severity == SEVERITY_HIGH:
        return _CLR_RED
    if severity == SEVERITY_MEDIUM:
        return _CLR_ORANGE
    if severity == SEVERITY_LOW:
        return _CLR_YELLOW
    return _CLR_GREEN


def _put_text_with_bg(
    frame: np.ndarray,
    text: str,
    org: tuple[int, int],
    font_scale: float = 0.55,
    color: tuple[int, int, int] = _CLR_WHITE,
    bg_color: Optional[tuple[int, int, int]] = _CLR_DARK_BG,
    thickness: int = 1,
    padding: int = 4,
) -> None:
    (tw, th), baseline = cv2.getTextSize(text, _FONT, font_scale, thickness)
    x, y = org
    if bg_color is not None:
        cv2.rectangle(
            frame,
            (x - padding, y - th - padding),
            (x + tw + padding, y + baseline + padding),
            bg_color,
            cv2.FILLED,
        )
    cv2.putText(frame, text, (x, y), _FONT, font_scale, color, thickness, cv2.LINE_AA)


def draw_detection_overlay(frame: np.ndarray, result: dict) -> np.ndarray:
    h, w = frame.shape[:2]

    bbox = result.get("face_bbox")
    severity = result.get("severity")
    color = _severity_color(severity)

    if bbox is not None:
        bx, by, bw, bh = bbox
        cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), color, 2)

    for key in ("left_eye", "right_eye"):
        pts = result.get(key)
        if pts is not None:
            pts_arr = np.array(pts, dtype=np.int32)
            cv2.polylines(frame, [pts_arr], isClosed=True, color=_CLR_GREEN, thickness=1)

    ear = result.get("ear")
    mar = result.get("mar")
    text_y = h - 16

    if ear is not None:
        ear_color = _CLR_RED if ear < EAR_THRESHOLD else _CLR_GREEN
        _put_text_with_bg(frame, f"EAR: {ear:.2f}", (10, text_y), color=ear_color)
        text_y -= 28

    if mar is not None:
        mar_color = _CLR_RED if mar > MAR_THRESHOLD else _CLR_GREEN
        _put_text_with_bg(frame, f"MAR: {mar:.2f}", (10, text_y), color=mar_color)
        text_y -= 28

    driver = result.get("driver_name")
    if driver and driver != "unknown":
        _put_text_with_bg(frame, f"Driver: {driver}", (10, text_y), color=_CLR_WHITE)
        text_y -= 28

    if severity is not None:
        _draw_severity_bar(frame, severity)

    if result.get("drowsy"):
        _put_text_with_bg(
            frame,
            "DROWSINESS ALERT",
            (w // 2 - 100, 60),
            font_scale=0.8,
            color=_CLR_WHITE,
            bg_color=_CLR_RED,
            thickness=2,
            padding=8,
        )

    if result.get("yawning"):
        _put_text_with_bg(
            frame,
            "YAWNING",
            (w // 2 - 50, 95),
            font_scale=0.65,
            color=_CLR_YELLOW,
            bg_color=_CLR_DARK_BG,
            thickness=2,
            padding=6,
        )

    return frame


def _draw_severity_bar(frame: np.ndarray, severity: str) -> None:
    h, w = frame.shape[:2]
    bar_w, bar_h = 120, 20
    x1 = w - bar_w - 10
    y1 = h - bar_h - 10

    cv2.rectangle(frame, (x1, y1), (x1 + bar_w, y1 + bar_h), _CLR_DARK_BG, cv2.FILLED)

    fill_map = {SEVERITY_LOW: 0.33, SEVERITY_MEDIUM: 0.66, SEVERITY_HIGH: 1.0}
    fill = fill_map.get(severity, 0.0)
    color = _severity_color(severity)
    fill_w = int(bar_w * fill)
    cv2.rectangle(frame, (x1, y1), (x1 + fill_w, y1 + bar_h), color, cv2.FILLED)

    cv2.putText(
        frame,
        severity.upper(),
        (x1 + 4, y1 + bar_h - 5),
        _FONT_SMALL,
        1.0,
        _CLR_WHITE,
        1,
        cv2.LINE_AA,
    )


def draw_status_bar(
    frame: np.ndarray,
    status_text: str,
    color: tuple[int, int, int] = _CLR_GREEN,
) -> np.ndarray:
    h, w = frame.shape[:2]
    bar_height = 32

    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, bar_height), color, cv2.FILLED)
    cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, dst=frame)

    cv2.putText(
        frame,
        status_text,
        (10, bar_height - 10),
        _FONT,
        0.55,
        _CLR_WHITE,
        1,
        cv2.LINE_AA,
    )
    return frame


def draw_fps(frame: np.ndarray, fps: float) -> np.ndarray:
    text = f"FPS: {fps:.1f}"
    w = frame.shape[1]
    _put_text_with_bg(
        frame,
        text,
        (w - 110, 22),
        font_scale=0.5,
        color=_CLR_GREEN if fps >= 15 else _CLR_YELLOW,
    )
    return frame


def draw_ear_graph(
    frame: np.ndarray,
    ear_history: list[float],
    x: int = 10,
    y: int = 80,
    w: int = 200,
    h: int = 80,
) -> np.ndarray:
    if len(ear_history) < 2:
        return frame

    overlay = frame.copy()
    cv2.rectangle(overlay, (x, y), (x + w, y + h), _CLR_DARK_BG, cv2.FILLED)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, dst=frame)

    cv2.rectangle(frame, (x, y), (x + w, y + h), _CLR_GRAY, 1)

    ear_min = 0.0
    ear_max = 0.5
    values = ear_history[-w:]

    n = len(values)
    step = w / max(n - 1, 1)

    def _to_px(i: int, val: float) -> tuple[int, int]:
        px_x = x + int(i * step)
        clamped = max(ear_min, min(val, ear_max))
        ratio = (clamped - ear_min) / (ear_max - ear_min)
        px_y = y + h - int(ratio * h)
        return (px_x, px_y)

    thresh_y = _to_px(0, EAR_THRESHOLD)[1]
    cv2.line(frame, (x, thresh_y), (x + w, thresh_y), _CLR_GRAPH_THRESH, 1, cv2.LINE_AA)
    cv2.putText(frame, "THR", (x + w + 3, thresh_y + 4), _FONT_SMALL, 0.8, _CLR_GRAPH_THRESH, 1)

    points = [_to_px(i, v) for i, v in enumerate(values)]
    for i in range(len(points) - 1):
        cv2.line(frame, points[i], points[i + 1], _CLR_GRAPH_LINE, 1, cv2.LINE_AA)

    cv2.putText(frame, "EAR", (x + 4, y + 14), _FONT_SMALL, 0.9, _CLR_WHITE, 1)

    return frame


def resize_for_stream(frame: np.ndarray, max_width: int = 640) -> np.ndarray:
    h, w = frame.shape[:2]
    if w <= max_width:
        return frame

    scale = max_width / w
    new_w = max_width
    new_h = int(h * scale)
    return cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
