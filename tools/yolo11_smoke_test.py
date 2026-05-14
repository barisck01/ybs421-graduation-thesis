#!/usr/bin/env python3
"""Small YOLO11 smoke test for local model and dataset checks."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Iterable


def _format_detections(names: dict[int, str], boxes) -> Iterable[str]:
    for box in boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        xyxy = box.xyxy[0].tolist()
        cls_name = names.get(cls_id, f"class_{cls_id}")
        yield f"{cls_name} conf={conf:.3f} box={[round(v, 1) for v in xyxy]}"


def main() -> int:
    parser = argparse.ArgumentParser(description="YOLO11 smoke test")
    parser.add_argument("--model", default="models/best.pt", help="Path to YOLO11 weights")
    parser.add_argument("--source", default="snapshots", help="Image, video, or folder source")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--save", action="store_true", help="Save annotated predictions")
    args = parser.parse_args()

    model_path = Path(args.model)
    if not model_path.exists():
        raise SystemExit(f"Model not found: {model_path}")

    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(f"ultralytics is not installed: {exc}") from exc

    model = YOLO(str(model_path))
    results = model.predict(source=args.source, conf=args.conf, save=args.save, verbose=False)
    if not results:
        print("No detections returned.")
        return 0

    names = results[0].names
    total = 0
    for result in results:
        boxes = getattr(result, "boxes", None)
        if boxes is None or len(boxes) == 0:
            continue
        for line in _format_detections(names, boxes):
            print(line)
            total += 1

    print(f"frames={len(results)} detections={total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
