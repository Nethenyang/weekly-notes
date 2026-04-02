"""Minimal webcam detection demo using YOLO11s."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import cv2

# Ensure local repo package imports work when running this file as a script.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Minimal YOLO11s webcam detector")
    parser.add_argument("--source", type=str, default="0", help="Camera index or video path")
    parser.add_argument("--imgsz", type=int, default=640, help="Inference image size")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--weights", type=str, default="", help="Optional path to .pt model")
    return parser.parse_args()


def parse_source(source: str):
    return int(source) if source.isdigit() else source


def main():
    args = parse_args()

    weights = Path(args.weights) if args.weights else (ROOT / "yolo11s.pt")
    if not weights.exists():
        raise FileNotFoundError(f"Model file not found: {weights}")

    model = YOLO(str(weights))

    cap = cv2.VideoCapture(parse_source(args.source))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {args.source}")

    print("Running YOLO11s webcam detection. Press 'q' to quit.")
    last_classes = None

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Failed to read frame. Exiting.")
            break

        result = model(frame, imgsz=args.imgsz, conf=args.conf, verbose=False)[0]

        class_names = []
        if result.boxes is not None and result.boxes.cls is not None and len(result.boxes.cls) > 0:
            class_ids = result.boxes.cls.int().tolist()
            class_names = sorted({model.names[i] for i in class_ids})

        current = ", ".join(class_names) if class_names else "none"
        if current != last_classes:
            print(f"Detected classes: {current}")
            last_classes = current

        vis = result.plot()
        cv2.imshow("YOLO11s Camera", vis)

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
