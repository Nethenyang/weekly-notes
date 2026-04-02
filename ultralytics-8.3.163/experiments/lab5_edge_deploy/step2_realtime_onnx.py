"""Step 2: Build a decoupled camera->preprocess->inference->postprocess real-time pipeline."""

from __future__ import annotations

import argparse
import sys
import time
from collections import deque
from pathlib import Path

import cv2

# Ensure local repo package imports work when running this file as a script.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from onnx_detector import YOLOOnnxDetector


def parse_source(source: str):
    return int(source) if source.isdigit() else source


def parse_args():
    parser = argparse.ArgumentParser(description="Lab5 real-time ONNX inference.")
    parser.add_argument("--onnx", type=str, required=True, help="Path to ONNX model")
    parser.add_argument("--source", type=str, default="0", help="Camera index or video path")
    parser.add_argument("--imgsz", type=int, default=640, help="Input image size")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--provider", type=str, default="CPUExecutionProvider", help="ONNX Runtime provider")
    parser.add_argument("--no-view", action="store_true", help="Disable window display (headless mode)")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N frames, 0 means infinite")
    return parser.parse_args()


def main():
    args = parse_args()

    detector = YOLOOnnxDetector(
        onnx_path=args.onnx,
        imgsz=args.imgsz,
        conf_thres=args.conf,
        iou_thres=args.iou,
        providers=[args.provider],
    )

    cap = cv2.VideoCapture(parse_source(args.source))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {args.source}")

    fps_window = deque(maxlen=30)
    print("[Lab5][Step2] Running real-time inference. Press 'q' to quit.")
    frames = 0

    while True:
        ok, frame = cap.read()
        if not ok:
            break

        t0 = time.perf_counter()
        dets = detector.infer(frame)
        dt = time.perf_counter() - t0

        fps = 1.0 / max(dt, 1e-9)
        fps_window.append(fps)
        fps_smooth = sum(fps_window) / len(fps_window)
        frames += 1

        vis = detector.draw(frame, dets)
        status = f"FPS: {fps_smooth:.1f} | Dets: {len(dets)} | Input: {args.imgsz}"
        cv2.putText(vis, status, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (30, 30, 255), 2, cv2.LINE_AA)

        if args.no_view:
            print(status)
        else:
            cv2.imshow("Lab5-Edge-Deploy", vis)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

        if args.max_frames > 0 and frames >= args.max_frames:
            break

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
