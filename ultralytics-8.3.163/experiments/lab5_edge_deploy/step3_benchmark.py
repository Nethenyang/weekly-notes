"""Step 3: Benchmark FPS at 640 and 320, plus small-object boundary indicator."""

from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path
from statistics import mean

import cv2

# Ensure local repo package imports work when running this file as a script.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from onnx_detector import YOLOOnnxDetector


def parse_source(source: str):
    return int(source) if source.isdigit() else source


def parse_args():
    parser = argparse.ArgumentParser(description="Lab5 benchmark at 640/320.")
    parser.add_argument("--onnx", type=str, required=True, help="Path to ONNX model")
    parser.add_argument("--source", type=str, default="0", help="Camera index or video path")
    parser.add_argument("--conf", type=float, default=0.25, help="Confidence threshold")
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--provider", type=str, default="CPUExecutionProvider", help="ONNX Runtime provider")
    parser.add_argument("--frames", type=int, default=180, help="Frames per resolution")
    parser.add_argument("--out", type=str, default="experiments/lab5_edge_deploy/benchmark_results.csv", help="CSV output")
    return parser.parse_args()


def run_one_resolution(onnx: str, source, imgsz: int, conf: float, iou: float, provider: str, frames: int):
    detector = YOLOOnnxDetector(
        onnx_path=onnx,
        imgsz=imgsz,
        conf_thres=conf,
        iou_thres=iou,
        providers=[provider],
    )

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open source: {source}")

    per_frame_ms = []
    det_counts = []
    small_obj_counts = []

    # Small object indicator: box area ratio < 1% of frame
    for _ in range(frames):
        ok, frame = cap.read()
        if not ok:
            break

        t0 = time.perf_counter()
        dets = detector.infer(frame)
        dt_ms = (time.perf_counter() - t0) * 1000.0

        h, w = frame.shape[:2]
        frame_area = float(h * w)
        small = 0
        for d in dets:
            x1, y1, x2, y2 = d.box_xyxy
            area = max(0, x2 - x1) * max(0, y2 - y1)
            if area / max(frame_area, 1.0) < 0.01:
                small += 1

        per_frame_ms.append(dt_ms)
        det_counts.append(len(dets))
        small_obj_counts.append(small)

    cap.release()

    if not per_frame_ms:
        raise RuntimeError("No frames processed during benchmark.")

    avg_ms = mean(per_frame_ms)
    avg_fps = 1000.0 / avg_ms
    return {
        "imgsz": imgsz,
        "avg_infer_ms": round(avg_ms, 3),
        "avg_fps": round(avg_fps, 2),
        "avg_det_count": round(mean(det_counts), 3),
        "avg_small_obj_count": round(mean(small_obj_counts), 3),
        "frames": len(per_frame_ms),
    }


def main():
    args = parse_args()
    source = parse_source(args.source)

    results = []
    for imgsz in (640, 320):
        print(f"[Lab5][Step3] Benchmarking imgsz={imgsz} ...")
        row = run_one_resolution(
            onnx=args.onnx,
            source=source,
            imgsz=imgsz,
            conf=args.conf,
            iou=args.iou,
            provider=args.provider,
            frames=args.frames,
        )
        results.append(row)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["imgsz", "avg_infer_ms", "avg_fps", "avg_det_count", "avg_small_obj_count", "frames"],
        )
        writer.writeheader()
        writer.writerows(results)

    print("\n[Lab5][Step3] Benchmark done.")
    for row in results:
        print(row)
    print(f"[Lab5][Step3] CSV saved: {out_path}")

    # Simple boundary hint for report writing
    r640 = next(r for r in results if r["imgsz"] == 640)
    r320 = next(r for r in results if r["imgsz"] == 320)
    print("\n[Lab5][Boundary Hint]")
    print(
        f"FPS gain (320 vs 640): {r320['avg_fps'] / max(r640['avg_fps'], 1e-9):.2f}x, "
        f"small-object indicator drop: {r640['avg_small_obj_count'] - r320['avg_small_obj_count']:.3f}"
    )


if __name__ == "__main__":
    main()
