"""Step 1: Export YOLO .pt weights to ONNX for lightweight edge deployment."""

from __future__ import annotations

import argparse
import shutil
import sys
from pathlib import Path

# Ensure local repo package imports work when running this file as a script.
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ultralytics import YOLO


def parse_args():
    parser = argparse.ArgumentParser(description="Export YOLO model to ONNX.")
    parser.add_argument("--weights", type=str, default="yolov8s.pt", help="Path to .pt weights")
    parser.add_argument("--imgsz", type=int, default=640, help="Export image size")
    parser.add_argument("--opset", type=int, default=18, help="ONNX opset")
    parser.add_argument("--device", type=str, default="cpu", help="Export device")
    parser.add_argument("--dynamic", action="store_true", help="Export dynamic-shape ONNX")
    parser.add_argument("--simplify", action="store_true", help="Apply ONNX simplify")
    parser.add_argument("--outdir", type=str, default="experiments/lab5_edge_deploy/models", help="Output dir")
    return parser.parse_args()


def main():
    args = parse_args()
    weights = Path(args.weights)
    if not weights.exists():
        raise FileNotFoundError(f"weights not found: {weights}")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    print(f"[Lab5][Step1] Exporting {weights} to ONNX ...")
    model = YOLO(str(weights))
    exported = model.export(
        format="onnx",
        imgsz=args.imgsz,
        opset=args.opset,
        dynamic=args.dynamic,
        simplify=args.simplify,
        device=args.device,
    )

    exported_path = Path(str(exported))
    if not exported_path.exists():
        raise FileNotFoundError(f"Export reported success but file missing: {exported_path}")

    target = outdir / f"{weights.stem}_{args.imgsz}.onnx"
    if exported_path.resolve() != target.resolve():
        shutil.copy2(exported_path, target)
    print(f"[Lab5][Step1] ONNX ready: {target}")


if __name__ == "__main__":
    main()
