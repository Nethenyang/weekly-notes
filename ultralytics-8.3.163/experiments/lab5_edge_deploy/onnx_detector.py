"""Lightweight YOLO ONNX detector used by Lab 5 scripts."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import cv2
import numpy as np
import onnxruntime as ort

from ultralytics.nn.autobackend import default_class_names


@dataclass
class Detection:
    """Single detection record in original image coordinates."""

    box_xyxy: Tuple[int, int, int, int]
    score: float
    class_id: int


class YOLOOnnxDetector:
    """ONNX Runtime detector with decoupled preprocess/infer/postprocess pipeline."""

    def __init__(
        self,
        onnx_path: str | Path,
        imgsz: int = 640,
        conf_thres: float = 0.25,
        iou_thres: float = 0.45,
        providers: Sequence[str] | None = None,
        class_yaml: str = "coco.yaml",
    ) -> None:
        self.onnx_path = str(onnx_path)
        self.imgsz = int(imgsz)
        self.conf_thres = float(conf_thres)
        self.iou_thres = float(iou_thres)
        self.providers = list(providers) if providers else ["CPUExecutionProvider"]

        self.session = ort.InferenceSession(self.onnx_path, providers=self.providers)
        self.input_name = self.session.get_inputs()[0].name
        self.input_shape = self.session.get_inputs()[0].shape

        h = self.input_shape[2]
        w = self.input_shape[3]
        self.in_h = int(self.imgsz if isinstance(h, str) else h)
        self.in_w = int(self.imgsz if isinstance(w, str) else w)
        self.names = default_class_names(class_yaml)

    @staticmethod
    def _letterbox(image: np.ndarray, new_shape: Tuple[int, int], color: Tuple[int, int, int] = (114, 114, 114)):
        """Resize image with unchanged aspect ratio and padding."""
        shape = image.shape[:2]  # (h, w)
        r = min(new_shape[0] / shape[0], new_shape[1] / shape[1])
        new_unpad = (int(round(shape[1] * r)), int(round(shape[0] * r)))

        dw = new_shape[1] - new_unpad[0]
        dh = new_shape[0] - new_unpad[1]
        dw /= 2
        dh /= 2

        if shape[::-1] != new_unpad:
            image = cv2.resize(image, new_unpad, interpolation=cv2.INTER_LINEAR)

        top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
        left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
        image = cv2.copyMakeBorder(image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
        return image, r, (left, top)

    def preprocess(self, frame_bgr: np.ndarray):
        """Convert BGR HWC frame to normalized BCHW float32 tensor."""
        image = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        image, ratio, pad = self._letterbox(image, (self.in_h, self.in_w))
        tensor = image.astype(np.float32) / 255.0
        tensor = np.transpose(tensor, (2, 0, 1))[None]  # BCHW
        return tensor, ratio, pad

    def _decode_outputs(
        self,
        output0: np.ndarray,
        ratio: float,
        pad: Tuple[int, int],
        image_shape: Tuple[int, int],
    ) -> List[Detection]:
        """Decode YOLO detection head output and apply NMS."""
        # Expected raw output for YOLO detect head: (1, C, N) or (1, N, C)
        pred = np.squeeze(output0)
        if pred.ndim != 2:
            return []

        if pred.shape[0] < pred.shape[1]:
            pred = pred.T  # N x C

        if pred.shape[1] < 6:
            return []

        boxes_xywh = pred[:, :4]
        cls_scores = pred[:, 4:]

        class_ids = np.argmax(cls_scores, axis=1)
        scores = cls_scores[np.arange(len(class_ids)), class_ids]

        mask = scores >= self.conf_thres
        if not np.any(mask):
            return []

        boxes_xywh = boxes_xywh[mask]
        scores = scores[mask]
        class_ids = class_ids[mask]

        # Map from letterboxed input back to original image
        boxes = []
        h0, w0 = image_shape
        for x, y, w, h in boxes_xywh:
            x -= pad[0]
            y -= pad[1]
            x /= ratio
            y /= ratio
            w /= ratio
            h /= ratio

            x1 = max(0, int(x - w / 2))
            y1 = max(0, int(y - h / 2))
            x2 = min(w0 - 1, int(x + w / 2))
            y2 = min(h0 - 1, int(y + h / 2))
            boxes.append([x1, y1, max(0, x2 - x1), max(0, y2 - y1)])

        indices = cv2.dnn.NMSBoxes(boxes, scores.tolist(), self.conf_thres, self.iou_thres)
        if indices is None or len(indices) == 0:
            return []

        indices = np.array(indices).reshape(-1)
        dets: List[Detection] = []
        for i in indices:
            x, y, w, h = boxes[int(i)]
            dets.append(
                Detection(
                    box_xyxy=(x, y, x + w, y + h),
                    score=float(scores[int(i)]),
                    class_id=int(class_ids[int(i)]),
                )
            )
        return dets

    def infer(self, frame_bgr: np.ndarray) -> List[Detection]:
        """Run one-frame inference and return final detections."""
        tensor, ratio, pad = self.preprocess(frame_bgr)
        outputs = self.session.run(None, {self.input_name: tensor})
        return self._decode_outputs(outputs[0], ratio, pad, frame_bgr.shape[:2])

    def draw(self, frame_bgr: np.ndarray, detections: List[Detection]) -> np.ndarray:
        """Render detections in-place for visualization."""
        for det in detections:
            x1, y1, x2, y2 = det.box_xyxy
            label = self.names.get(det.class_id, str(det.class_id))
            cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 220, 0), 2)
            cv2.putText(
                frame_bgr,
                f"{label} {det.score:.2f}",
                (x1, max(20, y1 - 6)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 220, 0),
                2,
                cv2.LINE_AA,
            )
        return frame_bgr
