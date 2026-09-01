"""
detection/detector.py
---------------------
YOLOv8-based object detector.  Wraps the Ultralytics YOLO model and exposes
a clean, pipeline-friendly interface so the rest of the system never touches
the raw Ultralytics API directly.

Design decisions:
  - Returns a list of Detection dataclasses so downstream modules are
    decoupled from ultralytics internals.
  - Supports device selection (cpu / cuda / mps) from config.
  - Class filtering lets us limit detection to relevant objects
    (e.g., only people) to reduce false-positive anomaly events.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class Detection:
    """A single object detection result for one frame."""
    class_id: int           # COCO class index
    class_name: str         # human-readable label
    confidence: float       # 0.0 – 1.0
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2) in pixels
    # Bounding-box centre — computed automatically
    center: Tuple[int, int] = field(init=False)

    def __post_init__(self) -> None:
        x1, y1, x2, y2 = self.bbox
        self.center = ((x1 + x2) // 2, (y1 + y2) // 2)

    @property
    def width(self) -> int:
        return self.bbox[2] - self.bbox[0]

    @property
    def height(self) -> int:
        return self.bbox[3] - self.bbox[1]

    @property
    def area(self) -> int:
        return self.width * self.height


# ---------------------------------------------------------------------------
# Detector
# ---------------------------------------------------------------------------

class ObjectDetector:
    """
    Wraps YOLOv8 for object detection.

    Parameters
    ----------
    model_path   : Path or str to a .pt weights file, or a model name like
                   'yolov8n.pt' (downloaded automatically on first use).
    confidence   : Minimum detection confidence (default 0.4).
    iou_threshold: NMS IoU threshold (default 0.45).
    device       : Inference device — 'cpu', 'cuda', 'mps', or '' (auto).
    allowed_classes: Optional list of COCO class IDs to keep.
                   None means keep all classes.
                   Example: [0] keeps only 'person'.
    """

    # COCO class names (80 classes) — used for labelling when model metadata
    # is unavailable.
    COCO_NAMES: List[str] = [
        "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
        "truck", "boat", "traffic light", "fire hydrant", "stop sign",
        "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
        "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
        "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
        "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
        "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
        "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
        "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
        "couch", "potted plant", "bed", "dining table", "toilet", "tv",
        "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
        "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
        "scissors", "teddy bear", "hair drier", "toothbrush",
    ]

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        confidence: float = 0.40,
        iou_threshold: float = 0.45,
        device: str = "",
        allowed_classes: Optional[List[int]] = None,
    ) -> None:
        logger.info("Loading YOLO model from '%s' …", model_path)
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.iou_threshold = iou_threshold
        self.device = device or ("cuda" if self._cuda_available() else "cpu")
        self.allowed_classes = allowed_classes  # None = no filter

        logger.info(
            "Detector ready | model=%s  device=%s  conf=%.2f  classes=%s",
            model_path, self.device, confidence,
            "all" if allowed_classes is None else allowed_classes,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Run inference on a single BGR frame (as returned by cv2.VideoCapture).

        Returns a list of Detection objects (may be empty).
        """
        if frame is None or frame.size == 0:
            return []

        results = self.model.predict(
            source=frame,
            conf=self.confidence,
            iou=self.iou_threshold,
            device=self.device,
            verbose=False,       # suppress per-frame console spam
            classes=self.allowed_classes,
        )

        detections: List[Detection] = []
        for result in results:
            boxes = result.boxes
            if boxes is None:
                continue
            for box in boxes:
                cls_id = int(box.cls[0])
                cls_name = (
                    result.names.get(cls_id)
                    or (self.COCO_NAMES[cls_id] if cls_id < len(self.COCO_NAMES) else str(cls_id))
                )
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

                detections.append(
                    Detection(
                        class_id=cls_id,
                        class_name=cls_name,
                        confidence=conf,
                        bbox=(x1, y1, x2, y2),
                    )
                )

        return detections

    # ------------------------------------------------------------------
    # Visualisation helpers
    # ------------------------------------------------------------------

    @staticmethod
    def draw_detections(
        frame: np.ndarray,
        detections: List[Detection],
        color: Tuple[int, int, int] = (0, 255, 0),
        thickness: int = 2,
        font_scale: float = 0.55,
    ) -> np.ndarray:
        """
        Draw bounding boxes and labels onto a copy of `frame`.
        Returns the annotated frame; the original is NOT modified.
        """
        annotated = frame.copy()
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            label = f"{det.class_name} {det.confidence:.0%}"

            # Box
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, thickness)

            # Label background
            (tw, th), baseline = cv2.getTextSize(
                label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness
            )
            cv2.rectangle(
                annotated,
                (x1, y1 - th - baseline - 4),
                (x1 + tw + 2, y1),
                color,
                cv2.FILLED,
            )
            cv2.putText(
                annotated, label,
                (x1 + 1, y1 - baseline - 2),
                cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                (0, 0, 0), thickness - 1, cv2.LINE_AA,
            )

        return annotated

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _cuda_available() -> bool:
        try:
            import torch
            return torch.cuda.is_available()
        except ImportError:
            return False
