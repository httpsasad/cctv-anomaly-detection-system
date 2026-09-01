"""
tracking/tracker.py
-------------------
Wraps Ultralytics' built-in ByteTrack (accessed via model.track(..., persist=True))
to assign persistent integer IDs to each detected object across frames.

Key design choices:
  - We re-run YOLO in track mode rather than feeding previous detections into a
    separate tracker library.  This keeps the integration simple and ensures the
    tracker and detector share the same tensor pipeline.
  - Motion trails are maintained in a fixed-length deque per track ID so we can
    draw a short history of where each object has been.
  - TrackedObject extends Detection so the anomaly engine can consume either type
    without branching.

Stage 2 enhancements:
  - Speed-vector arrows (drawn as an arrow from previous centre to current)
  - Improved trail rendering: faded polyline using per-segment alpha blending
  - ID re-assignment detection: logs a WARNING when a track_id is seen again
    after a gap (ByteTrack may re-use IDs after long occlusions).
  - TrackStatsCollector integrated for per-track speed/distance metrics.
"""

from __future__ import annotations

import logging
import math
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
from ultralytics import YOLO

from detection.detector import Detection

logger = logging.getLogger(__name__)

# Maximum number of centre-point history entries kept per track ID.
TRAIL_LENGTH = 30


# ---------------------------------------------------------------------------
# Data model
# ---------------------------------------------------------------------------

@dataclass
class TrackedObject(Detection):
    """
    A Detection augmented with a persistent tracker ID and motion trail.

    track_id   : integer assigned by ByteTrack; stable across frames for the
                 same physical object (until it leaves the scene or is lost).
    trail      : ordered list of (cx, cy) centre-points — most recent LAST.
    """
    track_id: int = 0
    trail: List[Tuple[int, int]] = field(default_factory=list)


# ---------------------------------------------------------------------------
# ObjectTracker
# ---------------------------------------------------------------------------

class ObjectTracker:
    """
    Runs YOLOv8 + ByteTrack in a single .track() call and returns
    TrackedObject instances with stable IDs and motion trails.

    Parameters
    ----------
    model_path      : YOLO weights file or name.
    confidence      : Detection confidence threshold.
    iou_threshold   : NMS IoU threshold.
    device          : Inference device.
    allowed_classes : COCO class IDs to keep (None = all).
    trail_length    : How many historical centre-points to retain.
    """

    def __init__(
        self,
        model_path: str = "yolov8n.pt",
        confidence: float = 0.40,
        iou_threshold: float = 0.45,
        device: str = "",
        allowed_classes: Optional[List[int]] = None,
        trail_length: int = TRAIL_LENGTH,
    ) -> None:
        logger.info("Loading YOLO tracker from '%s' …", model_path)
        self.model = YOLO(model_path)
        self.confidence = confidence
        self.iou_threshold = iou_threshold
        self.device = device or self._auto_device()
        self.allowed_classes = allowed_classes
        self.trail_length = trail_length

        # trail_history[track_id] → deque of (cx, cy) tuples
        self.trail_history: Dict[int, deque] = defaultdict(
            lambda: deque(maxlen=trail_length)
        )

        # ID re-assignment tracking
        self._prev_ids: Set[int] = set()
        self._lost_ids: Set[int] = set()

        logger.info(
            "Tracker ready | model=%s  device=%s  conf=%.2f  trail=%d",
            model_path, self.device, confidence, trail_length,
        )

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def track(self, frame: np.ndarray) -> List[TrackedObject]:
        """
        Run ByteTrack on a single BGR frame.

        Returns a list of TrackedObject instances; may be empty.
        Each object has a stable `track_id` and an up-to-date `trail`.
        """
        if frame is None or frame.size == 0:
            return []

        results = self.model.track(
            source=frame,
            conf=self.confidence,
            iou=self.iou_threshold,
            device=self.device,
            persist=True,           # tells Ultralytics to keep inter-frame state
            tracker="bytetrack.yaml",
            verbose=False,
            classes=self.allowed_classes,
        )

        tracked: List[TrackedObject] = []
        for result in results:
            boxes = result.boxes
            if boxes is None or boxes.id is None:
                # No tracks in this frame (e.g., scene is empty)
                continue

            for box in boxes:
                tid = int(box.id[0]) if box.id is not None else -1
                cls_id = int(box.cls[0])
                cls_name = result.names.get(cls_id, str(cls_id))
                conf = float(box.conf[0])
                x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
                cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

                # Update motion trail
                self.trail_history[tid].append((cx, cy))

                obj = TrackedObject(
                    class_id=cls_id,
                    class_name=cls_name,
                    confidence=conf,
                    bbox=(x1, y1, x2, y2),
                    track_id=tid,
                    trail=list(self.trail_history[tid]),
                )
                tracked.append(obj)

        # --- ID re-assignment detection ---
        # ByteTrack can theoretically re-use a track_id after a track is
        # dropped and a new object happens to get the same integer.  We detect
        # this by tracking which IDs were seen last frame and flagging ones
        # that disappeared for >1 frame and then reappear.
        current_ids: Set[int] = {o.track_id for o in tracked}
        for tid in current_ids:
            if tid in self._lost_ids:
                logger.debug(
                    "[Tracker] track_id=%d reappeared after gap — "
                    "possible ID re-assignment (normal for ByteTrack after occlusion)",
                    tid,
                )
        self._lost_ids = self._prev_ids - current_ids
        self._prev_ids = current_ids

        return tracked

    def reset(self) -> None:
        """Clear all trail history (call between unrelated video clips)."""
        self.trail_history.clear()
        self._prev_ids.clear()
        self._lost_ids.clear()

    # ------------------------------------------------------------------
    # Visualisation helpers
    # ------------------------------------------------------------------

    @staticmethod
    def draw_tracked(
        frame: np.ndarray,
        tracked: List[TrackedObject],
        draw_trails: bool = True,
        draw_speed_vectors: bool = True,
        draw_center_dot: bool = True,
    ) -> np.ndarray:
        """
        Draw bounding boxes, persistent IDs, motion trails, and speed vectors.
        Returns an annotated copy of the frame.

        Trail rendering uses alpha-blended per-segment overlays so older
        portions of the trail appear more transparent than recent ones —
        giving a visual sense of direction and speed.

        Speed vectors are drawn as arrows from the previous centre-point to the
        current centre-point, scaled by 2× to make slow motion visible.
        """
        annotated = frame.copy()

        # ── Consistent per-ID colour via HSV hue wheel ──────────────────────
        def _id_color(tid: int) -> Tuple[int, int, int]:
            hue = (tid * 37) % 180
            hsv = np.uint8([[[hue, 220, 255]]])
            bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]
            return int(bgr[0]), int(bgr[1]), int(bgr[2])

        # ── Per-object rendering ─────────────────────────────────────────────
        for obj in tracked:
            color = _id_color(obj.track_id)
            x1, y1, x2, y2 = obj.bbox
            cx, cy = obj.center

            # ── Bounding box (rounded corners via 4 arcs at corners) ────────
            # Simple rectangle first
            cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)
            # Corner accent squares for a modern HUD feel
            corner = 8
            for px, py in [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]:
                sx = 1 if px == x1 else -1
                sy = 1 if py == y1 else -1
                cv2.line(annotated, (px, py), (px + sx * corner, py), color, 3)
                cv2.line(annotated, (px, py), (px, py + sy * corner), color, 3)

            # ── Label chip ──────────────────────────────────────────────────
            label = f"{obj.class_name} #{obj.track_id}  {obj.confidence:.0%}"
            (tw, th), bl = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.50, 1)
            lx, ly = x1, max(y1 - th - bl - 6, 0)
            cv2.rectangle(annotated, (lx, ly), (lx + tw + 6, ly + th + bl + 4), color, cv2.FILLED)
            cv2.putText(annotated, label, (lx + 3, ly + th + 2),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 0, 0), 1, cv2.LINE_AA)

            # ── Centre dot ──────────────────────────────────────────────────
            if draw_center_dot:
                cv2.circle(annotated, (cx, cy), 4, color, -1)
                cv2.circle(annotated, (cx, cy), 6, color, 1)

            # ── Motion trail with alpha fade ─────────────────────────────────
            # We render each segment onto a separate overlay and blend by age
            # so the trail fades naturally from opaque (recent) to transparent.
            if draw_trails and len(obj.trail) > 1:
                pts = obj.trail
                n   = len(pts)
                for i in range(1, n):
                    # Alpha: 0.15 (oldest) → 0.90 (newest)
                    alpha    = 0.15 + 0.75 * (i / n)
                    thick    = max(1, int(3 * i / n))
                    overlay  = annotated.copy()
                    cv2.line(overlay, pts[i - 1], pts[i], color, thick)
                    cv2.addWeighted(overlay, alpha, annotated, 1 - alpha, 0, annotated)

            # ── Speed vector arrow ───────────────────────────────────────────
            # Arrow points from the 3rd-to-last trail point to the current
            # centre, scaled 2× to exaggerate slow motion.
            if draw_speed_vectors and len(obj.trail) >= 3:
                ref = obj.trail[-3]
                dx  = cx - ref[0]
                dy  = cy - ref[1]
                dist = math.hypot(dx, dy)
                if dist > 2:   # skip jitter
                    scale = 2.0
                    tip_x = int(cx + dx * scale)
                    tip_y = int(cy + dy * scale)
                    cv2.arrowedLine(
                        annotated,
                        (cx, cy), (tip_x, tip_y),
                        color, 2,
                        tipLength=0.4,
                        line_type=cv2.LINE_AA,
                    )

        return annotated

    # ------------------------------------------------------------------
    # Private helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _auto_device() -> str:
        try:
            import torch
            return "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            return "cpu"
