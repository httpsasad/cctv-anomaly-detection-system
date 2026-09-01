"""
pipeline/runner.py
------------------
Main processing loop — ties Detection → Tracking → Anomaly → Alert together.

Architecture
------------
  VideoSource (cv2.VideoCapture)
      ↓ raw frames
  ObjectTracker.track()   (YOLOv8 + ByteTrack)
      ↓ List[TrackedObject]
  AnomalyEngine.evaluate()
      ↓ List[AnomalyEvent]
  AlertPoster.post_event()     → POST /pipeline/event  (FastAPI)
  FramePoster.post_frame()     → POST /stream/frame    (MJPEG buffer)
  SnapshotSaver.save()         → saves JPEG crop to disk

The runner is designed to be launched as a background thread so the FastAPI
server can start first and accept WebSocket connections.
"""

from __future__ import annotations

import base64
import io
import logging
import os
import sys
import time
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import requests

# Make sure project root is on sys.path when run as a module
sys.path.insert(0, str(Path(__file__).parent.parent))

from anomaly.engine import AnomalyEngine, AnomalyEvent, Zone
from tracking.tracker import ObjectTracker, TrackedObject
from tracking.track_stats import TrackStatsCollector

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Configuration (override with environment variables)
# ---------------------------------------------------------------------------

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")
MODEL_PATH   = os.getenv("YOLO_MODEL", "yolov8n.pt")
CONF_THRESH  = float(os.getenv("CONF_THRESH", "0.40"))
DEVICE       = os.getenv("DEVICE", "")              # "" = auto
SOURCE_ID    = os.getenv("SOURCE_ID", "demo_cam_1")
SNAPSHOT_DIR = Path(os.getenv("SNAPSHOT_DIR", "data/snapshots"))
SNAPSHOT_DIR.mkdir(parents=True, exist_ok=True)

# Loitering threshold in seconds
LOITER_THRESHOLD_S = float(os.getenv("LOITER_THRESHOLD_S", "8.0"))

# Only detect persons (class 0) by default; change to None for all classes
ALLOWED_CLASSES = [0]  # person

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _save_snapshot(frame: np.ndarray, event: AnomalyEvent) -> str:
    """
    Save a JPEG crop around the object that triggered the event.
    Returns the file path string.
    """
    x1, y1, x2, y2 = event.bbox
    # Add 20px padding, clamped to frame dimensions
    h, w = frame.shape[:2]
    pad = 20
    x1c = max(0, x1 - pad)
    y1c = max(0, y1 - pad)
    x2c = min(w, x2 + pad)
    y2c = min(h, y2 + pad)
    crop = frame[y1c:y2c, x1c:x2c]

    fname = SNAPSHOT_DIR / f"{event.event_type.value}_{event.track_id}_{int(event.timestamp)}.jpg"
    cv2.imwrite(str(fname), crop)
    return str(fname)


def _post_event(event: AnomalyEvent, snapshot_path: str, extra_meta: dict | None = None) -> None:
    """POST anomaly event to the FastAPI backend (fire-and-forget)."""
    payload = {
        "source_id": SOURCE_ID,
        "object_id": event.track_id,
        "event_type": event.event_type.value,
        "zone_name": event.zone_name,
        "class_name": event.class_name,
        "snapshot_path": snapshot_path,
        "timestamp": event.timestamp,
        "metadata": extra_meta or {"duration_s": event.duration_s},
    }
    try:
        resp = requests.post(f"{BACKEND_URL}/pipeline/event", json=payload, timeout=2)
        resp.raise_for_status()
    except Exception as exc:
        logger.warning("Failed to POST event: %s", exc)



def _post_frame(frame: np.ndarray, telemetry: dict | None = None) -> None:
    """Encode frame as JPEG and POST to the backend's frame buffer with telemetry metadata."""
    ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
    if not ok:
        return
    b64 = base64.b64encode(buf.tobytes()).decode()
    payload = {"frame_b64": b64}
    if telemetry:
        payload.update(telemetry)
    try:
        requests.post(
            f"{BACKEND_URL}/stream/frame",
            json=payload,
            timeout=1,
        )
    except Exception:
        pass  # non-fatal



# ---------------------------------------------------------------------------
# Default zone configuration
# ---------------------------------------------------------------------------

def _default_zones(frame_width: int, frame_height: int) -> List[Zone]:
    """
    Creates two demo zones sized relative to the actual frame.
    Replace these coordinates with real camera geometry in production.

      Zone 1 — "restricted_area":  top-left quadrant (restricted)
      Zone 2 — "entrance":         bottom-right quadrant (loitering only)
    """
    w, h = frame_width, frame_height
    return [
        Zone(
            name="restricted_area",
            polygon=[
                (int(w * 0.05), int(h * 0.05)),
                (int(w * 0.45), int(h * 0.05)),
                (int(w * 0.45), int(h * 0.45)),
                (int(w * 0.05), int(h * 0.45)),
            ],
            restricted=True,
            loiter_threshold_s=LOITER_THRESHOLD_S,
            color=(0, 0, 220),  # red
        ),
        Zone(
            name="entrance",
            polygon=[
                (int(w * 0.55), int(h * 0.55)),
                (int(w * 0.95), int(h * 0.55)),
                (int(w * 0.95), int(h * 0.95)),
                (int(w * 0.55), int(h * 0.95)),
            ],
            restricted=False,
            loiter_threshold_s=LOITER_THRESHOLD_S,
            color=(0, 165, 255),  # orange
        ),
    ]


# ---------------------------------------------------------------------------
# Pipeline runner
# ---------------------------------------------------------------------------

class PipelineRunner:
    """
    Encapsulates the full detect→track→anomaly→alert pipeline.

    Parameters
    ----------
    source : int or str.  0 = default webcam, or a file path / RTSP URL.
    display: if True, show an annotated window (requires a display).
    max_frames: stop after this many frames (0 = run forever / until end of file).
    """

    def __init__(
        self,
        source: int | str = 0,
        display: bool = False,
        max_frames: int = 0,
        post_to_backend: bool = True,
        allowed_classes: List[int] | None = None,
    ) -> None:
        self.source = source
        self.display = display
        self.max_frames = max_frames
        self.post_to_backend = post_to_backend
        self.allowed_classes = allowed_classes if allowed_classes is not None else ALLOWED_CLASSES

        self.tracker = ObjectTracker(
            model_path=MODEL_PATH,
            confidence=CONF_THRESH,
            device=DEVICE,
            allowed_classes=self.allowed_classes,
            trail_length=45,
        )
        self.anomaly_engine = AnomalyEngine()
        self.stats_collector = TrackStatsCollector()
        from anomaly.zone_manager import ZoneManager
        self.zone_manager = ZoneManager()
        self._last_zones_mtime = 0.0

    def load_or_reload_zones(self, frame_w: int, frame_h: int) -> None:
        """Loads zones from ZoneManager and hot-reloads if zones.json has modified."""
        zone_file = self.zone_manager.zone_file
        mtime = 0.0
        if zone_file.exists():
            mtime = zone_file.stat().st_mtime
        else:
            # Create default zones relative to this frame size
            self.zone_manager.save_default_zones(frame_w, frame_h)
            mtime = zone_file.stat().st_mtime

        if mtime != self._last_zones_mtime:
            logger.info("Zones updated/initialised. Loading from %s", zone_file)
            loaded_zones = self.zone_manager.load_zones()
            self.anomaly_engine.zones = loaded_zones
            self._last_zones_mtime = mtime

    def run(self) -> None:
        cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            logger.error("Cannot open video source: %s", self.source)
            return

        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        frame_idx = 0
        t_start = time.perf_counter()

        logger.info(
            "Pipeline started | source=%s  fps=%.1f  model=%s",
            self.source, fps, MODEL_PATH,
        )

        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    logger.info("Video source exhausted after %d frames.", frame_idx)
                    break

                frame_idx += 1
                if self.max_frames and frame_idx > self.max_frames:
                    break

                # --- Load or hot-reload zones ---
                h, w = frame.shape[:2]
                self.load_or_reload_zones(w, h)

                # --- 1. Track & compute inference latency ---
                t0 = time.perf_counter()
                tracked: List[TrackedObject] = self.tracker.track(frame)
                inf_ms = (time.perf_counter() - t0) * 1000.0

                # Compute rolling FPS
                elapsed_total = time.perf_counter() - t_start
                curr_fps = frame_idx / max(elapsed_total, 0.001)

                # --- 1b. Accumulate per-track stats ---
                self.stats_collector.update(tracked)

                # --- 2. Anomaly detection ---
                events: List[AnomalyEvent] = self.anomaly_engine.evaluate(tracked, fps)

                # --- 3. Handle events ---
                for event in events:
                    snap_path = _save_snapshot(frame, event)
                    event.snapshot_path = snap_path
                    # Enrich event metadata with track speed/distance
                    track_stat = self.stats_collector.get_stats(event.track_id)
                    extra_meta = {}
                    if track_stat:
                        extra_meta = {
                            "duration_s": round(event.duration_s, 2),
                            "avg_speed_px": round(track_stat.avg_speed_px, 2),
                            "total_distance_px": round(track_stat.total_distance_px, 1),
                            "dwell_s": round(track_stat.dwell_seconds, 1),
                        }
                    logger.info("EVENT: %s", event.to_dict())
                    if self.post_to_backend:
                        _post_event(event, snap_path, extra_meta)

                # --- 4. Annotate frame ---
                annotated = frame.copy()
                # Draw zones first (underneath boxes)
                annotated = self.anomaly_engine.draw_zones(annotated, self.anomaly_engine.zones)
                # Draw tracked objects
                from tracking.tracker import ObjectTracker as OT
                annotated = OT.draw_tracked(annotated, tracked)
                # Overlay event banners
                for i, ev in enumerate(events):
                    banner = f"[{ev.event_type.value}] #{ev.track_id} in {ev.zone_name}"
                    cv2.putText(
                        annotated, banner,
                        (10, 30 + i * 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.75,
                        (0, 0, 255), 2, cv2.LINE_AA,
                    )

                # Frame counter & telemetry HUD
                cv2.putText(
                    annotated, f"Frame {frame_idx} | FPS {curr_fps:.1f} | {inf_ms:.1f}ms",
                    (10, annotated.shape[0] - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (200, 200, 200), 1, cv2.LINE_AA,
                )

                # --- 5. Push frame to backend MJPEG buffer with telemetry ---
                if self.post_to_backend and frame_idx % 2 == 0:
                    telemetry = {
                        "fps": round(curr_fps, 1),
                        "inference_ms": round(inf_ms, 1),
                        "active_count": len(tracked),
                    }
                    _post_frame(annotated, telemetry)

                # --- 6. Optional local display ---
                if self.display:
                    cv2.imshow("Surveillance — press Q to quit", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        logger.info("Display quit by user.")
                        break

        finally:
            cap.release()
            if self.display:
                cv2.destroyAllWindows()
            logger.info("Pipeline stopped.")


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Surveillance pipeline runner")
    parser.add_argument("--source", default="0", help="Video source: 0=webcam, path, or RTSP URL")
    parser.add_argument("--display", action="store_true", help="Show annotated video window")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (0=infinite)")
    parser.add_argument("--no-post", action="store_true", help="Disable HTTP posts to backend")
    parser.add_argument("--classes", default="", help="Comma-separated class IDs, e.g. 0,2,3,24 (empty=default)")
    args = parser.parse_args()

    # Allow numeric source (webcam index)
    source = int(args.source) if args.source.isdigit() else args.source

    allowed = None
    if args.classes.strip():
        try:
            allowed = [int(c) for c in args.classes.split(",") if c.strip()]
        except Exception:
            allowed = None

    runner = PipelineRunner(
        source=source,
        display=args.display,
        max_frames=args.max_frames,
        post_to_backend=not args.no_post,
        allowed_classes=allowed,
    )
    runner.run()

