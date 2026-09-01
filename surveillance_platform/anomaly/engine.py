"""
anomaly/engine.py
-----------------
Rule-based anomaly detection engine.

Two event types supported:
  INTRUSION  — a tracked object's centre enters a restricted zone polygon.
  LOITERING  — a tracked object has been inside a zone for longer than
               `loiter_threshold_seconds`.

Design philosophy:
  - Pure logic module; no I/O, no threading.  The caller (pipeline) feeds
    each frame's list of TrackedObjects and receives back AnomalyEvent items.
  - Zone polygons are ordinary NumPy arrays so cv2.pointPolygonTest() can be
    used directly (fast, exact integer-pixel arithmetic).
  - State per track ID is maintained internally across calls so the engine
    must be treated as stateful (one instance per video stream).
  - The engine is written so it can later be upgraded to an ML classifier by
    simply subclassing AnomalyEngine and overriding `evaluate()`.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

from tracking.tracker import TrackedObject

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Event type
# ---------------------------------------------------------------------------

class EventType(str, Enum):
    INTRUSION = "INTRUSION"
    LOITERING = "LOITERING"
    # Placeholder for future ML-based events
    UNATTENDED_OBJECT = "UNATTENDED_OBJECT"  # stub — not yet implemented


# ---------------------------------------------------------------------------
# Zone definition
# ---------------------------------------------------------------------------

@dataclass
class Zone:
    """
    A named polygon region in pixel coordinates.

    polygon : Nx2 array of (x, y) vertices in order (clockwise or CCW).
    restricted : if True, any entry triggers INTRUSION.
    loiter_threshold_s : seconds before a LOITERING event fires.
                         Set to None to disable loitering in this zone.
    """
    name: str
    polygon: np.ndarray                    # shape (N, 2), dtype int
    restricted: bool = True
    loiter_threshold_s: Optional[float] = 10.0
    color: Tuple[int, int, int] = (0, 0, 255)  # BGR for visualisation

    def __post_init__(self) -> None:
        # Ensure correct shape for cv2.pointPolygonTest
        self.polygon = np.array(self.polygon, dtype=np.int32).reshape(-1, 1, 2)

    def contains(self, point: Tuple[int, int]) -> bool:
        """
        Returns True if `point` (x, y) is inside or on the boundary.

        cv2.pointPolygonTest returns:
          +1 inside, 0 on boundary, -1 outside
        """
        result = cv2.pointPolygonTest(self.polygon, (float(point[0]), float(point[1])), False)
        return result >= 0


# ---------------------------------------------------------------------------
# Anomaly event
# ---------------------------------------------------------------------------

@dataclass
class AnomalyEvent:
    """Represents a detected anomaly for one tracked object in one zone."""
    event_type: EventType
    track_id: int
    class_name: str
    zone_name: str
    timestamp: float = field(default_factory=time.time)
    duration_s: float = 0.0     # relevant for LOITERING
    bbox: Tuple[int, int, int, int] = (0, 0, 0, 0)
    # snapshot_path set by the logger after saving the frame crop
    snapshot_path: Optional[str] = None

    def to_dict(self) -> dict:
        return {
            "event_type": self.event_type.value,
            "track_id": self.track_id,
            "class_name": self.class_name,
            "zone_name": self.zone_name,
            "timestamp": self.timestamp,
            "duration_s": round(self.duration_s, 2),
            "bbox": list(self.bbox),
            "snapshot_path": self.snapshot_path,
        }


# ---------------------------------------------------------------------------
# Per-track state
# ---------------------------------------------------------------------------

@dataclass
class _TrackState:
    """Internal bookkeeping for a single tracked object inside a zone."""
    first_seen_in_zone: float = 0.0   # epoch time when object entered zone
    intrusion_fired: bool = False      # prevent duplicate INTRUSION events
    loitering_fired: bool = False      # prevent duplicate LOITERING events


# ---------------------------------------------------------------------------
# Anomaly engine
# ---------------------------------------------------------------------------

class AnomalyEngine:
    """
    Evaluates a list of TrackedObjects against registered Zone polygons each
    frame and returns any newly-triggered AnomalyEvent instances.

    Usage
    -----
        engine = AnomalyEngine(zones=[zone1, zone2])
        events = engine.evaluate(tracked_objects, fps=30)
    """

    def __init__(self, zones: Optional[List[Zone]] = None) -> None:
        self.zones: List[Zone] = zones or []
        # State: (zone_name, track_id) → _TrackState
        self._state: Dict[Tuple[str, int], _TrackState] = {}

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def add_zone(self, zone: Zone) -> None:
        self.zones.append(zone)
        logger.info("Zone added: '%s' (restricted=%s)", zone.name, zone.restricted)

    def evaluate(
        self,
        objects: List[TrackedObject],
        fps: float = 30.0,
    ) -> List[AnomalyEvent]:
        """
        Process one frame's worth of tracked objects.

        Returns a (possibly empty) list of new AnomalyEvent instances that
        were triggered this frame. Repeated/sustained events are suppressed
        — each (zone, track_id) pair only fires INTRUSION once per entry,
        and LOITERING once per continuous stay.

        `fps` is used to convert frame indices to seconds for loitering;
        pass the actual stream FPS for accuracy.
        """
        if not self.zones:
            return []

        now = time.time()
        events: List[AnomalyEvent] = []

        # Build a set of (zone_name, track_id) pairs that are active this frame
        active_keys = set()

        for obj in objects:
            for zone in self.zones:
                key = (zone.name, obj.track_id)
                inside = zone.contains(obj.center)

                if inside:
                    active_keys.add(key)
                    state = self._state.setdefault(key, _TrackState(first_seen_in_zone=now))

                    # --- INTRUSION ---
                    if zone.restricted and not state.intrusion_fired:
                        state.intrusion_fired = True
                        ev = AnomalyEvent(
                            event_type=EventType.INTRUSION,
                            track_id=obj.track_id,
                            class_name=obj.class_name,
                            zone_name=zone.name,
                            timestamp=now,
                            bbox=obj.bbox,
                        )
                        events.append(ev)
                        logger.warning(
                            "[INTRUSION] track_id=%d class=%s zone='%s'",
                            obj.track_id, obj.class_name, zone.name,
                        )

                    # --- LOITERING ---
                    if zone.loiter_threshold_s is not None:
                        dwell = now - state.first_seen_in_zone
                        if dwell >= zone.loiter_threshold_s and not state.loitering_fired:
                            state.loitering_fired = True
                            ev = AnomalyEvent(
                                event_type=EventType.LOITERING,
                                track_id=obj.track_id,
                                class_name=obj.class_name,
                                zone_name=zone.name,
                                timestamp=now,
                                duration_s=dwell,
                                bbox=obj.bbox,
                            )
                            events.append(ev)
                            logger.warning(
                                "[LOITERING] track_id=%d class=%s zone='%s' dwell=%.1fs",
                                obj.track_id, obj.class_name, zone.name, dwell,
                            )

                else:
                    # Object has left the zone — reset its state so it can
                    # trigger again if it re-enters.
                    if key in self._state:
                        del self._state[key]

        # Clean up state for tracks no longer visible at all
        current_tids = {obj.track_id for obj in objects}
        stale_keys = [k for k in self._state if k[1] not in current_tids]
        for k in stale_keys:
            del self._state[k]

        return events

    def reset(self) -> None:
        """Clear all internal state (use between unrelated clips)."""
        self._state.clear()

    # ------------------------------------------------------------------
    # Visualisation helpers
    # ------------------------------------------------------------------

    @staticmethod
    def draw_zones(
        frame: np.ndarray,
        zones: List[Zone],
        alpha: float = 0.25,
    ) -> np.ndarray:
        """
        Overlay zone polygons as semi-transparent fills + outlines on `frame`.
        Returns the annotated copy.
        """
        annotated = frame.copy()
        overlay = frame.copy()

        for zone in zones:
            pts = zone.polygon.reshape(-1, 1, 2)
            cv2.fillPoly(overlay, [pts], zone.color)

        # Blend with alpha for transparency effect
        cv2.addWeighted(overlay, alpha, annotated, 1 - alpha, 0, annotated)

        # Draw polygon outlines on top (fully opaque)
        for zone in zones:
            pts = zone.polygon.reshape(-1, 1, 2)
            cv2.polylines(annotated, [pts], isClosed=True, color=zone.color, thickness=2)
            # Zone label in the bounding-box centre
            m = cv2.moments(pts.astype(np.float32))
            if m["m00"] != 0:
                cx = int(m["m10"] / m["m00"])
                cy = int(m["m01"] / m["m00"])
                cv2.putText(
                    annotated, zone.name, (cx - 30, cy),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA,
                )

        return annotated
