"""
tracking/track_stats.py
-----------------------
Per-track statistics collector — runs alongside the tracker to accumulate
metrics useful for anomaly detection and the dashboard analytics panel.

For each track ID, we maintain:
  - first_seen / last_seen timestamps
  - total distance travelled (pixel metres)
  - average speed (px/frame)
  - bounding-box size history (for unattended-object detection in future)
  - whether the track is currently 'active' (seen in the last N frames)

Design note:
  This is a pure data-accumulation module; it never modifies frames.
  The anomaly engine reads speed/distance from TrackStats to support
  future ML-based anomaly features (e.g., "running" = high speed).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


@dataclass
class TrackStats:
    """Accumulated statistics for a single track ID."""
    track_id: int
    class_name: str
    first_seen: float = field(default_factory=time.time)   # epoch
    last_seen: float  = field(default_factory=time.time)
    frame_count: int  = 0

    # Pixel-space motion
    positions: List[Tuple[int, int]] = field(default_factory=list)  # (cx, cy) history
    total_distance_px: float = 0.0     # cumulative Euclidean distance
    last_speed_px: float     = 0.0     # distance from previous frame to this one
    avg_speed_px: float      = 0.0     # rolling average

    # Bounding-box size (for unattended-object: size stops changing)
    bbox_areas: List[int] = field(default_factory=list)

    @property
    def dwell_seconds(self) -> float:
        """Wall-clock seconds since the track was first seen."""
        return self.last_seen - self.first_seen

    @property
    def is_stationary(self, threshold_px: float = 5.0) -> bool:
        """
        True if the average speed over the track lifetime is below threshold.
        Useful for unattended-object detection (stationary, no person nearby).
        """
        return self.avg_speed_px < threshold_px

    def update(
        self,
        center: Tuple[int, int],
        bbox_area: int,
        timestamp: Optional[float] = None,
    ) -> None:
        """
        Called once per frame for each visible track.
        Updates position history, distance, and speed.
        """
        now = timestamp or time.time()
        self.last_seen = now
        self.frame_count += 1

        # Distance from previous position
        if self.positions:
            prev = self.positions[-1]
            dist = math.hypot(center[0] - prev[0], center[1] - prev[1])
            self.total_distance_px += dist
            self.last_speed_px = dist
            # Exponential moving average for speed (α=0.3)
            self.avg_speed_px = 0.3 * dist + 0.7 * self.avg_speed_px

        self.positions.append(center)
        self.bbox_areas.append(bbox_area)

    def to_dict(self) -> dict:
        return {
            "track_id": self.track_id,
            "class_name": self.class_name,
            "first_seen": round(self.first_seen, 2),
            "last_seen": round(self.last_seen, 2),
            "dwell_s": round(self.dwell_seconds, 2),
            "frame_count": self.frame_count,
            "total_distance_px": round(self.total_distance_px, 1),
            "avg_speed_px": round(self.avg_speed_px, 2),
            "last_speed_px": round(self.last_speed_px, 2),
        }


class TrackStatsCollector:
    """
    Manages a dictionary of TrackStats, one per track ID.

    Usage
    -----
        collector = TrackStatsCollector()
        # Every frame after ObjectTracker.track():
        collector.update(tracked_objects)
        # Query:
        stats = collector.get_stats(track_id=3)
        all_stats = collector.all_stats()
    """

    def __init__(self) -> None:
        self._stats: Dict[int, TrackStats] = {}

    def update(self, tracked: list) -> None:
        """
        Process one frame's list of TrackedObjects.
        Creates new TrackStats entries for new IDs.
        """
        for obj in tracked:
            tid = obj.track_id
            if tid not in self._stats:
                self._stats[tid] = TrackStats(
                    track_id=tid,
                    class_name=obj.class_name,
                )
            self._stats[tid].update(
                center=obj.center,
                bbox_area=obj.area,
            )

    def get_stats(self, track_id: int) -> Optional[TrackStats]:
        return self._stats.get(track_id)

    def all_stats(self) -> List[TrackStats]:
        return list(self._stats.values())

    def summary(self) -> dict:
        """Return a high-level summary dict for the dashboard HUD."""
        total = len(self._stats)
        if not total:
            return {"total_tracks": 0, "active": 0, "avg_speed_px": 0.0}
        speeds = [s.avg_speed_px for s in self._stats.values()]
        return {
            "total_tracks": total,
            "avg_speed_px": round(sum(speeds) / total, 2),
        }

    def reset(self) -> None:
        self._stats.clear()
