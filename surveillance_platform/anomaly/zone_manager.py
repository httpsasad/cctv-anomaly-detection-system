"""
anomaly/zone_manager.py
-----------------------
Runtime zone manager — loads, saves, and hot-reloads zone configurations
so operators can edit zones via the REST API without restarting the pipeline.

Zone definitions are persisted as JSON to data/zones.json.
The pipeline calls zone_manager.get_zones() each startup; the API calls
zone_manager.save_zones() when an operator adds/removes a zone via the
dashboard.

Zone polygon format stored in JSON:
  {
    "name": "restricted_area",
    "polygon": [[x1,y1],[x2,y2],...],
    "restricted": true,
    "loiter_threshold_s": 8.0,
    "color": [0, 0, 220]
  }
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import List, Optional

import numpy as np

from anomaly.engine import Zone

logger = logging.getLogger(__name__)

DEFAULT_ZONE_FILE = Path("data/zones.json")


class ZoneManager:
    """Persists and manages zone configurations on disk."""

    def __init__(self, zone_file: Path = DEFAULT_ZONE_FILE) -> None:
        self.zone_file = zone_file
        self.zone_file.parent.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def load_zones(self) -> List[Zone]:
        """
        Load zones from disk.  Returns an empty list if the file doesn't exist.
        """
        if not self.zone_file.exists():
            logger.info("No zone file found at %s — using defaults.", self.zone_file)
            return []
        try:
            with open(self.zone_file, "r") as f:
                data = json.load(f)
            zones = [self._from_dict(z) for z in data]
            logger.info("Loaded %d zone(s) from %s", len(zones), self.zone_file)
            return zones
        except Exception as exc:
            logger.error("Failed to load zones: %s", exc)
            return []

    def save_zones(self, zones: List[Zone]) -> None:
        """Persist current zone list to disk."""
        data = [self._to_dict(z) for z in zones]
        with open(self.zone_file, "w") as f:
            json.dump(data, f, indent=2)
        logger.info("Saved %d zone(s) to %s", len(zones), self.zone_file)

    def save_default_zones(self, frame_w: int, frame_h: int) -> List[Zone]:
        """
        Create and persist the default zone layout relative to a frame size.
        Called by the pipeline on first run when no zone file exists.
        """
        w, h = frame_w, frame_h
        zones = [
            Zone(
                name="restricted_area",
                polygon=[
                    (int(w * 0.05), int(h * 0.05)),
                    (int(w * 0.45), int(h * 0.05)),
                    (int(w * 0.45), int(h * 0.45)),
                    (int(w * 0.05), int(h * 0.45)),
                ],
                restricted=True,
                loiter_threshold_s=8.0,
                color=(0, 0, 220),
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
                loiter_threshold_s=8.0,
                color=(0, 165, 255),
            ),
        ]
        self.save_zones(zones)
        return zones

    # ------------------------------------------------------------------
    # Serialisation helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _to_dict(zone: Zone) -> dict:
        # polygon is stored as Nx1x2 after Zone.__post_init__; flatten to Nx2
        pts = zone.polygon.reshape(-1, 2).tolist()
        return {
            "name": zone.name,
            "polygon": pts,
            "restricted": zone.restricted,
            "loiter_threshold_s": zone.loiter_threshold_s,
            "color": list(zone.color),
        }

    @staticmethod
    def _from_dict(d: dict) -> Zone:
        return Zone(
            name=d["name"],
            polygon=d["polygon"],
            restricted=d.get("restricted", True),
            loiter_threshold_s=d.get("loiter_threshold_s", 8.0),
            color=tuple(d.get("color", [0, 0, 220])),
        )
