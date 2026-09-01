"""
tests/test_all.py
------------------
Comprehensive pytest suite for SentinelAI platform covering:
- Object Detector (YOLOv8 wrapper)
- Tracker & TrackStats
- Anomaly Engine & Zone Manager
- Backend FastAPI REST Endpoints
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
import pytest
import numpy as np

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from detection.detector import ObjectDetector, Detection
from tracking.tracker import ObjectTracker, TrackedObject
from tracking.track_stats import TrackStatsCollector
from anomaly.engine import AnomalyEngine, Zone, EventType
from anomaly.zone_manager import ZoneManager


# ============================================================================
# 1. Detection Module Tests
# ============================================================================

def test_detector_initialization():
    detector = ObjectDetector(model_path="yolov8n.pt", confidence=0.25)
    assert detector is not None
    assert detector.confidence == 0.25

def test_detector_empty_frame():
    detector = ObjectDetector(model_path="yolov8n.pt", confidence=0.5)
    blank_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    detections = detector.detect(blank_frame)
    assert isinstance(detections, list)

def test_draw_detections():
    blank_frame = np.zeros((480, 640, 3), dtype=np.uint8)
    det = Detection(class_id=0, class_name="person", confidence=0.9, bbox=(10, 10, 100, 200))
    annotated = ObjectDetector.draw_detections(blank_frame, [det])
    assert annotated.shape == (480, 640, 3)


# ============================================================================
# 2. Tracking Module Tests
# ============================================================================

def test_tracker_initialization():
    tracker = ObjectTracker(model_path="yolov8n.pt")
    assert tracker is not None

def test_track_stats_collector():
    collector = TrackStatsCollector()
    obj1 = TrackedObject(
        class_id=0, class_name="person", confidence=0.9,
        bbox=(10, 10, 50, 100), track_id=1, trail=[(30, 55)]
    )
    collector.update([obj1])
    summary = collector.summary()
    assert summary["total_tracks"] == 1
    assert len(collector.all_stats()) == 1


# ============================================================================
# 3. Anomaly Engine Tests
# ============================================================================

def test_anomaly_intrusion_and_loitering():
    restricted = Zone(
        name="test_restricted",
        polygon=[(50, 50), (200, 50), (200, 200), (50, 200)],
        restricted=True,
        loiter_threshold_s=1.0,
    )
    engine = AnomalyEngine(zones=[restricted])

    # Object enters restricted zone
    obj = TrackedObject(
        class_id=0, class_name="person", confidence=0.9,
        bbox=(80, 80, 120, 150), track_id=1, trail=[(100, 115)]
    )

    # 1. Intrusion event on entry
    events1 = engine.evaluate([obj])
    assert len(events1) == 1
    assert events1[0].event_type == EventType.INTRUSION

    # 2. No repeat intrusion on second frame
    events2 = engine.evaluate([obj])
    assert len(events2) == 0

    # 3. Loitering after threshold
    key = ("test_restricted", 1)
    if key in engine._state:
        engine._state[key].first_seen_in_zone -= 2.0

    events3 = engine.evaluate([obj])
    assert len(events3) == 1
    assert events3[0].event_type == EventType.LOITERING

def test_zone_manager_persistence(tmp_path):
    zone_file = tmp_path / "zones.json"
    zm = ZoneManager(zone_file=zone_file)
    zone1 = Zone(name="zone1", polygon=[(0, 0), (100, 0), (100, 100), (0, 100)])
    zm.save_zones([zone1])

    loaded = zm.load_zones()
    assert len(loaded) == 1
    assert loaded[0].name == "zone1"


# ============================================================================
# 4. Backend API Tests (FastAPI TestClient)
# ============================================================================

from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)

def test_backend_health():
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "ok"
    assert "pipeline_live" in data

def test_backend_incidents_flow():
    # Ingest incident
    payload = {
        "source_id": "cam_01",
        "object_id": 99,
        "event_type": "INTRUSION",
        "zone_name": "test_zone",
        "class_name": "person",
    }
    post_res = client.post("/pipeline/event", json=payload)
    assert post_res.status_code == 201
    inc_id = post_res.json()["id"]

    # List incidents
    get_res = client.get("/incidents")
    assert get_res.status_code == 200
    assert get_res.json()["count"] >= 1

    # Delete incident
    del_res = client.delete(f"/incidents/{inc_id}")
    assert del_res.status_code == 200

def test_backend_analytics():
    res = client.get("/analytics/summary")
    assert res.status_code == 200
    data = res.json()
    assert "total" in data
    assert "today" in data

def test_backend_zones():
    zone_payload = {
        "name": "api_test_zone",
        "polygon": [[0, 0], [50, 0], [50, 50], [0, 50]],
        "restricted": True,
        "loiter_threshold_s": 5.0,
        "color": [255, 0, 0]
    }
    post_res = client.post("/zones", json=zone_payload)
    assert post_res.status_code in (201, 409)

    list_res = client.get("/zones")
    assert list_res.status_code == 200

    del_res = client.delete("/zones/api_test_zone")
    assert del_res.status_code == 200

def test_pipeline_control():
    status_res = client.get("/pipeline/status")
    assert status_res.status_code == 200
    assert "running" in status_res.json()

    stop_res = client.post("/pipeline/stop")
    assert stop_res.status_code == 200
    assert stop_res.json()["status"] == "stopped"

def test_csv_export():
    res = client.get("/incidents/export/csv")
    assert res.status_code == 200
    assert "text/csv" in res.headers["content-type"]
    assert "Timestamp" in res.text


