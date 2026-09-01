"""
scripts/test_stage3_anomaly.py
-------------------------------
Stage 3 test — verifies the full anomaly detection engine:

  1. Two zones are defined (restricted + loitering).
  2. Simulated TrackedObject paths that cross both zones.
  3. INTRUSION event fires on first entry into the restricted zone.
  4. LOITERING event fires after the threshold (fast-forwarded via fake timestamps).
  5. Object leaving zone resets state (confirmed by re-entry firing a new INTRUSION).
  6. ZoneManager round-trips zones to disk and reloads them correctly.
  7. Output annotated video saved to data/stage3_output.mp4.

Run from the project root:
    python scripts/test_stage3_anomaly.py
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2
import numpy as np

from anomaly.engine import AnomalyEngine, AnomalyEvent, EventType, Zone
from anomaly.zone_manager import ZoneManager
from tracking.tracker import ObjectTracker, TrackedObject

W, H = 640, 480
FPS  = 25
OUTPUT = Path("data/stage3_output.mp4")
OUTPUT.parent.mkdir(parents=True, exist_ok=True)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_fake_track(
    track_id: int,
    class_name: str,
    cx: int,
    cy: int,
    trail: list | None = None,
) -> TrackedObject:
    """Build a TrackedObject at a given pixel position for unit-testing."""
    half_w, half_h = 20, 50
    obj = TrackedObject(
        class_id=0,
        class_name=class_name,
        confidence=0.85,
        bbox=(cx - half_w, cy - half_h, cx + half_w, cy + half_h),
        track_id=track_id,
        trail=trail or [(cx, cy)],
    )
    return obj


def _draw_test_frame(
    frame: np.ndarray,
    zones: list,
    tracked: list,
    events: list,
    frame_idx: int,
    label: str = "",
) -> np.ndarray:
    """Draw zones + tracked objects + event banners onto a copy of frame."""
    annotated = AnomalyEngine.draw_zones(frame, zones)
    annotated = ObjectTracker.draw_tracked(annotated, tracked)
    for i, ev in enumerate(events):
        color = (0, 0, 255) if ev.event_type == EventType.INTRUSION else (0, 140, 255)
        banner = f"[{ev.event_type.value}] track #{ev.track_id} in {ev.zone_name}"
        cv2.putText(annotated, banner, (10, 30 + i * 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.70, color, 2, cv2.LINE_AA)
    cv2.putText(annotated, f"Frame {frame_idx}  {label}",
                (10, H - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (160, 200, 160), 1)
    return annotated


# ---------------------------------------------------------------------------
# Unit tests (pure logic, no video I/O)
# ---------------------------------------------------------------------------

def run_unit_tests() -> int:
    """
    Runs deterministic unit tests against the AnomalyEngine.
    Returns number of failures.
    """
    failures = 0

    # Define two zones
    restricted = Zone(
        name="restricted_area",
        polygon=[(100, 100), (300, 100), (300, 300), (100, 300)],
        restricted=True,
        loiter_threshold_s=2.0,   # short threshold for testing
    )
    loiter_zone = Zone(
        name="loiter_zone",
        polygon=[(350, 300), (600, 300), (600, 450), (350, 450)],
        restricted=False,
        loiter_threshold_s=2.0,
    )

    engine = AnomalyEngine(zones=[restricted, loiter_zone])

    # --- Test 1: Object inside restricted zone → INTRUSION on first frame ---
    track_inside = _make_fake_track(1, "person", cx=200, cy=200)
    events = engine.evaluate([track_inside])
    assert any(e.event_type == EventType.INTRUSION for e in events), \
        "TEST 1 FAIL: Expected INTRUSION for object inside restricted zone"
    print("  [PASS] Test 1 — INTRUSION fires on zone entry")

    # --- Test 2: INTRUSION does NOT fire a second time (idempotent) ---
    events2 = engine.evaluate([track_inside])
    assert not any(e.event_type == EventType.INTRUSION for e in events2), \
        "TEST 2 FAIL: INTRUSION should not fire twice"
    print("  [PASS] Test 2 — INTRUSION fires only once per entry")

    # --- Test 3: Object leaves zone → state reset ---
    track_outside = _make_fake_track(1, "person", cx=50, cy=50)  # outside polygon
    engine.evaluate([track_outside])
    # Re-enter
    events3 = engine.evaluate([track_inside])
    assert any(e.event_type == EventType.INTRUSION for e in events3), \
        "TEST 3 FAIL: INTRUSION should re-fire after zone re-entry"
    print("  [PASS] Test 3 — INTRUSION re-fires after re-entry")

    # --- Test 4: LOITERING fires after threshold ---
    engine.reset()
    # Manually set first_seen far in the past to simulate time passing
    engine.evaluate([_make_fake_track(2, "person", cx=200, cy=200)])
    # Manipulate internal state to simulate 3 seconds having passed
    key = ("restricted_area", 2)
    if key in engine._state:
        engine._state[key].first_seen_in_zone -= 3.0   # wind back 3s
    events4 = engine.evaluate([_make_fake_track(2, "person", cx=200, cy=200)])
    assert any(e.event_type == EventType.LOITERING for e in events4), \
        "TEST 4 FAIL: Expected LOITERING after threshold exceeded"
    print("  [PASS] Test 4 — LOITERING fires after threshold")

    # --- Test 5: LOITERING does NOT fire twice ---
    events5 = engine.evaluate([_make_fake_track(2, "person", cx=200, cy=200)])
    assert not any(e.event_type == EventType.LOITERING for e in events5), \
        "TEST 5 FAIL: LOITERING should not fire twice"
    print("  [PASS] Test 5 — LOITERING fires only once")

    # --- Test 6: Object outside all zones → no events ---
    engine.reset()
    track_clear = _make_fake_track(3, "person", cx=10, cy=10)
    events6 = engine.evaluate([track_clear])
    assert len(events6) == 0, "TEST 6 FAIL: No events expected for object outside zones"
    print("  [PASS] Test 6 — No events outside zones")

    # --- Test 7: ZoneManager round-trip ---
    zm = ZoneManager(zone_file=Path("data/test_zones.json"))
    zm.save_zones([restricted, loiter_zone])
    loaded = zm.load_zones()
    assert len(loaded) == 2, "TEST 7 FAIL: Expected 2 zones after round-trip"
    assert loaded[0].name == "restricted_area", "TEST 7 FAIL: Zone name mismatch"
    # Clean up
    Path("data/test_zones.json").unlink(missing_ok=True)
    print("  [PASS] Test 7 — ZoneManager persists and reloads zones correctly")

    # --- Test 8: UNATTENDED_OBJECT stub is defined ---
    assert hasattr(EventType, "UNATTENDED_OBJECT"), \
        "TEST 8 FAIL: EventType.UNATTENDED_OBJECT stub missing"
    print("  [PASS] Test 8 — UNATTENDED_OBJECT event type stub present")

    return failures


# ---------------------------------------------------------------------------
# Visual test — annotated video output
# ---------------------------------------------------------------------------

def run_visual_test() -> None:
    """
    Produce an annotated video showing both zones and simulated tracks
    with INTRUSION / LOITERING events overlaid, using the REAL tracker
    on the realistic_video.mp4.
    """
    source = Path("data/realistic_video.mp4")
    if not source.exists():
        print(f"  Skipping visual test — {source} not found.")
        return

    print(f"\n  Running visual test on {source} ...")
    tracker = ObjectTracker(
        model_path="yolov8n.pt",
        confidence=0.25,
        allowed_classes=[0],   # person only
        trail_length=40,
    )

    engine = AnomalyEngine()
    zm = ZoneManager()
    existing = zm.load_zones()
    if existing:
        for z in existing: engine.add_zone(z)
    else:
        engine.add_zone(Zone(
            name="restricted_area",
            polygon=[(32, 24), (288, 24), (288, 216), (32, 216)],
            restricted=True, loiter_threshold_s=5.0, color=(0, 0, 220),
        ))
        engine.add_zone(Zone(
            name="entrance",
            polygon=[(352, 264), (608, 264), (608, 456), (352, 456)],
            restricted=False, loiter_threshold_s=5.0, color=(0, 165, 255),
        ))

    cap = cv2.VideoCapture(str(source))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fw = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    fh = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = cv2.VideoWriter(
        str(OUTPUT),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps, (fw, fh),
    )

    frame_idx = 0
    total_events = 0

    while True:
        ret, frame = cap.read()
        if not ret: break
        frame_idx += 1

        tracked = tracker.track(frame)
        events = engine.evaluate(tracked, fps)
        total_events += len(events)

        annotated = _draw_test_frame(
            frame, engine.zones, tracked, events, frame_idx,
            label=f"tracks={len(tracked)} events_total={total_events}",
        )
        writer.write(annotated)

        if frame_idx % 50 == 0:
            print(f"    ... frame {frame_idx}/{total}  events_so_far={total_events}")

    cap.release()
    writer.release()
    print(f"  Visual output: {OUTPUT.resolve()}")
    print(f"  Total anomaly events detected: {total_events}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 60)
    print("[Stage 3] Anomaly Engine Unit Tests")
    print("=" * 60)
    failures = run_unit_tests()

    print()
    print("=" * 60)
    print("[Stage 3] Visual Test (annotated video)")
    print("=" * 60)
    run_visual_test()

    print()
    if failures == 0:
        print("[Stage 3] ALL TESTS PASSED")
    else:
        print(f"[Stage 3] {failures} TEST(S) FAILED")
        sys.exit(1)


if __name__ == "__main__":
    main()
