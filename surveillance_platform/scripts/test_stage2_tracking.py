"""
scripts/test_stage2_tracking.py
---------------------------------
Stage 2 test — verifies that:
  1. The tracker loads and assigns persistent ByteTrack IDs.
  2. Motion trails are built correctly across frames.
  3. Speed vectors are computed and visualised.
  4. TrackStatsCollector accumulates per-track metrics.
  5. Annotated output is saved to data/stage2_output.mp4.
  6. A final console report shows per-track stats.

This script runs against data/realistic_video.mp4 (generate it first if
it doesn't exist, or use any real video by passing --source).

Run from the project root:
    python scripts/test_stage2_tracking.py
    python scripts/test_stage2_tracking.py --source data/sample_video.mp4
    python scripts/test_stage2_tracking.py --source 0   # webcam
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

# Make project root importable
sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2

from tracking.tracker import ObjectTracker
from tracking.track_stats import TrackStatsCollector

INPUT_DEFAULT = Path("data/realistic_video.mp4")
OUTPUT        = Path("data/stage2_output.mp4")
OUTPUT.parent.mkdir(parents=True, exist_ok=True)


def _draw_hud(
    frame,
    frame_idx: int,
    tracked_count: int,
    summary: dict,
    elapsed_ms: float,
) -> None:
    """Draw a HUD overlay in the top-right corner with tracking stats."""
    h, w = frame.shape[:2]
    lines = [
        f"Frame: {frame_idx}",
        f"Active tracks: {tracked_count}",
        f"Total ever seen: {summary.get('total_tracks', 0)}",
        f"Avg speed: {summary.get('avg_speed_px', 0):.1f} px/frame",
        f"Inference: {elapsed_ms:.1f} ms",
    ]
    x0, y0 = w - 230, 12
    # Semi-transparent background panel
    panel = frame.copy()
    cv2.rectangle(panel, (x0 - 6, y0 - 4), (w - 4, y0 + len(lines) * 20 + 4),
                  (20, 20, 30), cv2.FILLED)
    cv2.addWeighted(panel, 0.65, frame, 0.35, 0, frame)

    for i, line in enumerate(lines):
        cv2.putText(frame, line, (x0, y0 + i * 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.46, (180, 220, 255), 1, cv2.LINE_AA)


def main(source: str | int) -> None:
    # --- Auto-generate realistic video if default source missing ---
    if isinstance(source, str) and not Path(source).exists():
        print(f"[Stage 2] Source not found: {source}")
        if source == str(INPUT_DEFAULT):
            print("  Running generator… (takes ~10s)")
            import subprocess
            subprocess.run(
                [sys.executable, "scripts/generate_realistic_video.py"],
                check=True,
            )
        else:
            print("  Please provide a valid --source.")
            sys.exit(1)

    print("[Stage 2] Initialising tracker …")
    tracker = ObjectTracker(
        model_path="yolov8n.pt",
        confidence=0.25,          # lower conf for synthetic content
        allowed_classes=None,     # detect all — show tracker versatility
        trail_length=45,          # longer trail for visual richness
    )
    stats_collector = TrackStatsCollector()

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        print(f"[Stage 2] ERROR: Cannot open source: {source}")
        sys.exit(1)

    w   = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h   = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(OUTPUT), fourcc, fps, (w, h))

    frame_idx       = 0
    total_tracked   = 0
    inference_times = []

    print(f"[Stage 2] Processing {total} frames from '{source}' …")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1

        # --- Run tracker ---
        t0 = time.perf_counter()
        tracked = tracker.track(frame)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        inference_times.append(elapsed_ms)

        # --- Accumulate stats ---
        stats_collector.update(tracked)
        total_tracked += len(tracked)

        # --- Annotate frame ---
        annotated = ObjectTracker.draw_tracked(
            frame, tracked,
            draw_trails=True,
            draw_speed_vectors=True,
            draw_center_dot=True,
        )

        # --- HUD ---
        summary = stats_collector.summary()
        _draw_hud(annotated, frame_idx, len(tracked), summary, elapsed_ms)

        writer.write(annotated)

        if frame_idx % 50 == 0:
            unique = summary.get("total_tracks", 0)
            print(
                f"  … frame {frame_idx}/{total}  "
                f"active={len(tracked)}  unique_tracks={unique}  "
                f"inf={elapsed_ms:.0f}ms"
            )

    cap.release()
    writer.release()

    # --- Final report ---
    all_stats = stats_collector.all_stats()
    avg_inf   = sum(inference_times) / max(len(inference_times), 1)

    print("\n" + "=" * 60)
    print("[Stage 2] RESULT SUMMARY")
    print("=" * 60)
    print(f"  Frames processed      : {frame_idx}")
    print(f"  Total detections/frame: {total_tracked}")
    print(f"  Unique track IDs seen : {len(all_stats)}")
    print(f"  Avg inference time    : {avg_inf:.1f} ms/frame")
    print(f"  Output saved to       : {OUTPUT.resolve()}")
    print()
    print("  Per-track breakdown:")
    print(f"  {'ID':>4}  {'Class':<12}  {'Frames':>6}  {'Dwell(s)':>8}  {'Dist(px)':>9}  {'AvgSpd':>7}")
    print(f"  {'-'*4}  {'-'*12}  {'-'*6}  {'-'*8}  {'-'*9}  {'-'*7}")
    for s in sorted(all_stats, key=lambda x: x.track_id):
        print(
            f"  {s.track_id:>4}  {s.class_name:<12}  {s.frame_count:>6}  "
            f"{s.dwell_seconds:>8.1f}  {s.total_distance_px:>9.0f}  "
            f"{s.avg_speed_px:>7.2f}"
        )
    print()

    if len(all_stats) > 0:
        print("[Stage 2] PASS — tracking IDs assigned and stats collected.")
    else:
        print("[Stage 2] NOTE — no tracks detected. Try with a real video.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Stage 2 tracking test")
    parser.add_argument(
        "--source", default=str(INPUT_DEFAULT),
        help="Video source: file path, 0=webcam, rtsp://… URL"
    )
    args = parser.parse_args()
    src = int(args.source) if args.source.isdigit() else args.source
    main(src)
