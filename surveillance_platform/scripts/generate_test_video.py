"""
scripts/generate_test_video.py
------------------------------
Generates a synthetic test video (640x480, 10 seconds at 25 fps) using
OpenCV drawing primitives — simulates two "persons" (coloured rectangles)
moving across the frame, one of which enters the restricted zone.

Run:
    python scripts/generate_test_video.py
    # → data/sample_video.mp4
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import cv2
import numpy as np

OUTPUT_PATH = Path("data/sample_video.mp4")
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

W, H = 640, 480
FPS = 25
DURATION_S = 15
TOTAL_FRAMES = FPS * DURATION_S


def draw_person(frame: np.ndarray, cx: int, cy: int, pid: int, color) -> None:
    """Draw a stylised 'person' silhouette (head + body rectangle)."""
    # Body
    bw, bh = 30, 55
    cv2.rectangle(frame, (cx - bw // 2, cy - bh // 2), (cx + bw // 2, cy + bh // 2), color, -1)
    # Head
    cv2.circle(frame, (cx, cy - bh // 2 - 14), 14, color, -1)
    # ID label
    cv2.putText(frame, f"P{pid}", (cx - 10, cy + bh // 2 + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)


def main() -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(OUTPUT_PATH), fourcc, FPS, (W, H))

    if not writer.isOpened():
        print("ERROR: VideoWriter failed to open — check codec support.")
        sys.exit(1)

    for i in range(TOTAL_FRAMES):
        t = i / FPS  # time in seconds

        # --- Background gradient ---
        frame = np.zeros((H, W, 3), dtype=np.uint8)
        frame[:] = (25, 25, 35)  # dark-navy background
        # Subtle grid
        for gx in range(0, W, 40):
            cv2.line(frame, (gx, 0), (gx, H), (40, 40, 50), 1)
        for gy in range(0, H, 40):
            cv2.line(frame, (0, gy), (W, gy), (40, 40, 50), 1)

        # --- Zone outlines (preview only — engine draws filled polys) ---
        zone1_pts = np.array([[32, 24], [288, 24], [288, 216], [32, 216]], np.int32)
        zone2_pts = np.array([[352, 264], [608, 264], [608, 456], [352, 456]], np.int32)
        cv2.polylines(frame, [zone1_pts.reshape(-1, 1, 2)], True, (0, 0, 180), 2)
        cv2.polylines(frame, [zone2_pts.reshape(-1, 1, 2)], True, (0, 120, 200), 2)
        cv2.putText(frame, "RESTRICTED", (40, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 80, 255), 1)
        cv2.putText(frame, "ENTRANCE",  (360, 260), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 140, 255), 1)

        # --- Person 1: walks L→R, enters restricted zone (t=2→6s) ---
        p1x = int(50 + (W - 100) * min(t / 10.0, 1.0))
        p1y = int(H * 0.25)
        draw_person(frame, p1x, p1y, 1, (100, 220, 100))  # green

        # --- Person 2: enters bottom-right quadrant at t=5, loiters ---
        if t >= 5:
            p2_progress = min((t - 5) / 3.0, 1.0)
            p2x = int(W * 0.60 + 60 * math.sin(t * 0.8))  # slight oscillation → loitering
            p2y = int(H * 0.75 + 20 * math.cos(t * 1.2))
            draw_person(frame, p2x, p2y, 2, (220, 150, 50))  # orange

        # Timestamp overlay
        cv2.putText(frame, f"t={t:.1f}s  frame={i}", (W - 200, H - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (160, 160, 160), 1, cv2.LINE_AA)

        writer.write(frame)

    writer.release()
    print(f"Test video saved to: {OUTPUT_PATH.resolve()}")
    print(f"  Resolution: {W}x{H}  |  FPS: {FPS}  |  Duration: {DURATION_S}s")


if __name__ == "__main__":
    main()
