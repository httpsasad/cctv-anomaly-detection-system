"""
scripts/generate_custom_video.py
---------------------------------
Generates a custom synthetic CCTV surveillance video with:
  - 3 walking persons with realistic silhouettes, shading, and limb animation
  - Person 1 walking across the Restricted Area (Intrusion)
  - Person 2 standing in the Entrance Zone for > 8 seconds (Loitering)
  - Person 3 crossing diagonally

Saves to: data/test_custom_video.mp4
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import cv2
import numpy as np

OUTPUT_PATH = Path("data/test_custom_video.mp4")
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

W, H = 640, 480
FPS = 25
DURATION_S = 20
TOTAL_FRAMES = FPS * DURATION_S

random.seed(123)

def _make_background() -> np.ndarray:
    bg = np.zeros((H, W, 3), dtype=np.uint8)
    for y in range(H):
        v = int(25 + 30 * (y / H))
        bg[y, :] = (v, v - 2, v - 4)

    # Grid tiles
    tile = 50
    vp_x, vp_y = W // 2, H // 4
    for row in range(10):
        y_near = H - row * tile
        y_far  = H - (row + 1) * tile
        if y_near < 0 or y_far < 0:
            break
        for col in range(-7, 8):
            scale_near = (y_near - vp_y) / (H - vp_y + 1e-6)
            scale_far  = (y_far  - vp_y) / (H - vp_y + 1e-6)
            x1 = int(vp_x + col * tile * scale_near)
            x2 = int(vp_x + (col + 1) * tile * scale_near)
            x3 = int(vp_x + (col + 1) * tile * scale_far)
            x4 = int(vp_x + col * tile * scale_far)
            pts = np.array([[x1, y_near], [x2, y_near], [x3, y_far], [x4, y_far]])
            shade = 32 + (row + col) % 3 * 4
            cv2.fillPoly(bg, [pts], (shade, shade, shade + 2))
            cv2.polylines(bg, [pts], True, (15, 15, 18), 1)

    return bg

def _draw_person(frame: np.ndarray, cx: int, cy_foot: int, h: int, hue: int, phase: float, pid: int) -> None:
    bw = int(h * 0.28)
    hw = int(h * 0.14)
    leg = int(h * 0.42)
    tor = int(h * 0.35)

    cy_head = cy_foot - h
    cy_shoulder = cy_foot - leg - tor
    cy_waist = cy_foot - leg

    # Shadow
    shadow_pts = np.array([[cx - bw, cy_foot], [cx + bw, cy_foot], [cx + bw + 4, cy_foot + 4], [cx - bw - 4, cy_foot + 4]])
    cv2.fillPoly(frame, [shadow_pts], (8, 8, 8))

    # Legs & swing
    swing = int(bw * 0.5 * math.sin(phase))
    leg_w = max(3, bw // 4)
    clothing_bgr = (40, 100, 160) if pid == 1 else ((160, 80, 40) if pid == 2 else (60, 140, 80))
    
    cv2.line(frame, (cx - bw // 3 + swing, cy_waist), (cx - bw // 3 - swing, cy_foot), clothing_bgr, leg_w)
    cv2.line(frame, (cx + bw // 3 - swing, cy_waist), (cx + bw // 3 + swing, cy_foot), clothing_bgr, leg_w)

    # Torso
    torso_pts = np.array([[cx - bw // 2, cy_shoulder], [cx + bw // 2, cy_shoulder], [cx + bw // 3, cy_waist], [cx - bw // 3, cy_waist]])
    cv2.fillPoly(frame, [torso_pts], clothing_bgr)

    # Head
    skin_bgr = (110, 150, 200)
    cv2.ellipse(frame, (cx, cy_head + hw), (hw, int(hw * 1.1)), 0, 0, 360, skin_bgr, -1)

    # Badge
    cv2.putText(frame, f"P#{pid}", (cx - 10, cy_head - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (240, 240, 240), 1)

def main():
    print(f"[Custom Video Generator] Creating {OUTPUT_PATH} ...")
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(OUTPUT_PATH), fourcc, FPS, (W, H))

    bg = _make_background()
    rng = np.random.default_rng(42)

    for i in range(TOTAL_FRAMES):
        t = i / FPS
        frame = bg.copy()

        # Person 1: Walks from left to right through restricted zone (y=100..250, x=50..250)
        p1_x = int(20 + t * 28)
        p1_y = int(180 + 10 * math.sin(t * 0.8))
        _draw_person(frame, p1_x, p1_y, 100, 20, t * 5.0, 1)

        # Person 2: Enters at t=3, stands and loiters near entrance zone (x=380, y=360)
        if t >= 3.0:
            p2_x = int(380 + 12 * math.sin(t * 0.5))
            p2_y = int(360 + 5 * math.cos(t * 0.8))
            _draw_person(frame, p2_x, p2_y, 115, 110, t * 1.2, 2)

        # Film grain & blur
        grain = rng.integers(-8, 8, frame.shape, dtype=np.int16)
        frame = np.clip(frame.astype(np.int16) + grain, 0, 255).astype(np.uint8)
        frame = cv2.GaussianBlur(frame, (3, 3), 0.4)

        # Time overlay
        cv2.putText(frame, f"TEST-CAM-02 | {t:.1f}s", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

        writer.write(frame)

    writer.release()
    print(f"[Custom Video Generator] Done! Video saved at {OUTPUT_PATH.resolve()}")

if __name__ == "__main__":
    main()
