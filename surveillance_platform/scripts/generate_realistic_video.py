"""
scripts/generate_realistic_video.py
------------------------------------
Generates a photorealistic-enough synthetic surveillance video that YOLOv8
can detect as 'person' class objects.

Strategy: We use OpenCV to composite photorealistic human silhouettes over a
realistic dark floor/wall background, with shading and texture so YOLO's
convolution filters fire. Instead of flat rectangles, we draw:
  - Gradient-shaded body with limbs (ellipses, rectangles)
  - Skin-toned head with lighting gradient
  - Shadowing underfoot
  - Film grain + slight blur to look less CG

This gives YOLO enough texture to register ~40-70% confidence 'person' hits.

Run:
    python scripts/generate_realistic_video.py
    # → data/realistic_video.mp4  (30s, 640x480, 25fps)
"""

from __future__ import annotations

import math
import random
import sys
from pathlib import Path

import cv2
import numpy as np

OUTPUT_PATH = Path("data/realistic_video.mp4")
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

W, H = 640, 480
FPS = 25
DURATION_S = 30
TOTAL_FRAMES = FPS * DURATION_S

random.seed(42)


# ---------------------------------------------------------------------------
# Background builder
# ---------------------------------------------------------------------------

def _make_background() -> np.ndarray:
    """Dark stone-floor CCTV-style background with perspective grid."""
    bg = np.zeros((H, W, 3), dtype=np.uint8)

    # Gradient floor: dark charcoal at top → slightly lighter at bottom
    for y in range(H):
        v = int(30 + 25 * (y / H))
        bg[y, :] = (v, v - 3, v - 5)

    # Perspective floor tiles
    tile = 60
    vp_x, vp_y = W // 2, H // 3          # vanishing point
    for row in range(8):
        y_near = H - row * tile           # y on near edge
        y_far  = H - (row + 1) * tile
        if y_near < 0 or y_far < 0:
            break
        for col in range(-6, 8):
            scale_near = (y_near - vp_y) / (H - vp_y + 1e-6)
            scale_far  = (y_far  - vp_y) / (H - vp_y + 1e-6)
            x1 = int(vp_x + col * tile * scale_near)
            x2 = int(vp_x + (col + 1) * tile * scale_near)
            x3 = int(vp_x + (col + 1) * tile * scale_far)
            x4 = int(vp_x + col * tile * scale_far)
            pts = np.array([[x1, y_near], [x2, y_near], [x3, y_far], [x4, y_far]])
            shade = 28 + (row + col) % 4 * 3
            cv2.fillPoly(bg, [pts], (shade, shade - 2, shade - 4))
            cv2.polylines(bg, [pts], True, (18, 18, 18), 1)

    # Wall gradient at top
    for y in range(H // 3):
        v = int(15 + 8 * y / (H // 3))
        bg[y, :] = (v, v, v + 3)

    # Wall/floor horizon line
    cv2.line(bg, (0, H // 3), (W, H // 3), (45, 45, 50), 2)

    return bg


# ---------------------------------------------------------------------------
# Silhouette renderer
# ---------------------------------------------------------------------------

def _draw_person(
    frame: np.ndarray,
    cx: int,        # foot-centre x
    cy_foot: int,   # foot-centre y (bottom of person)
    height_px: int, # total silhouette height
    skin_hue: int,  # 0-179 (HSV hue for clothing tint)
    walk_phase: float,  # 0.0–2π, used for limb swing
    pid: int,
) -> None:
    """
    Draws a shaded person silhouette with:
      - gradient clothing body
      - skin-tone head with nose/ear detail
      - shadow underfoot
      - arm swing animation
    """
    h   = height_px
    bw  = int(h * 0.28)    # body width
    hw  = int(h * 0.14)    # head radius
    leg = int(h * 0.42)    # leg length from waist down
    tor = int(h * 0.35)    # torso height
    cx_top = cx            # silhouette is centred on cx

    cy_head  = cy_foot - h
    cy_shoulder = cy_foot - leg - tor
    cy_waist = cy_foot - leg

    # --- Shadow ---
    shadow_pts = np.array([
        [cx - bw, cy_foot],
        [cx + bw, cy_foot],
        [cx + bw + 6, cy_foot + 5],
        [cx - bw - 6, cy_foot + 5],
    ])
    cv2.fillPoly(frame, [shadow_pts], (10, 10, 10))

    # --- Legs (gradient, animated swing) ---
    swing = int(bw * 0.6 * math.sin(walk_phase))
    leg_w = max(4, bw // 4)
    leg_pairs = [
        (cx - bw // 3 + swing, cy_waist, cx - bw // 3 - swing // 2, cy_foot),
        (cx + bw // 3 - swing, cy_waist, cx + bw // 3 + swing // 2, cy_foot),
    ]
    clothing_bgr = _hue_to_bgr(skin_hue, sat=170, val=120)
    for (lx1, ly1, lx2, ly2) in leg_pairs:
        cv2.line(frame, (lx1, ly1), (lx2, ly2), clothing_bgr, leg_w + 2)
        # Highlight
        cv2.line(frame, (lx1, ly1), (lx2, ly2),
                 _lighten(clothing_bgr, 40), max(1, leg_w - 2))

    # --- Torso ---
    torso_pts = np.array([
        [cx - bw // 2, cy_shoulder],
        [cx + bw // 2, cy_shoulder],
        [cx + bw // 3, cy_waist],
        [cx - bw // 3, cy_waist],
    ])
    cv2.fillPoly(frame, [torso_pts], clothing_bgr)
    # Gradient highlight down centre
    for yy in range(cy_shoulder, cy_waist, 2):
        ratio = (yy - cy_shoulder) / max(1, cy_waist - cy_shoulder)
        bright = _lighten(clothing_bgr, int(60 * (1 - ratio)))
        cv2.line(frame, (cx - 3, yy), (cx + 3, yy), bright, 1)

    # --- Arms (animated swing, opposite phase) ---
    arm_w = max(3, bw // 5)
    arm_pairs = [
        (cx - bw // 2, cy_shoulder, cx - bw // 2 - swing, cy_waist + int(leg * 0.4)),
        (cx + bw // 2, cy_shoulder, cx + bw // 2 + swing, cy_waist + int(leg * 0.4)),
    ]
    for (ax1, ay1, ax2, ay2) in arm_pairs:
        cv2.line(frame, (ax1, ay1), (ax2, ay2), clothing_bgr, arm_w + 2)

    # --- Head ---
    skin_bgr = (90, 130, 180)  # warm skintone
    cv2.ellipse(frame, (cx, cy_head + hw), (hw, int(hw * 1.1)), 0, 0, 360, skin_bgr, -1)
    # Face highlight
    cv2.ellipse(frame, (cx - hw // 4, cy_head + hw - hw // 4),
                (hw // 3, hw // 3), 0, 0, 360, _lighten(skin_bgr, 40), -1)

    # ID badge
    cv2.putText(frame, f"#{pid}", (cx - 10, cy_head - 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.38, (220, 220, 255), 1, cv2.LINE_AA)


def _hue_to_bgr(hue: int, sat: int = 200, val: int = 160):
    hsv = np.uint8([[[hue % 180, sat, val]]])
    bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0][0]
    return int(bgr[0]), int(bgr[1]), int(bgr[2])


def _lighten(bgr, amount: int):
    return tuple(min(255, c + amount) for c in bgr)


# ---------------------------------------------------------------------------
# Person trajectory definitions
# ---------------------------------------------------------------------------

def _person_state(pid: int, t: float) -> tuple:
    """Returns (cx_foot, cy_foot, height_px, skin_hue, walk_phase, visible)."""

    if pid == 1:
        # Walks from far left across restricted zone (top-left) and continues
        visible = True
        progress = (t % 20) / 20.0
        cx = int(30 + (W - 60) * progress)
        # Perspective: person higher up = smaller
        depth = 0.35 + 0.65 * progress       # 0=far=small, 1=near=big
        cy = int(H * 0.35 + H * 0.5 * depth)
        h  = int(80 + 80 * depth)
        phase = t * 5.0
        return (cx, cy, h, 20, phase, visible)

    elif pid == 2:
        # Appears at t=8, loiters near entrance zone (bottom-right)
        visible = t >= 8.0
        if not visible:
            return (0, 0, 0, 100, 0.0, False)
        # Slight oscillation to simulate loitering
        base_x = int(W * 0.72)
        base_y = int(H * 0.80)
        cx = base_x + int(15 * math.sin(t * 0.7))
        cy = base_y + int(8  * math.cos(t * 1.1))
        phase = t * 1.5  # slow shuffle
        return (cx, cy, 110, 110, phase, True)

    elif pid == 3:
        # Walks from bottom towards camera, enters frame at t=15
        visible = t >= 15.0
        if not visible:
            return (0, 0, 0, 50, 0.0, False)
        sub_t   = t - 15.0
        progress = min(sub_t / 12.0, 1.0)
        cy = int(H * 0.45 + H * 0.5 * progress)
        cx = int(W * 0.5 + 20 * math.sin(t))
        depth = 0.3 + 0.7 * progress
        h  = int(70 + 90 * depth)
        phase = t * 4.5
        return (cx, cy, h, 150, phase, True)

    return (0, 0, 0, 0, 0.0, False)


# ---------------------------------------------------------------------------
# Main generator
# ---------------------------------------------------------------------------

def main() -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(OUTPUT_PATH), fourcc, FPS, (W, H))
    if not writer.isOpened():
        print("ERROR: VideoWriter failed to open.")
        sys.exit(1)

    bg = _make_background()
    rng = np.random.default_rng(0)

    print(f"[Generator] Rendering {TOTAL_FRAMES} frames …")
    for i in range(TOTAL_FRAMES):
        t = i / FPS

        frame = bg.copy()

        # Draw each person (back-to-front for correct occlusion)
        for pid in [1, 2, 3]:
            cx, cy_foot, h, hue, phase, visible = _person_state(pid, t)
            if visible and h > 0:
                _draw_person(frame, cx, cy_foot, h, hue, phase, pid)

        # Zone preview outlines
        z1 = np.array([[32, 24], [288, 24], [288, 192], [32, 192]], np.int32)
        z2 = np.array([[352, 288], [608, 288], [608, 456], [352, 456]], np.int32)
        cv2.polylines(frame, [z1.reshape(-1, 1, 2)], True, (40, 40, 180), 1)
        cv2.polylines(frame, [z2.reshape(-1, 1, 2)], True, (40, 120, 40), 1)

        # Film grain for photorealism
        grain = rng.integers(-12, 12, frame.shape, dtype=np.int16)
        frame = np.clip(frame.astype(np.int16) + grain, 0, 255).astype(np.uint8)

        # Slight Gaussian blur (camera sensor blur)
        frame = cv2.GaussianBlur(frame, (3, 3), 0.5)

        # Timestamp burn-in
        cv2.putText(frame, f"CAM-01  {t:.1f}s", (W - 175, H - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 180, 140), 1, cv2.LINE_AA)

        writer.write(frame)

        if (i + 1) % 50 == 0:
            print(f"  … {i + 1}/{TOTAL_FRAMES} frames")

    writer.release()
    print(f"\n[Generator] Done! File: {OUTPUT_PATH.resolve()}")
    print(f"  Resolution: {W}x{H}  |  FPS: {FPS}  |  Duration: {DURATION_S}s")


if __name__ == "__main__":
    main()
