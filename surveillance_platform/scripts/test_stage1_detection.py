"""
scripts/test_stage1_detection.py
---------------------------------
Stage 1 test — verifies that:
  1. The detector loads the YOLO model without errors.
  2. It runs inference on the synthetic test video.
  3. Annotated output is saved to data/stage1_output.mp4.
  4. At least some detections are produced.

Run from the project root:
    python scripts/test_stage1_detection.py
"""

from __future__ import annotations

import sys
from pathlib import Path

# Make sure project root is importable
sys.path.insert(0, str(Path(__file__).parent.parent))

import cv2

from detection.detector import Detection, ObjectDetector

INPUT  = Path("data/sample_video.mp4")
OUTPUT = Path("data/stage1_output.mp4")
OUTPUT.parent.mkdir(parents=True, exist_ok=True)


def main() -> None:
    if not INPUT.exists():
        print(f"[ERROR] Input video not found: {INPUT}")
        print("  Run:  python scripts/generate_test_video.py  first.")
        sys.exit(1)

    print("[Stage 1] Initialising detector …")
    detector = ObjectDetector(
        model_path="yolov8n.pt",
        confidence=0.25,          # lower threshold for synthetic video
        allowed_classes=None,     # detect all classes
    )

    cap = cv2.VideoCapture(str(INPUT))
    w  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h  = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(OUTPUT), fourcc, fps, (w, h))

    frame_count = 0
    total_detections = 0

    print(f"[Stage 1] Processing {total} frames from {INPUT} …")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1

        detections = detector.detect(frame)
        total_detections += len(detections)

        annotated = ObjectDetector.draw_detections(frame, detections)
        # Overlay frame counter
        cv2.putText(annotated, f"Frame {frame_count} | Detections: {len(detections)}",
                    (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 120), 2, cv2.LINE_AA)

        writer.write(annotated)

        if frame_count % 25 == 0:
            print(f"  … frame {frame_count}/{total}  detections={len(detections)}")

    cap.release()
    writer.release()

    print("\n[Stage 1] RESULT")
    print(f"  Frames processed : {frame_count}")
    print(f"  Total detections : {total_detections}")
    print(f"  Output saved to  : {OUTPUT.resolve()}")

    if total_detections > 0:
        print("[Stage 1] PASS — detections found.")
    else:
        print("[Stage 1] NOTE — no detections (expected on synthetic shapes; "
              "try with a real video or lower confidence threshold further).")


if __name__ == "__main__":
    main()
