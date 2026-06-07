from __future__ import annotations

import glob
import sys
import traceback
from pathlib import Path

import cv2
from ultralytics import YOLO


PROJECT_ROOT = Path(r"C:\Users\MSI\Desktop\project\depth_estimation")
FRAMES_DIR = PROJECT_ROOT / "outputs" / "frames"
OUTPUT_PATH = FRAMES_DIR / "yolo_test_result.png"

VEHICLE_CLASSES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}


def select_frame_path() -> Path:
    frame_paths = sorted(glob.glob(str(FRAMES_DIR / "*.png")))
    if not frame_paths:
        raise FileNotFoundError(f"No .png files found in {FRAMES_DIR}")
    return Path(frame_paths[0])


def main() -> None:
    frame_path = select_frame_path()
    print(f"Selected frame: {frame_path.name}")

    frame_bgr = cv2.imread(str(frame_path))
    if frame_bgr is None:
        raise RuntimeError(f"Failed to read frame: {frame_path}")

    model = YOLO("yolov8n.pt")

    results = model(frame_bgr, conf=0.3, verbose=False)
    result = results[0]

    detections_found = 0
    if result.boxes is not None:
        boxes = result.boxes
        class_ids = boxes.cls.detach().cpu().numpy().astype(int)
        confidences = boxes.conf.detach().cpu().numpy()
        coordinates = boxes.xyxy.detach().cpu().numpy()

        for class_id, confidence, bbox in zip(class_ids, confidences, coordinates):
            if class_id not in VEHICLE_CLASSES:
                continue

            x1, y1, x2, y2 = [int(round(value)) for value in bbox]
            class_name = VEHICLE_CLASSES[class_id]
            print(f"  [{class_name}] conf={confidence:.2f} bbox=({x1},{y1},{x2},{y2})")

            cv2.rectangle(frame_bgr, (x1, y1), (x2, y2), (0, 255, 0), 2)
            label = f"{class_name} {confidence:.2f}"
            text_y = max(y1 - 10, 20)
            cv2.putText(
                frame_bgr,
                label,
                (x1, text_y),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
                cv2.LINE_AA,
            )
            detections_found += 1

    if detections_found == 0:
        print("WARNING: 0 vehicles detected")

    cv2.imwrite(str(OUTPUT_PATH), frame_bgr)
    print(f"Total vehicle detections found: {detections_found}")
    print(f"Saved annotated frame: {OUTPUT_PATH}")
    print("YOLO SMOKE TEST PASSED")


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)