from __future__ import annotations

import json
import math
import os
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[2]
MAPPING_PATH = ROOT / "outputs" / "v3" / "session_mapping.json"
SOURCE_VIDEO = ROOT / "data" / "V3" / "videos" / "20260424_131754-TM02HRO-StabilityTests_CAM-Doc-L_rectified.mp4"
OUTPUT_DETECTIONS_DIR = ROOT / "outputs" / "v3" / "detections"
OUTPUT_VIDEOS_DIR = ROOT / "outputs" / "v3" / "videos"
MODEL_PATH = ROOT / "yolov8n.pt"

# Camera parameters for geometric depth computation
FX = 336.296
FY = 335.481
CX = 649.672
CY = 483.029
HOOD_Y = 840
FPS = 30
MAX_RELIABLE_RANGE = 30.0  # updated from 40m to 30m
MIN_RELIABLE_RANGE = 3.0
# Note: CAM_Z and CAM_PITCH_RAD removed; depth computed from known object heights
FRAME_WIDTH = 1280
FRAME_HEIGHT = 960
ALLOWED_CLASS_IDS = [0, 1, 2, 3, 5, 7]

YOLO_CLASSES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

CSV_FIELDS = [
    "timestamp_s",
    "frame_number",
    "object_id",
    "yolo_class_id",
    "yolo_class_name",
    "confidence",
    "x1",
    "y1",
    "x2",
    "y2",
    "bbox_cx",
    "pos_x_m",
    "pos_y_m",
    "distance_m",
    "in_range",
]


def load_session_timestamp() -> str:
    if not MAPPING_PATH.exists():
        raise FileNotFoundError(f"Missing session mapping: {MAPPING_PATH}")

    mapping = json.loads(MAPPING_PATH.read_text(encoding="utf-8"))
    sessions = mapping.get("sessions", [])
    if not sessions:
        raise RuntimeError("Session mapping does not contain any sessions")

    session = sessions[0]
    timestamp = session.get("timestamp")
    mapped_video = Path(session.get("front_video", ""))

    if timestamp is None:
        raise RuntimeError("Session mapping is missing a timestamp")

    if mapped_video.exists() and mapped_video.resolve() != SOURCE_VIDEO.resolve():
        print(f"WARNING: session mapping front video does not match source video: {mapped_video}")

    return str(timestamp)


def validate_inputs() -> bool:
    print("=== VALIDATION ===")

    if not SOURCE_VIDEO.exists():
        print(f"MISSING: source video {SOURCE_VIDEO}")
        return False
    print(f"OK: source video {SOURCE_VIDEO.name}")

    if not MODEL_PATH.exists():
        print(f"MISSING: YOLO model {MODEL_PATH}")
        return False
    print(f"OK: YOLO model {MODEL_PATH.name}")

    OUTPUT_DETECTIONS_DIR.mkdir(parents=True, exist_ok=True)
    OUTPUT_VIDEOS_DIR.mkdir(parents=True, exist_ok=True)
    print("OK: output directories ready")

    return True


def load_models() -> YOLO:
    """Load YOLO model only (using geometric depth, no neural network depth)."""
    yolo_model = YOLO(str(MODEL_PATH))
    print("YOLO model loaded")
    return yolo_model


def compute_geometric_depth(x1: int, y1: int, x2: int, y2: int) -> tuple[float | None, float | None, float | None]:
    """
    Compute forward distance and lateral offset using geometric formula.
    
    Uses the bottom edge of the bounding box and camera parameters to compute
    the 3D position of the object.
    
    Args:
        x1, y1, x2, y2: Bounding box coordinates in pixels
    
    Returns:
        (pos_x, pos_y, euclidean) in meters, or (None, None, None) if invalid
    """
    # This function is intentionally deprecated: depth is computed from known object heights.
    # Keep a fallback that returns None to force calling code to use the height-based method.
    return None, None, None


KNOWN_HEIGHTS = {
    'car': 1.5,
    'bus': 3.2,
    'truck': 3.5,
    'person': 1.7,
    'motorcycle': 1.2,
    'bicycle': 1.1,
}


def compute_depth_from_height(x1: int, y1: int, x2: int, y2: int, class_name: str) -> tuple[float | None, float | None, float | None]:
    """Compute forward distance using known object height and bbox pixel height.

    pos_x = (known_h * FY) / box_height_px
    pos_y = pos_x * (x_center - CX) / FX
    """
    # Hood mask already checked by caller; enforce small-box guard
    box_height_px = int(y2) - int(y1)
    if box_height_px <= 5:
        return None, None, None

    known_h = KNOWN_HEIGHTS.get(class_name)
    if known_h is None:
        return None, None, None

    # Compute forward distance (meters)
    pos_x = (known_h * FY) / float(box_height_px)

    # Range guard
    if pos_x < MIN_RELIABLE_RANGE or pos_x > MAX_RELIABLE_RANGE:
        return None, None, None

    x_center = (x1 + x2) / 2.0
    pos_y = pos_x * (x_center - CX) / FX

    euclidean = math.sqrt(pos_x**2 + pos_y**2)

    return round(pos_x, 1), round(pos_y, 1), round(euclidean, 1)


def resize_frame(frame_bgr: np.ndarray) -> np.ndarray:
    if frame_bgr.shape[1] != FRAME_WIDTH or frame_bgr.shape[0] != FRAME_HEIGHT:
        return cv2.resize(frame_bgr, (FRAME_WIDTH, FRAME_HEIGHT), interpolation=cv2.INTER_LINEAR)
    return frame_bgr


def draw_label(frame: np.ndarray, x1: int, y1: int, label: str, color: tuple[int, int, int]) -> None:
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.5
    thickness = 1
    (text_width, text_height), baseline = cv2.getTextSize(label, font, scale, thickness)
    text_x = x1
    text_y = max(y1 - 6, text_height + 8)
    bg_x1 = text_x
    bg_y1 = max(text_y - text_height - baseline - 4, 0)
    bg_x2 = min(bg_x1 + text_width + 8, frame.shape[1] - 1)
    bg_y2 = min(text_y + baseline, frame.shape[0] - 1)

    cv2.rectangle(frame, (bg_x1, bg_y1), (bg_x2, bg_y2), color, -1)
    cv2.putText(frame, label, (bg_x1 + 4, text_y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)


def overlay_info_box(frame: np.ndarray, frame_number: int, total_frames: int, detections_count: int) -> None:
    text_lines = [
        f"Frame: {frame_number}/{total_frames}",
        f"Time: {frame_number / FPS:.2f}s",
        f"Detections: {detections_count}",
    ]

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = 0.55
    thickness = 1
    line_gap = 6

    sizes = [cv2.getTextSize(line, font, scale, thickness) for line in text_lines]
    text_width = max(size[0][0] for size in sizes)
    text_height = sum(size[0][1] for size in sizes) + line_gap * (len(text_lines) - 1)

    padding = 10
    box_w = text_width + padding * 2
    box_h = text_height + padding * 2
    x2 = frame.shape[1] - 12
    y1 = 12
    x1 = max(x2 - box_w, 0)
    y2 = min(y1 + box_h, frame.shape[0] - 1)

    overlay = frame.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)

    cursor_y = y1 + padding + sizes[0][0][1]
    for line, size in zip(text_lines, sizes):
        cv2.putText(frame, line, (x1 + padding, cursor_y), font, scale, (255, 255, 255), thickness, cv2.LINE_AA)
        cursor_y += size[0][1] + line_gap


def process_video(timestamp: str, yolo_model: YOLO) -> tuple[pd.DataFrame, Path]:
    output_csv_path = OUTPUT_DETECTIONS_DIR / f"{timestamp}_front_detections.csv"
    output_video_path = OUTPUT_VIDEOS_DIR / f"{timestamp}_FC_depth_annotated.mp4"

    cap = cv2.VideoCapture(str(SOURCE_VIDEO))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {SOURCE_VIDEO}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    if total_frames <= 0:
        total_frames = 0

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_video_path), fourcc, FPS, (FRAME_WIDTH, FRAME_HEIGHT))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError(f"Could not open video writer: {output_video_path}")

    detections: list[dict[str, object]] = []
    frame_number = 0
    class_counts: Counter[str] = Counter()
    total_detections = 0
    in_range_detections = 0
    frame_264_detections: list[dict[str, object]] = []

    while True:
        ret, frame_bgr = cap.read()
        if not ret:
            break

        frame_number += 1
        
        if frame_bgr.shape[1] != FRAME_WIDTH or frame_bgr.shape[0] != FRAME_HEIGHT:
            frame_bgr = cv2.resize(frame_bgr, (FRAME_WIDTH, FRAME_HEIGHT), interpolation=cv2.INTER_LINEAR)

        annotated_frame = frame_bgr.copy()

        if HOOD_Y < annotated_frame.shape[0]:
            annotated_frame[HOOD_Y:, :] = (35, 35, 35)

        frame_detections_count = 0

        try:
            results = yolo_model.track(
                annotated_frame,
                tracker="bytetrack.yaml",
                persist=True,
                verbose=False,
                conf=0.25,
                classes=ALLOWED_CLASS_IDS,
                device="cpu",
            )
        except Exception as exc:
            print(f"WARNING: YOLO failed on frame {frame_number}: {exc}")
            results = []

        if results and len(results) > 0:
            result = results[0]
            boxes = getattr(result, "boxes", None)

            if boxes is not None and len(boxes) > 0:
                xyxy = boxes.xyxy.cpu().numpy()
                class_ids = boxes.cls.cpu().numpy().astype(int)
                confidences = boxes.conf.cpu().numpy()
                track_ids = None
                if getattr(boxes, "id", None) is not None:
                    try:
                        track_ids = boxes.id.cpu().numpy().astype(int)
                    except Exception:
                        track_ids = None

                for idx in range(xyxy.shape[0]):
                    yolo_class_id = int(class_ids[idx])
                    if yolo_class_id not in YOLO_CLASSES:
                        continue

                    x1, y1, x2, y2 = [int(round(value)) for value in xyxy[idx].tolist()]
                    x1 = max(0, min(x1, FRAME_WIDTH - 1))
                    y1 = max(0, min(y1, FRAME_HEIGHT - 1))
                    x2 = max(0, min(x2, FRAME_WIDTH - 1))
                    y2 = max(0, min(y2, FRAME_HEIGHT - 1))

                    if x2 <= x1 or y2 <= y1:
                        continue
                    if y2 >= HOOD_Y:
                        continue

                    # Compute depth using known-object-height method
                    yolo_class_name = YOLO_CLASSES[yolo_class_id]
                    pos_x, pos_y, euclidean = compute_depth_from_height(x1, y1, x2, y2, yolo_class_name)

                    # Skip detections where depth could not be computed
                    if pos_x is None:
                        continue

                    bbox_cx = (x1 + x2) / 2.0
                    in_range = (pos_x >= MIN_RELIABLE_RANGE and pos_x <= MAX_RELIABLE_RANGE)

                    confidence = float(confidences[idx])
                    object_id = -1
                    if track_ids is not None and idx < len(track_ids):
                        object_id = int(track_ids[idx])

                    yolo_class_name = YOLO_CLASSES[yolo_class_id]
                    detection_dict = {
                        "timestamp_s": round(frame_number / FPS, 3),
                        "frame_number": frame_number,
                        "object_id": object_id,
                        "yolo_class_id": yolo_class_id,
                        "yolo_class_name": yolo_class_name,
                        "confidence": round(confidence, 3),
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                        "bbox_cx": round(bbox_cx, 1),
                        "pos_x_m": pos_x,
                        "pos_y_m": pos_y,
                        "distance_m": euclidean,
                        "in_range": in_range,
                    }
                    detections.append(detection_dict)
                    
                    # Store frame 264 detections for sanity check
                    if frame_number == 264:
                        frame_264_detections.append(detection_dict)
                    
                    class_counts[yolo_class_name] += 1
                    total_detections += 1
                    if in_range:
                        in_range_detections += 1

                    color = (0, 255, 0) if in_range else (160, 160, 160)
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                    draw_label(annotated_frame, x1, y1, f"{yolo_class_name} {pos_x}m", color)
                    frame_detections_count += 1

        overlay_info_box(annotated_frame, frame_number, total_frames, frame_detections_count)
        writer.write(annotated_frame)

        if frame_number % 300 == 0:
            print(f"Frame {frame_number}/{total_frames} | Detections: {frame_detections_count}")

    cap.release()
    writer.release()

    df = pd.DataFrame(detections, columns=CSV_FIELDS)
    df.to_csv(output_csv_path, index=False)

    print("\n=== PROCESSING COMPLETE ===")
    print(f"Frames processed: {frame_number}")
    print(f"Total detections: {total_detections}")

    in_range_pct = (in_range_detections / total_detections * 100.0) if total_detections else 0.0
    print(f"In-range detections (<=30m): {in_range_detections} ({in_range_pct:.1f}%)")
    print(f"Classes detected: {dict(sorted(class_counts.items()))}")

    # Sanity check: print frame 264 detections
    if frame_264_detections:
        print(f"\n=== SANITY CHECK: Frame 264 detections ({len(frame_264_detections)} total) ===")
        for det in frame_264_detections:
            box_h = det['y2'] - det['y1']
            print(f"  {det['yolo_class_name']} | box_height_px={box_h} | pos_x={det['pos_x_m']} | pos_y={det['pos_y_m']}")

        # Check if any cars are between 5m and 20m
        cars_in_band = [d for d in frame_264_detections if d['yolo_class_name'] == 'car' and 5.0 <= d['pos_x_m'] <= 20.0]
        if not cars_in_band:
            print("  WARNING: No cars detected between 5m and 20m in frame 264")

    csv_size_mb = output_csv_path.stat().st_size / (1024 * 1024)
    video_size_mb = output_video_path.stat().st_size / (1024 * 1024)
    print(f"Detection CSV saved: {output_csv_path} ({csv_size_mb:.1f} MB)")
    print(f"Video saved: {output_video_path} ({video_size_mb:.1f} MB)")

    if total_detections < 100:
        print("Low detection count — check model loading and video path")

    return df, output_video_path


def main() -> None:
    try:
        timestamp = load_session_timestamp()
    except Exception as exc:
        print(f"ERROR: could not load session mapping: {exc}")
        return

    print(f"Session timestamp: {timestamp}")
    print(f"Source video: {SOURCE_VIDEO}")
    print(f"Session mapping: {MAPPING_PATH}")

    if not validate_inputs():
        return

    try:
        yolo_model = load_models()
    except Exception as exc:
        print(f"ERROR: failed to load models: {exc}")
        return

    try:
        df, _ = process_video(timestamp, yolo_model)
    except Exception as exc:
        print(f"ERROR: processing failed: {exc}")
        return

    if df.empty:
        print("WARNING: no detections were written")


if __name__ == "__main__":
    main()