from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path

import cv2
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parent
SESSION_MAPPING_PATH = ROOT / "outputs" / "v3" / "session_mapping.json"
OUTPUT_DIR = ROOT / "outputs" / "v3" / "detections"
MODEL_PATH = ROOT / "yolov8n.pt"

DETECT_CLASS_IDS = [0, 1, 2, 3, 5, 7]

CLASS_NAMES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

FRONT_PARAMS = {
    "cam_z": 1.26,
    "cam_pitch_deg": 27.0,
    "cam_yaw_deg": 1.0,
    "cam_roll_deg": 0.0,
    "fx": 336.296,
    "fy": 335.481,
    "cx": 649.672,
    "cy": 483.029,
    "hood_y": 840,
    "max_reliable_range": 40.0,
    "fps": 30.0,
}

REAR_PARAMS = {
    "cam_z": 1.24,
    "cam_pitch_deg": 35.0,
    "cam_yaw_deg": 2.0,
    "cam_roll_deg": -14.0,
    "fx": 336.296,
    "fy": 335.481,
    "cx": 649.672,
    "cy": 483.029,
    "hood_y": None,
    "max_reliable_range": 40.0,
    "fps": 20.0,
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


def compute_distance(y2: float, cam_z: float, cam_pitch_deg: float, fy: float, cy: float):
    cam_pitch_rad = math.radians(cam_pitch_deg)
    total_angle = math.atan((y2 - cy) / fy) - cam_pitch_rad
    if total_angle <= 0:
        return None
    distance = cam_z / math.tan(total_angle)
    if distance <= 0 or distance > 200:
        return None
    return round(distance, 1)


def compute_lateral(bbox_cx: float, y2: float, pos_x: float, cam_roll_deg: float, cx: float, fx: float, cy: float):
    cam_roll_rad = math.radians(-cam_roll_deg)
    u = bbox_cx - cx
    v = y2 - cy
    u_corrected = u * math.cos(cam_roll_rad) + v * math.sin(cam_roll_rad)
    pos_y = -pos_x * u_corrected / fx
    return round(pos_y, 1)


def detect_video_type(video_path: Path):
    name = video_path.name
    if "Doc-L" in name:
        return "front", FRONT_PARAMS
    if "Doc-B" in name:
        return "rear", REAR_PARAMS
    return None, None


def safe_model_names(model: YOLO):
    names = getattr(model, "names", {})
    if isinstance(names, dict):
        return names
    if isinstance(names, list):
        return {idx: name for idx, name in enumerate(names)}
    return {}


def validate_environment():
    print(f"Session mapping: {SESSION_MAPPING_PATH}")
    if not SESSION_MAPPING_PATH.exists():
        print("ERROR: session_mapping.json not found")
        return None

    try:
        mapping = json.loads(SESSION_MAPPING_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        print(f"ERROR: failed to read session mapping: {exc}")
        return None

    sessions = mapping.get("sessions", [])
    print(f"Sessions in mapping: {len(sessions)}")
    if len(sessions) != 3:
        print("ERROR: expected 3 sessions in mapping")
        return None

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Detection output directory: {OUTPUT_DIR}")

    missing_files = 0
    for session in sessions:
        for key in ("front_video", "rear_video"):
            video_path = Path(session[key])
            if video_path.exists():
                cap = cv2.VideoCapture(str(video_path))
                if cap.isOpened():
                    cap.release()
                    print(f"OK video: {video_path.name}")
                else:
                    print(f"ERROR: cannot open video: {video_path}")
                    missing_files += 1
            else:
                print(f"ERROR: missing video file: {video_path}")
                missing_files += 1

    try:
        _ = YOLO(str(MODEL_PATH))
        print(f"YOLO model loadable: {MODEL_PATH.name}")
    except Exception as exc:
        print(f"ERROR: failed to load YOLO model: {exc}")
        return None

    if missing_files:
        print(f"WARNING: {missing_files} video validation issue(s) found; processing will continue")

    return mapping


def process_video(video_path: Path, timestamp: str, camera_name: str, params: dict, model_path: Path):
    output_path = OUTPUT_DIR / f"{timestamp}_{camera_name}_detections.csv"
    model = YOLO(str(model_path))
    names = safe_model_names(model)

    total_frames = 0
    detections_written = 0
    in_range_count = 0
    out_of_range_count = 0
    class_counts = Counter()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"Processed: {video_path.name}")
        print("  ERROR: could not open video")
        with output_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
            writer.writeheader()
        print(f"  CSV saved: {output_path}")
        return False
    cap.release()

    with output_path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=CSV_FIELDS)
        writer.writeheader()

        try:
            results = model.track(
                source=str(video_path),
                stream=True,
                persist=True,
                tracker="bytetrack.yaml",
                device="cpu",
                conf=0.25,
                classes=DETECT_CLASS_IDS,
                verbose=False,
            )
        except Exception as exc:
            print(f"Processed: {video_path.name}")
            print(f"  ERROR: YOLO track failed to start: {exc}")
            print(f"  CSV saved: {output_path}")
            return False

        for frame_number, result in enumerate(results, start=1):
            total_frames = frame_number
            try:
                boxes = getattr(result, "boxes", None)
                if boxes is None or len(boxes) == 0:
                    continue

                xyxy = boxes.xyxy.cpu().numpy()
                class_ids = boxes.cls.cpu().numpy().astype(int)
                confidences = boxes.conf.cpu().numpy()

                track_ids = None
                if getattr(boxes, "id", None) is not None:
                    try:
                        track_ids = boxes.id.cpu().numpy().astype(int)
                    except Exception:
                        track_ids = None

                timestamp_s = round(frame_number / params["fps"], 3)

                for idx in range(xyxy.shape[0]):
                    class_id = int(class_ids[idx])
                    if class_id not in DETECT_CLASS_IDS:
                        continue

                    x1, y1, x2, y2 = [float(value) for value in xyxy[idx].tolist()]
                    if params["hood_y"] is not None and y2 >= params["hood_y"]:
                        continue

                    pos_x = compute_distance(
                        y2=y2,
                        cam_z=params["cam_z"],
                        cam_pitch_deg=params["cam_pitch_deg"],
                        fy=params["fy"],
                        cy=params["cy"],
                    )
                    if pos_x is None:
                        continue

                    bbox_cx = (x1 + x2) / 2.0
                    pos_y = compute_lateral(
                        bbox_cx=bbox_cx,
                        y2=y2,
                        pos_x=pos_x,
                        cam_roll_deg=params["cam_roll_deg"],
                        cx=params["cx"],
                        fx=params["fx"],
                        cy=params["cy"],
                    )
                    distance_m = round(math.sqrt(pos_x ** 2 + pos_y ** 2), 1)
                    in_range = pos_x <= params["max_reliable_range"]

                    object_id = -1
                    if track_ids is not None and idx < len(track_ids):
                        try:
                            object_id = int(track_ids[idx])
                        except Exception:
                            object_id = -1

                    class_name = names.get(class_id, CLASS_NAMES.get(class_id, str(class_id)))
                    confidence = float(confidences[idx])

                    writer.writerow(
                        {
                            "timestamp_s": timestamp_s,
                            "frame_number": frame_number,
                            "object_id": object_id,
                            "yolo_class_id": class_id,
                            "yolo_class_name": class_name,
                            "confidence": round(confidence, 4),
                            "x1": round(x1, 2),
                            "y1": round(y1, 2),
                            "x2": round(x2, 2),
                            "y2": round(y2, 2),
                            "bbox_cx": round(bbox_cx, 2),
                            "pos_x_m": pos_x,
                            "pos_y_m": pos_y,
                            "distance_m": distance_m,
                            "in_range": in_range,
                        }
                    )
                    detections_written += 1
                    if in_range:
                        in_range_count += 1
                    else:
                        out_of_range_count += 1
                    class_counts[class_name] += 1

            except Exception as frame_exc:
                print(f"  WARNING: skipping frame {frame_number} in {video_path.name}: {frame_exc}")
                continue

    print(f"Processed: {video_path.name}")
    print(
        f"  Frames: {total_frames} | Detections: {detections_written} | In-range: {in_range_count} | Out-of-range: {out_of_range_count}"
    )
    print(f"  Classes detected: {dict(sorted(class_counts.items()))}")
    print(f"  CSV saved: {output_path}")

    if detections_written == 0:
        print("  WARNING: no detections were written for this video")

    return True


def main():
    mapping = validate_environment()
    if mapping is None:
        return

    sessions = sorted(mapping["sessions"], key=lambda item: item["session_id"])

    processed_any = False
    for session in sessions:
        timestamp = session["timestamp"]
        for video_key, camera_name in (("front_video", "front"), ("rear_video", "rear")):
            video_path = Path(session[video_key])
            if not video_path.exists():
                print(f"Processed: {video_path.name if video_path.name else video_key}")
                print("  ERROR: missing file, skipped")
                continue

            params = FRONT_PARAMS if camera_name == "front" else REAR_PARAMS
            try:
                process_video(video_path, timestamp, camera_name, params, MODEL_PATH)
                processed_any = True
            except Exception as exc:
                print(f"Processed: {video_path.name}")
                print(f"  ERROR: unexpected failure: {exc}")
                continue

    if processed_any:
        print("ALL VIDEOS PROCESSED")
    else:
        print("NO VIDEOS PROCESSED")


if __name__ == "__main__":
    main()