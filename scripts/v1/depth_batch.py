from __future__ import annotations
import os
import math
import glob
import csv
import time
import traceback
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from transformers import pipeline
from ultralytics import YOLO

# CONSTANTS
CAM_Z         = 1.26
CAM_PITCH_RAD = math.radians(27.0)
FY            = 335.481
FX            = 336.296
CY            = 483.029
CX            = 649.672
MAX_DIST      = 30.0
HOOD_Y        = 840
HOOD_COLOR    = (80, 80, 80)
VEHICLE_CLASSES = {0:"person", 1:"bicycle", 2:"car",
                   3:"motorcycle", 5:"bus", 7:"truck"}
CONF_THRESHOLD = 0.3


def compute_distance(y_bottom: float) -> float | None:
    angle = math.atan2((y_bottom - CY), FY)
    total_angle = angle - CAM_PITCH_RAD
    if total_angle <= 0:
        return None
    d = CAM_Z / math.tan(total_angle)
    if d <= 0 or d > MAX_DIST:
        return None
    return round(d, 1)


def compute_lateral(bbox_center_x: float, pos_x: float) -> float:
    pos_y = -pos_x * (bbox_center_x - CX) / FX
    return round(pos_y, 1)


def to_numpy(x):
    if x is None:
        return None
    try:
        # torch tensor
        return x.cpu().numpy()
    except Exception:
        try:
            return np.array(x)
        except Exception:
            return None


def main():
    root = os.path.dirname(os.path.abspath(__file__))

    # OUTPUT FOLDER SETUP
    out_videos_dir = os.path.join(root, "outputs", "videos")
    out_csv_dir = os.path.join(root, "outputs", "csv")
    os.makedirs(out_videos_dir, exist_ok=True)
    os.makedirs(out_csv_dir, exist_ok=True)

    # Remove existing CSVs to avoid mixing old and new formats
    for fpath in glob.glob(os.path.join(out_csv_dir, "*.csv")):
        try:
            os.remove(fpath)
        except Exception:
            pass

    # MODEL LOADING
    depth_pipe = pipeline(
        "depth-estimation",
        model="depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
        device=0,
    )
    print("Depth model loaded on CUDA")

    yolo_model = YOLO("yolov8n.pt")
    print("YOLO model loaded")

    # VIDEO LIST
    video_paths = sorted(glob.glob(os.path.join(root, "videos", "*.mp4")))
    print(f"Found {len(video_paths)} videos to process")

    summary = []

    for vid_path in video_paths:
        video_stem = Path(vid_path).stem
        try:
            cap = cv2.VideoCapture(vid_path)
            if not cap.isOpened():
                print(f"Corrupted or unreadable video: {vid_path}")
                continue

            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            print(f"Processing: {video_stem} | Frames: {total} | FPS: {fps}")

            out_video_path = os.path.join(out_videos_dir, f"{video_stem}_depth.mp4")
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(out_video_path, fourcc, fps, (2560, 960))

            csv_path = os.path.join(out_csv_dir, f"{video_stem}_data.csv")
            csv_file = open(csv_path, "w", newline='', encoding='utf-8')
            csv_writer = csv.writer(csv_file)
            csv_writer.writerow(["timestamp_s", "frame_number", "object_id", "class", "confidence", "pos_x_m", "pos_y_m", "distance_m"])

            frame_num = 0
            csv_rows = 0

            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                try:
                    # Ensure left side is 1280x960
                    frame_resized = cv2.resize(frame, (1280, 960), interpolation=cv2.INTER_LINEAR)

                    # DEPTH SIDE
                    rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
                    pil = Image.fromarray(rgb)
                    depth_out = depth_pipe(pil)
                    # extract predicted_depth
                    if isinstance(depth_out, dict) and "predicted_depth" in depth_out:
                        dep = depth_out["predicted_depth"]
                    elif isinstance(depth_out, list) and len(depth_out) and isinstance(depth_out[0], dict) and "predicted_depth" in depth_out[0]:
                        dep = depth_out[0]["predicted_depth"]
                    else:
                        # try attribute
                        dep = depth_out

                    # convert to numpy
                    if hasattr(dep, 'cpu'):
                        dep_np = dep.cpu().numpy()
                    else:
                        dep_np = np.array(dep)

                    # If depth_pipe returned batch dimension
                    if dep_np.ndim == 3:
                        dep_np = dep_np[0]

                    # Normalize per-frame
                    dmin, dmax = np.min(dep_np), np.max(dep_np)
                    if dmax - dmin > 1e-6:
                        dep_norm = (dep_np - dmin) / (dmax - dmin)
                    else:
                        dep_norm = np.zeros_like(dep_np)
                    dep_uint8 = (dep_norm * 255.0).astype(np.uint8)
                    dep_resized = cv2.resize(dep_uint8, (1280, 960), interpolation=cv2.INTER_LINEAR)
                    depth_colormap = cv2.applyColorMap(dep_resized, cv2.COLORMAP_INFERNO)

                    # Apply hood mask on depth side and draw boundary
                    if HOOD_Y < depth_colormap.shape[0]:
                        depth_colormap[HOOD_Y:, :] = HOOD_COLOR
                        cv2.line(depth_colormap, (0, HOOD_Y), (depth_colormap.shape[1]-1, HOOD_Y), (255,255,255), 1)

                    # YOLO TRACKING
                    results = yolo_model.track(
                        frame_resized,
                        conf=CONF_THRESHOLD,
                        persist=True,
                        tracker="bytetrack.yaml",
                        verbose=False,
                    )

                    # results is a list; use first
                    if len(results) == 0 or getattr(results[0], 'boxes', None) is None:
                        boxes = None
                    else:
                        boxes = results[0].boxes

                    if boxes is None or getattr(boxes, 'id', None) is None:
                        # tracker not initialized yet on this frame; skip detection processing
                        pass
                    else:
                        xyxy = to_numpy(getattr(boxes, 'xyxy', None))
                        cls_arr = to_numpy(getattr(boxes, 'cls', None))
                        conf_arr = to_numpy(getattr(boxes, 'conf', None))
                        id_arr = to_numpy(getattr(boxes, 'id', None))

                        if xyxy is None:
                            xyxy = []

                        for i in range(len(xyxy)):
                            x1, y1, x2, y2 = xyxy[i].astype(int)
                            track_id = int(id_arr[i]) if id_arr is not None else -1
                            class_id = int(cls_arr[i]) if cls_arr is not None else -1
                            conf = float(conf_arr[i]) if conf_arr is not None else 0.0

                            if class_id not in VEHICLE_CLASSES:
                                continue
                            class_name = VEHICLE_CLASSES[class_id]

                            # HOOD FILTER
                            if y2 >= HOOD_Y:
                                continue

                            # DISTANCE
                            pos_x = compute_distance(y2)
                            if pos_x is not None:
                                bbox_cx = (x1 + x2) / 2.0
                                pos_y = compute_lateral(bbox_cx, pos_x)
                                dist_label = f"{pos_x}m"
                            else:
                                pos_y = None
                                dist_label = ">30m"

                            label = f"{class_name}#{track_id} {dist_label}"

                            # DRAW ON ORIGINAL FRAME (left side)
                            cv2.rectangle(frame_resized, (x1, y1), (x2, y2), (0,255,0), 2)
                            cv2.putText(frame_resized, label, (x1, max(y1-8,0)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)

                            # DRAW ON DEPTH SIDE (right side) - clip bottom
                            draw_y2 = min(y2, HOOD_Y - 1)
                            cv2.rectangle(depth_colormap, (x1, y1), (x2, draw_y2), (255,255,255), 2)
                            cv2.putText(depth_colormap, label, (x1, max(y1-8,0)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

                            # CSV ROW
                            timestamp_s = frame_num / fps
                            if pos_x is not None and pos_y is not None:
                                distance_m = round(math.sqrt(pos_x**2 + pos_y**2), 1)
                            else:
                                distance_m = ""
                            csv_writer.writerow([
                                f"{timestamp_s:.2f}",
                                frame_num,
                                track_id,
                                class_name,
                                round(conf, 2),
                                pos_x if pos_x is not None else "",
                                pos_y if pos_y is not None else "",
                                distance_m,
                            ])
                            csv_rows += 1

                    # COMBINE
                    combined = np.hstack([frame_resized, depth_colormap])
                    writer.write(combined)

                    # PROGRESS
                    if frame_num % 100 == 0 and frame_num > 0:
                        percent = (frame_num / total * 100) if total > 0 else 0.0
                        print(f"  Frame {frame_num}/{total} ({percent:.1f}%)")

                    frame_num += 1

                except RuntimeError as e:
                    # Check for CUDA OOM
                    if 'out of memory' in str(e).lower():
                        print(f"CUDA OOM at frame {frame_num}; skipping video {video_stem}")
                        writer.release()
                        csv_file.close()
                        cap.release()
                        raise
                    else:
                        raise

            writer.release()
            csv_file.close()
            cap.release()

            print(f"Saved video: {out_video_path}")
            print(f"Saved CSV:   {csv_path}")

            # collect summary info
            vid_mb = os.path.getsize(out_video_path) / (1024*1024) if os.path.exists(out_video_path) else 0
            # count csv rows excluding header
            with open(csv_path, 'r', encoding='utf-8') as f:
                row_count = sum(1 for _ in f) - 1

            summary.append((out_video_path, vid_mb, csv_path, row_count))

        except Exception:
            print(f"Error processing {vid_path}")
            traceback.print_exc()
            continue

    # SUMMARY
    print(f"BATCH COMPLETE: {len(summary)} videos processed")
    for vid_path, vid_mb, csv_path, row_count in summary:
        print(f"{vid_path} - {vid_mb:.1f} MB")
        print(f"{csv_path} - {row_count} rows")


if __name__ == '__main__':
    main()

import glob
import math
import os
import sys
import traceback
from pathlib import Path

os.environ["USE_TF"] = "0"
os.environ["TRANSFORMERS_NO_TF"] = "1"

import cv2
import numpy as np
import torch
from PIL import Image
from ultralytics import YOLO
from transformers import pipeline


PROJECT_ROOT = Path(r"C:\Users\MSI\Desktop\project\depth_estimation")
VIDEOS_DIR = PROJECT_ROOT / "videos"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "videos"

CAM_Z = 1.26
CAM_PITCH_RAD = math.radians(27.0)
FY = 335.481
CY = 483.029
MAX_DIST = 30.0
HOOD_Y = 840
HOOD_COLOR = (80, 80, 80)
VEHICLE_CLASSES = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}
CONF_THRESHOLD = 0.3

FRAME_WIDTH = 1280
FRAME_HEIGHT = 960
OUTPUT_SIZE = (FRAME_WIDTH * 2, FRAME_HEIGHT)
DEPTH_MODEL_NAME = "depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf"


def compute_distance(y_bottom: int):
    angle = math.atan2((y_bottom - CY), FY)
    total_angle = angle - CAM_PITCH_RAD
    if total_angle <= 0:
        return None
    d = CAM_Z / math.tan(total_angle)
    if d <= 0 or d > MAX_DIST:
        return None
    return round(d, 1)


def normalize_depth(depth_array: np.ndarray) -> np.ndarray:
    depth_min = float(np.min(depth_array))
    depth_max = float(np.max(depth_array))
    if depth_max > depth_min:
        normalized = (depth_array - depth_min) / (depth_max - depth_min)
        return (normalized * 255.0).astype(np.uint8)
    return np.zeros_like(depth_array, dtype=np.uint8)


def load_models():
    depth_pipe = pipeline(
        "depth-estimation",
        model=DEPTH_MODEL_NAME,
        device=0,
    )
    print("Depth model loaded on CUDA")

    yolo_model = YOLO("yolov8n.pt")
    print("YOLO model loaded")
    return depth_pipe, yolo_model


def depth_to_array(prediction) -> np.ndarray:
    predicted_depth = prediction["predicted_depth"]
    if isinstance(predicted_depth, torch.Tensor):
        return predicted_depth.squeeze().detach().cpu().numpy()
    return np.asarray(predicted_depth).squeeze()


def format_label(class_name: str, y_bottom: int) -> str:
    distance = compute_distance(y_bottom)
    if distance is None:
        return f"{class_name} >30m"
    return f"{class_name} {distance}m"


def draw_detection(frame: np.ndarray, bbox, class_name: str, y_bottom: int, color, thickness: int) -> None:
    x1, y1, x2, y2 = [int(round(value)) for value in bbox]
    label = format_label(class_name, y_bottom)
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    cv2.putText(
        frame,
        label,
        (x1, max(y1 - 8, 0)),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.6,
        color,
        2,
        cv2.LINE_AA,
    )


def process_video(video_path: Path, depth_pipe, yolo_model):
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        print(f"Failed to open video: {video_path.name}")
        return False, None, video_path.name

    writer = None
    output_path = OUTPUT_DIR / f"{video_path.stem}_depth.mp4"

    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        print(f"Processing: {video_path.name} | Frames: {frame_count} | FPS: {fps}")

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(output_path), fourcc, fps, OUTPUT_SIZE)
        if not writer.isOpened():
            raise RuntimeError(f"VideoWriter failed to initialize: path={output_path} codec=mp4v")

        current_frame = 0

        while True:
            success, frame_bgr = capture.read()
            if not success or frame_bgr is None:
                break

            if frame_bgr.shape[1] != FRAME_WIDTH or frame_bgr.shape[0] != FRAME_HEIGHT:
                frame_bgr = cv2.resize(frame_bgr, (FRAME_WIDTH, FRAME_HEIGHT), interpolation=cv2.INTER_AREA)

            original_frame = frame_bgr.copy()
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(frame_rgb)

            try:
                depth_prediction = depth_pipe(pil_image)
            except RuntimeError as exc:
                if "out of memory" in str(exc).lower():
                    print(f"CUDA out of memory at frame {current_frame} in {video_path.name}")
                    if writer is not None:
                        writer.release()
                    return False, output_path, video_path.name
                raise

            depth_array = depth_to_array(depth_prediction)
            depth_uint8 = normalize_depth(depth_array)
            depth_uint8 = cv2.resize(depth_uint8, (FRAME_WIDTH, FRAME_HEIGHT), interpolation=cv2.INTER_LINEAR)
            depth_colormap = cv2.applyColorMap(depth_uint8, cv2.COLORMAP_INFERNO)
            depth_colormap[HOOD_Y:, :] = HOOD_COLOR
            cv2.line(depth_colormap, (0, HOOD_Y), (FRAME_WIDTH, HOOD_Y), (255, 255, 255), 1)

            results = yolo_model(original_frame, conf=CONF_THRESHOLD, verbose=False)
            result = results[0]

            if result.boxes is not None:
                boxes = result.boxes
                class_ids = boxes.cls.detach().cpu().numpy().astype(int)
                confidences = boxes.conf.detach().cpu().numpy()
                coordinates = boxes.xyxy.detach().cpu().numpy()

                for class_id, confidence, bbox in zip(class_ids, confidences, coordinates):
                    if class_id not in VEHICLE_CLASSES:
                        continue

                    class_name = VEHICLE_CLASSES[class_id]
                    x1, y1, x2, y2 = [int(round(value)) for value in bbox]
                    if y2 >= HOOD_Y:
                        continue
                    distance_label = format_label(class_name, y2)
                    draw_detection(original_frame, bbox, class_name, y2, (0, 255, 0), 2)
                    cv2.rectangle(depth_colormap, (x1, y1), (x2, y2), (255, 255, 255), 2)
                    cv2.putText(
                        depth_colormap,
                        distance_label,
                        (x1, max(y1 - 8, 0)),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.6,
                        (255, 255, 255),
                        2,
                        cv2.LINE_AA,
                    )

            combined = np.hstack([original_frame, depth_colormap])
            writer.write(combined)

            current_frame += 1
            if current_frame % 100 == 0:
                percent = (current_frame / frame_count * 100.0) if frame_count > 0 else 0.0
                print(f"  Frame {current_frame}/{frame_count} ({percent:.1f}%)")

        if writer is not None:
            writer.release()
        print(f"Saved: {output_path}")
        return True, output_path, None

    finally:
        capture.release()
        if writer is not None:
            writer.release()


def main() -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    video_paths = sorted(glob.glob(str(VIDEOS_DIR / "*.mp4")))
    print(f"Found {len(video_paths)} videos to process")
    if not video_paths:
        return

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available. This batch script requires GPU execution.")

    depth_pipe, yolo_model = load_models()

    successful_outputs: list[Path] = []
    skipped_videos: list[str] = []

    for video_name in video_paths:
        video_path = Path(video_name)
        try:
            succeeded, output_path, skipped_name = process_video(video_path, depth_pipe, yolo_model)
            if succeeded and output_path is not None:
                successful_outputs.append(output_path)
            elif skipped_name:
                skipped_videos.append(skipped_name)
        except Exception:
            print(f"Unexpected error while processing {video_path.name}")
            traceback.print_exc()
            raise

    print(f"BATCH COMPLETE: {len(successful_outputs)} videos processed")
    for output_path in successful_outputs:
        size_mb = os.path.getsize(output_path) / (1024 * 1024)
        print(f"{output_path.name}: {size_mb:.2f} MB")

    if skipped_videos:
        print("Skipped videos:")
        for skipped_video in skipped_videos:
            print(skipped_video)


if __name__ == "__main__":
    try:
        main()
    except Exception:
        traceback.print_exc()
        sys.exit(1)