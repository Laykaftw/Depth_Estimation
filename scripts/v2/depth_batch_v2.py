import os
import math
import time
import csv
import traceback
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

import torch
from transformers import pipeline
from ultralytics import YOLO

# CONSTANTS (V2 camera parameters)
CAM_Z = 1.14
CAM_PITCH_RAD = math.radians(4.0)
FY = 335.481
FX = 336.296
CY = 483.029
CX = 649.672
MAX_DIST = 30.0
HOOD_Y = 730
HOOD_COLOR = (80, 80, 80)
CAM_ROLL_RAD = math.radians(7.0)
CONF_THRESHOLD = 0.3

PERSON_CLASS = {0: "person"}

ROOT = Path(__file__).resolve().parent
INPUT_VIDEOS = ROOT / "videos"
OUT_VIDEOS = ROOT / "outputs" / "v2" / "videos"
OUT_CSV = ROOT / "outputs" / "v2" / "csv"
OUT_FRAMES = ROOT / "outputs" / "v2" / "frames"


def to_numpy(x):
    # Convert various types returned by models to numpy
    try:
        if x is None:
            return None
        # torch tensor
        if hasattr(x, "cpu") and hasattr(x, "numpy"):
            return x.cpu().numpy()
        # numpy array
        if isinstance(x, np.ndarray):
            return x
        # PIL Image
        if isinstance(x, Image.Image):
            return np.array(x)
        # dict or list with predicted_depth
        if isinstance(x, dict) and "predicted_depth" in x:
            return to_numpy(x["predicted_depth"])
        if isinstance(x, list) and len(x) > 0:
            return to_numpy(x[0])
    except Exception:
        return None
    return None


def compute_distance(y_bottom):
    angle = math.atan2((y_bottom - CY), FY)
    total_angle = angle - CAM_PITCH_RAD
    if total_angle <= 0:
        return None
    d = CAM_Z / math.tan(total_angle)
    if d <= 0 or d > MAX_DIST:
        return None
    return round(d, 1)


def compute_lateral(bbox_center_x, bbox_bottom_y, pos_x):
    # Apply roll correction to pixel coordinates before lateral computation
    # Roll rotates the image plane — correct for it before projecting
    u = bbox_center_x - CX
    v = bbox_bottom_y - CY
    u_corrected = u * math.cos(CAM_ROLL_RAD) + v * math.sin(CAM_ROLL_RAD)
    pos_y = -pos_x * u_corrected / FX
    return round(pos_y, 1)


def ensure_dirs():
    OUT_VIDEOS.mkdir(parents=True, exist_ok=True)
    OUT_CSV.mkdir(parents=True, exist_ok=True)
    OUT_FRAMES.mkdir(parents=True, exist_ok=True)


def check_cuda():
    ok = torch.cuda.is_available()
    print(f"CUDA available: {ok}")
    return ok


def main():
    ensure_dirs()

    # Validation gate: count mp4s
    mp4s = sorted([p for p in INPUT_VIDEOS.glob("*.mp4")])
    if len(mp4s) < 4:
        print(f"WARNING: Found only {len(mp4s)} mp4(s) in {INPUT_VIDEOS}")
    print(f"Found {len(mp4s)} videos to process")

    # Check CUDA
    if not check_cuda():
        print("CUDA not available — aborting.")
        return

    # Load depth model
    print("Loading depth model...")
    depth_pipe = pipeline(
        "depth-estimation",
        model="depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
        device=0,
    )
    print("Depth model loaded on CUDA")

    # Load YOLO
    print("Loading YOLO model...")
    yolo_model = YOLO("yolov8n.pt")
    print("YOLO model loaded")

    processed = []

    for vid_path in mp4s:
        try:
            cap = cv2.VideoCapture(str(vid_path))
            if not cap.isOpened():
                print(f"Failed to open video: {vid_path.name}")
                continue
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            print(f"Processing: {vid_path.name} | Frames: {total} | FPS: {fps}")

            out_video_path = OUT_VIDEOS / f"{vid_path.stem}_depth.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(str(out_video_path), fourcc, fps, (w * 2, h))

            out_csv_path = OUT_CSV / f"{vid_path.stem}_data.csv"
            csv_file = open(out_csv_path, "w", newline="", encoding="utf-8")
            csv_writer = csv.writer(csv_file)
            csv_writer.writerow([
                "timestamp_s",
                "frame_number",
                "object_id",
                "class",
                "confidence",
                "pos_x_m",
                "pos_y_m",
                "distance_m",
            ])
            csv_rows = 0

            frame_idx = 0
            last_progress = time.time()

            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                frame_idx += 1
                timestamp_s = round(frame_idx / fps, 2)

                try:
                    # DEPTH SIDE
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    pil = Image.fromarray(rgb)

                    depth_result = depth_pipe(pil)
                    # extract predicted_depth robustly
                    pred = None
                    if isinstance(depth_result, list) and len(depth_result) > 0:
                        r0 = depth_result[0]
                    else:
                        r0 = depth_result
                    if hasattr(r0, "predicted_depth"):
                        pred = r0.predicted_depth
                    elif isinstance(r0, dict) and "predicted_depth" in r0:
                        pred = r0["predicted_depth"]
                    else:
                        pred = r0

                    depth_np = to_numpy(pred)
                    if depth_np is None:
                        # fallback blank depth
                        depth_uint8 = np.zeros((h, w), dtype=np.uint8)
                    else:
                        # ensure single-channel
                        if depth_np.ndim == 3:
                            depth_np = depth_np.squeeze()
                        # normalize per-frame
                        dmin = float(np.nanmin(depth_np))
                        dmax = float(np.nanmax(depth_np))
                        if dmax - dmin <= 0:
                            depth_uint8 = np.zeros((depth_np.shape[0], depth_np.shape[1]), dtype=np.uint8)
                        else:
                            norm = (depth_np - dmin) / (dmax - dmin)
                            norm = (norm * 255.0).astype(np.uint8)
                            depth_uint8 = norm

                    # resize to video dims
                    depth_resized = cv2.resize(depth_uint8, (w, h), interpolation=cv2.INTER_LINEAR)
                    depth_colormap = cv2.applyColorMap(depth_resized, cv2.COLORMAP_INFERNO)

                    # apply hood mask and boundary
                    if HOOD_Y < h:
                        depth_colormap[HOOD_Y:, :] = HOOD_COLOR
                        cv2.line(depth_colormap, (0, HOOD_Y), (w, HOOD_Y), (255, 255, 255), 1)

                    # YOLO tracking
                    results = yolo_model.track(
                        frame,
                        conf=CONF_THRESHOLD,
                        persist=True,
                        tracker="bytetrack.yaml",
                        verbose=False,
                    )

                    boxes = results[0].boxes
                    ids = getattr(boxes, "id", None)
                    if ids is None:
                        # skip detections for this frame
                        pass
                    else:
                        # convert arrays
                        xyxy = to_numpy(getattr(boxes, "xyxy", None))
                        cls = to_numpy(getattr(boxes, "cls", None))
                        confs = to_numpy(getattr(boxes, "conf", None))
                        ids_np = to_numpy(ids)

                        if xyxy is not None:
                            for i in range(xyxy.shape[0]):
                                try:
                                    class_id = int(cls[i]) if cls is not None else -1
                                except Exception:
                                    class_id = -1
                                if class_id != 0:
                                    continue

                                x1, y1, x2, y2 = xyxy[i].astype(int).tolist()
                                track_id = int(ids_np[i])
                                conf = float(confs[i]) if confs is not None else 0.0

                                # Hood filter
                                if y2 >= HOOD_Y:
                                    continue

                                pos_x = compute_distance(y2)
                                if pos_x is not None:
                                    bbox_cx = (x1 + x2) / 2.0
                                    pos_y = compute_lateral(bbox_cx, y2, pos_x)
                                    distance_m = round(math.sqrt(pos_x ** 2 + pos_y ** 2), 1)
                                    dist_label = f"{pos_x}m"
                                else:
                                    pos_y = None
                                    distance_m = None
                                    dist_label = ">30m"

                                label = f"person#{track_id} {dist_label}"

                                # Draw on original frame (green)
                                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
                                cv2.putText(frame, label, (x1, max(y1 - 8, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)

                                # Draw on depth side (white), clip bottom to HOOD_Y-1
                                draw_y2 = min(y2, HOOD_Y - 1)
                                cv2.rectangle(depth_colormap, (x1, y1), (x2, draw_y2), (255, 255, 255), 2)
                                cv2.putText(depth_colormap, label, (x1, max(y1 - 8, 0)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

                                # CSV row
                                csv_writer.writerow([
                                    timestamp_s,
                                    frame_idx,
                                    track_id,
                                    "person",
                                    round(conf, 2),
                                    pos_x if pos_x is not None else "",
                                    pos_y if pos_y is not None else "",
                                    distance_m if distance_m is not None else "",
                                ])
                                csv_rows += 1

                    # combine and write
                    combined = np.hstack([frame, depth_colormap])
                    writer.write(combined)

                    # progress print every 100 frames
                    if frame_idx % 100 == 0 or (time.time() - last_progress) > 10:
                        pct = (frame_idx / total * 100) if total > 0 else 0
                        print(f"  Frame {frame_idx}/{total} ({pct:.1f}%)")
                        last_progress = time.time()

                except RuntimeError as re:
                    if "out of memory" in str(re).lower():
                        print(f"CUDA OOM at frame {frame_idx} in {vid_path.name}")
                        traceback.print_exc()
                        break
                    else:
                        raise
                except Exception:
                    print(f"Error processing frame {frame_idx} in {vid_path.name}")
                    traceback.print_exc()
                    # continue to next frame
                    continue

            # cleanup per-video
            cap.release()
            writer.release()
            csv_file.close()

            # record outputs
            vid_size_mb = round(os.path.getsize(out_video_path) / (1024 * 1024), 2) if out_video_path.exists() else 0
            processed.append((out_video_path, vid_size_mb, out_csv_path, csv_rows))

            print(f"Saved video: {out_video_path}")
            print(f"Saved CSV:   {out_csv_path}")

        except Exception:
            print(f"Failed processing {vid_path.name}")
            traceback.print_exc()
            try:
                cap.release()
            except Exception:
                pass
            try:
                writer.release()
            except Exception:
                pass

    # SUMMARY
    n = len(processed)
    print(f"BATCH COMPLETE: {n} videos processed")
    for vpath, vsize, cpath, rows in processed:
        print(f"  {vpath.name} - {vsize} MB")
        print(f"  {cpath.name} - {rows} rows")


if __name__ == "__main__":
    main()
