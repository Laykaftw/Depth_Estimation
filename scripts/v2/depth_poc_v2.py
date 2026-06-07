from __future__ import annotations

import os
import math
import glob
from pathlib import Path
import traceback

import cv2
import numpy as np
from PIL import Image

from transformers import pipeline
from ultralytics import YOLO


# Camera parameters for V2
CAM_Z = 1.14
CAM_PITCH_RAD = math.radians(4.0)
FY = 335.481
FX = 336.296
CY = 483.029
CX = 649.672
MAX_DIST = 30.0


def compute_distance(y_bottom: float) -> float | None:
    angle = math.atan2((y_bottom - CY), FY)
    total_angle = angle - CAM_PITCH_RAD
    if total_angle <= 0:
        return None
    d = CAM_Z / math.tan(total_angle)
    if d <= 0 or d > MAX_DIST:
        return None
    return round(d, 1)


def main():
    root = os.path.dirname(os.path.abspath(__file__))
    videos_dir = os.path.join(root, "videos")
    out_dir = os.path.join(root, "outputs", "v2", "frames")
    os.makedirs(out_dir, exist_ok=True)

    video_paths = sorted(glob.glob(os.path.join(videos_dir, "*.mp4")))
    if not video_paths:
        print(f"No mp4 files found in {videos_dir}")
        return

    vid_path = video_paths[0]
    vid_stem = Path(vid_path).stem
    print(f"Selected video: {vid_path}")

    cap = cv2.VideoCapture(vid_path)
    if not cap.isOpened():
        print(f"Failed to open video: {vid_path}")
        return

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    # choose frame 100 or middle
    target_frame = 100 if total > 100 else max(0, total // 2)

    def extract_and_process(frame_idx):
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ret, frame = cap.read()
        if not ret:
            return None
        # Resize to 1280x960 for PoC
        frame_resized = cv2.resize(frame, (1280, 960), interpolation=cv2.INTER_LINEAR)
        rgb = cv2.cvtColor(frame_resized, cv2.COLOR_BGR2RGB)
        return frame_resized, rgb

    result = extract_and_process(target_frame)
    if result is None:
        print(f"Unable to extract frame {target_frame}; aborting")
        cap.release()
        return

    frame_resized, rgb = result

    # Load models
    depth_pipe = pipeline(
        "depth-estimation",
        model="depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
        device=0,
    )
    print("Depth model loaded on CUDA")

    yolo_model = YOLO("yolov8n.pt")
    print("YOLO model loaded")

    # Run depth
    depth_out = depth_pipe(Image.fromarray(rgb))
    if isinstance(depth_out, list) and len(depth_out) and isinstance(depth_out[0], dict) and "predicted_depth" in depth_out[0]:
        dep = depth_out[0]["predicted_depth"]
    elif isinstance(depth_out, dict) and "predicted_depth" in depth_out:
        dep = depth_out["predicted_depth"]
    else:
        dep = depth_out

    if hasattr(dep, 'cpu'):
        dep_np = dep.cpu().numpy()
    else:
        dep_np = np.array(dep)

    if dep_np.ndim == 3:
        dep_np = dep_np[0]

    dmin, dmax = float(np.min(dep_np)), float(np.max(dep_np))
    if dmax - dmin > 1e-6:
        dep_norm = (dep_np - dmin) / (dmax - dmin)
    else:
        dep_norm = np.zeros_like(dep_np)
    dep_uint8 = (dep_norm * 255.0).astype(np.uint8)
    dep_resized = cv2.resize(dep_uint8, (frame_resized.shape[1], frame_resized.shape[0]), interpolation=cv2.INTER_LINEAR)
    depth_colormap = cv2.applyColorMap(dep_resized, cv2.COLORMAP_INFERNO)

    # Run YOLO detections (no tracker) — filter to class 0 (person)
    results = yolo_model(frame_resized, conf=0.3, verbose=False)
    detections = results[0].boxes if len(results) > 0 else None
    persons = []
    if detections is not None:
        xyxy = getattr(detections, 'xyxy', None)
        cls_arr = getattr(detections, 'cls', None)
        conf_arr = getattr(detections, 'conf', None)
        if xyxy is not None:
            xyxy = xyxy.cpu().numpy() if hasattr(xyxy, 'cpu') else np.array(xyxy)
            cls_arr = cls_arr.cpu().numpy() if (cls_arr is not None and hasattr(cls_arr, 'cpu')) else (np.array(cls_arr) if cls_arr is not None else None)
            conf_arr = conf_arr.cpu().numpy() if (conf_arr is not None and hasattr(conf_arr, 'cpu')) else (np.array(conf_arr) if conf_arr is not None else None)
            for i in range(len(xyxy)):
                class_id = int(cls_arr[i]) if cls_arr is not None else -1
                if class_id != 0:
                    continue
                x1, y1, x2, y2 = xyxy[i].astype(int)
                d = compute_distance(y2)
                if d is not None:
                    label = f"person {d}m"
                else:
                    label = "person >30m"
                persons.append((x1, y1, x2, y2, label, d))
                print(f"DEBUG: y_bottom={y2}, distance={(d if d is not None else '>30m')}" )

    if not persons:
        # try frame 200 if available
        alt_frame = 200 if total > 200 else None
        if alt_frame is not None:
            alt_result = extract_and_process(alt_frame)
            if alt_result is not None:
                frame_resized, rgb = alt_result
                # rerun depth and detection
                depth_out = depth_pipe(Image.fromarray(rgb))
                if isinstance(depth_out, list) and len(depth_out) and isinstance(depth_out[0], dict) and "predicted_depth" in depth_out[0]:
                    dep = depth_out[0]["predicted_depth"]
                elif isinstance(depth_out, dict) and "predicted_depth" in depth_out:
                    dep = depth_out["predicted_depth"]
                else:
                    dep = depth_out
                if hasattr(dep, 'cpu'):
                    dep_np = dep.cpu().numpy()
                else:
                    dep_np = np.array(dep)
                if dep_np.ndim == 3:
                    dep_np = dep_np[0]
                dmin, dmax = float(np.min(dep_np)), float(np.max(dep_np))
                if dmax - dmin > 1e-6:
                    dep_norm = (dep_np - dmin) / (dmax - dmin)
                else:
                    dep_norm = np.zeros_like(dep_np)
                dep_uint8 = (dep_norm * 255.0).astype(np.uint8)
                dep_resized = cv2.resize(dep_uint8, (frame_resized.shape[1], frame_resized.shape[0]), interpolation=cv2.INTER_LINEAR)
                depth_colormap = cv2.applyColorMap(dep_resized, cv2.COLORMAP_INFERNO)

                results = yolo_model(frame_resized, conf=0.3, verbose=False)
                detections = results[0].boxes if len(results) > 0 else None
                if detections is not None:
                    xyxy = getattr(detections, 'xyxy', None)
                    cls_arr = getattr(detections, 'cls', None)
                    conf_arr = getattr(detections, 'conf', None)
                    if xyxy is not None:
                        xyxy = xyxy.cpu().numpy() if hasattr(xyxy, 'cpu') else np.array(xyxy)
                        cls_arr = cls_arr.cpu().numpy() if (cls_arr is not None and hasattr(cls_arr, 'cpu')) else (np.array(cls_arr) if cls_arr is not None else None)
                        for i in range(len(xyxy)):
                            class_id = int(cls_arr[i]) if cls_arr is not None else -1
                            if class_id != 0:
                                continue
                            x1, y1, x2, y2 = xyxy[i].astype(int)
                            d = compute_distance(y2)
                            if d is not None:
                                label = f"person {d}m"
                            else:
                                label = "person >30m"
                            persons.append((x1, y1, x2, y2, label, d))
                            print(f"DEBUG: y_bottom={y2}, distance={(d if d is not None else '>30m')}" )

    if not persons:
        print("WARNING: 0 persons detected in frame 100 and fallback frame")

    # Draw detections
    for (x1, y1, x2, y2, label, d) in persons:
        cv2.rectangle(frame_resized, (x1, y1), (x2, y2), (0,255,0), 2)
        cv2.putText(frame_resized, label, (x1, max(y1-8,0)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0,255,0), 2)
        draw_y2 = y2
        cv2.rectangle(depth_colormap, (x1, y1), (x2, draw_y2), (255,255,255), 2)
        cv2.putText(depth_colormap, label, (x1, max(y1-8,0)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255,255,255), 2)

    combined = np.hstack([frame_resized, depth_colormap])
    out_path = os.path.join(out_dir, f"{vid_stem}_frame{target_frame}_poc.png")
    cv2.imwrite(out_path, combined)
    print(f"Saved PNG: {out_path}")

    # Confirm size with PIL
    img = Image.open(out_path)
    print(f"PNG size: {img.size[0]}x{img.size[1]}")

    cap.release()


if __name__ == '__main__':
    try:
        main()
    except RuntimeError as e:
        if 'out of memory' in str(e).lower():
            print('CUDA OOM encountered; aborting PoC')
            raise
        else:
            raise
    except Exception:
        traceback.print_exc()
        raise
