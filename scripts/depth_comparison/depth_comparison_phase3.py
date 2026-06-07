from __future__ import annotations

import json
import time
from pathlib import Path
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
import pandas as pd
import torch
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[2]
VIDEO_PATH = ROOT / "data" / "V2" / "videos" / "2_rectified.mp4"
RADAR_CLEANED_PATH = ROOT / "outputs" / "depth_comparison" / "radar_cleaned" / "20260429_144825_FC_cleaned.csv"
DETECTIONS_DIR = ROOT / "outputs" / "depth_comparison" / "detections"
YOLO_BOXES_PATH = DETECTIONS_DIR / "yolo_boxes.json"
GEOMETRIC_CSV_PATH = DETECTIONS_DIR / "20260429_144825_geometric_detections.csv"
DAV2_CSV_PATH = DETECTIONS_DIR / "20260429_144825_dav2_detections.csv"
MARIGOLD_CSV_PATH = DETECTIONS_DIR / "20260429_144825_marigold_detections.csv"
DEPTHPRO_CSV_PATH = DETECTIONS_DIR / "20260429_144825_depthpro_detections.csv"
YOLO_MODEL_PATH = ROOT / "yolov8n.pt"

CAMERA_PARAMS = {
    "FX": 336.296,
    "FY": 335.481,
    "CX": 649.672,
    "CY": 483.029,
    "CAM_Z": 1.26,
    "HOOD_Y": 840,
    "FPS": 20,
    "MIN_RANGE": 1.0,
    "MAX_RANGE": 30.0,
}

KNOWN_HEIGHTS = {
    "person": 1.70,
    "bicycle": 1.10,
    "motorcycle": 1.20,
    "car": 1.50,
    "bus": 3.20,
    "truck": 3.50,
}

YOLO_CLASS_MAP = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

OUTPUT_COLUMNS = [
    "frame_number",
    "timestamp_ns",
    "yolo_class_name",
    "yolo_class_id",
    "confidence",
    "box_x1",
    "box_y1",
    "box_x2",
    "box_y2",
    "pos_x_m",
    "pos_y_m",
]


def ensure_output_dirs() -> None:
    DETECTIONS_DIR.mkdir(parents=True, exist_ok=True)


def load_radar_frames() -> set[int]:
    """Load radar CSV and return set of unique frame numbers."""
    if not RADAR_CLEANED_PATH.exists():
        print(f"ERROR: Radar cleaned CSV not found: {RADAR_CLEANED_PATH}")
        raise SystemExit(1)
    
    df = pd.read_csv(RADAR_CLEANED_PATH)
    df["frame_number"] = (df["time_s"] * CAMERA_PARAMS["FPS"]).round().astype(int)
    radar_frames = set(df["frame_number"].unique())
    print(f"Radar-matched frames: {len(radar_frames)} unique frames identified")
    return radar_frames


def pass1_yolo_detection() -> dict:
    """PASS 1: Run YOLO on every frame, save to yolo_boxes.json."""
    print("\n=== PASS 1: YOLO Detection ===")
    
    if not VIDEO_PATH.exists():
        print(f"ERROR: Video not found: {VIDEO_PATH}")
        raise SystemExit(1)
    
    if not YOLO_MODEL_PATH.exists():
        print(f"ERROR: YOLO model not found: {YOLO_MODEL_PATH}")
        raise SystemExit(1)
    
    model = YOLO(str(YOLO_MODEL_PATH))
    capture = cv2.VideoCapture(str(VIDEO_PATH))
    if not capture.isOpened():
        print(f"ERROR: Could not open video: {VIDEO_PATH}")
        raise SystemExit(1)
    
    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    yolo_boxes = {}
    class_counts = {}
    total_detections = 0
    
    frame_number = 0
    while True:
        success, frame_bgr = capture.read()
        if not success:
            break
        
        results = model(frame_bgr, conf=0.40, verbose=False)
        frame_detections = []
        
        for result in results:
            for box in result.boxes:
                class_id = int(box.cls[0].item())
                if class_id not in YOLO_CLASS_MAP:
                    continue
                
                x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                x1, y1, x2, y2 = float(x1), float(y1), float(x2), float(y2)
                
                if y2 >= CAMERA_PARAMS["HOOD_Y"]:
                    continue
                
                class_name = YOLO_CLASS_MAP[class_id]
                confidence = float(box.conf[0].item())
                box_height_px = y2 - y1
                box_cx = (x1 + x2) / 2.0
                box_cy = (y1 + y2) / 2.0
                
                detection = {
                    "frame_number": frame_number,
                    "yolo_class_id": class_id,
                    "yolo_class_name": class_name,
                    "confidence": confidence,
                    "box_x1": x1,
                    "box_y1": y1,
                    "box_x2": x2,
                    "box_y2": y2,
                    "box_height_px": box_height_px,
                    "box_cx": box_cx,
                    "box_cy": box_cy,
                }
                frame_detections.append(detection)
                total_detections += 1
                class_counts[class_name] = class_counts.get(class_name, 0) + 1
        
        if frame_detections:
            yolo_boxes[str(frame_number)] = frame_detections
        
        frame_number += 1
    
    capture.release()
    
    with open(YOLO_BOXES_PATH, "w") as f:
        json.dump(yolo_boxes, f)
    
    print(f"Total detections: {total_detections}")
    print("Class breakdown:")
    for class_name, count in sorted(class_counts.items()):
        print(f"  {class_name}: {count}")
    
    return yolo_boxes


def pass2_geometric_depth(yolo_boxes: dict) -> None:
    """PASS 2: Compute geometric depth from object size."""
    print("\n=== PASS 2: Geometric Depth ===")
    
    rows = []
    skipped = 0
    
    for frame_str, detections in yolo_boxes.items():
        frame_number = int(frame_str)
        timestamp_ns = round(frame_number / CAMERA_PARAMS["FPS"] * 1e9)
        
        for det in detections:
            class_name = det["yolo_class_name"]
            known_h = KNOWN_HEIGHTS.get(class_name)
            box_height_px = det["box_height_px"]
            
            if known_h is None or box_height_px <= 5:
                skipped += 1
                continue
            
            pos_x = (known_h * CAMERA_PARAMS["FY"]) / box_height_px
            pos_y = pos_x * (det["box_cx"] - CAMERA_PARAMS["CX"]) / CAMERA_PARAMS["FX"]
            
            if not (CAMERA_PARAMS["MIN_RANGE"] <= pos_x <= CAMERA_PARAMS["MAX_RANGE"]):
                skipped += 1
                continue
            
            row = {
                "frame_number": frame_number,
                "timestamp_ns": timestamp_ns,
                "yolo_class_name": class_name,
                "yolo_class_id": det["yolo_class_id"],
                "confidence": det["confidence"],
                "box_x1": det["box_x1"],
                "box_y1": det["box_y1"],
                "box_x2": det["box_x2"],
                "box_y2": det["box_y2"],
                "pos_x_m": pos_x,
                "pos_y_m": pos_y,
            }
            rows.append(row)
    
    df = pd.DataFrame(rows)
    df = df[OUTPUT_COLUMNS]
    df.to_csv(GEOMETRIC_CSV_PATH, index=False)
    print(f"Detections saved: {len(rows)}")
    print(f"Detections skipped (out of range or no height): {skipped}")


def pass3_depth_anything_v2(yolo_boxes: dict) -> None:
    """PASS 3: Depth Anything V2 Metric Outdoor."""
    print("\n=== PASS 3: Depth Anything V2 Metric Outdoor ===")
    
    from transformers import pipeline
    
    depth_pipeline = pipeline(
        task="depth-estimation",
        model="depth-anything/Depth-Anything-V2-Metric-Outdoor-Small-hf",
        device=0,
    )
    
    capture = cv2.VideoCapture(str(VIDEO_PATH))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {VIDEO_PATH}")
    
    frame_number = 0
    rows = []
    in_range_count = 0
    
    while True:
        success, frame_bgr = capture.read()
        if not success:
            break
        
        frame_str = str(frame_number)
        if frame_str not in yolo_boxes:
            frame_number += 1
            continue
        
        from PIL import Image
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(frame_rgb)
        
        try:
            prediction = depth_pipeline(pil_image)
            depth_map = np.array(prediction["predicted_depth"]).squeeze()
        except Exception as e:
            print(f"WARNING: Depth Anything V2 failed on frame {frame_number}: {e}")
            frame_number += 1
            continue
        
        timestamp_ns = round(frame_number / CAMERA_PARAMS["FPS"] * 1e9)
        
        for det in yolo_boxes[frame_str]:
            sample_x = int(det["box_cx"])
            sample_y = int(det["box_y1"] + 0.75 * (det["box_y2"] - det["box_y1"]))
            
            sample_x = max(3, min(sample_x, depth_map.shape[1] - 4))
            sample_y = max(3, min(sample_y, depth_map.shape[0] - 4))
            
            patch = depth_map[sample_y - 3 : sample_y + 4, sample_x - 3 : sample_x + 4]
            pos_x = float(np.median(patch)) if patch.size > 0 else 0.0
            
            pos_y = pos_x * (det["box_cx"] - CAMERA_PARAMS["CX"]) / CAMERA_PARAMS["FX"]
            
            if not (CAMERA_PARAMS["MIN_RANGE"] <= pos_x <= CAMERA_PARAMS["MAX_RANGE"]):
                continue
            
            row = {
                "frame_number": frame_number,
                "timestamp_ns": timestamp_ns,
                "yolo_class_name": det["yolo_class_name"],
                "yolo_class_id": det["yolo_class_id"],
                "confidence": det["confidence"],
                "box_x1": det["box_x1"],
                "box_y1": det["box_y1"],
                "box_x2": det["box_x2"],
                "box_y2": det["box_y2"],
                "pos_x_m": pos_x,
                "pos_y_m": pos_y,
            }
            rows.append(row)
            in_range_count += 1
        
        if (frame_number + 1) % 100 == 0:
            print(f"  Processed {frame_number + 1} frames...")
        
        frame_number += 1
    
    capture.release()
    del depth_pipeline
    torch.cuda.empty_cache()
    
    df = pd.DataFrame(rows)
    df = df[OUTPUT_COLUMNS]
    df.to_csv(DAV2_CSV_PATH, index=False)
    print(f"In-range detections saved: {in_range_count}")


def pass4_marigold(yolo_boxes: dict) -> None:
    """PASS 4: Marigold (affine-invariant relative depth)."""
    print("\n=== PASS 4: Marigold ===")
    
    from diffusers import MarigoldDepthPipeline
    from PIL import Image
    
    pipeline = MarigoldDepthPipeline.from_pretrained(
        "prs-eth/marigold-depth-lcm-v1-0",
        variant="fp16",
        torch_dtype=torch.float16,
    ).to("cuda")
    
    capture = cv2.VideoCapture(str(VIDEO_PATH))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {VIDEO_PATH}")
    
    frame_number = 0
    rows = []
    
    while True:
        success, frame_bgr = capture.read()
        if not success:
            break
        
        frame_str = str(frame_number)
        if frame_str not in yolo_boxes:
            frame_number += 1
            continue
        
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(frame_rgb)
        
        try:
            output = pipeline(
                pil_image,
                num_inference_steps=4,
                processing_resolution=384,
                match_input_resolution=True,
                output_type="np",
            )
            depth_map = np.array(output.prediction).squeeze()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            output = pipeline(
                pil_image,
                num_inference_steps=4,
                processing_resolution=384,
                match_input_resolution=True,
                output_type="np",
            )
            depth_map = np.array(output.prediction).squeeze()
        except Exception as e:
            print(f"WARNING: Marigold failed on frame {frame_number}: {e}")
            frame_number += 1
            continue
        
        timestamp_ns = round(frame_number / CAMERA_PARAMS["FPS"] * 1e9)
        
        for det in yolo_boxes[frame_str]:
            sample_x = int(det["box_cx"])
            sample_y = int(det["box_y1"] + 0.75 * (det["box_y2"] - det["box_y1"]))
            
            sample_x = max(3, min(sample_x, depth_map.shape[1] - 4))
            sample_y = max(3, min(sample_y, depth_map.shape[0] - 4))
            
            patch = depth_map[sample_y - 3 : sample_y + 4, sample_x - 3 : sample_x + 4]
            pos_x = float(np.median(patch)) if patch.size > 0 else 0.0
            
            row = {
                "frame_number": frame_number,
                "timestamp_ns": timestamp_ns,
                "yolo_class_name": det["yolo_class_name"],
                "yolo_class_id": det["yolo_class_id"],
                "confidence": det["confidence"],
                "box_x1": det["box_x1"],
                "box_y1": det["box_y1"],
                "box_x2": det["box_x2"],
                "box_y2": det["box_y2"],
                "pos_x_m": pos_x,
                "pos_y_m": 0.0,
            }
            rows.append(row)
        
        if (frame_number + 1) % 100 == 0:
            print(f"  Processed {frame_number + 1} frames...")
        
        frame_number += 1
    
    capture.release()
    del pipeline
    torch.cuda.empty_cache()
    
    df = pd.DataFrame(rows)
    df["depth_type"] = "relative"
    df = df[OUTPUT_COLUMNS + ["depth_type"]]
    df.to_csv(MARIGOLD_CSV_PATH, index=False)
    print(f"Detections saved: {len(rows)}")


def pass5_depth_pro(yolo_boxes: dict, radar_frames: set) -> None:
    """PASS 5: Depth Pro (metric, radar-matched frames only)."""
    print("\n=== PASS 5: Depth Pro ===")
    
    import depth_pro
    from PIL import Image
    
    model, transform = depth_pro.create_model_and_transforms(
        device=torch.device("cuda"),
        precision=torch.float16,
    )
    model = model.to("cuda").eval()
    
    capture = cv2.VideoCapture(str(VIDEO_PATH))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {VIDEO_PATH}")
    
    frame_number = 0
    rows = []
    in_range_count = 0
    start_time = time.time()
    processed_radar_frames = 0
    
    while True:
        success, frame_bgr = capture.read()
        if not success:
            break
        
        if frame_number not in radar_frames:
            frame_number += 1
            continue
        
        frame_str = str(frame_number)
        if frame_str not in yolo_boxes:
            frame_number += 1
            continue
        
        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        pil_image = Image.fromarray(frame_rgb)
        
        try:
            tensor = transform(pil_image)
            prediction = model.infer(tensor)
            depth_map = prediction["depth"].detach().cpu().numpy().squeeze()
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            tensor = transform(pil_image)
            prediction = model.infer(tensor)
            depth_map = prediction["depth"].detach().cpu().numpy().squeeze()
        except Exception as e:
            print(f"WARNING: Depth Pro failed on frame {frame_number}: {e}")
            frame_number += 1
            continue
        
        timestamp_ns = round(frame_number / CAMERA_PARAMS["FPS"] * 1e9)
        
        for det in yolo_boxes[frame_str]:
            sample_x = int(det["box_cx"])
            sample_y = int(det["box_y1"] + 0.75 * (det["box_y2"] - det["box_y1"]))
            
            sample_x = max(3, min(sample_x, depth_map.shape[1] - 4))
            sample_y = max(3, min(sample_y, depth_map.shape[0] - 4))
            
            patch = depth_map[sample_y - 3 : sample_y + 4, sample_x - 3 : sample_x + 4]
            pos_x = float(np.median(patch)) if patch.size > 0 else 0.0
            
            pos_y = pos_x * (det["box_cx"] - CAMERA_PARAMS["CX"]) / CAMERA_PARAMS["FX"]
            
            if not (CAMERA_PARAMS["MIN_RANGE"] <= pos_x <= CAMERA_PARAMS["MAX_RANGE"]):
                continue
            
            row = {
                "frame_number": frame_number,
                "timestamp_ns": timestamp_ns,
                "yolo_class_name": det["yolo_class_name"],
                "yolo_class_id": det["yolo_class_id"],
                "confidence": det["confidence"],
                "box_x1": det["box_x1"],
                "box_y1": det["box_y1"],
                "box_x2": det["box_x2"],
                "box_y2": det["box_y2"],
                "pos_x_m": pos_x,
                "pos_y_m": pos_y,
            }
            rows.append(row)
            in_range_count += 1
        
        processed_radar_frames += 1
        if processed_radar_frames % 50 == 0:
            elapsed = time.time() - start_time
            avg_time_per_frame = elapsed / processed_radar_frames
            remaining_radar_frames = len(radar_frames) - processed_radar_frames
            eta_seconds = avg_time_per_frame * remaining_radar_frames
            print(f"  Processed {processed_radar_frames}/{len(radar_frames)} radar frames (~{eta_seconds:.1f}s remaining)")
        
        frame_number += 1
    
    capture.release()
    del model
    torch.cuda.empty_cache()
    
    df = pd.DataFrame(rows)
    df["depth_type"] = "metric"
    df = df[OUTPUT_COLUMNS + ["depth_type"]]
    df.to_csv(DEPTHPRO_CSV_PATH, index=False)
    print(f"In-range detections saved: {in_range_count}")


def main() -> None:
    ensure_output_dirs()
    
    radar_frames = load_radar_frames()
    yolo_boxes = pass1_yolo_detection()
    pass2_geometric_depth(yolo_boxes)
    pass3_depth_anything_v2(yolo_boxes)
    pass4_marigold(yolo_boxes)
    pass5_depth_pro(yolo_boxes, radar_frames)
    
    print("\n=== Phase 3 Complete ===")


if __name__ == "__main__":
    main()
