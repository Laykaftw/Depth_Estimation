from __future__ import annotations

import math
from pathlib import Path
from collections import defaultdict

import cv2
import pandas as pd
import numpy as np


ROOT = Path(__file__).resolve().parents[2]
DETECTION_PATH = ROOT / "outputs" / "v3" / "detections" / "20260424_131754_front_detections.csv"
RADAR_PATH = ROOT / "outputs" / "v3" / "radar_cleaned" / "20260424_131754_FC_cleaned.csv"
VIDEO_PATH = ROOT / "data" / "V3" / "videos" / "20260424_131754-TM02HRO-StabilityTests_CAM-Doc-L_rectified.mp4"
OUTPUT_DIR = ROOT / "outputs" / "v3" / "kpi"
VIDEO_OUTPUT_DIR = ROOT / "outputs" / "v3" / "videos"

# Camera parameters
FX = 336.296
FY = 335.481
CX = 649.672
CY = 483.029
CAM_Z = 1.26
RADAR_Z = 0.45
CAM_PITCH_RAD = math.radians(27.0)
HOOD_Y = 840
FPS = 30
MAX_RELIABLE_RANGE = 40.0
PIXEL_THRESHOLD = 150
DISTANCE_GATE_MIN = 3.0
DISTANCE_GATE_FACTOR = 0.5
TIME_ALIGN_THRESHOLD = 0.1
RADAR_TIME_MATCH_THRESHOLD = 0.05
RATIO_MIN = 0.25
RATIO_MAX = 2.0


def validate_inputs() -> bool:
    """Validate input files."""
    print("=== VALIDATION ===")
    
    if not DETECTION_PATH.exists():
        print(f"MISSING: {DETECTION_PATH}")
        return False
    print(f"OK: {DETECTION_PATH.name}")
    
    if not RADAR_PATH.exists():
        print(f"MISSING: {RADAR_PATH}")
        return False
    print(f"OK: {RADAR_PATH.name}")
    
    if not VIDEO_PATH.exists():
        print(f"MISSING: {VIDEO_PATH}")
        return False
    print(f"OK: {VIDEO_PATH.name}")
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    VIDEO_OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"OK: output directories ready")
    
    return True


def load_csvs() -> tuple[pd.DataFrame, pd.DataFrame] | tuple[None, None]:
    """Load both CSVs."""
    print("\n=== LOADING ===")
    
    try:
        det = pd.read_csv(DETECTION_PATH, sep=",")
        print(f"Detections: {len(det)} rows")
        
        radar = pd.read_csv(RADAR_PATH, sep=",")
        print(f"Radar: {len(radar)} rows")
        
        return det, radar
    except Exception as exc:
        print(f"ERROR: could not load CSVs: {exc}")
        return None, None


def project_radar_to_image(pos_x_m: float, pos_y_m: float) -> tuple[int, int] | tuple[None, None]:
    """Project radar position to image space."""
    if pos_x_m <= 0:
        return None, None
    
    try:
        # 3D point in pre-rotation camera frame.
        x0 = -pos_y_m
        y0 = CAM_Z - RADAR_Z
        z0 = pos_x_m

        # Apply camera downward pitch rotation.
        x_c = x0
        y_c = z0 * math.sin(CAM_PITCH_RAD) + y0 * math.cos(CAM_PITCH_RAD)
        z_c = z0 * math.cos(CAM_PITCH_RAD) - y0 * math.sin(CAM_PITCH_RAD)

        if z_c <= 0:
            return None, None

        u = FX * x_c / z_c + CX
        v = FY * y_c / z_c + CY
        
        if not (-100 < u < 1380 and -100 < v < 1060):
            return None, None
        
        return int(u), int(v)
    except Exception:
        return None, None


def diagnostic_projection_sanity_check() -> bool:
    """Validate synthetic 10m straight-ahead radar projection."""
    x_r = 10.0
    y_r = 0.0

    x0 = -y_r
    y0 = CAM_Z - RADAR_Z
    z0 = x_r

    x_c = x0
    y_c = x0 * 0.0 + (z0 * math.sin(CAM_PITCH_RAD) + y0 * math.cos(CAM_PITCH_RAD))
    z_c = z0 * math.cos(CAM_PITCH_RAD) - y0 * math.sin(CAM_PITCH_RAD)

    if z_c <= 0:
        print("Diagnostic A failed: synthetic point projected behind camera")
        print(f"Intermediate values: X0={x0}, Y0={y0}, Z0={z0}, X_c={x_c}, Y_c={y_c}, Z_c={z_c}")
        return False

    u = FX * x_c / z_c + CX
    v = FY * y_c / z_c + CY

    print(f"Diagnostic A synthetic point (x_r=10.0, y_r=0.0) -> (u={u:.2f}, v={v:.2f})")

    if v < CY:
        print("Diagnostic A failed: v < CY after projection fix")
        print(f"Intermediate values: X0={x0}, Y0={y0}, Z0={z0}, X_c={x_c}, Y_c={y_c}, Z_c={z_c}")
        return False

    return True


def filter_by_range(det: pd.DataFrame, radar: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Filter both CSVs to max reliable range."""
    print("\n=== RANGE FILTERING ===")
    
    det_in = len(det)
    det = det[det["pos_x_m"] <= MAX_RELIABLE_RANGE]
    print(f"Detections <= {MAX_RELIABLE_RANGE}m: {len(det)} ({len(det)/det_in*100:.1f}% retained)")
    
    radar_in = len(radar)
    radar = radar[radar["pos_x_m"] <= MAX_RELIABLE_RANGE]
    print(f"Radar <= {MAX_RELIABLE_RANGE}m: {len(radar)} ({len(radar)/radar_in*100:.1f}% retained)")
    
    return det, radar


def validate_distance_gating(det: pd.DataFrame, radar: pd.DataFrame) -> bool:
    """Print first 20 timestamp matches showing pixel distances and match decisions.

    This replaces the previous distance-gating validation. For each of the
    first 20 radar timestamps (that align to a detection timestamp within
    TIME_ALIGN_THRESHOLD) print: t= | radar_x= | candidates= | pixel_dist= | matched=yes/no
    """
    print("\n=== SANITY: First 20 timestamp matches (pixel gating only) ===")

    # Group by timestamp
    det_by_time = {}
    for _, row in det.iterrows():
        ts = float(row["timestamp_s"])
        if ts not in det_by_time:
            det_by_time[ts] = []
        det_by_time[ts].append(row)

    radar_by_time = {}
    for _, row in radar.iterrows():
        ts = float(row["radar_time_s"])
        if ts not in radar_by_time:
            radar_by_time[ts] = []
        radar_by_time[ts].append(row)

    det_times_sorted = sorted(det_by_time.keys())
    radar_times_sorted = sorted(radar_by_time.keys())

    printed = 0
    for radar_ts in radar_times_sorted:
        if printed >= 20:
            break

        radar_rows = radar_by_time[radar_ts]

        # Find nearest det timestamp
        nearest_det_ts = None
        min_delta = float("inf")
        for det_ts in det_times_sorted:
            delta = abs(radar_ts - det_ts)
            if delta < min_delta and delta <= TIME_ALIGN_THRESHOLD:
                min_delta = delta
                nearest_det_ts = det_ts

        if nearest_det_ts is None:
            continue

        radar_row = radar_rows[0]
        radar_x = float(radar_row["pos_x_m"])

        # Project to image to compute pixel distances
        u, v = project_radar_to_image(radar_x, float(radar_row.get("pos_y_m", 0.0)))
        if u is None:
            # cannot project; skip printing
            continue

        det_rows = det_by_time[nearest_det_ts]
        candidates = len(det_rows)
        # Print per-candidate details
        for det_row in det_rows:
            camera_pos_x = float(det_row["pos_x_m"])
            bbox_cy = (float(det_row["y1"]) + float(det_row["y2"])) / 2.0
            bbox_cx = float(det_row["bbox_cx"])
            pixel_dist = math.hypot(u - bbox_cx, v - bbox_cy)

            # Ratio check guard
            if radar_x <= 0:
                ratio_val = None
            else:
                ratio_val = camera_pos_x / radar_x

            ratio_str = f"{ratio_val:.3f}" if ratio_val is not None else "n/a"
            matched = "yes" if (pixel_dist < PIXEL_THRESHOLD and ratio_val is not None and RATIO_MIN <= ratio_val <= RATIO_MAX) else "no"

            print(
                f"t={radar_ts:.3f}s | radar_x={radar_x:.2f}m | camera_pos_x={camera_pos_x:.2f}m | ratio={ratio_str} | pixel_dist={pixel_dist:.1f}px | matched={matched}"
            )

        printed += 1

    print("Sanity print complete.")
    return True


def compute_associations_with_distance_gating(det: pd.DataFrame, radar: pd.DataFrame) -> list[dict]:
    """Compute spatial associations using pixel-distance gating only."""
    print("\n=== COMPUTING ASSOCIATIONS (pixel gating only) ===")
    
    associations = []
    
    # Group detections by timestamp
    det_by_time = {}
    for _, row in det.iterrows():
        ts = float(row["timestamp_s"])
        if ts not in det_by_time:
            det_by_time[ts] = []
        det_by_time[ts].append(row)
    
    # Group radar by timestamp
    radar_by_time = {}
    for _, row in radar.iterrows():
        ts = float(row["radar_time_s"])
        if ts not in radar_by_time:
            radar_by_time[ts] = []
        radar_by_time[ts].append(row)
    
    # For each radar timestamp
    for radar_ts, radar_rows in radar_by_time.items():
        # Find nearest detection timestamp
        det_times = sorted(det_by_time.keys())
        nearest_det_ts = None
        min_delta = float("inf")
        
        for det_ts in det_times:
            delta = abs(radar_ts - det_ts)
            if delta < min_delta and delta <= TIME_ALIGN_THRESHOLD:
                min_delta = delta
                nearest_det_ts = det_ts
        
        if nearest_det_ts is None:
            continue
        
        det_rows = det_by_time[nearest_det_ts]
        available_yolo_indices = set(range(len(det_rows)))
        
        # For each radar detection
        for radar_row in radar_rows:
            radar_x = float(radar_row["pos_x_m"])
            radar_y = float(radar_row["pos_y_m"])

            # Project to image
            u, v = project_radar_to_image(radar_x, radar_y)
            if u is None:
                continue

            # Do NOT apply any range-based distance gate here.
            # Use pixel distance threshold only (PIXEL_THRESHOLD).
            best_dist = float("inf")
            best_idx = None

            for yolo_idx in list(available_yolo_indices):
                yolo_row = det_rows[yolo_idx]
                bbox_cy = (float(yolo_row["y1"]) + float(yolo_row["y2"])) / 2.0
                bbox_cx = float(yolo_row["bbox_cx"])

                pixel_dist = math.hypot(u - bbox_cx, v - bbox_cy)

                # Guard against division by zero and compute ratio
                camera_pos_x = float(yolo_row["pos_x_m"])
                if radar_x <= 0:
                    continue
                ratio = camera_pos_x / radar_x

                # Apply ratio-based gate and pixel threshold
                if not (RATIO_MIN <= ratio <= RATIO_MAX):
                    continue

                if pixel_dist < best_dist and pixel_dist < PIXEL_THRESHOLD:
                    best_dist = pixel_dist
                    best_idx = yolo_idx
            
            if best_idx is not None:
                yolo_row = det_rows[best_idx]
                available_yolo_indices.remove(best_idx)
                
                yolo_class_id = int(yolo_row["yolo_class_id"])
                radar_yolo_class_id = int(radar_row["yolo_class_id"])
                class_match = (yolo_class_id == radar_yolo_class_id)
                
                associations.append({
                    "time_s": round(radar_ts, 3),
                    "frame_number": int(radar_ts * FPS),
                    "radar_pos_x": round(radar_x, 2),
                    "radar_pos_y": round(radar_y, 2),
                    "yolo_pos_x": round(float(yolo_row["pos_x_m"]), 2),
                    "yolo_pos_y": round(float(yolo_row["pos_y_m"]), 2),
                    "yolo_class_name": str(yolo_row["yolo_class_name"]),
                    "radar_class_name": str(radar_row["dominant_radar_class_name"]),
                    "class_match": class_match,
                    "pixel_distance": round(best_dist, 1),
                    "projected_u": u,
                    "projected_v": v,
                })
    
    print(f"Total associations found: {len(associations)}")
    if not associations:
        print("Distance gate too strict — try reducing DISTANCE_GATE_FACTOR")
    
    return associations


def compute_kpis(associations: list[dict], radar: pd.DataFrame) -> dict:
    """Compute KPIs."""
    if not associations:
        return {}
    
    df_assoc = pd.DataFrame(associations)
    
    kpis = {}
    radar_in_range = len(radar[radar["pos_x_m"] <= MAX_RELIABLE_RANGE])
    
    # Overall
    delta_x = df_assoc["yolo_pos_x"] - df_assoc["radar_pos_x"]
    delta_y = df_assoc["yolo_pos_y"] + df_assoc["radar_pos_y"]
    
    mae = np.mean(np.abs(delta_x))
    rmse = np.sqrt(np.mean(delta_x**2))
    radar_std = np.std(df_assoc["radar_pos_x"])
    yolo_std = np.std(df_assoc["yolo_pos_x"])
    class_agreement = (df_assoc["class_match"].sum() / len(df_assoc) * 100.0) if len(df_assoc) > 0 else 0.0
    lateral_bias = np.mean(delta_y)
    assoc_rate = (len(df_assoc) / radar_in_range * 100.0) if radar_in_range > 0 else 0.0
    
    kpis["ALL"] = {
        "n_associations": len(df_assoc),
        "KPI1_MAE": round(mae, 3),
        "KPI1_RMSE": round(rmse, 3),
        "KPI2_radar_std": round(radar_std, 3),
        "KPI2_yolo_std": round(yolo_std, 3),
        "KPI3_association_rate": round(assoc_rate, 2),
        "KPI4_lateral_bias": round(lateral_bias, 3),
        "KPI5_class_agreement": round(class_agreement, 2),
    }
    
    # Per-class
    for class_name in df_assoc["yolo_class_name"].unique():
        subset = df_assoc[df_assoc["yolo_class_name"] == class_name]
        delta_x_c = subset["yolo_pos_x"] - subset["radar_pos_x"]
        delta_y_c = subset["yolo_pos_y"] + subset["radar_pos_y"]
        
        mae_c = np.mean(np.abs(delta_x_c))
        rmse_c = np.sqrt(np.mean(delta_x_c**2))
        radar_std_c = np.std(subset["radar_pos_x"])
        yolo_std_c = np.std(subset["yolo_pos_x"])
        class_agree_c = (subset["class_match"].sum() / len(subset) * 100.0) if len(subset) > 0 else 0.0
        lateral_bias_c = np.mean(delta_y_c)
        
        kpis[class_name] = {
            "n_associations": len(subset),
            "KPI1_MAE": round(mae_c, 3),
            "KPI1_RMSE": round(rmse_c, 3),
            "KPI2_radar_std": round(radar_std_c, 3),
            "KPI2_yolo_std": round(yolo_std_c, 3),
            "KPI3_association_rate": None,
            "KPI4_lateral_bias": round(lateral_bias_c, 3),
            "KPI5_class_agreement": round(class_agree_c, 2),
        }
    
    return kpis


def print_kpi_table(kpis: dict) -> None:
    """Print KPI table."""
    print("\n=== OVERALL KPIs ===")
    overall = kpis.get("ALL", {})
    print(f"Total associations: {overall.get('n_associations', 0)}")
    print(f"KPI1: MAE={overall.get('KPI1_MAE', 0)}m, RMSE={overall.get('KPI1_RMSE', 0)}m")
    print(f"KPI2: Radar STD={overall.get('KPI2_radar_std', 0)}m, YOLO STD={overall.get('KPI2_yolo_std', 0)}m")
    print(f"KPI3: Association rate={overall.get('KPI3_association_rate', 0)}%")
    print(f"KPI4: Lateral bias={overall.get('KPI4_lateral_bias', 0)}m")
    print(f"KPI5: Class agreement={overall.get('KPI5_class_agreement', 0)}%")
    
    print("\n=== PER-CLASS KPIs ===")
    print(f"{'Class':<20} {'N Assoc':<10} {'MAE (m)':<12} {'RMSE (m)':<12} {'Lateral Bias':<14} {'Class Agree%':<12}")
    print("-" * 90)
    
    for class_name in sorted(kpis.keys()):
        if class_name == "ALL":
            continue
        kpi = kpis[class_name]
        print(
            f"{class_name:<20} {kpi['n_associations']:<10} "
            f"{kpi['KPI1_MAE']:<12.3f} {kpi['KPI1_RMSE']:<12.3f} "
            f"{kpi['KPI4_lateral_bias']:<14.3f} {kpi['KPI5_class_agreement']:<12.2f}"
        )


def build_frame_lookups(det: pd.DataFrame, radar: pd.DataFrame) -> tuple[dict, dict]:
    """Pre-build frame lookup dictionaries."""
    radar_by_frame = defaultdict(list)
    detections_by_frame = defaultdict(list)
    
    for _, row in radar.iterrows():
        ts = float(row["radar_time_s"])
        frame = int(round(ts * FPS))
        radar_by_frame[frame].append(row)
    
    for _, row in det.iterrows():
        frame = int(row["frame_number"])
        detections_by_frame[frame].append(row)
    
    return dict(radar_by_frame), dict(detections_by_frame)


def build_associations_lookup(associations_df: pd.DataFrame) -> dict:
    if associations_df.empty:
        raise ValueError("Association CSV is empty; cannot build frame lookup")

    associations_by_frame = {}

    if "frame_number" in associations_df.columns:
        frame_keys = pd.to_numeric(associations_df["frame_number"], errors="coerce").round().astype("Int64")
    elif "timestamp_ns" in associations_df.columns:
        ts_ns = pd.to_numeric(associations_df["timestamp_ns"], errors="coerce")
        first_timestamp_ns = ts_ns.iloc[0]
        frame_keys = (((ts_ns - first_timestamp_ns) / 1e9) * FPS).round().astype("Int64")
    else:
        raise ValueError(
            f"Association CSV missing expected frame key columns. Columns: {list(associations_df.columns)}"
        )

    for idx, (_, row) in enumerate(associations_df.iterrows()):
        fn_val = frame_keys.iloc[idx]
        if pd.isna(fn_val):
            continue
        # CRITICAL: Ensure key is NATIVE Python int, not numpy or pandas int
        fn = int(fn_val)
        if fn not in associations_by_frame:
            associations_by_frame[fn] = []
        associations_by_frame[fn].append(row.to_dict())

    if len(associations_by_frame) == 0:
        raise ValueError(
            "associations_by_frame is empty after build. "
            f"Columns: {list(associations_df.columns)} | dtypes: {associations_df.dtypes.to_dict()}"
        )

    keys_sorted = sorted(associations_by_frame.keys())
    sample_entries = [
        (k, len(associations_by_frame[k])) for k in keys_sorted[:3]
    ]
    print(f"associations_by_frame keys: {len(associations_by_frame)}")
    print(f"associations_by_frame min key: {keys_sorted[0]}")
    print(f"associations_by_frame max key: {keys_sorted[-1]}")
    print(f"associations_by_frame sample entries: {sample_entries}")

    return associations_by_frame


def draw_dashed_line(frame, pt1, pt2, color, thickness=1, dash_length=5):
    """Draw a dashed line."""
    x1, y1 = pt1
    x2, y2 = pt2
    dx = x2 - x1
    dy = y2 - y1
    distance = math.hypot(dx, dy)
    if distance == 0:
        return
    
    steps = int(distance / (dash_length + 3))
    for i in range(steps):
        start_x = int(x1 + (dx / distance) * i * (dash_length + 3))
        start_y = int(y1 + (dy / distance) * i * (dash_length + 3))
        end_x = int(start_x + (dx / distance) * dash_length)
        end_y = int(start_y + (dy / distance) * dash_length)
        cv2.line(frame, (start_x, start_y), (end_x, end_y), color, thickness)


def annotate_video(det: pd.DataFrame, radar: pd.DataFrame, associations: list[dict]) -> Path:
    """Generate annotated video."""
    print("\n=== ANNOTATING VIDEO ===")
    
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        print(f"ERROR: could not open video: {VIDEO_PATH}")
        return None
    
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    # save with v3 suffix per pipeline request
    output_path = ROOT / "outputs" / "v3" / "video" / "20260424_131754_FC_annotated_v4.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(output_path), fourcc, FPS, (width, height))
    
    associations_df = pd.DataFrame(associations)
    if associations_df.empty:
        print(f"ERROR: association data is empty; columns={list(associations_df.columns)}")
        return None

    radar_by_frame, detections_by_frame = build_frame_lookups(det, radar)
    associations_by_frame = build_associations_lookup(associations_df)

    print("First-30-frame association counts:")
    for frame_idx in range(1, 31):
        print(f"frame {frame_idx}: {len(associations_by_frame.get(frame_idx, []))}")
    
    # DIAGNOSTIC: Check associations_by_frame key types
    sample_key = list(associations_by_frame.keys())[0]
    print(f"\n=== DIAGNOSTIC: associations_by_frame ===")
    print(f"First key: {sample_key}, type: {type(sample_key)}")
    print(f"Sample keys (first 5): {list(associations_by_frame.keys())[:5]}")
    
    # SANITY CHECK: Test specific frames before rendering
    print(f"\n=== SANITY CHECK: Frame association lookups ===")
    test_keys = [201, 204, 300, 600, 900]
    for k in test_keys:
        count = len(associations_by_frame.get(k, []))
        print(f"frame {k} -> {count} associations")
    
    # Verify at least some associations are found
    found_any = False
    for k in test_keys:
        if len(associations_by_frame.get(k, [])) > 0:
            found_any = True
            break
    
    if not found_any:
        print("\nERROR: Sanity check failed - no associations found in test frames!")
        print(f"Dictionary has {len(associations_by_frame)} entries")
        if associations_by_frame:
            first_5_keys = list(associations_by_frame.keys())[:5]
            print(f"First 5 keys in dictionary: {first_5_keys}")
            for key in first_5_keys:
                print(f"  key {key} (type: {type(key).__name__}) -> {len(associations_by_frame[key])} associations")
        return None
    
    print(f"Sanity check PASSED - rendering video with associations")
    
    # Per-frame association counts for frames 195-215 (to confirm expected range)
    print(f"\n=== Per-frame association counts (frames 195-215) ===")
    for frame_idx in range(195, 216):
        count = len(associations_by_frame.get(frame_idx, []))
        if count > 0:
            print(f"frame {frame_idx}: {count} associations")
    
    frame_num = 0
    
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        
        frame_num += 1
        timestamp_s = frame_num / FPS
        
        # Hood mask
        cv2.rectangle(frame, (0, HOOD_Y), (width, height), (30, 30, 30), -1)
        
        # Ensure frame_num is native Python int for dictionary queries
        current_frame = int(frame_num)
        
        # Draw YOLO detections
        yolo_rows = detections_by_frame.get(current_frame, [])
        for yolo_row in yolo_rows:
            x1, y1, x2, y2 = int(yolo_row["x1"]), int(yolo_row["y1"]), int(yolo_row["x2"]), int(yolo_row["y2"])
            bbox_cx = float(yolo_row["bbox_cx"])
            class_name = str(yolo_row["yolo_class_name"])
            pos_x = float(yolo_row["pos_x_m"])
            
            # Check if matched
            is_matched = any(
                assoc for assoc in associations_by_frame.get(current_frame, [])
                if abs(assoc["yolo_pos_x"] - pos_x) < 0.01 and abs(assoc["yolo_pos_y"] - float(yolo_row["pos_y_m"])) < 0.01
            )
            
            color = (0, 255, 0) if is_matched else (255, 255, 255)
            thickness = 2 if is_matched else 1
            
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
            label = f"{class_name} {pos_x:.1f}m"
            cv2.rectangle(frame, (x1, max(y1 - 20, 0)), (x1 + 120, y1), color, -1)
            cv2.putText(frame, label, (x1 + 2, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 0), 1)
        
        # Draw radar projections
        radar_rows_all = radar_by_frame.get(current_frame, [])
        for radar_row in radar_rows_all:
            radar_x = float(radar_row["pos_x_m"])
            radar_y = float(radar_row["pos_y_m"])
            
            u, v = project_radar_to_image(radar_x, radar_y)
            if u is None:
                continue
            
            if radar_x > MAX_RELIABLE_RANGE:
                cv2.circle(frame, (u, v), 3, (80, 80, 80), -1)
            else:
                # Check if matched
                is_matched_radar = any(
                    assoc for assoc in associations_by_frame.get(current_frame, [])
                    if abs(assoc["radar_pos_x"] - radar_x) < 0.01 and abs(assoc["radar_pos_y"] - radar_y) < 0.01
                )
                
                if is_matched_radar:
                    cv2.circle(frame, (u, v), 8, (0, 255, 0), -1)
                    cv2.putText(frame, f"{radar_x:.1f}m", (u + 8, v - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 0), 1)
                else:
                    cv2.circle(frame, (u, v), 6, (0, 255, 255), -1)
                    cv2.putText(frame, f"{radar_x:.1f}m", (u + 8, v - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 255, 255), 1)
        
        # Draw association lines
        for assoc in associations_by_frame.get(current_frame, []):
            u_r = assoc["projected_u"]
            v_r = assoc["projected_v"]
            u_y = int(assoc["yolo_pos_x"] * FX / assoc["yolo_pos_x"])  # bbox_cx approx
            # Find actual bbox_cx
            for yolo_row in yolo_rows:
                if abs(float(yolo_row["pos_x_m"]) - assoc["yolo_pos_x"]) < 0.1:
                    u_y = int(yolo_row["bbox_cx"])
                    v_y = int((float(yolo_row["y1"]) + float(yolo_row["y2"])) / 2)
                    break
            else:
                continue
            
            draw_dashed_line(frame, (u_r, v_r), (u_y, v_y), (0, 200, 0), thickness=1)
        
        # Draw legend
        overlay = frame.copy()
        cv2.rectangle(overlay, (10, 10), (210, 165), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, frame, 0.4, 0, frame)
        
        cv2.circle(frame, (25, 30), 5, (0, 255, 0), -1)
        cv2.putText(frame, "FC Radar (matched)", (35, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
        
        cv2.circle(frame, (25, 50), 4, (0, 255, 255), -1)
        cv2.putText(frame, "FC Radar (unmatched)", (35, 55), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
        
        cv2.circle(frame, (25, 70), 2, (80, 80, 80), -1)
        cv2.putText(frame, "Radar (>40m)", (35, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
        
        cv2.rectangle(frame, (20, 85), (30, 95), (0, 255, 0), 2)
        cv2.putText(frame, "YOLO matched", (35, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
        
        cv2.rectangle(frame, (20, 105), (30, 115), (255, 255, 255), 1)
        cv2.putText(frame, "YOLO unmatched", (35, 115), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
        
        cv2.line(frame, (20, 125), (30, 125), (0, 200, 0), 1)
        cv2.putText(frame, "Association", (35, 130), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
        
        # Frame info
        overlay2 = frame.copy()
        cv2.rectangle(overlay2, (1050, 10), (1270, 85), (0, 0, 0), -1)
        cv2.addWeighted(overlay2, 0.6, frame, 0.4, 0, frame)
        
        n_radar = len(radar_rows_all)
        n_matched = len(associations_by_frame.get(current_frame, []))
        
        cv2.putText(frame, f"Frame: {frame_num}", (1060, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        cv2.putText(frame, f"Time: {timestamp_s:.2f}s", (1060, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        cv2.putText(frame, f"Radar: {n_radar} | Matched: {n_matched}", (1060, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1)
        
        writer.write(frame)
        
        if frame_num % 300 == 0:
            print(f"Frame {frame_num}/{total_frames} | Associations this frame: {n_matched}")
    
    cap.release()
    writer.release()
    
    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"Video saved: {output_path.name} — {size_mb:.1f} MB")
    
    return output_path


def save_outputs(associations: list[dict], kpis: dict, radar: pd.DataFrame) -> None:
    """Save association and KPI CSVs."""
    # Associations
    df_assoc = pd.DataFrame(associations)
    assoc_path = OUTPUT_DIR / "20260424_131754_FC_associations.csv"
    df_assoc.to_csv(assoc_path, index=False, sep=",")
    print(f"Association CSV saved: {assoc_path.name}")
    
    # KPI summary
    radar_in_range = len(radar[radar["pos_x_m"] <= MAX_RELIABLE_RANGE])
    
    rows = []
    for class_name in sorted(kpis.keys()):
        kpi = kpis[class_name]
        assoc_rate = (kpi['n_associations'] / radar_in_range * 100.0) if radar_in_range > 0 else 0.0
        
        rows.append({
            "class_name": class_name,
            "n_associations": kpi['n_associations'],
            "KPI1_MAE": kpi['KPI1_MAE'],
            "KPI1_RMSE": kpi['KPI1_RMSE'],
            "KPI2_radar_std": kpi['KPI2_radar_std'],
            "KPI2_yolo_std": kpi['KPI2_yolo_std'],
            "KPI3_association_rate": round(assoc_rate, 2),
            "KPI4_lateral_bias": kpi['KPI4_lateral_bias'],
            "KPI5_class_agreement": kpi['KPI5_class_agreement'],
        })
    
    df_kpi = pd.DataFrame(rows)
    kpi_path = OUTPUT_DIR / "20260424_131754_FC_kpi_summary.csv"
    df_kpi.to_csv(kpi_path, index=False, sep=",")
    print(f"KPI summary CSV saved: {kpi_path.name}")


def main() -> None:
    if not validate_inputs():
        return

    if not diagnostic_projection_sanity_check():
        print("Halting before video rendering due to projection sanity failure")
        return
    
    det, radar = load_csvs()
    if det is None or radar is None:
        return
    
    det, radar = filter_by_range(det, radar)
    
    # Validate distance gating before full run
    if not validate_distance_gating(det, radar):
        print("GATE NOT WORKING")
        return
    
    associations = compute_associations_with_distance_gating(det, radar)
    
    if not associations:
        return
    
    kpis = compute_kpis(associations, radar)
    print_kpi_table(kpis)
    
    save_outputs(associations, kpis, radar)
    associations_df = pd.DataFrame(associations)
    build_associations_lookup(associations_df)
    
    print("\n=== VIDEO ANNOTATION ===")
    annotate_video(det, radar, associations)
    
    print("\n=== COMPLETE ===")


if __name__ == "__main__":
    main()
