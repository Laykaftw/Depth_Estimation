from __future__ import annotations

import math
from pathlib import Path
from collections import defaultdict

import pandas as pd
import numpy as np


ROOT = Path(__file__).resolve().parent
DETECTION_PATH = ROOT / "outputs" / "v3" / "detections" / "20260424_131754_front_detections.csv"
RADAR_PATH = ROOT / "outputs" / "v3" / "radar_cleaned" / "20260424_131754_FC_cleaned.csv"
OUTPUT_DIR = ROOT / "outputs" / "v3" / "kpi"

# Camera parameters
FX = 336.296
FY = 335.481
CX = 649.672
CY = 483.029
CAM_Z = 1.26
CAM_PITCH_RAD = math.radians(27.0)
ASSOCIATION_THRESHOLD_PX = 150
MAX_RELIABLE_RANGE = 40.0
TIME_ALIGN_THRESHOLD = 0.1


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
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"OK: output directory ready")
    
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
        u = CX - (pos_y_m / pos_x_m) * FX
        angle_to_point = math.atan(CAM_Z / pos_x_m)
        v = CY + FY * math.tan(CAM_PITCH_RAD - angle_to_point)
        
        if not (-100 < u < 1380 and -100 < v < 1060):
            return None, None
        
        return int(u), int(v)
    except Exception:
        return None, None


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


def compute_associations(det: pd.DataFrame, radar: pd.DataFrame) -> list[dict]:
    """Compute spatial associations between radar and YOLO detections."""
    print("\n=== COMPUTING ASSOCIATIONS ===")
    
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
    
    # For each radar timestamp, find nearest detection timestamp
    for radar_ts, radar_rows in radar_by_time.items():
        # Find nearest detection timestamp within threshold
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
        
        # Build list of available YOLO detections (each can match once)
        available_yolo_indices = set(range(len(det_rows)))
        
        # For each radar detection, project and find nearest YOLO
        for radar_row in radar_rows:
            radar_x = float(radar_row["pos_x_m"])
            radar_y = float(radar_row["pos_y_m"])
            
            # Project to image
            u, v = project_radar_to_image(radar_x, radar_y)
            if u is None:
                continue
            
            # Find nearest YOLO detection
            best_dist = float("inf")
            best_idx = None
            
            for yolo_idx in available_yolo_indices:
                yolo_row = det_rows[yolo_idx]
                bbox_cy = (float(yolo_row["y1"]) + float(yolo_row["y2"])) / 2.0
                bbox_cx = float(yolo_row["bbox_cx"])
                
                pixel_dist = math.hypot(u - bbox_cx, v - bbox_cy)
                
                if pixel_dist < best_dist and pixel_dist < ASSOCIATION_THRESHOLD_PX:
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
    return associations


def compute_kpis(associations: list[dict]) -> dict:
    """Compute KPIs overall and per class."""
    if not associations:
        print("ERROR: No associations found")
        return {}
    
    df_assoc = pd.DataFrame(associations)
    
    kpis = {}
    
    # Overall KPIs
    delta_x = df_assoc["yolo_pos_x"] - df_assoc["radar_pos_x"]
    delta_y = df_assoc["yolo_pos_y"] - df_assoc["radar_pos_y"]
    
    mae = np.mean(np.abs(delta_x))
    rmse = np.sqrt(np.mean(delta_x**2))
    radar_std = np.std(df_assoc["radar_pos_x"])
    yolo_std = np.std(df_assoc["yolo_pos_x"])
    class_agreement = (df_assoc["class_match"].sum() / len(df_assoc) * 100.0) if len(df_assoc) > 0 else 0.0
    lateral_bias = np.mean(delta_y)
    
    kpis["ALL"] = {
        "n_associations": len(df_assoc),
        "KPI1_MAE": round(mae, 3),
        "KPI1_RMSE": round(rmse, 3),
        "KPI2_radar_std": round(radar_std, 3),
        "KPI2_yolo_std": round(yolo_std, 3),
        "KPI3_association_rate": None,  # Will compute from radar counts
        "KPI4_lateral_bias": round(lateral_bias, 3),
        "KPI5_class_agreement": round(class_agreement, 2),
    }
    
    # Per-class KPIs
    for class_name in df_assoc["yolo_class_name"].unique():
        subset = df_assoc[df_assoc["yolo_class_name"] == class_name]
        delta_x_class = subset["yolo_pos_x"] - subset["radar_pos_x"]
        delta_y_class = subset["yolo_pos_y"] - subset["radar_pos_y"]
        
        mae_c = np.mean(np.abs(delta_x_class))
        rmse_c = np.sqrt(np.mean(delta_x_class**2))
        radar_std_c = np.std(subset["radar_pos_x"])
        yolo_std_c = np.std(subset["yolo_pos_x"])
        class_agree_c = (subset["class_match"].sum() / len(subset) * 100.0) if len(subset) > 0 else 0.0
        lateral_bias_c = np.mean(delta_y_class)
        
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


def print_kpi_table(kpis: dict, radar: pd.DataFrame) -> None:
    """Print KPI table to console."""
    print("\n=== OVERALL KPIs ===")
    overall = kpis.get("ALL", {})
    print(f"Total associations: {overall.get('n_associations', 0)}")
    print(f"KPI1: MAE={overall.get('KPI1_MAE', 0)}m, RMSE={overall.get('KPI1_RMSE', 0)}m")
    print(f"KPI2: Radar STD={overall.get('KPI2_radar_std', 0)}m, YOLO STD={overall.get('KPI2_yolo_std', 0)}m")
    print(f"KPI4: Lateral bias={overall.get('KPI4_lateral_bias', 0)}m")
    print(f"KPI5: Class agreement={overall.get('KPI5_class_agreement', 0)}%")
    
    # Compute association rate from radar data
    radar_in_range = len(radar[radar["pos_x_m"] <= MAX_RELIABLE_RANGE])
    assoc_rate = (overall.get('n_associations', 0) / radar_in_range * 100.0) if radar_in_range > 0 else 0.0
    print(f"KPI3: Association rate={assoc_rate:.1f}%")
    
    # Per-class table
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


def save_associations(associations: list[dict]) -> Path:
    """Save association CSV."""
    df = pd.DataFrame(associations)
    path = OUTPUT_DIR / "20260424_131754_FC_associations.csv"
    df.to_csv(path, index=False, sep=",")
    print(f"\nAssociation CSV saved: {path.name}")
    return path


def save_kpi_summary(kpis: dict, radar: pd.DataFrame) -> Path:
    """Save KPI summary CSV."""
    rows = []
    
    # Compute radar in-range for association rate
    radar_in_range = len(radar[radar["pos_x_m"] <= MAX_RELIABLE_RANGE])
    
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
    
    df = pd.DataFrame(rows)
    path = OUTPUT_DIR / "20260424_131754_FC_kpi_summary.csv"
    df.to_csv(path, index=False, sep=",")
    print(f"KPI summary CSV saved: {path.name}")
    return path


def main() -> None:
    if not validate_inputs():
        return
    
    det, radar = load_csvs()
    if det is None or radar is None:
        return
    
    det, radar = filter_by_range(det, radar)
    
    associations = compute_associations(det, radar)
    
    if not associations:
        print("No associations found — check time alignment and projection formula")
        return
    
    kpis = compute_kpis(associations)
    
    print_kpi_table(kpis, radar)
    
    save_associations(associations)
    save_kpi_summary(kpis, radar)
    
    print("\n=== COMPLETE ===")


if __name__ == "__main__":
    main()
