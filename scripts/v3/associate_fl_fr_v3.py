from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent.parent.parent
DETECTION_PATH = ROOT / "outputs" / "v3" / "detections" / "20260424_131754_front_detections.csv"
RADAR_PATHS = {
    "FL": ROOT / "outputs" / "v3" / "radar_cleaned" / "20260424_131754_FL_cleaned.csv",
    "FR": ROOT / "outputs" / "v3" / "radar_cleaned" / "20260424_131754_FR_cleaned.csv",
}
OUTPUT_DIR = ROOT / "outputs" / "v3" / "kpi"

# Camera parameters
FX = 336.296
FY = 335.481
CX = 649.672
CY = 483.029
CAM_Z = 1.26
CAM_PITCH_RAD = math.radians(27.0)
RADAR_Z = 0.45
FPS = 30.0

PIXEL_THRESHOLD = 150.0
RATIO_MIN = 0.25
RATIO_MAX = 2.0
MAX_RANGE = 30.0

CLASS_NAMES = {
    0: "Unknown",
    1: "Other",
    2: "Ped",
    3: "PedestrianGroup",
    4: "Bike",
    5: "Motorbike",
    6: "Car",
    7: "Vehicle_With_Trailer",
    8: "Long_Vehicle",
    9: "Animal",
    10: "Vulnerable_Road_User",
    11: "Non_Vulnerable_Road_User",
}


def validate_detection_schema(det: pd.DataFrame) -> bool:
    required_columns = {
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
    }
    missing_columns = sorted(required_columns - set(det.columns))
    if missing_columns:
        print("ERROR: detection CSV missing expected columns")
        print(f"Missing: {missing_columns}")
        print(f"Available columns: {list(det.columns)}")
        return False
    return True


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame] | tuple[None, None]:
    print("=== LOADING ===")
    if not DETECTION_PATH.exists():
        print(f"ERROR: detection CSV missing: {DETECTION_PATH}")
        return None, None

    try:
        det = pd.read_csv(DETECTION_PATH, sep=",")
    except Exception as exc:
        print(f"ERROR: could not load detection CSV: {exc}")
        return None, None

    if not validate_detection_schema(det):
        return None, None

    print(f"Detections loaded: {len(det)} rows")

    radar_frames = []
    for sensor_name, radar_path in RADAR_PATHS.items():
        if not radar_path.exists():
            print(f"ERROR: radar CSV missing for {sensor_name}: {radar_path}")
            return None, None
        try:
            radar = pd.read_csv(radar_path, sep=",")
        except Exception as exc:
            print(f"ERROR: could not load radar CSV for {sensor_name}: {exc}")
            return None, None
        radar["sensor_name"] = sensor_name
        radar_frames.append(radar)
        print(f"{sensor_name} radar loaded: {len(radar)} rows")

    radar = pd.concat(radar_frames, ignore_index=True)
    return det, radar


def project_radar_to_image(pos_x_m: float, pos_y_m: float) -> tuple[float, float] | tuple[None, None]:
    if pd.isna(pos_x_m) or pd.isna(pos_y_m):
        return None, None

    x0 = -float(pos_y_m)
    y0 = CAM_Z - RADAR_Z
    z0 = float(pos_x_m)

    if z0 <= 0:
        return None, None

    theta = CAM_PITCH_RAD
    x_c = x0
    y_c = z0 * math.sin(theta) + y0 * math.cos(theta)
    z_c = z0 * math.cos(theta) - y0 * math.sin(theta)

    if z_c <= 0:
        return None, None

    u = FX * x_c / z_c + CX
    v = FY * y_c / z_c + CY

    if u < 0 or u > 1280 or v < 0 or v > 960:
        return None, None

    return u, v


def prepare_detection_groups(det: pd.DataFrame) -> dict[int, list[dict]]:
    det_groups: dict[int, list[dict]] = {}
    for _, row in det.iterrows():
        frame_number = int(row["frame_number"])
        det_groups.setdefault(frame_number, []).append(row.to_dict())
    return det_groups


def prepare_radar_sensor(radar: pd.DataFrame, sensor_name: str) -> pd.DataFrame:
    sensor_radar = radar[radar["sensor_name"] == sensor_name].copy()
    before_rows = len(sensor_radar)
    sensor_radar = sensor_radar[sensor_radar["pos_x_m"] > 0].copy()
    removed_behind = before_rows - len(sensor_radar)

    before_range = len(sensor_radar)
    sensor_radar = sensor_radar[sensor_radar["pos_x_m"] <= MAX_RANGE].copy()
    removed_range = before_range - len(sensor_radar)

    print(f"\n=== {sensor_name} PRE-FILTER ===")
    print(f"Removed behind sensor (pos_x_m <= 0): {removed_behind}")
    print(f"Removed beyond {MAX_RANGE:.1f}m: {removed_range}")
    print(f"Radar rows remaining: {len(sensor_radar)}")

    return sensor_radar


def build_radar_projection_lookup(radar: pd.DataFrame) -> pd.DataFrame:
    projections = []
    for _, row in radar.iterrows():
        radar_x = float(row["pos_x_m"])
        radar_y = float(row["pos_y_m"])
        projected_u, projected_v = project_radar_to_image(radar_x, radar_y)
        projections.append(
            {
                **row.to_dict(),
                "projected_u": projected_u,
                "projected_v": projected_v,
                "frame_number": int(round(float(row["radar_time_s"]) * FPS)),
            }
        )
    return pd.DataFrame(projections)


def find_matching_frame(frame_number: int, available_frames: list[int]) -> int | None:
    if not available_frames:
        return None

    if frame_number in available_frames:
        return frame_number

    return min(available_frames, key=lambda candidate: abs(candidate - frame_number))


def compute_associations(det_groups: dict[int, list[dict]], radar: pd.DataFrame) -> list[dict]:
    associations: list[dict] = []
    available_frames = sorted(det_groups.keys())

    for _, radar_row in radar.iterrows():
        radar_time_s = float(radar_row["radar_time_s"])
        radar_x = float(radar_row["pos_x_m"])
        radar_y = float(radar_row["pos_y_m"])
        projected_u, projected_v = project_radar_to_image(radar_x, radar_y)

        if projected_u is None or projected_v is None:
            continue

        radar_frame = int(round(radar_time_s * FPS))
        matched_frame = find_matching_frame(radar_frame, available_frames)
        if matched_frame is None:
            continue

        candidates = det_groups.get(matched_frame, [])
        best_match = None
        best_pixel_distance = float("inf")

        for candidate in candidates:
            yolo_pos_x = float(candidate["pos_x_m"])
            yolo_pos_y = float(candidate["pos_y_m"])
            if yolo_pos_x <= 0:
                continue

            ratio = yolo_pos_x / radar_x
            if ratio < RATIO_MIN or ratio > RATIO_MAX:
                continue

            bbox_cx = float(candidate["bbox_cx"])
            bbox_cy = (float(candidate["y1"]) + float(candidate["y2"])) / 2.0
            pixel_distance = math.hypot(projected_u - bbox_cx, projected_v - bbox_cy)
            if pixel_distance > PIXEL_THRESHOLD:
                continue

            if pixel_distance < best_pixel_distance:
                best_pixel_distance = pixel_distance
                best_match = candidate

        if best_match is None:
            continue

        yolo_pos_x = float(best_match["pos_x_m"])
        yolo_pos_y = float(best_match["pos_y_m"])
        yolo_class_id = int(best_match["yolo_class_id"])
        yolo_class_name = str(best_match["yolo_class_name"])
        radar_class_id = int(radar_row["dominant_radar_class_id"])
        radar_class_name = str(radar_row["dominant_radar_class_name"])

        associations.append(
            {
                "time_s": round(radar_time_s, 3),
                "frame_number": matched_frame,
                "radar_pos_x": round(radar_x, 2),
                "radar_pos_y": round(radar_y, 2),
                "yolo_pos_x": round(yolo_pos_x, 2),
                "yolo_pos_y": round(yolo_pos_y, 2),
                "yolo_class_name": yolo_class_name,
                "radar_class_name": radar_class_name,
                "class_match": yolo_class_id == radar_class_id,
                "pixel_distance": round(best_pixel_distance, 1),
                "projected_u": round(float(projected_u), 1),
                "projected_v": round(float(projected_v), 1),
            }
        )

    return associations


def compute_kpis(associations: list[dict], radar_in_range: int) -> dict:
    if not associations:
        return {}

    assoc_df = pd.DataFrame(associations)
    delta_x = assoc_df["yolo_pos_x"] - assoc_df["radar_pos_x"]
    delta_y = assoc_df["yolo_pos_y"] + assoc_df["radar_pos_y"]

    kpis = {
        "ALL": {
            "n_associations": len(assoc_df),
            "KPI1_MAE": round(float(np.mean(np.abs(delta_x))), 3),
            "KPI1_RMSE": round(float(np.sqrt(np.mean(delta_x**2))), 3),
            "KPI2_radar_std": round(float(np.std(assoc_df["radar_pos_x"])), 3),
            "KPI2_yolo_std": round(float(np.std(assoc_df["yolo_pos_x"])), 3),
            "KPI3_association_rate": round((len(assoc_df) / radar_in_range * 100.0) if radar_in_range > 0 else 0.0, 2),
            "KPI4_lateral_bias": round(float(np.mean(delta_y)), 3),
            "KPI5_class_agreement": round(float(assoc_df["class_match"].mean() * 100.0), 2),
        }
    }

    for class_name in sorted(assoc_df["yolo_class_name"].unique()):
        subset = assoc_df[assoc_df["yolo_class_name"] == class_name]
        delta_x_class = subset["yolo_pos_x"] - subset["radar_pos_x"]
        delta_y_class = subset["yolo_pos_y"] + subset["radar_pos_y"]

        kpis[class_name] = {
            "n_associations": len(subset),
            "KPI1_MAE": round(float(np.mean(np.abs(delta_x_class))), 3),
            "KPI1_RMSE": round(float(np.sqrt(np.mean(delta_x_class**2))), 3),
            "KPI2_radar_std": round(float(np.std(subset["radar_pos_x"])), 3),
            "KPI2_yolo_std": round(float(np.std(subset["yolo_pos_x"])), 3),
            "KPI3_association_rate": round((len(subset) / radar_in_range * 100.0) if radar_in_range > 0 else 0.0, 2),
            "KPI4_lateral_bias": round(float(np.mean(delta_y_class)), 3),
            "KPI5_class_agreement": round(float(subset["class_match"].mean() * 100.0), 2),
        }

    return kpis


def print_kpis(sensor_name: str, kpis: dict, radar_in_range: int) -> None:
    if not kpis:
        print(f"No associations for {sensor_name}")
        return

    overall = kpis["ALL"]
    print(f"\n=== {sensor_name} KPI SUMMARY ===")
    print(f"Total associations: {overall['n_associations']}")
    print(f"Radar in range: {radar_in_range}")
    print(f"KPI1: MAE={overall['KPI1_MAE']}m, RMSE={overall['KPI1_RMSE']}m")
    print(f"KPI2: Radar STD={overall['KPI2_radar_std']}m, YOLO STD={overall['KPI2_yolo_std']}m")
    print(f"KPI3: Association rate={overall['KPI3_association_rate']:.2f}%")
    print(f"KPI4: Lateral bias={overall['KPI4_lateral_bias']}m")
    print(f"KPI5: Class agreement={overall['KPI5_class_agreement']}%")

    print("\nPer-class breakdown:")
    print(f"{'Class':<22} {'N Assoc':<10} {'MAE (m)':<10} {'RMSE (m)':<10} {'Assoc %':<10} {'Lateral Bias':<14} {'Agree %':<10}")
    print("-" * 92)
    for class_name in sorted(key for key in kpis.keys() if key != "ALL"):
        row = kpis[class_name]
        print(
            f"{class_name:<22} {row['n_associations']:<10} {row['KPI1_MAE']:<10.3f} {row['KPI1_RMSE']:<10.3f} "
            f"{row['KPI3_association_rate']:<10.2f} {row['KPI4_lateral_bias']:<14.3f} {row['KPI5_class_agreement']:<10.2f}"
        )


def save_outputs(sensor_name: str, associations: list[dict], kpis: dict) -> tuple[Path, Path]:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    assoc_path = OUTPUT_DIR / f"20260424_131754_{sensor_name}_associations.csv"
    assoc_df = pd.DataFrame(associations)
    assoc_df.to_csv(assoc_path, index=False, sep=",")

    summary_rows = []
    for class_name in ["ALL"] + [name for name in sorted(kpis.keys()) if name != "ALL"]:
        row = kpis[class_name]
        summary_rows.append(
            {
                "class_name": class_name,
                "n_associations": row["n_associations"],
                "KPI1_MAE": row["KPI1_MAE"],
                "KPI1_RMSE": row["KPI1_RMSE"],
                "KPI2_radar_std": row["KPI2_radar_std"],
                "KPI2_yolo_std": row["KPI2_yolo_std"],
                "KPI3_association_rate": row["KPI3_association_rate"],
                "KPI4_lateral_bias": row["KPI4_lateral_bias"],
                "KPI5_class_agreement": row["KPI5_class_agreement"],
            }
        )

    summary_path = OUTPUT_DIR / f"20260424_131754_{sensor_name}_kpi_summary.csv"
    pd.DataFrame(summary_rows).to_csv(summary_path, index=False, sep=",")

    return assoc_path, summary_path


def diagnose_zero_associations(sensor_name: str, radar: pd.DataFrame, det_groups: dict[int, list[dict]]) -> None:
    print(f"No associations found for {sensor_name} — showing first 5 radar projections")
    available_frames = sorted(det_groups.keys())
    for _, radar_row in radar.head(5).iterrows():
        radar_x = float(radar_row["pos_x_m"])
        radar_y = float(radar_row["pos_y_m"])
        u, v = project_radar_to_image(radar_x, radar_y)
        radar_frame = int(round(float(radar_row["radar_time_s"]) * FPS))
        matched_frame = find_matching_frame(radar_frame, available_frames)
        print(
            f"  time_s={float(radar_row['radar_time_s']):.3f}, pos=({radar_x:.2f}, {radar_y:.2f}), "
            f"frame={radar_frame}, matched_frame={matched_frame}, pixel=({u}, {v})"
        )


def process_sensor(sensor_name: str, det_groups: dict[int, list[dict]], radar: pd.DataFrame) -> bool:
    sensor_radar = prepare_radar_sensor(radar, sensor_name)
    radar_in_range = len(sensor_radar)
    associations = compute_associations(det_groups, sensor_radar)

    if not associations:
        diagnose_zero_associations(sensor_name, sensor_radar, det_groups)
        return False

    kpis = compute_kpis(associations, radar_in_range)
    print_kpis(sensor_name, kpis, radar_in_range)
    assoc_path, summary_path = save_outputs(sensor_name, associations, kpis)
    print(f"Saved: {assoc_path}")
    print(f"Saved: {summary_path}")
    return True


def main() -> None:
    det, radar = load_inputs()
    if det is None or radar is None:
        return

    det_groups = prepare_detection_groups(det)

    all_ok = True
    for sensor_name in ["FL", "FR"]:
        ok = process_sensor(sensor_name, det_groups, radar)
        all_ok = all_ok and ok

    if all_ok:
        print("\n=== COMPLETE ===")
    else:
        print("\n=== COMPLETE WITH WARNINGS ===")


if __name__ == "__main__":
    main()