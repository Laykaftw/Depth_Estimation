from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RADAR_CLEANED_PATH = ROOT / "outputs" / "depth_comparison" / "radar_cleaned" / "20260429_144825_FC_cleaned.csv"
DETECTIONS_DIR = ROOT / "outputs" / "depth_comparison" / "detections"
OUTPUT_PATH = ROOT / "outputs" / "depth_comparison" / "kpi" / "comparison_summary_pixelgate_only.csv"

GEOMETRIC_CSV_PATH = DETECTIONS_DIR / "20260429_144825_geometric_detections.csv"
DAV2_CSV_PATH = DETECTIONS_DIR / "20260429_144825_dav2_detections.csv"
DEPTHPRO_CSV_PATH = DETECTIONS_DIR / "20260429_144825_depthpro_detections.csv"
MARIGOLD_CSV_PATH = DETECTIONS_DIR / "20260429_144825_marigold_detections.csv"
ZOEDEPTH_CSV_PATH = DETECTIONS_DIR / "zoedepth_detections.csv"

FX = 336.296
FY = 335.481
CX = 649.672
CY = 483.029
CAM_Z = 1.26
CAM_PITCH_RAD = 0.4712
RADAR_Z = 0.45
FPS = 20
PIXEL_THRESHOLD = 150.0
IMG_W = 1280
IMG_H = 960

RADAR_TO_YOLO_CLASS_MAP = {
    2: 0,
}


def load_and_project_radar() -> pd.DataFrame:
    if not RADAR_CLEANED_PATH.exists():
        raise FileNotFoundError(f"Radar CSV not found: {RADAR_CLEANED_PATH}")

    radar = pd.read_csv(RADAR_CLEANED_PATH)
    required = {
        "time_s",
        "pos_x_m",
        "pos_y_m",
        "dominant_radar_class_id",
        "dominant_radar_class_name",
    }
    missing = required - set(radar.columns)
    if missing:
        raise ValueError(f"Radar CSV missing required columns: {sorted(missing)}")

    radar = radar.copy()
    radar["frame_number"] = np.rint(radar["time_s"] * FPS).astype(int)

    x0 = -radar["pos_y_m"].to_numpy(dtype=float)
    y0 = float(CAM_Z - RADAR_Z)
    z0 = radar["pos_x_m"].to_numpy(dtype=float)

    x_c = x0
    y_c = z0 * np.sin(CAM_PITCH_RAD) + y0 * np.cos(CAM_PITCH_RAD)
    z_c = z0 * np.cos(CAM_PITCH_RAD) - y0 * np.sin(CAM_PITCH_RAD)

    valid_depth = z_c > 0
    u = FX * x_c / z_c + CX
    v = FY * y_c / z_c + CY

    in_image = (u >= 0) & (u <= IMG_W) & (v >= 0) & (v <= IMG_H)
    valid = valid_depth & in_image

    radar = radar.loc[valid].copy()
    radar["u"] = u[valid]
    radar["v"] = v[valid]
    radar.rename(
        columns={
            "pos_x_m": "radar_pos_x_m",
            "pos_y_m": "radar_pos_y_m",
            "dominant_radar_class_id": "radar_class_id",
            "dominant_radar_class_name": "radar_class",
        },
        inplace=True,
    )
    return radar


def load_detection_csv(path: Path, method: str) -> pd.DataFrame | None:
    if not path.exists():
        print(f"Missing detection CSV: {path}")
        return None

    det = pd.read_csv(path)
    required = {"frame_number", "box_x1", "box_y1", "box_x2", "box_y2", "pos_x_m", "pos_y_m", "yolo_class_name"}
    missing = required - set(det.columns)
    if missing:
        raise ValueError(f"{method}: detections CSV missing required columns: {sorted(missing)}")

    numeric_cols = ["box_x1", "box_y1", "box_x2", "box_y2", "pos_x_m", "pos_y_m"]
    before = len(det)
    det = det.replace([np.inf, -np.inf], np.nan)
    det = det.dropna(subset=numeric_cols)
    dropped = before - len(det)
    if dropped:
        print(f"{method}: dropped {dropped} rows with NaN/inf values before association")

    det = det.copy()
    if "box_cx" not in det.columns:
        det["box_cx"] = (det["box_x1"].astype(float) + det["box_x2"].astype(float)) / 2.0
    if "box_cy" not in det.columns:
        det["box_cy"] = (det["box_y1"].astype(float) + det["box_y2"].astype(float)) / 2.0
    return det


def compute_class_match(radar_class_id: int, yolo_class_id: int) -> bool:
    expected = RADAR_TO_YOLO_CLASS_MAP.get(int(radar_class_id))
    return expected is not None and expected == int(yolo_class_id)


def associate_by_pixel_only(radar_df: pd.DataFrame, det_df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    if det_df.empty:
        return pd.DataFrame(), 0

    det_groups = {int(frame): group for frame, group in det_df.groupby("frame_number")}
    rows: list[dict] = []
    total_radar_in_bounds = 0

    for radar in radar_df.itertuples(index=False):
        frame = int(radar.frame_number)
        total_radar_in_bounds += 1
        frame_dets = det_groups.get(frame)
        if frame_dets is None or frame_dets.empty:
            continue

        dx = frame_dets["box_cx"].to_numpy(dtype=float) - float(radar.u)
        dy = frame_dets["box_y2"].to_numpy(dtype=float) - float(radar.v)
        distances = np.sqrt(dx * dx + dy * dy)

        min_idx = int(np.argmin(distances))
        min_dist = float(distances[min_idx])
        if min_dist > PIXEL_THRESHOLD:
            continue

        det_row = frame_dets.iloc[min_idx]
        rows.append(
            {
                "frame_number": frame,
                "radar_pos_x_m": float(radar.radar_pos_x_m),
                "radar_pos_y_m": float(radar.radar_pos_y_m),
                "camera_pos_x_m": float(det_row["pos_x_m"]),
                "camera_pos_y_m": float(det_row["pos_y_m"]),
                "radar_class": str(radar.radar_class),
                "yolo_class_name": str(det_row["yolo_class_name"]),
                "class_agree": compute_class_match(int(radar.radar_class_id), int(det_row.get("yolo_class_id", -1))),
                "pixel_distance": min_dist,
            }
        )

    assoc = pd.DataFrame(rows)
    return assoc, total_radar_in_bounds


def compute_kpis(method: str, assoc: pd.DataFrame, total_radar_in_bounds: int) -> dict:
    if assoc.empty:
        return {
            "method": method,
            "n_assoc": 0,
            "MAE": 0.0,
            "RMSE": 0.0,
            "radar_std": 0.0,
            "camera_std": 0.0,
            "assoc_rate": 0.0,
            "lateral_bias": 0.0,
            "class_agreement": 0.0,
        }

    err = assoc["camera_pos_x_m"] - assoc["radar_pos_x_m"]
    return {
        "method": method,
        "n_assoc": int(len(assoc)),
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err * err))),
        "radar_std": float(np.std(assoc["radar_pos_x_m"], ddof=0)),
        "camera_std": float(np.std(assoc["camera_pos_x_m"], ddof=0)),
        "assoc_rate": float(len(assoc) / total_radar_in_bounds) if total_radar_in_bounds else 0.0,
        "lateral_bias": float(np.mean(assoc["camera_pos_y_m"] + assoc["radar_pos_y_m"])),
        "class_agreement": float(np.mean(assoc["class_agree"].astype(float)) * 100.0),
    }


def load_all_methods(radar_df: pd.DataFrame) -> list[dict]:
    specs = [
        ("geometric", GEOMETRIC_CSV_PATH),
        ("dav2", DAV2_CSV_PATH),
        ("depthpro", DEPTHPRO_CSV_PATH),
        ("marigold", MARIGOLD_CSV_PATH),
        ("zoedepth", ZOEDEPTH_CSV_PATH),
    ]

    results: list[dict] = []
    for method, path in specs:
        det_df = load_detection_csv(path, method)
        if det_df is None:
            continue

        assoc_df, total_radar_in_bounds = associate_by_pixel_only(radar_df, det_df)
        if assoc_df.empty:
            print(f"Warning: {method} has zero associations")
        kpi = compute_kpis(method, assoc_df, total_radar_in_bounds)
        results.append(kpi)

    return results


def main() -> None:
    radar_df = load_and_project_radar()
    results = load_all_methods(radar_df)

    if not results:
        raise RuntimeError("No methods were processed successfully.")

    summary_df = pd.DataFrame(results)
    summary_df = summary_df.sort_values("MAE", ascending=True, kind="mergesort")

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(OUTPUT_PATH, index=False)

    display = summary_df.copy()
    for col in ["MAE", "RMSE", "radar_std", "camera_std", "assoc_rate", "lateral_bias", "class_agreement"]:
        display[col] = display[col].map(lambda x: f"{x:.4f}")

    print("\n=== Pixel Gate Only — KPI Comparison ===")
    print(display.to_string(index=False))


if __name__ == "__main__":
    main()