from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RADAR_CLEANED_PATH = ROOT / "outputs" / "depth_comparison" / "radar_cleaned" / "20260429_144825_FC_cleaned.csv"
DETECTIONS_DIR = ROOT / "outputs" / "depth_comparison" / "detections"
KPI_DIR = ROOT / "outputs" / "depth_comparison" / "kpi"

GEOMETRIC_CSV_PATH = DETECTIONS_DIR / "20260429_144825_geometric_detections.csv"
DEPTHPRO_CSV_PATH = DETECTIONS_DIR / "20260429_144825_depthpro_detections.csv"
ZOEDEPTH_CSV_PATH = DETECTIONS_DIR / "zoedepth_detections.csv"

OUT_DEPTHPRO_PATH = KPI_DIR / "ensemble_zoedepth_depthpro.csv"
OUT_GEOMETRIC_PATH = KPI_DIR / "ensemble_zoedepth_geometric.csv"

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

WEIGHTS = [0.3, 0.4, 0.5, 0.6, 0.7]


def require_inputs() -> None:
    required_paths = [RADAR_CLEANED_PATH, GEOMETRIC_CSV_PATH, DEPTHPRO_CSV_PATH, ZOEDEPTH_CSV_PATH]
    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(f"Missing input file: {path}")


def load_and_project_radar() -> pd.DataFrame:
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


def load_detection_csv(path: Path, method: str) -> pd.DataFrame:
    det = pd.read_csv(path)
    required = {"frame_number", "box_x1", "box_y1", "box_x2", "box_y2", "pos_x_m", "pos_y_m", "yolo_class_name"}
    missing = required - set(det.columns)
    if missing:
        raise ValueError(f"{method}: detections CSV missing required columns: {sorted(missing)}")

    det = det.replace([np.inf, -np.inf], np.nan)
    numeric_cols = ["box_x1", "box_y1", "box_x2", "box_y2", "pos_x_m", "pos_y_m"]
    before = len(det)
    det = det.dropna(subset=numeric_cols)
    dropped = before - len(det)
    if dropped:
        print(f"{method}: dropped {dropped} rows with NaN/inf values before ensemble merge")

    det = det.copy()
    det["box_cx"] = (det["box_x1"].astype(float) + det["box_x2"].astype(float)) / 2.0
    det["box_cy"] = (det["box_y1"].astype(float) + det["box_y2"].astype(float)) / 2.0

    if "yolo_class_id" not in det.columns:
        det["yolo_class_id"] = np.nan

    return det


def compute_class_match(radar_class_id: int, yolo_class_id: float | int | None, yolo_class_name: str, radar_class: str) -> bool:
    expected = RADAR_TO_YOLO_CLASS_MAP.get(int(radar_class_id))
    if pd.notna(yolo_class_id):
        return expected is not None and expected == int(yolo_class_id)
    return str(yolo_class_name) == str(radar_class)


def merge_pair(det_a: pd.DataFrame, det_b: pd.DataFrame, pair_name: str) -> pd.DataFrame | None:
    merge_keys = ["frame_number", "box_x1", "box_y1", "box_x2", "box_y2"]
    merged = det_a.merge(
        det_b,
        on=merge_keys,
        suffixes=("_a", "_b"),
        how="inner",
    )

    if merged.empty:
        print(f"{pair_name}: merge produced zero rows on {merge_keys}")
        print(f"{pair_name}: frames overlap={len(set(det_a['frame_number'].astype(int).unique()) & set(det_b['frame_number'].astype(int).unique()))}")
        return None

    return merged


def build_ensemble_rows(merged: pd.DataFrame, weight_zoedepth: float, first_method: str) -> pd.DataFrame:
    pos_x_a = f"pos_x_m_a"
    pos_y_a = f"pos_y_m_a"
    pos_x_b = f"pos_x_m_b"
    pos_y_b = f"pos_y_m_b"

    ensemble = merged.copy()
    ensemble["box_cx"] = (ensemble["box_x1"].astype(float) + ensemble["box_x2"].astype(float)) / 2.0
    ensemble["box_cy"] = (ensemble["box_y1"].astype(float) + ensemble["box_y2"].astype(float)) / 2.0
    ensemble["pos_x_m"] = weight_zoedepth * ensemble[pos_x_a].astype(float) + (1.0 - weight_zoedepth) * ensemble[pos_x_b].astype(float)
    ensemble["pos_y_m"] = weight_zoedepth * ensemble[pos_y_a].astype(float) + (1.0 - weight_zoedepth) * ensemble[pos_y_b].astype(float)

    before = len(ensemble)
    ensemble = ensemble.replace([np.inf, -np.inf], np.nan)
    ensemble = ensemble.dropna(subset=["pos_x_m", "pos_y_m"])
    dropped = before - len(ensemble)
    if dropped:
        print(f"{first_method}: weight {weight_zoedepth:.1f} dropped {dropped} blended rows with NaN/inf")

    return ensemble


def associate_pixel_gate_only(radar_df: pd.DataFrame, ensemble_df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    det_groups = {int(frame): group for frame, group in ensemble_df.groupby("frame_number")}
    rows: list[dict] = []
    total_radar_in_bounds = 0

    for radar in radar_df.itertuples(index=False):
        total_radar_in_bounds += 1
        frame_dets = det_groups.get(int(radar.frame_number))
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
        yolo_class_id = det_row.get("yolo_class_id_a", np.nan)
        if pd.isna(yolo_class_id):
            yolo_class_id = det_row.get("yolo_class_id_b", np.nan)
        yolo_class_name = det_row.get("yolo_class_name_a", det_row.get("yolo_class_name_b", ""))

        rows.append(
            {
                "frame_number": int(radar.frame_number),
                "radar_pos_x_m": float(radar.radar_pos_x_m),
                "radar_pos_y_m": float(radar.radar_pos_y_m),
                "camera_pos_x_m": float(det_row["pos_x_m"]),
                "camera_pos_y_m": float(det_row["pos_y_m"]),
                "radar_class": str(radar.radar_class),
                "yolo_class_name": str(yolo_class_name),
                "class_agreement": compute_class_match(int(radar.radar_class_id), yolo_class_id, yolo_class_name, radar.radar_class),
                "pixel_distance": min_dist,
            }
        )

    assoc = pd.DataFrame(rows)
    return assoc, total_radar_in_bounds


def compute_kpis(method: str, assoc: pd.DataFrame, total_radar_in_bounds: int) -> dict:
    if assoc.empty:
        print(f"Warning: {method} has zero associations")
        return {
            "weight_zoedepth": np.nan,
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
        "n_assoc": int(len(assoc)),
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err * err))),
        "radar_std": float(np.std(assoc["radar_pos_x_m"], ddof=0)),
        "camera_std": float(np.std(assoc["camera_pos_x_m"], ddof=0)),
        "assoc_rate": float(len(assoc) / total_radar_in_bounds) if total_radar_in_bounds else 0.0,
        "lateral_bias": float(np.mean(assoc["camera_pos_y_m"] + assoc["radar_pos_y_m"])),
        "class_agreement": float(np.mean(assoc["class_agreement"].astype(float)) * 100.0),
    }


def run_pair(pair_name: str, det_a: pd.DataFrame, det_b: pd.DataFrame, out_path: Path) -> pd.DataFrame:
    merged = merge_pair(det_a, det_b, pair_name)
    if merged is None:
        return pd.DataFrame(columns=["weight_zoedepth", "n_assoc", "MAE", "RMSE", "radar_std", "camera_std", "assoc_rate", "lateral_bias", "class_agreement"])

    radar_df = load_and_project_radar()
    rows: list[dict] = []

    for weight in WEIGHTS:
        ensemble_df = build_ensemble_rows(merged, weight, pair_name)
        assoc_df, total_radar_in_bounds = associate_pixel_gate_only(radar_df, ensemble_df)
        kpi = compute_kpis(pair_name, assoc_df, total_radar_in_bounds)
        kpi["weight_zoedepth"] = weight
        rows.append(kpi)

    summary_df = pd.DataFrame(rows)
    summary_df = summary_df[
        ["weight_zoedepth", "n_assoc", "MAE", "RMSE", "radar_std", "camera_std", "assoc_rate", "lateral_bias", "class_agreement"]
    ]
    summary_df.to_csv(out_path, index=False)
    return summary_df.sort_values("weight_zoedepth", ascending=True, kind="mergesort")


def print_pair_results(title: str, summary_df: pd.DataFrame) -> None:
    print(f"\n=== Ensemble Results: {title} ===")
    display = summary_df.copy()
    for col in ["MAE", "RMSE", "radar_std", "camera_std", "assoc_rate", "lateral_bias", "class_agreement"]:
        display[col] = display[col].map(lambda x: f"{x:.4f}")
    print(display.to_string(index=False))

    best_idx = summary_df["MAE"].idxmin()
    best = summary_df.loc[best_idx]
    print(f"Best weight: {best['weight_zoedepth']:.1f}  MAE: {best['MAE']:.3f} m")


def main() -> None:
    require_inputs()

    geometric = load_detection_csv(GEOMETRIC_CSV_PATH, "geometric")
    depthpro = load_detection_csv(DEPTHPRO_CSV_PATH, "depthpro")
    zoedepth = load_detection_csv(ZOEDEPTH_CSV_PATH, "zoedepth")

    pair1 = run_pair("ZoeDepth + Depth Pro", zoedepth, depthpro, OUT_DEPTHPRO_PATH)
    pair2 = run_pair("ZoeDepth + Geometric", zoedepth, geometric, OUT_GEOMETRIC_PATH)

    print_pair_results("ZoeDepth + Depth Pro", pair1)
    print_pair_results("ZoeDepth + Geometric", pair2)

    print("\n=== vs Baseline (pixel gate only) ===")
    print("depthpro standalone  MAE: 7.3531 m")
    print("zoedepth standalone  MAE: 7.8936 m")
    print("geometric standalone MAE: 10.9606 m")


if __name__ == "__main__":
    main()