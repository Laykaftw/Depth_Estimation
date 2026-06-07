from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RADAR_CLEANED_PATH = ROOT / "outputs" / "depth_comparison" / "radar_cleaned" / "20260429_144825_FC_cleaned.csv"
DETECTIONS_DIR = ROOT / "outputs" / "depth_comparison" / "detections"
KPI_DIR = ROOT / "outputs" / "depth_comparison" / "kpi"

GEOMETRIC_CSV_PATH = DETECTIONS_DIR / "20260429_144825_geometric_detections.csv"
DAV2_CSV_PATH = DETECTIONS_DIR / "20260429_144825_dav2_detections.csv"
MARIGOLD_CSV_PATH = DETECTIONS_DIR / "20260429_144825_marigold_detections.csv"
DEPTHPRO_CSV_PATH = DETECTIONS_DIR / "20260429_144825_depthpro_detections.csv"

GEOMETRIC_ASSOC_PATH = KPI_DIR / "20260429_144825_geometric_associations.csv"
DAV2_ASSOC_PATH = KPI_DIR / "20260429_144825_dav2_associations.csv"
MARIGOLD_ASSOC_PATH = KPI_DIR / "20260429_144825_marigold_associations.csv"
DEPTHPRO_ASSOC_PATH = KPI_DIR / "20260429_144825_depthpro_associations.csv"
SUMMARY_PATH = KPI_DIR / "comparison_summary.csv"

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
    2: 0,  # Radar Ped -> YOLO person
}

COMMON_ASSOC_COLUMNS = [
    "frame_number",
    "radar_x_m",
    "radar_y_m",
    "camera_pos_x_m",
    "camera_pos_y_m",
    "radar_class",
    "yolo_class",
    "class_match",
    "pixel_distance",
]


def ensure_dirs() -> None:
    KPI_DIR.mkdir(parents=True, exist_ok=True)


def load_and_project_radar() -> pd.DataFrame:
    if FPS != 20:
        raise RuntimeError(f"FPS must be 20 for Phase 4. Found {FPS}.")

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
            "pos_x_m": "radar_x_m",
            "pos_y_m": "radar_y_m",
            "dominant_radar_class_id": "radar_class_id",
            "dominant_radar_class_name": "radar_class",
        },
        inplace=True,
    )

    return radar


def load_detections(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Detections CSV not found: {path}")

    det = pd.read_csv(path)
    required = {
        "frame_number",
        "yolo_class_name",
        "yolo_class_id",
        "box_x1",
        "box_x2",
        "pos_x_m",
    }
    missing = required - set(det.columns)
    if missing:
        raise ValueError(f"Detections CSV missing required columns: {sorted(missing)}")

    det = det.copy()
    det["box_cx"] = (det["box_x1"].astype(float) + det["box_x2"].astype(float)) / 2.0
    return det


def get_frame_range(series: pd.Series) -> tuple[int, int]:
    return int(series.min()), int(series.max())


def compute_class_match(radar_class_id: int, yolo_class_id: int) -> bool:
    expected = RADAR_TO_YOLO_CLASS_MAP.get(int(radar_class_id))
    return expected is not None and expected == int(yolo_class_id)


def associate_by_pixel(
    radar_df: pd.DataFrame,
    det_df: pd.DataFrame,
    camera_x_fn: Callable[[pd.Series], float],
    eligible_frames: set[int] | None = None,
    include_det_columns: list[str] | None = None,
) -> tuple[pd.DataFrame, int]:
    if det_df.empty:
        return pd.DataFrame(columns=COMMON_ASSOC_COLUMNS), 0

    det_groups = {int(frame): group for frame, group in det_df.groupby("frame_number")}

    rows: list[dict] = []
    total_radar_in_range = 0

    for radar in radar_df.itertuples(index=False):
        frame = int(radar.frame_number)
        if eligible_frames is not None and frame not in eligible_frames:
            continue

        total_radar_in_range += 1
        frame_dets = det_groups.get(frame)
        if frame_dets is None or frame_dets.empty:
            continue

        dx = frame_dets["box_cx"].to_numpy(dtype=float) - float(radar.u)
        # Use bottom-center anchor because radar projection corresponds to ground contact.
        dy = frame_dets["box_y2"].to_numpy(dtype=float) - float(radar.v)
        distances = np.sqrt(dx * dx + dy * dy)

        min_idx = int(np.argmin(distances))
        min_dist = float(distances[min_idx])
        if min_dist > PIXEL_THRESHOLD:
            continue

        det_row = frame_dets.iloc[min_idx]
        cam_x = float(camera_x_fn(det_row))
        cam_y = float(cam_x * (float(det_row["box_cx"]) - CX) / FX)

        rows.append(
            {
                "frame_number": frame,
                "radar_x_m": float(radar.radar_x_m),
                "radar_y_m": float(radar.radar_y_m),
                "camera_pos_x_m": cam_x,
                "camera_pos_y_m": cam_y,
                "radar_class": str(radar.radar_class),
                "yolo_class": str(det_row["yolo_class_name"]),
                "class_match": compute_class_match(int(radar.radar_class_id), int(det_row["yolo_class_id"])),
                "pixel_distance": min_dist,
            }
        )
        if include_det_columns:
            for col in include_det_columns:
                rows[-1][col] = det_row[col] if col in det_row.index else np.nan

    assoc = pd.DataFrame(rows)
    if assoc.empty:
        columns = COMMON_ASSOC_COLUMNS + (include_det_columns or [])
        assoc = pd.DataFrame(columns=columns)
    else:
        columns = COMMON_ASSOC_COLUMNS + (include_det_columns or [])
        assoc = assoc[columns]

    return assoc, total_radar_in_range


def fit_marigold_alignment(raw_assoc: pd.DataFrame) -> tuple[float, float, float, bool]:
    if raw_assoc.empty:
        print("Marigold alignment failed: no raw associations available.")
        return 1.0, 0.0, 0.0, False

    x = raw_assoc["camera_pos_x_m"].to_numpy(dtype=float)
    y = raw_assoc["radar_x_m"].to_numpy(dtype=float)
    if len(x) < 2:
        print("Marigold alignment failed: fewer than 2 pairs.")
        return 1.0, 0.0, 0.0, False

    a = np.column_stack([x, np.ones_like(x)])
    try:
        coeffs, *_ = np.linalg.lstsq(a, y, rcond=None)
        scale = float(coeffs[0])
        offset = float(coeffs[1])
    except Exception as exc:
        print(f"Marigold alignment failed during least-squares fit: {exc}")
        return 1.0, 0.0, 0.0, False

    y_hat = scale * x + offset
    ss_res = float(np.sum((y - y_hat) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    r2 = 1.0 if ss_tot == 0 and ss_res == 0 else (0.0 if ss_tot == 0 else 1.0 - ss_res / ss_tot)

    reliable = r2 >= 0.1
    print(f"Marigold alignment: scale={scale:.6f}, offset={offset:.6f}, R^2={r2:.4f}")
    if r2 < 0.1:
        print("Marigold alignment is unreliable (R^2 < 0.1). Excluding from summary.")
    elif r2 < 0.5:
        print("Marigold alignment warning: R^2 < 0.5 (below success criterion).")

    return scale, offset, r2, reliable


def compute_kpis(method: str, assoc: pd.DataFrame, total_radar_in_range: int) -> dict:
    if assoc.empty:
        return {
            "method": method,
            "n_assoc": 0,
            "MAE": np.nan,
            "RMSE": np.nan,
            "radar_std": np.nan,
            "camera_std": np.nan,
            "assoc_rate": 0.0,
            "lateral_bias": np.nan,
            "class_agreement": np.nan,
        }

    err = assoc["radar_x_m"] - assoc["camera_pos_x_m"]
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err * err)))
    radar_std = float(np.std(assoc["radar_x_m"], ddof=0))
    camera_std = float(np.std(assoc["camera_pos_x_m"], ddof=0))
    assoc_rate = float(len(assoc) / total_radar_in_range) if total_radar_in_range > 0 else 0.0
    lateral_bias = float(np.mean(assoc["camera_pos_y_m"] + assoc["radar_y_m"]))
    class_agreement = float(np.mean(assoc["class_match"].astype(float)) * 100.0)

    return {
        "method": method,
        "n_assoc": int(len(assoc)),
        "MAE": mae,
        "RMSE": rmse,
        "radar_std": radar_std,
        "camera_std": camera_std,
        "assoc_rate": assoc_rate,
        "lateral_bias": lateral_bias,
        "class_agreement": class_agreement,
    }


def print_frame_mismatch(method: str, radar_df: pd.DataFrame, det_df: pd.DataFrame) -> None:
    if det_df.empty:
        print(f"{method}: detections CSV has zero rows.")
        return

    radar_min, radar_max = get_frame_range(radar_df["frame_number"])
    det_min, det_max = get_frame_range(det_df["frame_number"])
    print(
        f"{method}: zero rows matching radar frames. "
        f"Radar frames [{radar_min}, {radar_max}], detection frames [{det_min}, {det_max}]."
    )


def run_standard_method(
    method_name: str,
    det_path: Path,
    assoc_out: Path,
    radar_df: pd.DataFrame,
    eligible_frames: set[int] | None = None,
) -> tuple[pd.DataFrame, dict] | None:
    det_df = load_detections(det_path)
    radar_frames = set(radar_df["frame_number"].unique())
    det_frames = set(det_df["frame_number"].astype(int).unique())

    overlap = radar_frames & det_frames
    if eligible_frames is not None:
        overlap = overlap & eligible_frames

    if len(overlap) == 0:
        print_frame_mismatch(method_name, radar_df, det_df)
        return None

    assoc, total_radar_in_range = associate_by_pixel(
        radar_df,
        det_df,
        camera_x_fn=lambda row: float(row["pos_x_m"]),
        eligible_frames=eligible_frames,
    )
    assoc.to_csv(assoc_out, index=False)
    print(f"{method_name}: associations={len(assoc)}, total_radar_in_range={total_radar_in_range}")

    kpi = compute_kpis(method_name, assoc, total_radar_in_range)
    return assoc, kpi


def run_marigold_method(radar_df: pd.DataFrame) -> tuple[pd.DataFrame, dict] | None:
    method_name = "marigold"
    det_df = load_detections(MARIGOLD_CSV_PATH)

    radar_frames = set(radar_df["frame_number"].unique())
    det_frames = set(det_df["frame_number"].astype(int).unique())
    if len(radar_frames & det_frames) == 0:
        print_frame_mismatch(method_name, radar_df, det_df)
        return None

    raw_assoc, _ = associate_by_pixel(
        radar_df,
        det_df,
        camera_x_fn=lambda row: float(row["pos_x_m"]),
        eligible_frames=None,
    )

    scale, offset, r2, reliable = fit_marigold_alignment(raw_assoc)

    det_aligned = det_df.copy()
    det_aligned["marigold_raw"] = det_aligned["pos_x_m"].astype(float)
    det_aligned["marigold_scale"] = scale
    det_aligned["marigold_offset"] = offset
    det_aligned["pos_x_aligned"] = scale * det_aligned["marigold_raw"] + offset

    assoc, total_radar_in_range = associate_by_pixel(
        radar_df,
        det_aligned,
        camera_x_fn=lambda row: float(row["pos_x_aligned"]),
        eligible_frames=None,
        include_det_columns=["marigold_raw", "marigold_scale", "marigold_offset", "pos_x_aligned"],
    )

    for col in ["marigold_raw", "marigold_scale", "marigold_offset", "pos_x_aligned"]:
        if col not in assoc.columns:
            assoc[col] = np.nan

    assoc = assoc[COMMON_ASSOC_COLUMNS + ["marigold_raw", "marigold_scale", "marigold_offset", "pos_x_aligned"]]
    assoc.to_csv(MARIGOLD_ASSOC_PATH, index=False)
    print(f"marigold: associations={len(assoc)}, total_radar_in_range={total_radar_in_range}")

    kpi = compute_kpis(method_name, assoc, total_radar_in_range)
    if not reliable:
        return assoc, {**kpi, "exclude_from_summary": True, "marigold_r2": r2}

    return assoc, {**kpi, "exclude_from_summary": False, "marigold_r2": r2}


def print_kpi_table(summary_df: pd.DataFrame) -> None:
    if summary_df.empty:
        print("No methods available for KPI table.")
        return

    display = summary_df.copy()
    numeric_cols = [
        "MAE",
        "RMSE",
        "radar_std",
        "camera_std",
        "assoc_rate",
        "lateral_bias",
        "class_agreement",
    ]
    for col in numeric_cols:
        if col in display.columns:
            display[col] = display[col].map(lambda x: f"{x:.4f}" if pd.notna(x) else "nan")

    print("\n=== KPI Comparison Table ===")
    print(display.to_string(index=False))


def main() -> None:
    ensure_dirs()

    radar_df = load_and_project_radar()
    print(f"Projected radar detections in image bounds: {len(radar_df)}")

    results: list[dict] = []

    geo_result = run_standard_method("geometric", GEOMETRIC_CSV_PATH, GEOMETRIC_ASSOC_PATH, radar_df)
    if geo_result is not None:
        _, geo_kpi = geo_result
        results.append(geo_kpi)

    dav2_result = run_standard_method("dav2", DAV2_CSV_PATH, DAV2_ASSOC_PATH, radar_df)
    if dav2_result is not None:
        _, dav2_kpi = dav2_result
        results.append(dav2_kpi)

    marigold_result = run_marigold_method(radar_df)
    if marigold_result is not None:
        _, marigold_kpi = marigold_result
        if not marigold_kpi.get("exclude_from_summary", False):
            results.append(marigold_kpi)

    depthpro_det_df = load_detections(DEPTHPRO_CSV_PATH)
    depthpro_frames = set(depthpro_det_df["frame_number"].astype(int).unique())
    depthpro_result = run_standard_method(
        "depthpro",
        DEPTHPRO_CSV_PATH,
        DEPTHPRO_ASSOC_PATH,
        radar_df,
        eligible_frames=depthpro_frames,
    )
    if depthpro_result is not None:
        _, depthpro_kpi = depthpro_result
        results.append(depthpro_kpi)

    if results:
        summary_df = pd.DataFrame(results)
        summary_df = summary_df[
            [
                "method",
                "n_assoc",
                "MAE",
                "RMSE",
                "radar_std",
                "camera_std",
                "assoc_rate",
                "lateral_bias",
                "class_agreement",
            ]
        ]
        summary_df.to_csv(SUMMARY_PATH, index=False)
        print_kpi_table(summary_df)
        print(f"\nSaved summary: {SUMMARY_PATH}")
    else:
        print("No valid methods to include in summary.")


if __name__ == "__main__":
    main()