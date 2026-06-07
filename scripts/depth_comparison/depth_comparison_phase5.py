from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
VIDEO_PATH = ROOT / "data" / "V2" / "videos" / "2_rectified.mp4"
RADAR_CLEANED_PATH = ROOT / "outputs" / "depth_comparison" / "radar_cleaned" / "20260429_144825_FC_cleaned.csv"
DETECTIONS_DIR = ROOT / "outputs" / "depth_comparison" / "detections"
KPI_DIR = ROOT / "outputs" / "depth_comparison" / "kpi"

DEPTHPRO_CSV_PATH = DETECTIONS_DIR / "20260429_144825_depthpro_detections.csv"
ZOEDEPTH_CSV_PATH = DETECTIONS_DIR / "zoedepth_detections.csv"
ZOEDEPTH_ASSOC_PATH = KPI_DIR / "zoedepth_associations.csv"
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
ZOE_INPUT_SIZE = 518
DEPTH_MIN_M = 3.0
DEPTH_MAX_M = 30.0

RADAR_TO_YOLO_CLASS_MAP = {
    2: 0,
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

DEPTHPRO_OUTPUT_COLUMNS = [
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
    "depth_type",
    "in_range",
]


def ensure_dirs() -> None:
    DETECTIONS_DIR.mkdir(parents=True, exist_ok=True)
    KPI_DIR.mkdir(parents=True, exist_ok=True)


def require_inputs() -> None:
    required_paths = [
        VIDEO_PATH,
        RADAR_CLEANED_PATH,
        DEPTHPRO_CSV_PATH,
    ]
    for path in required_paths:
        if not path.exists():
            raise FileNotFoundError(f"Missing input file: {path}")


def load_and_project_radar() -> pd.DataFrame:
    if FPS != 20:
        raise RuntimeError(f"FPS must be 20 for this session. Found {FPS}.")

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
    det = pd.read_csv(path)
    required = {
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
        "depth_type",
    }
    missing = required - set(det.columns)
    if missing:
        raise ValueError(f"Detections CSV missing required columns: {sorted(missing)}")
    det = det.copy()
    det["box_cx"] = (det["box_x1"].astype(float) + det["box_x2"].astype(float)) / 2.0
    return det


def compute_class_match(radar_class_id: int, yolo_class_id: int) -> bool:
    expected = RADAR_TO_YOLO_CLASS_MAP.get(int(radar_class_id))
    return expected is not None and expected == int(yolo_class_id)


def is_oom_error(exc: Exception) -> bool:
    return isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower()


def load_zoedepth_model() -> torch.nn.Module:
    try:
        model = torch.hub.load("isl-org/ZoeDepth", "ZoeD_NK", pretrained=False)
    except Exception as exc:
        raise RuntimeError(f"Failed to install or load ZoeDepth: {exc}") from exc

    checkpoint_path = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "ZoeD_M12_NK.pt"
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"ZoeDepth checkpoint not found: {checkpoint_path}")

    state = torch.load(checkpoint_path, map_location="cpu")
    if isinstance(state, dict):
        for key in ("state_dict", "model", "model_state_dict"):
            if key in state and isinstance(state[key], dict):
                state = state[key]
                break

    if isinstance(state, dict):
        filtered_state = {
            key: value
            for key, value in state.items()
            if not key.endswith("relative_position_index")
        }
        model.load_state_dict(filtered_state, strict=False)

    try:
        blocks = model.core.core.pretrained.model.blocks
    except AttributeError:
        blocks = []

    for block in blocks:
        if not hasattr(block, "drop_path"):
            block.drop_path = torch.nn.Identity()

    return model.to("cuda").eval()


def infer_depth_map(model: torch.nn.Module, pil_image: Image.Image) -> np.ndarray:
    with torch.no_grad():
        depth_result = model.infer_pil(pil_image)

    if isinstance(depth_result, torch.Tensor):
        depth_map = depth_result.detach().float().cpu().numpy()
    else:
        depth_map = np.asarray(depth_result)

    depth_map = np.squeeze(depth_map).astype(float)
    if depth_map.ndim != 2:
        raise RuntimeError(f"Unexpected ZoeDepth output shape: {depth_map.shape}")
    return depth_map


def sample_depth_patch(depth_map: np.ndarray, box_x1: float, box_y1: float, box_x2: float, box_y2: float) -> float:
    sample_x = int(round((float(box_x1) + float(box_x2)) / 2.0))
    sample_y = int(round(float(box_y1) + 0.75 * (float(box_y2) - float(box_y1))))

    x1 = max(0, sample_x - 3)
    x2 = min(IMG_W, sample_x + 4)
    y1 = max(0, sample_y - 3)
    y2 = min(IMG_H, sample_y + 4)

    patch = depth_map[y1:y2, x1:x2]
    if patch.size == 0:
        return float("nan")
    return float(np.median(patch))


def build_zoedepth_detections(det_df: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    model = load_zoedepth_model()
    capture = cv2.VideoCapture(str(VIDEO_PATH))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {VIDEO_PATH}")

    processed_rows: list[dict] = []
    oom_frames = 0
    out_of_range_count = 0

    frame_numbers = sorted(int(frame) for frame in det_df["frame_number"].astype(int).unique())
    for frame_number in frame_numbers:
        frame_rows = det_df.loc[det_df["frame_number"].astype(int) == frame_number].copy()

        capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
        success, frame_bgr = capture.read()
        if not success or frame_bgr is None:
            print(f"ZoeDepth: frame read failed for frame {frame_number}")
            continue

        try:
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(frame_rgb).resize((ZOE_INPUT_SIZE, ZOE_INPUT_SIZE), Image.Resampling.BILINEAR)
            depth_map_small = infer_depth_map(model, pil_image)
            depth_map = cv2.resize(depth_map_small, (IMG_W, IMG_H), interpolation=cv2.INTER_NEAREST)
        except Exception as exc:
            if is_oom_error(exc):
                oom_frames += 1
                torch.cuda.empty_cache()
                print(f"ZoeDepth: OOM on frame {frame_number}, skipping frame")
                continue
            raise

        for _, det in frame_rows.iterrows():
            depth_m = sample_depth_patch(
                depth_map,
                float(det["box_x1"]),
                float(det["box_y1"]),
                float(det["box_x2"]),
                float(det["box_y2"]),
            )
            in_range = bool(np.isfinite(depth_m) and DEPTH_MIN_M <= depth_m <= DEPTH_MAX_M)
            if not in_range:
                out_of_range_count += 1

            pos_y_m = float(depth_m * (((float(det["box_x1"]) + float(det["box_x2"])) / 2.0) - CX) / FX)
            processed_rows.append(
                {
                    "frame_number": int(det["frame_number"]),
                    "timestamp_ns": int(det["timestamp_ns"]),
                    "yolo_class_name": str(det["yolo_class_name"]),
                    "yolo_class_id": int(det["yolo_class_id"]),
                    "confidence": float(det["confidence"]),
                    "box_x1": float(det["box_x1"]),
                    "box_y1": float(det["box_y1"]),
                    "box_x2": float(det["box_x2"]),
                    "box_y2": float(det["box_y2"]),
                    "pos_x_m": depth_m,
                    "pos_y_m": pos_y_m,
                    "depth_type": "metric",
                    "in_range": in_range,
                }
            )

        torch.cuda.empty_cache()

    capture.release()

    processed = pd.DataFrame(processed_rows)
    if processed.empty:
        processed = pd.DataFrame(columns=DEPTHPRO_OUTPUT_COLUMNS)
    else:
        processed = processed[DEPTHPRO_OUTPUT_COLUMNS]

    return processed, oom_frames, out_of_range_count


def associate_zoedepth(radar_df: pd.DataFrame, det_df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    if det_df.empty:
        return pd.DataFrame(columns=COMMON_ASSOC_COLUMNS), 0

    det_groups = {int(frame): group for frame, group in det_df.groupby("frame_number")}
    eligible_frames = set(int(frame) for frame in det_df["frame_number"].astype(int).unique())

    rows: list[dict] = []
    total_radar_in_range = 0

    for radar in radar_df.itertuples(index=False):
        frame = int(radar.frame_number)
        if frame not in eligible_frames:
            continue

        total_radar_in_range += 1
        frame_dets = det_groups.get(frame)
        if frame_dets is None or frame_dets.empty:
            continue

        frame_dets = frame_dets.loc[frame_dets["in_range"].astype(bool)].copy()
        if frame_dets.empty:
            continue

        ratio_min = 0.25 * float(radar.radar_x_m)
        ratio_max = 2.0 * float(radar.radar_x_m)
        frame_dets = frame_dets.loc[(frame_dets["pos_x_m"] >= ratio_min) & (frame_dets["pos_x_m"] <= ratio_max)]
        if frame_dets.empty:
            continue

        dx = frame_dets["box_cx"].to_numpy(dtype=float) - float(radar.u)
        dy = frame_dets["box_y2"].to_numpy(dtype=float) - float(radar.v)
        distances = np.sqrt(dx * dx + dy * dy)

        min_idx = int(np.argmin(distances))
        min_dist = float(distances[min_idx])
        if min_dist > PIXEL_THRESHOLD:
            continue

        det_row = frame_dets.iloc[min_idx]
        cam_x = float(det_row["pos_x_m"])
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

    assoc = pd.DataFrame(rows)
    if assoc.empty:
        assoc = pd.DataFrame(columns=COMMON_ASSOC_COLUMNS)
    else:
        assoc = assoc[COMMON_ASSOC_COLUMNS]
    return assoc, total_radar_in_range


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


def print_summary(summary_row: dict, frames_oom: int, detections_oor: int) -> None:
    print("\nZoeDepth Results")
    print(f"  N associations : {summary_row['n_assoc']}")
    print(f"  MAE            : {summary_row['MAE']:.4f} m")
    print(f"  RMSE           : {summary_row['RMSE']:.4f} m")
    print(f"  Assoc rate     : {summary_row['assoc_rate'] * 100.0:.2f}%")
    print(f"  Class agree    : {summary_row['class_agreement']:.2f}%")
    print(f"  Lateral bias   : {summary_row['lateral_bias']:.4f} m")
    print(f"  Frames OOM     : {frames_oom}")
    print(f"  Detections OOR : {detections_oor}")


def append_summary_row(summary_row: dict) -> pd.DataFrame:
    summary_columns = [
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

    if SUMMARY_PATH.exists():
        summary_df = pd.read_csv(SUMMARY_PATH)
        summary_df = summary_df.loc[summary_df["method"].astype(str) != "zoedepth"].copy()
    else:
        summary_df = pd.DataFrame(columns=summary_columns)

    updated = pd.concat([summary_df, pd.DataFrame([summary_row])], ignore_index=True)
    updated = updated[summary_columns]
    updated.to_csv(SUMMARY_PATH, index=False)
    return updated


def main() -> None:
    ensure_dirs()
    require_inputs()

    radar_df = load_and_project_radar()
    print(f"Projected radar detections in image bounds: {len(radar_df)}")

    depthpro_df = load_detections(DEPTHPRO_CSV_PATH)
    if ZOEDEPTH_CSV_PATH.exists():
        zoedepth_df = pd.read_csv(ZOEDEPTH_CSV_PATH)
        frames_oom = 0
        detections_oor = int((~zoedepth_df["in_range"].astype(bool)).sum()) if "in_range" in zoedepth_df.columns else 0
        print(f"Reusing existing ZoeDepth detections: {len(zoedepth_df)} -> {ZOEDEPTH_CSV_PATH}")
    else:
        zoedepth_df, frames_oom, detections_oor = build_zoedepth_detections(depthpro_df)
        zoedepth_df.to_csv(ZOEDEPTH_CSV_PATH, index=False)
        print(f"Saved ZoeDepth detections: {len(zoedepth_df)} -> {ZOEDEPTH_CSV_PATH}")

    # Ensure box_cx exists for association
    if "box_cx" not in zoedepth_df.columns:
        zoedepth_df["box_cx"] = (zoedepth_df["box_x1"].astype(float) + zoedepth_df["box_x2"].astype(float)) / 2.0
        zoedepth_df.to_csv(ZOEDEPTH_CSV_PATH, index=False)
        print("Added missing column box_cx to ZoeDepth detections.")

    assoc_df, total_radar_in_range = associate_zoedepth(radar_df, zoedepth_df)
    assoc_df.to_csv(ZOEDEPTH_ASSOC_PATH, index=False)
    print(f"zoedepth: associations={len(assoc_df)}, total_radar_in_range={total_radar_in_range}")

    kpi = compute_kpis("zoedepth", assoc_df, total_radar_in_range)
    summary_df = append_summary_row(kpi)
    print(f"Saved summary: {SUMMARY_PATH}")

    print_summary(kpi, frames_oom, detections_oor)

    display = summary_df.copy()
    for col in ["MAE", "RMSE", "radar_std", "camera_std", "assoc_rate", "lateral_bias", "class_agreement"]:
        if col in display.columns:
            display[col] = display[col].map(lambda x: f"{x:.4f}" if pd.notna(x) else "nan")

    print("\n=== KPI Comparison Table ===")
    print(display.to_string(index=False))


if __name__ == "__main__":
    main()