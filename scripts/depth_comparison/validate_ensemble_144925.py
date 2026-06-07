from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
from PIL import Image
from ultralytics import YOLO


ROOT = Path(__file__).resolve().parents[2]
VIDEO_PATH = ROOT / "data" / "V2" / "videos" / "3_rectified.mp4"
RAW_RADAR_PATH = ROOT / "data" / "V2" / "radar_csv" / "20260429_144925_TM63HRO_7G2USSR_dummy_3m_CAM-Doc-B_FC_objlist.csv"
RADAR_CLEANED_PATH = ROOT / "outputs" / "depth_comparison" / "radar_cleaned" / "20260429_144925_FC_cleaned.csv"
OUTPUT_PATH = ROOT / "outputs" / "depth_comparison" / "kpi" / "ensemble_validation_144925.csv"
YOLOV8L_PATH = ROOT / "yolov8l.pt"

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
HOOD_Y = 840
ZOE_INPUT_SIZE = 518
WEIGHT_ZOE = 0.5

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

YOLO_CLASS_MAP = {
    0: "person",
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck",
}

KNOWN_HEIGHTS = {
    "person": 1.70,
    "bicycle": 1.10,
    "motorcycle": 1.20,
    "car": 1.50,
    "bus": 3.20,
    "truck": 3.50,
}

RADAR_TO_YOLO_CLASS_MAP = {
    2: 0,
}


def ensure_dirs() -> None:
    RADAR_CLEANED_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)


def find_timestamp_column(df: pd.DataFrame) -> str | None:
    for column_name in df.columns:
        numeric_values = pd.to_numeric(df[column_name], errors="coerce")
        if numeric_values.notna().any() and numeric_values.max() > 1e18:
            return column_name
    return None


def find_confidence_columns(df: pd.DataFrame) -> list[str] | None:
    confidence_columns: list[str] = []
    for column_name in df.columns:
        lower_name = column_name.lower()
        if "confidence" in lower_name and "[" in column_name and "]" in column_name:
            confidence_columns.append(column_name)

    if len(confidence_columns) < 12:
        return None

    def extract_index(column_name: str) -> int:
        try:
            start_index = column_name.index("[") + 1
            end_index = column_name.index("]")
            return int(column_name[start_index:end_index])
        except Exception:
            return 999

    confidence_columns.sort(key=extract_index)
    return confidence_columns[:12]


def clean_radar_csv() -> pd.DataFrame:
    if not RAW_RADAR_PATH.exists():
        print(f"Raw radar CSV not found: {RAW_RADAR_PATH}")
        raise SystemExit(1)

    df = pd.read_csv(RAW_RADAR_PATH, sep=",")
    total_rows_before = len(df)

    timestamp_column = find_timestamp_column(df)
    if timestamp_column is None:
        print(f"Radar cleaning failed: no timestamp column > 1e18 in {RAW_RADAR_PATH}")
        raise SystemExit(1)

    confidence_columns = find_confidence_columns(df)
    if confidence_columns is None:
        print("Radar cleaning failed: could not identify 12 confidence columns")
        raise SystemExit(1)

    timestamp_ns = pd.to_numeric(df[timestamp_column], errors="coerce")
    time_s = (timestamp_ns - timestamp_ns.min()) / 1e9

    pos_x_source = next(
        (
            column_name
            for column_name in [
                r"TrAi_DynamicObject_t\posXInM_fl32",
                "posXInM_fl32",
                "pos_x_m",
            ]
            if column_name in df.columns
        ),
        None,
    )
    pos_y_source = next(
        (
            column_name
            for column_name in [
                r"TrAi_DynamicObject_t\posYInM_fl32",
                "posYInM_fl32",
                "pos_y_m",
            ]
            if column_name in df.columns
        ),
        None,
    )
    vel_x_source = next(
        (
            column_name
            for column_name in [
                r"TrAi_DynamicObject_t\dynVelocityXInMpS_fl32",
                "dynVelocityXInMpS_fl32",
                "vel_x",
            ]
            if column_name in df.columns
        ),
        None,
    )
    vel_y_source = next(
        (
            column_name
            for column_name in [
                r"TrAi_DynamicObject_t\dynVelocityYInMpS_fl32",
                "dynVelocityYInMpS_fl32",
                "vel_y",
            ]
            if column_name in df.columns
        ),
        None,
    )

    required_sources = {
        "pos_x_m": pos_x_source,
        "pos_y_m": pos_y_source,
        "vel_x": vel_x_source,
        "vel_y": vel_y_source,
    }
    missing_sources = [out_name for out_name, source_name in required_sources.items() if source_name is None]
    if missing_sources:
        print(f"Radar cleaning failed: missing columns for {', '.join(missing_sources)}")
        raise SystemExit(1)

    confidence_values = df[confidence_columns].apply(pd.to_numeric, errors="coerce").fillna(0).to_numpy()
    dominant_class_ids = confidence_values.argmax(axis=1)

    cleaned_df = pd.DataFrame(
        {
            "time_s": time_s,
            "timestamp_ns": timestamp_ns,
            "pos_x_m": pd.to_numeric(df[pos_x_source], errors="coerce"),
            "pos_y_m": pd.to_numeric(df[pos_y_source], errors="coerce"),
            "vel_x": pd.to_numeric(df[vel_x_source], errors="coerce"),
            "vel_y": pd.to_numeric(df[vel_y_source], errors="coerce"),
            "dominant_radar_class_id": pd.Series(dominant_class_ids, index=df.index),
        }
    )
    cleaned_df["dominant_radar_class_name"] = cleaned_df["dominant_radar_class_id"].apply(
        lambda class_id: CLASS_NAMES.get(int(class_id), "Unknown")
    )

    before_range_filter = len(cleaned_df)
    cleaned_df = cleaned_df[(cleaned_df["pos_x_m"] > 0) & (cleaned_df["pos_x_m"] <= 30.0)].copy()
    if before_range_filter > 0 and cleaned_df.empty:
        print(f"Radar cleaning removed all rows at range filter pos_x_m in (0, 30]. Raw rows: {total_rows_before}")
        raise SystemExit(1)

    cleaned_df = cleaned_df[
        [
            "time_s",
            "timestamp_ns",
            "pos_x_m",
            "pos_y_m",
            "vel_x",
            "vel_y",
            "dominant_radar_class_id",
            "dominant_radar_class_name",
        ]
    ]

    cleaned_df.to_csv(RADAR_CLEANED_PATH, index=False)
    print(f"Radar rows before cleaning: {total_rows_before}")
    print(f"Radar rows after cleaning : {len(cleaned_df)}")
    print(f"Saved cleaned radar CSV: {RADAR_CLEANED_PATH}")
    return cleaned_df


def load_and_project_radar(cleaned_df: pd.DataFrame) -> pd.DataFrame:
    required = {
        "time_s",
        "pos_x_m",
        "pos_y_m",
        "dominant_radar_class_id",
        "dominant_radar_class_name",
    }
    missing = required - set(cleaned_df.columns)
    if missing:
        raise ValueError(f"Cleaned radar CSV missing required columns: {sorted(missing)}")

    radar = cleaned_df.copy()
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


def run_yolo_detection() -> pd.DataFrame:
    if not VIDEO_PATH.exists():
        raise FileNotFoundError(f"Video not found: {VIDEO_PATH}")

    model_source = str(YOLOV8L_PATH) if YOLOV8L_PATH.exists() else "yolov8l.pt"
    model = YOLO(model_source)
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {VIDEO_PATH}")

    rows: list[dict] = []
    frame_number = 0
    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break

        if frame_number % 100 == 0:
            print(f"YOLO processing frame {frame_number}")

        results = model(frame_bgr, conf=0.40, verbose=False, device=0)
        for result in results:
            for box in result.boxes:
                class_id = int(box.cls[0].item())
                if class_id not in YOLO_CLASS_MAP:
                    continue

                x1, y1, x2, y2 = box.xyxy[0].detach().cpu().numpy().tolist()
                if y2 > HOOD_Y:
                    continue

                rows.append(
                    {
                        "frame_number": int(frame_number),
                        "yolo_class_id": class_id,
                        "yolo_class_name": YOLO_CLASS_MAP[class_id],
                        "confidence": float(box.conf[0].item()),
                        "box_x1": float(x1),
                        "box_y1": float(y1),
                        "box_x2": float(x2),
                        "box_y2": float(y2),
                    }
                )

        frame_number += 1

    cap.release()

    det_df = pd.DataFrame(rows)
    if det_df.empty:
        print("YOLO produced zero detections across entire video.")
        raise SystemExit(1)

    return det_df


def build_geometric(det_df: pd.DataFrame) -> pd.DataFrame:
    geom = det_df.copy()
    geom["box_height_px"] = geom["box_y2"].astype(float) - geom["box_y1"].astype(float)
    geom = geom[geom["box_height_px"] > 0].copy()
    geom["known_height_m"] = geom["yolo_class_name"].map(KNOWN_HEIGHTS)
    geom = geom[geom["known_height_m"].notna()].copy()
    geom["box_cx"] = (geom["box_x1"].astype(float) + geom["box_x2"].astype(float)) / 2.0
    geom["geometric_pos_x_m"] = (geom["known_height_m"] * FY) / geom["box_height_px"]
    geom["geometric_pos_y_m"] = (geom["box_cx"] - CX) * geom["geometric_pos_x_m"] / FX

    return geom[
        [
            "frame_number",
            "yolo_class_id",
            "yolo_class_name",
            "confidence",
            "box_x1",
            "box_y1",
            "box_x2",
            "box_y2",
            "geometric_pos_x_m",
            "geometric_pos_y_m",
        ]
    ]


def load_zoedepth_model() -> torch.nn.Module:
    try:
        model = torch.hub.load("isl-org/ZoeDepth", "ZoeD_NK", pretrained=True)
    except Exception:
        # Fallback used previously in this workspace for hub/timm compatibility.
        model = torch.hub.load("isl-org/ZoeDepth", "ZoeD_NK", pretrained=False)
        checkpoint_path = Path.home() / ".cache" / "torch" / "hub" / "checkpoints" / "ZoeD_M12_NK.pt"
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"ZoeDepth checkpoint not found: {checkpoint_path}")
        state = torch.load(checkpoint_path, map_location="cpu")
        if isinstance(state, dict):
            for key in ("state_dict", "model", "model_state_dict"):
                if key in state and isinstance(state[key], dict):
                    state = state[key]
                    break
            filtered = {k: v for k, v in state.items() if not k.endswith("relative_position_index")}
            model.load_state_dict(filtered, strict=False)
        try:
            blocks = model.core.core.pretrained.model.blocks
        except AttributeError:
            blocks = []
        for block in blocks:
            if not hasattr(block, "drop_path"):
                block.drop_path = torch.nn.Identity()

    return model.to("cuda").eval()


def sample_patch_median(depth_map: np.ndarray, sample_x: int, sample_y: int) -> float:
    x1 = max(0, sample_x - 3)
    x2 = min(IMG_W, sample_x + 4)
    y1 = max(0, sample_y - 3)
    y2 = min(IMG_H, sample_y + 4)
    patch = depth_map[y1:y2, x1:x2]
    if patch.size == 0:
        return float("nan")
    return float(np.median(patch))


def run_zoedepth(det_df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    model = load_zoedepth_model()
    cap = cv2.VideoCapture(str(VIDEO_PATH))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {VIDEO_PATH}")

    oom_frames = 0
    rows: list[dict] = []
    frame_numbers = sorted(det_df["frame_number"].astype(int).unique().tolist())
    print(f"ZoeDepth target frames with detections: {len(frame_numbers)}")

    for idx, frame_number in enumerate(frame_numbers, start=1):
        frame_rows = det_df[det_df["frame_number"].astype(int) == frame_number].copy()
        if idx == 1 or idx % 25 == 0:
            print(f"ZoeDepth progress: {idx}/{len(frame_numbers)} (frame {frame_number})")
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(frame_number))
        ok, frame_bgr = cap.read()
        if not ok or frame_bgr is None:
            continue

        try:
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            pil_image = Image.fromarray(frame_rgb).resize((ZOE_INPUT_SIZE, ZOE_INPUT_SIZE), Image.Resampling.BILINEAR)
            with torch.no_grad():
                depth_result = model.infer_pil(pil_image)
            if isinstance(depth_result, torch.Tensor):
                depth_small = depth_result.detach().float().cpu().numpy()
            else:
                depth_small = np.asarray(depth_result)
            depth_small = np.squeeze(depth_small).astype(float)
            depth_map = cv2.resize(depth_small, (IMG_W, IMG_H), interpolation=cv2.INTER_NEAREST)
        except Exception as exc:
            if isinstance(exc, torch.cuda.OutOfMemoryError) or "out of memory" in str(exc).lower():
                oom_frames += 1
                torch.cuda.empty_cache()
                continue
            raise

        for _, det in frame_rows.iterrows():
            sample_x = int((float(det["box_x1"]) + float(det["box_x2"])) / 2)
            sample_y = int(float(det["box_y1"]) + 0.75 * (float(det["box_y2"]) - float(det["box_y1"])))
            z_x = sample_patch_median(depth_map, sample_x, sample_y)
            z_y = (sample_x - CX) * z_x / FX
            rows.append(
                {
                    "frame_number": int(det["frame_number"]),
                    "box_x1": float(det["box_x1"]),
                    "box_y1": float(det["box_y1"]),
                    "box_x2": float(det["box_x2"]),
                    "box_y2": float(det["box_y2"]),
                    "zoedepth_pos_x_m": float(z_x),
                    "zoedepth_pos_y_m": float(z_y),
                }
            )

        torch.cuda.empty_cache()

    cap.release()
    return pd.DataFrame(rows), oom_frames


def build_ensemble(geometric_df: pd.DataFrame, zoe_df: pd.DataFrame) -> pd.DataFrame:
    merge_keys = ["frame_number", "box_x1", "box_y1", "box_x2", "box_y2"]
    merged = geometric_df.merge(zoe_df, on=merge_keys, how="inner")
    if merged.empty:
        print("Ensemble join produced zero rows.")
        print(f"Geometric columns: {list(geometric_df.columns)}")
        print(f"ZoeDepth columns: {list(zoe_df.columns)}")
        raise SystemExit(1)

    merged["ensemble_pos_x_m"] = WEIGHT_ZOE * merged["zoedepth_pos_x_m"] + (1.0 - WEIGHT_ZOE) * merged["geometric_pos_x_m"]
    merged["ensemble_pos_y_m"] = WEIGHT_ZOE * merged["zoedepth_pos_y_m"] + (1.0 - WEIGHT_ZOE) * merged["geometric_pos_y_m"]
    merged["anchor_x"] = (merged["box_x1"].astype(float) + merged["box_x2"].astype(float)) / 2.0
    merged["anchor_y"] = merged["box_y2"].astype(float)
    return merged


def compute_class_match(radar_class_id: int, yolo_class_id: int) -> bool:
    expected = RADAR_TO_YOLO_CLASS_MAP.get(int(radar_class_id))
    return expected is not None and expected == int(yolo_class_id)


def associate_pixel_gate(radar_df: pd.DataFrame, ensemble_df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    det_groups = {int(frame): group for frame, group in ensemble_df.groupby("frame_number")}
    rows: list[dict] = []
    total_radar_in_bounds = 0

    for radar in radar_df.itertuples(index=False):
        total_radar_in_bounds += 1
        frame_dets = det_groups.get(int(radar.frame_number))
        if frame_dets is None or frame_dets.empty:
            continue

        dx = frame_dets["anchor_x"].to_numpy(dtype=float) - float(radar.u)
        dy = frame_dets["anchor_y"].to_numpy(dtype=float) - float(radar.v)
        distances = np.sqrt(dx * dx + dy * dy)

        min_idx = int(np.argmin(distances))
        min_dist = float(distances[min_idx])
        if min_dist > PIXEL_THRESHOLD:
            continue

        det_row = frame_dets.iloc[min_idx]
        rows.append(
            {
                "frame_number": int(radar.frame_number),
                "radar_pos_x_m": float(radar.radar_pos_x_m),
                "radar_pos_y_m": float(radar.radar_pos_y_m),
                "camera_pos_x_m": float(det_row["ensemble_pos_x_m"]),
                "camera_pos_y_m": float(det_row["ensemble_pos_y_m"]),
                "class_match": compute_class_match(int(radar.radar_class_id), int(det_row["yolo_class_id"])),
            }
        )

    return pd.DataFrame(rows), total_radar_in_bounds


def compute_kpis(assoc_df: pd.DataFrame, total_radar_in_bounds: int) -> dict:
    if assoc_df.empty:
        raise RuntimeError("No associations found (n_assoc = 0).")

    err = assoc_df["camera_pos_x_m"] - assoc_df["radar_pos_x_m"]
    return {
        "n_assoc": int(len(assoc_df)),
        "MAE": float(np.mean(np.abs(err))),
        "RMSE": float(np.sqrt(np.mean(err * err))),
        "radar_std": float(np.std(assoc_df["radar_pos_x_m"], ddof=0)),
        "camera_std": float(np.std(assoc_df["camera_pos_x_m"], ddof=0)),
        "assoc_rate": float(len(assoc_df) / total_radar_in_bounds) if total_radar_in_bounds else 0.0,
        "lateral_bias": float(np.mean(assoc_df["camera_pos_y_m"] + assoc_df["radar_pos_y_m"])),
        "class_agreement": float(np.mean(assoc_df["class_match"].astype(float)) * 100.0),
    }


def main() -> None:
    ensure_dirs()
    cleaned_radar = clean_radar_csv()
    radar_proj_df = load_and_project_radar(cleaned_radar)

    yolo_df = run_yolo_detection()
    geometric_df = build_geometric(yolo_df)
    zoe_df, oom_frames = run_zoedepth(yolo_df)
    ensemble_df = build_ensemble(geometric_df, zoe_df)

    assoc_df, total_radar_in_bounds = associate_pixel_gate(radar_proj_df, ensemble_df)
    kpi = compute_kpis(assoc_df, total_radar_in_bounds)

    result = pd.DataFrame(
        [
            {
                "session": "144925",
                "weight_zoedepth": WEIGHT_ZOE,
                **kpi,
            }
        ]
    )
    result.to_csv(OUTPUT_PATH, index=False)

    diff = float(kpi["MAE"] - 5.608)
    verdict = "GENERALISES" if abs(diff) <= 1.0 else "OVERFIT"

    print("\n=== Validation Run — Session 144925 ===")
    print("ZoeDepth + Geometric  w=0.5")
    print(f"  N associations : {kpi['n_assoc']}")
    print(f"  MAE            : {kpi['MAE']:.3f} m")
    print(f"  RMSE           : {kpi['RMSE']:.3f} m")
    print(f"  radar_std      : {kpi['radar_std']:.3f} m")
    print(f"  camera_std     : {kpi['camera_std']:.3f} m")
    print(f"  Assoc rate     : {kpi['assoc_rate'] * 100.0:.2f}%")
    print(f"  Lateral bias   : {kpi['lateral_bias']:.3f} m")
    print(f"  Class agree    : {kpi['class_agreement']:.2f}%")
    print(f"  ZoeDepth OOM frames : {oom_frames}")

    print("\n=== Generalisation Check ===")
    print("  Session 144825 MAE (tuning)     : 5.608 m")
    print(f"  Session 144925 MAE (validation) : {kpi['MAE']:.3f} m")
    print(f"  Difference                      : {diff:.3f} m")
    print(f"  Verdict: {verdict} if difference <= 1.0 m, OVERFIT if difference > 1.0 m")

    radar_std_delta = abs(kpi["radar_std"] - 5.453)
    print(f"  radar_std delta vs 5.453 m      : {radar_std_delta:.3f} m")


if __name__ == "__main__":
    main()