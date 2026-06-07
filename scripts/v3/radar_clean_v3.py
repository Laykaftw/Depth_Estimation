from __future__ import annotations

import json
from pathlib import Path
import math
import pandas as pd


ROOT = Path(__file__).resolve().parent
MAPPING_PATH = ROOT / "outputs" / "v3" / "session_mapping.json"
OUTPUT_DIR = ROOT / "outputs" / "v3" / "radar_cleaned"

RAW_COLS = {
    "timestamp": "Timestamp",
    "statusObjectId": "TrAi_DynamicObject_t\\statusObjectId_u16",
    "bbox_length": "TrAi_DynamicObject_t\\bboxBoundingBoxExtentLengthInM_fl32",
    "bbox_width": "TrAi_DynamicObject_t\\bboxBoundingBoxExtentWidthInM_fl32",
    "vel_x": "TrAi_DynamicObject_t\\dynVelocityXInMpS_fl32",
    "vel_y": "TrAi_DynamicObject_t\\dynVelocityYInMpS_fl32",
    "raw_pos_x": "TrAi_DynamicObject_t\\posXInM_fl32",
    "raw_pos_y": "TrAi_DynamicObject_t\\posYInM_fl32",
}


def find_timestamp_col(df: pd.DataFrame):
    for col in df.columns:
        try:
            s = pd.to_numeric(df[col], errors="coerce")
            if s.dropna().gt(1e18).any():
                return col
        except Exception:
            continue
    return None


def process_file(path: Path, sensor_code: str, timestamp: str):
    try:
        df = pd.read_csv(path, sep=",")
    except Exception as exc:
        print(f"ERROR: failed to read {path.name}: {exc}")
        return False

    n_loaded = len(df)
    ts_col = find_timestamp_col(df)
    if ts_col is None:
        print(f"ERROR: timestamp column not found in {path.name}; columns: {list(df.columns)}")
        return False

    # relative seconds
    df["radar_time_s"] = (pd.to_numeric(df[ts_col], errors="coerce") - pd.to_numeric(df[ts_col], errors="coerce").min()) / 1e9

    # rename
    for short, raw in RAW_COLS.items():
        if raw in df.columns:
            df[short] = pd.to_numeric(df[raw], errors="coerce") if short.startswith("raw_") or short in ("vel_x", "vel_y", "bbox_length", "bbox_width") else df[raw]
        else:
            df[short] = pd.NA

    # transform coordinates
    if sensor_code in ("RL", "RR"):
        df["pos_x_m"] = -df["raw_pos_x"]
        df["pos_y_m"] = -df["raw_pos_y"]
    else:
        df["pos_x_m"] = df["raw_pos_x"]
        df["pos_y_m"] = df["raw_pos_y"]

    # filter positive forward distance
    before = len(df)
    df = df[df["pos_x_m"] > 0].copy()
    after = len(df)

    # select output cols
    out = df[["radar_time_s", "statusObjectId", "pos_x_m", "pos_y_m", "vel_x", "vel_y", "bbox_length", "bbox_width"]].copy()

    # ensure output dir
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / f"{timestamp}_{sensor_code}_cleaned.csv"
    out.to_csv(out_path, index=False)

    # stats
    unique_ts = out["radar_time_s"].nunique()
    posx_min = float(out["pos_x_m"].min()) if not out["pos_x_m"].isna().all() else math.nan
    posx_max = float(out["pos_x_m"].max()) if not out["pos_x_m"].isna().all() else math.nan
    posy_min = float(out["pos_y_m"].min()) if not out["pos_y_m"].isna().all() else math.nan
    posy_max = float(out["pos_y_m"].max()) if not out["pos_y_m"].isna().all() else math.nan
    velx_min = float(out["vel_x"].min()) if not out["vel_x"].isna().all() else math.nan
    velx_max = float(out["vel_x"].max()) if not out["vel_x"].isna().all() else math.nan
    bbox_min = float(out["bbox_length"].min()) if not out["bbox_length"].isna().all() else math.nan
    bbox_max = float(out["bbox_length"].max()) if not out["bbox_length"].isna().all() else math.nan

    print(f"=== {sensor_code} Session ({timestamp}) ===")
    print(f"  Rows loaded: {n_loaded} | After pos_x > 0 filter: {after} | Dropped: {before - after}")
    print(f"  Unique timestamps: {unique_ts}")
    print(f"  posX range: {posx_min:.3f} to {posx_max:.3f} m")
    print(f"  posY range: {posy_min:.3f} to {posy_max:.3f} m")
    print(f"  Velocity X range: {velx_min:.3f} to {velx_max:.3f} m/s")
    print(f"  bbox_length range: {bbox_min:.3f} to {bbox_max:.3f} m")

    return True


def main():
    if not MAPPING_PATH.exists():
        print(f"ERROR: mapping not found: {MAPPING_PATH}")
        return

    mapping = json.loads(MAPPING_PATH.read_text(encoding="utf-8"))
    sessions = mapping.get("sessions", [])
    if len(sessions) != 3:
        print(f"ERROR: expected 3 sessions, found {len(sessions)}")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    all_ok = True
    for idx, session in enumerate(sessions, start=1):
        ts = session.get("timestamp")
        for sensor_key in ["radar_FC", "radar_FL", "radar_FR", "radar_RL", "radar_RR"]:
            path_str = session.get(sensor_key)
            if not path_str:
                print(f"WARNING: {sensor_key} missing for session {ts}")
                all_ok = False
                continue
            path = Path(path_str)
            if not path.exists():
                print(f"ERROR: file not found: {path}")
                all_ok = False
                continue

            sensor_code = sensor_key.split("_")[-1]
            ok = process_file(path, sensor_code, ts)
            if not ok:
                all_ok = False

    if all_ok:
        print("ALL RADAR CSVs PROCESSED")
    else:
        print("RADAR PROCESSING COMPLETED WITH WARNINGS")


if __name__ == "__main__":
    main()
