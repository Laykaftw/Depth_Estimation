from __future__ import annotations

import json
from pathlib import Path

import cv2
import pandas as pd


BASE = Path(r"C:\Users\MSI\Desktop\project\Depth_Estimation")
SESSION = "20260424_131754"

VIDEO = BASE / "data" / "V3" / "videos" / "20260424_131754-TM02HRO-StabilityTests_CAM-Doc-L_rectified.mp4"
FC = BASE / "data" / "V3" / "radar_csv" / "20260424_131754-TM02HRO-StabilityTests_CAM-Doc-B_FC_objlist.csv"
FL = BASE / "data" / "V3" / "radar_csv" / "20260424_131754-TM02HRO-StabilityTests_CAM-Doc-B_FL_objlist.csv"
FR = BASE / "data" / "V3" / "radar_csv" / "20260424_131754-TM02HRO-StabilityTests_CAM-Doc-B_FR_objlist.csv"
EGO = BASE / "data" / "V3" / "radar_csv" / "20260424_131754-TM02HRO-StabilityTests_CAM-Doc-B_EgoValues.csv"

OUTPUT_DIR = BASE / "outputs" / "v3"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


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


def detect_timestamp_col(df: pd.DataFrame) -> str | None:
    for col in df.columns:
        values = pd.to_numeric(df[col], errors="coerce")
        if values.notna().any() and values.max() > 1e18:
            return col
    return None


def detect_pos_col(df: pd.DataFrame, needles: list[str]) -> str | None:
    lowered = {c.lower(): c for c in df.columns}
    for needle in needles:
        for key, original in lowered.items():
            if key == needle.lower() or needle.lower() in key:
                return original
    return None


def load_csv(path: Path, sep: str) -> pd.DataFrame | None:
    try:
        return pd.read_csv(path, sep=sep)
    except Exception as exc:
        print(f"ERROR: could not load {path.name}: {exc}")
        return None


def print_fc_sample(path: Path) -> None:
    print(f"FC radar CSV: {path.name}")
    df = load_csv(path, sep=",")
    if df is None:
        return

    print(f"Total rows: {len(df)}")
    ts_col = detect_timestamp_col(df)
    if ts_col:
        unique_ts = pd.to_numeric(df[ts_col], errors="coerce").dropna().nunique()
        print(f"Timestamp column: {ts_col}")
        print(f"Total unique timestamps: {unique_ts}")
    else:
        print("Timestamp column: not found")

    posx_col = detect_pos_col(df, ["posx", "pos_x"])
    posy_col = detect_pos_col(df, ["posy", "pos_y"])
    if posx_col:
        posx = pd.to_numeric(df[posx_col], errors="coerce")
        print(f"posX min/max/mean: {posx.min():.3f} / {posx.max():.3f} / {posx.mean():.3f}")
    else:
        print("posX column: not found")
    if posy_col:
        posy = pd.to_numeric(df[posy_col], errors="coerce")
        print(f"posY min/max: {posy.min():.3f} / {posy.max():.3f}")
    else:
        print("posY column: not found")

    numeric_cols: list[str] = []
    for col in df.columns:
        series = pd.to_numeric(df[col], errors="coerce")
        if series.notna().any():
            numeric_cols.append(col)

    def confidence_column_for_class(class_idx: int) -> str | None:
        candidates = [
            f"class_{class_idx}",
            f"conf_{class_idx}",
            f"confidence_{class_idx}",
            f"cls_{class_idx}",
            f"c{class_idx}",
        ]
        for candidate in candidates:
            for col in df.columns:
                if candidate.lower() == col.lower() or candidate.lower() in col.lower():
                    return col
        tail = numeric_cols[-12:]
        if len(tail) == 12:
            return tail[class_idx]
        return None

    car_col = confidence_column_for_class(6)
    ped_col = confidence_column_for_class(2)
    if car_col:
        car_conf = pd.to_numeric(df[car_col], errors="coerce")
        print(f"Rows with class [6] confidence > 0: {(car_conf > 0).sum()}")
    else:
        print("Rows with class [6] confidence > 0: could not identify confidence column")
    if ped_col:
        ped_conf = pd.to_numeric(df[ped_col], errors="coerce")
        print(f"Rows with class [2] confidence > 0: {(ped_conf > 0).sum()}")
    else:
        print("Rows with class [2] confidence > 0: could not identify confidence column")

    conf_cols = numeric_cols[-12:]
    if len(conf_cols) != 12:
        print("Dominant class distribution: could not identify 12 confidence columns")
        return

    confidence = df[conf_cols].apply(pd.to_numeric, errors="coerce").fillna(0)
    dominant = confidence.to_numpy().argmax(axis=1)
    counts = pd.Series(dominant).value_counts().sort_index()
    total = len(df)
    print("Dominant class distribution:")
    for idx in range(12):
        count = int(counts.get(idx, 0))
        pct = (count / total * 100.0) if total else 0.0
        print(f"{CLASS_NAMES[idx]}: {count} rows ({pct:.2f}%)")


def print_ego_sample(path: Path) -> None:
    print(f"Ego CSV: {path.name}")
    df = load_csv(path, sep=";")
    if df is None:
        return

    print(f"Total rows: {len(df)}")
    print("Column names:")
    for column in df.columns:
        print(f"  {column}")
    print("First 3 data rows:")
    print(df.head(3).to_string(index=False))

    speed_columns = [column for column in df.columns if "speed" in column.lower()]
    if speed_columns:
        speed_col = speed_columns[0]
        speed = pd.to_numeric(df[speed_col], errors="coerce")
        print(f"Speed column: {speed_col}")
        print(f"Speed min/max: {speed.min():.3f} / {speed.max():.3f}")
    else:
        print("Speed column: not found")


def print_video_properties(path: Path) -> None:
    print(f"Video: {path.name}")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        print(f"ERROR: could not open video: {path}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    duration = (frame_count / fps) if fps else 0.0
    print(f"Frame width: {width}")
    print(f"Frame height: {height}")
    print(f"FPS: {fps:.3f}")
    print(f"Total frame count: {frame_count}")
    print(f"Duration (s): {duration:.3f}")
    cap.release()


def save_session_mapping() -> Path:
    mapping = {
        "sessions": [
            {
                "session_id": 1,
                "timestamp": SESSION,
                "front_video": str(VIDEO),
                "radar_FC": str(FC),
                "radar_FL": str(FL),
                "radar_FR": str(FR),
                "ego_csv": str(EGO),
            }
        ]
    }
    path = OUTPUT_DIR / "session_mapping.json"
    path.write_text(json.dumps(mapping, indent=2), encoding="utf-8")
    return path


def main() -> None:
    expected = [VIDEO, FC, FL, FR, EGO]
    found = 0
    for path in expected:
        if path.exists():
            print(f"OK: {path.name}")
            found += 1
        else:
            print(f"MISSING: {path.name}")

    print(f"{found}/5 files found")
    if found != 5:
        print("WARNING: One or more required files are missing. Exiting cleanly.")
        return

    print_fc_sample(FC)
    print_ego_sample(EGO)
    print_video_properties(VIDEO)

    mapping_path = save_session_mapping()
    print(f"Saved session mapping: {mapping_path}")


if __name__ == "__main__":
    main()
