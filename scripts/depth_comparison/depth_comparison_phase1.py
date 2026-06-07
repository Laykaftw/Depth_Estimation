from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
RADAR_PATH = ROOT / "data" / "V2" / "radar_csv" / "20260429_144825_TM63HRO_7G2USSR_dummy_3m_CAM-Doc-B_FC_objlist.csv"
VIDEO_PATH = ROOT / "data" / "V2" / "videos" / "2_rectified.mp4"
OUTPUT_ROOT = ROOT / "outputs" / "depth_comparison"
RADAR_CLEANED_DIR = OUTPUT_ROOT / "radar_cleaned"
DETECTIONS_DIR = OUTPUT_ROOT / "detections"
KPI_DIR = OUTPUT_ROOT / "kpi"
VIDEOS_DIR = OUTPUT_ROOT / "videos"
OUTPUT_PATH = RADAR_CLEANED_DIR / "20260429_144825_FC_cleaned.csv"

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


def ensure_output_dirs() -> None:
    for path in (RADAR_CLEANED_DIR, DETECTIONS_DIR, KPI_DIR, VIDEOS_DIR):
        path.mkdir(parents=True, exist_ok=True)


def find_timestamp_column(df: pd.DataFrame) -> str | None:
    for column_name in df.columns:
        numeric_values = pd.to_numeric(df[column_name], errors="coerce")
        if numeric_values.notna().any() and numeric_values.max() > 1e18:
            return column_name
    return None


def print_timestamp_diagnostics(df: pd.DataFrame) -> None:
    print("No timestamp column > 1e18 found.")
    print("Columns and max values:")
    for column_name in df.columns:
        numeric_values = pd.to_numeric(df[column_name], errors="coerce")
        print(f"  {column_name}: {numeric_values.max()}")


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


def clean_radar_csv() -> pd.DataFrame | None:
    if not RADAR_PATH.exists():
        print(f"Radar file not found: {RADAR_PATH}")
        return None

    df = pd.read_csv(RADAR_PATH, sep=",")
    total_rows_before = len(df)

    timestamp_column = find_timestamp_column(df)
    if timestamp_column is None:
        print_timestamp_diagnostics(df)
        return None

    confidence_columns = find_confidence_columns(df)
    if confidence_columns is None:
        print("Could not identify 12 confidence columns.")
        print("Columns found:")
        for column_name in df.columns:
            print(f"  {column_name}")
        return None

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
    missing_sources = [output_name for output_name, source_name in required_sources.items() if source_name is None]
    if missing_sources:
        print(f"Missing required radar columns for: {', '.join(missing_sources)}")
        print("Available columns:")
        for column_name in df.columns:
            print(f"  {column_name}")
        return None

    confidence_values = (
        df[confidence_columns]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
        .to_numpy()
    )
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
    cleaned_df = cleaned_df[(cleaned_df["pos_x_m"] > 0) & (cleaned_df["pos_x_m"] <= 30.0)].copy()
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

    cleaned_df.to_csv(OUTPUT_PATH, index=False)

    print("Radar summary")
    print(f"Total rows before filtering: {total_rows_before}")
    print(f"Total rows after filtering: {len(cleaned_df)}")
    if len(cleaned_df) > 0:
        print(f"Time range: {cleaned_df['time_s'].min():.6f} to {cleaned_df['time_s'].max():.6f} s")
    else:
        print("Time range: n/a")
    print("Class distribution:")
    class_counts = cleaned_df["dominant_radar_class_name"].value_counts(dropna=False)
    for class_name, count in class_counts.items():
        print(f"  {class_name}: {count}")
    print("First 3 rows of cleaned CSV:")
    print(cleaned_df.head(3).to_string(index=False))
    print(f"Saved cleaned radar CSV: {OUTPUT_PATH}")

    return cleaned_df


def verify_video() -> bool:
    if not VIDEO_PATH.exists():
        print(f"Video not found: {VIDEO_PATH}")
        return False

    try:
        import cv2
    except Exception as exc:
        print(f"OpenCV import error for {VIDEO_PATH}: {exc}")
        return False

    capture = cv2.VideoCapture(str(VIDEO_PATH))
    if not capture.isOpened():
        print(f"Could not open video: {VIDEO_PATH}")
        print("OpenCV error: VideoCapture.isOpened() returned False")
        return False

    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = float(capture.get(cv2.CAP_PROP_FPS))
    width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration_s = frame_count / fps if fps > 0 else 0.0

    capture.release()

    print("Video summary")
    print(f"Total frame count: {frame_count}")
    print(f"FPS: {fps:.3f}")
    print(f"Resolution: {width} x {height}")
    print(f"Duration (s): {duration_s:.3f}")
    return True


def main() -> None:
    ensure_output_dirs()
    cleaned_df = clean_radar_csv()
    video_ok = verify_video()

    if cleaned_df is None or not video_ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()