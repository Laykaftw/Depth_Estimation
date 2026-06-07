from __future__ import annotations

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent.parent.parent
FC_CLEANED_PATH = ROOT / "outputs" / "v3" / "radar_cleaned" / "20260424_131754_FC_cleaned.csv"
RAW_DIR = ROOT / "data" / "V3" / "radar_csv"
OUTPUT_DIR = ROOT / "outputs" / "v3" / "radar_cleaned"

SENSOR_FILES = {
    "FL": RAW_DIR / "20260424_131754-TM02HRO-StabilityTests_CAM-Doc-B_FL_objlist.csv",
    "FR": RAW_DIR / "20260424_131754-TM02HRO-StabilityTests_CAM-Doc-B_FR_objlist.csv",
}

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

RADAR_TO_YOLO = {
    2: 0,
    4: 1,
    6: 2,
    5: 3,
    8: 7,
}


def read_fc_schema() -> list[str] | None:
    if not FC_CLEANED_PATH.exists():
        print(f"ERROR: FC cleaned reference not found: {FC_CLEANED_PATH}")
        return None

    fc_df = pd.read_csv(FC_CLEANED_PATH)
    print("=== FC CLEANED SCHEMA ===")
    for column_name in fc_df.columns:
        print(column_name)
    return list(fc_df.columns)


def find_timestamp_column(df: pd.DataFrame) -> str | None:
    for column_name in df.columns:
        numeric_values = pd.to_numeric(df[column_name], errors="coerce")
        if numeric_values.notna().any() and numeric_values.max() > 1e18:
            return column_name
    return None


def print_timestamp_diagnostics(df: pd.DataFrame) -> None:
    print("All columns and max values:")
    for column_name in df.columns:
        numeric_values = pd.to_numeric(df[column_name], errors="coerce")
        max_value = numeric_values.max()
        print(f"  {column_name}: {max_value}")


def find_confidence_columns(df: pd.DataFrame) -> list[str] | None:
    confidence_columns = []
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


def dominant_class_from_confidence(df: pd.DataFrame, confidence_columns: list[str]) -> pd.DataFrame:
    confidence_values = (
        df[confidence_columns]
        .apply(pd.to_numeric, errors="coerce")
        .fillna(0)
        .to_numpy()
    )
    dominant_indices = confidence_values.argmax(axis=1)
    dominant_confidence = confidence_values.max(axis=1)

    df["dominant_radar_class_id"] = pd.Series(dominant_indices, index=df.index).where(dominant_confidence > 0, -1)
    df["dominant_radar_class_name"] = df["dominant_radar_class_id"].apply(
        lambda class_id: CLASS_NAMES.get(int(class_id), "Unknown") if int(class_id) >= 0 else "Unknown"
    )
    df["dominant_confidence"] = pd.Series(dominant_confidence, index=df.index).round().astype(int)
    df["yolo_class_id"] = df["dominant_radar_class_id"].apply(
        lambda class_id: RADAR_TO_YOLO.get(int(class_id), -1) if int(class_id) >= 0 else -1
    )
    return df


def load_and_clean_sensor(sensor_name: str, raw_path: Path, fc_columns: list[str]) -> bool:
    if not raw_path.exists():
        print(f"ERROR: raw CSV not found: {raw_path}")
        return False

    print(f"\n=== {sensor_name} ===")
    df = pd.read_csv(raw_path, sep=",")

    timestamp_column = find_timestamp_column(df)
    if timestamp_column is None:
        print("ERROR: no timestamp column > 1e18 found")
        print_timestamp_diagnostics(df)
        return False

    confidence_columns = find_confidence_columns(df)
    if confidence_columns is None:
        print("ERROR: could not identify 12 confidence columns")
        print(f"Columns found: {list(df.columns)}")
        return False

    timestamp_ns = pd.to_numeric(df[timestamp_column], errors="coerce")
    time_s = (timestamp_ns - timestamp_ns.min()) / 1e9

    output_df = pd.DataFrame(
        {
            "radar_time_s": time_s,
            "statusObjectId": pd.to_numeric(
                df["TrAi_DynamicObject_t\\statusObjectId_u16"], errors="coerce"
            ),
            "pos_x_m": pd.to_numeric(df["TrAi_DynamicObject_t\\posXInM_fl32"], errors="coerce"),
            "pos_y_m": pd.to_numeric(df["TrAi_DynamicObject_t\\posYInM_fl32"], errors="coerce"),
            "vel_x": pd.to_numeric(df["TrAi_DynamicObject_t\\dynVelocityXInMpS_fl32"], errors="coerce"),
            "vel_y": pd.to_numeric(df["TrAi_DynamicObject_t\\dynVelocityYInMpS_fl32"], errors="coerce"),
            "bbox_length_m": pd.to_numeric(
                df["TrAi_DynamicObject_t\\bboxBoundingBoxExtentLengthInM_fl32"], errors="coerce"
            ),
            "bbox_width_m": pd.to_numeric(
                df["TrAi_DynamicObject_t\\bboxBoundingBoxExtentWidthInM_fl32"], errors="coerce"
            ),
        }
    )

    output_df = dominant_class_from_confidence(output_df.join(df[confidence_columns]), confidence_columns)
    output_df = output_df[fc_columns]

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / f"20260424_131754_{sensor_name}_cleaned.csv"
    output_df.to_csv(output_path, index=False)

    total_rows = len(output_df)
    time_min = output_df["radar_time_s"].min()
    time_max = output_df["radar_time_s"].max()
    print(f"Total rows: {total_rows}")
    print(f"Time range: {time_min:.6f} to {time_max:.6f} s")
    print("Class distribution:")
    class_counts = output_df["dominant_radar_class_name"].value_counts(dropna=False)
    for class_name, count in class_counts.items():
        print(f"  {class_name}: {count}")
    print("First 3 rows:")
    print(output_df.head(3).to_string(index=False))
    print(f"Saved: {output_path}")
    return True


def main() -> None:
    fc_columns = read_fc_schema()
    if fc_columns is None:
        return

    all_ok = True
    for sensor_name in ("FL", "FR"):
        ok = load_and_clean_sensor(sensor_name, SENSOR_FILES[sensor_name], fc_columns)
        all_ok = all_ok and ok

    if not all_ok:
        print("Completed with errors")


if __name__ == "__main__":
    main()