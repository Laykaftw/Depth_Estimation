from __future__ import annotations

from pathlib import Path
from collections import defaultdict

import pandas as pd


ROOT = Path(__file__).resolve().parent
RADAR_PATH = ROOT / "data" / "V3" / "radar_csv" / "20260424_131754-TM02HRO-StabilityTests_CAM-Doc-B_FC_objlist.csv"
OUTPUT_DIR = ROOT / "outputs" / "v3" / "radar_cleaned"

# Class name mapping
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

# Radar to YOLO class mapping
RADAR_TO_YOLO = {
    2: 0,   # Ped → person
    4: 1,   # Bike → bicycle
    6: 2,   # Car → car
    5: 3,   # Motorbike → motorcycle
    8: 7,   # Long_Vehicle → truck
}

# Classes to keep after filtering
KEEP_CLASSES = {2, 4, 5, 6, 8}


def validate_inputs() -> bool:
    """Validate that the radar CSV exists."""
    print("=== VALIDATION ===")
    if not RADAR_PATH.exists():
        print(f"MISSING: {RADAR_PATH}")
        return False
    print(f"OK: {RADAR_PATH.name}")
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print(f"OK: output directory ready")
    return True


def load_radar_csv() -> pd.DataFrame | None:
    """Load the FC radar CSV."""
    print("\n=== LOADING ===")
    try:
        df = pd.read_csv(RADAR_PATH, sep=",")
        print(f"Loaded {len(df)} rows")
        print(f"Total columns: {len(df.columns)}")
        print(f"First 3 columns: {', '.join(df.columns[:3])}")
        return df
    except Exception as exc:
        print(f"ERROR: could not load CSV: {exc}")
        return None


def find_timestamp_column(df: pd.DataFrame) -> str | None:
    """Find the timestamp column (values > 1e18)."""
    for col in df.columns:
        values = pd.to_numeric(df[col], errors="coerce")
        if values.notna().any() and values.max() > 1e18:
            return col
    return None


def find_confidence_columns(df: pd.DataFrame) -> list[str] | None:
    """Find the 12 confidence columns."""
    # Look for columns matching the pattern
    conf_cols = []
    for col in df.columns:
        if "confidence" in col.lower() and "[" in col and "]" in col:
            conf_cols.append(col)
    
    if len(conf_cols) >= 12:
        # Sort by the index within brackets [0], [1], etc.
        def extract_index(col_name: str) -> int:
            try:
                start = col_name.index("[") + 1
                end = col_name.index("]")
                return int(col_name[start:end])
            except Exception:
                return 999
        
        conf_cols.sort(key=extract_index)
        return conf_cols[:12]
    
    return None


def preprocess_radar(df: pd.DataFrame) -> pd.DataFrame | None:
    """Preprocess the radar CSV."""
    print("\n=== PREPROCESSING ===")
    
    # Find timestamp column
    ts_col = find_timestamp_column(df)
    if not ts_col:
        print("ERROR: timestamp column not found")
        return None
    print(f"Timestamp column: {ts_col}")
    
    # Find confidence columns
    conf_cols = find_confidence_columns(df)
    if not conf_cols:
        print("ERROR: could not identify 12 confidence columns")
        print(f"Columns found: {list(df.columns)}")
        return None
    print(f"Confidence columns identified: {conf_cols[0]} ... {conf_cols[-1]}")
    
    # Convert timestamp to relative seconds
    ts_numeric = pd.to_numeric(df[ts_col], errors="coerce")
    ts_min = ts_numeric.min()
    df["radar_time_s"] = (ts_numeric - ts_min) / 1e9
    
    # Rename columns to short names (try multiple possible names)
    rename_map = {}
    
    # Column name mappings (using actual column names from CSV)
    col_mapping = {
        "statusObjectId": ["TrAi_DynamicObject_t\\statusObjectId_u16"],
        "bbox_length_m": ["TrAi_DynamicObject_t\\bboxBoundingBoxExtentLengthInM_fl32"],
        "bbox_width_m": ["TrAi_DynamicObject_t\\bboxBoundingBoxExtentWidthInM_fl32"],
        "exist_prob": ["TrAi_DynamicObject_t\\statusExistenceProbability_u8"],
        "vel_x": ["TrAi_DynamicObject_t\\dynVelocityXInMpS_fl32"],
        "vel_y": ["TrAi_DynamicObject_t\\dynVelocityYInMpS_fl32"],
        "raw_pos_x": ["TrAi_DynamicObject_t\\posXInM_fl32"],
        "raw_pos_y": ["TrAi_DynamicObject_t\\posYInM_fl32"],
    }
    
    for short_name, candidates in col_mapping.items():
        for candidate in candidates:
            if candidate in df.columns:
                rename_map[candidate] = short_name
                break
    
    df = df.rename(columns=rename_map)
    
    # Create confidence column mapping (conf_0 through conf_11)
    for i, col in enumerate(conf_cols):
        df[f"conf_{i}"] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    
    # Compute dominant class
    conf_array = df[[f"conf_{i}" for i in range(12)]].values
    dominant_indices = conf_array.argmax(axis=1)
    max_confs = conf_array.max(axis=1)
    
    df["dominant_radar_class_id"] = dominant_indices
    df["dominant_radar_class_id"] = df["dominant_radar_class_id"].where(max_confs > 0, -1)
    df["dominant_radar_class_name"] = df["dominant_radar_class_id"].apply(
        lambda idx: CLASS_NAMES.get(int(idx), "Unknown") if idx >= 0 else "Unknown"
    )
    df["dominant_confidence"] = max_confs.astype(int)
    
    # Map radar class to YOLO class
    df["yolo_class_id"] = df["dominant_radar_class_id"].apply(
        lambda idx: RADAR_TO_YOLO.get(int(idx), -1) if idx >= 0 else -1
    )
    
    # Coordinate assignment (FC is front — no transform)
    if "raw_pos_x" in df.columns:
        df["pos_x_m"] = pd.to_numeric(df["raw_pos_x"], errors="coerce").fillna(0)
    else:
        df["pos_x_m"] = 0.0
    
    if "raw_pos_y" in df.columns:
        df["pos_y_m"] = pd.to_numeric(df["raw_pos_y"], errors="coerce").fillna(0)
    else:
        df["pos_y_m"] = 0.0
    
    # Apply filters
    print("\n=== FILTERING ===")
    initial_rows = len(df)
    
    # Filter 1: pos_x > 0
    df = df[df["pos_x_m"] > 0]
    print(f"After pos_x > 0: {len(df)} rows remaining")
    
    # Filter 2: dominant class in KEEP_CLASSES
    df = df[df["dominant_radar_class_id"].isin(KEEP_CLASSES)]
    print(f"After class filter: {len(df)} rows remaining")
    
    # Filter 3: confidence >= 50
    df = df[df["dominant_confidence"] >= 50]
    rows_after_conf = len(df)
    print(f"After confidence >= 50: {rows_after_conf} rows remaining")
    
    # If nothing left, try threshold 25
    if rows_after_conf == 0:
        df_temp = pd.read_csv(RADAR_PATH, sep=",")
        ts_numeric = pd.to_numeric(df_temp[ts_col], errors="coerce")
        ts_min = ts_numeric.min()
        df_temp["radar_time_s"] = (ts_numeric - ts_min) / 1e9
        
        # Apply same column mapping
        rename_map_temp = {}
        col_mapping_temp = {
            "statusObjectId": ["TrAi_DynamicObject_t\\statusObjectId_u16"],
            "bbox_length_m": ["TrAi_DynamicObject_t\\bboxBoundingBoxExtentLengthInM_fl32"],
            "bbox_width_m": ["TrAi_DynamicObject_t\\bboxBoundingBoxExtentWidthInM_fl32"],
            "exist_prob": ["TrAi_DynamicObject_t\\statusExistenceProbability_u8"],
            "vel_x": ["TrAi_DynamicObject_t\\dynVelocityXInMpS_fl32"],
            "vel_y": ["TrAi_DynamicObject_t\\dynVelocityYInMpS_fl32"],
            "raw_pos_x": ["TrAi_DynamicObject_t\\posXInM_fl32"],
            "raw_pos_y": ["TrAi_DynamicObject_t\\posYInM_fl32"],
        }
        for short_name, candidates in col_mapping_temp.items():
            for candidate in candidates:
                if candidate in df_temp.columns:
                    rename_map_temp[candidate] = short_name
                    break
        df_temp = df_temp.rename(columns=rename_map_temp)
        for i, col in enumerate(conf_cols):
            df_temp[f"conf_{i}"] = pd.to_numeric(df_temp[col], errors="coerce").fillna(0)
        conf_array = df_temp[[f"conf_{i}" for i in range(12)]].values
        dominant_indices = conf_array.argmax(axis=1)
        max_confs = conf_array.max(axis=1)
        df_temp["dominant_radar_class_id"] = dominant_indices
        df_temp["dominant_radar_class_id"] = df_temp["dominant_radar_class_id"].where(max_confs > 0, -1)
        df_temp["dominant_radar_class_name"] = df_temp["dominant_radar_class_id"].apply(
            lambda idx: CLASS_NAMES.get(int(idx), "Unknown") if idx >= 0 else "Unknown"
        )
        df_temp["dominant_confidence"] = max_confs.astype(int)
        df_temp["yolo_class_id"] = df_temp["dominant_radar_class_id"].apply(
            lambda idx: RADAR_TO_YOLO.get(int(idx), -1) if idx >= 0 else -1
        )
        if "raw_pos_x" in df_temp.columns:
            df_temp["pos_x_m"] = pd.to_numeric(df_temp["raw_pos_x"], errors="coerce").fillna(0)
        else:
            df_temp["pos_x_m"] = 0.0
        if "raw_pos_y" in df_temp.columns:
            df_temp["pos_y_m"] = pd.to_numeric(df_temp["raw_pos_y"], errors="coerce").fillna(0)
        else:
            df_temp["pos_y_m"] = 0.0
        df_temp = df_temp[df_temp["pos_x_m"] > 0]
        df_temp = df_temp[df_temp["dominant_radar_class_id"].isin(KEEP_CLASSES)]
        df_temp = df_temp[df_temp["dominant_confidence"] >= 25]
        df = df_temp
        print(f"WARNING: confidence threshold reduced to 25; now {len(df)} rows")
    
    return df, initial_rows


def save_cleaned_radar(df: pd.DataFrame) -> Path:
    """Save the cleaned radar CSV."""
    output_columns = [
        "radar_time_s",
        "statusObjectId",
        "pos_x_m",
        "pos_y_m",
        "vel_x",
        "vel_y",
        "bbox_length_m",
        "bbox_width_m",
        "dominant_radar_class_id",
        "dominant_radar_class_name",
        "dominant_confidence",
        "yolo_class_id",
    ]
    
    # Keep only columns that exist
    available_cols = [col for col in output_columns if col in df.columns]
    df_out = df[available_cols]
    
    output_path = OUTPUT_DIR / "20260424_131754_FC_cleaned.csv"
    df_out.to_csv(output_path, index=False, sep=",")
    return output_path


def print_summary(df: pd.DataFrame, initial_rows: int) -> None:
    """Print preprocessing summary."""
    print("\n=== FC Radar Preprocessing Summary ===")
    print(f"Total rows loaded: {initial_rows}")
    retained = len(df)
    pct = (retained / initial_rows * 100.0) if initial_rows > 0 else 0.0
    print(f"Rows after all filters: {retained} ({pct:.1f}% retained)")
    
    unique_ts = df["radar_time_s"].nunique()
    print(f"Unique timestamps after filtering: {unique_ts}")
    
    pos_x = pd.to_numeric(df["pos_x_m"], errors="coerce")
    pos_y = pd.to_numeric(df["pos_y_m"], errors="coerce")
    print(f"posX range: {pos_x.min():.2f} to {pos_x.max():.2f} m")
    print(f"posY range: {pos_y.min():.2f} to {pos_y.max():.2f} m")
    
    print("Class distribution after filtering:")
    class_counts = df["dominant_radar_class_name"].value_counts().sort_values(ascending=False)
    for class_name, count in class_counts.items():
        pct = (count / retained * 100.0) if retained > 0 else 0.0
        print(f"  {class_name}: {count} rows ({pct:.1f}%)")
    
    avg_per_ts = (retained / unique_ts) if unique_ts > 0 else 0.0
    print(f"Avg objects per timestamp: {avg_per_ts:.1f}")


def main() -> None:
    if not validate_inputs():
        return
    
    df = load_radar_csv()
    if df is None:
        return
    
    result = preprocess_radar(df)
    if result is None:
        return
    
    df_cleaned, initial_rows = result
    
    print_summary(df_cleaned, initial_rows)
    
    output_path = save_cleaned_radar(df_cleaned)
    print(f"CSV saved: {output_path}")


if __name__ == "__main__":
    main()
