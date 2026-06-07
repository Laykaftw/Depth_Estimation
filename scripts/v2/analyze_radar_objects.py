import pandas as pd
import numpy as np

# Load radar CSV Run 1 with comma separator
radar_path = "radar_csv/20260429_144725_TM63HRO_7G2USSR_dummy_3m_CAM-Doc-B_FC_objlist.csv"
df = pd.read_csv(radar_path, sep=",")

# Find class [2] column
conf_col = None
for col in df.columns:
    if "classificationtypeconfidence" in col.lower() and "[2]" in col:
        conf_col = col
        break

if conf_col is None:
    print("ERROR: Could not find class [2] confidence column")
    exit(1)

# Filter to rows where class [2] > 0
df_filtered = df[pd.to_numeric(df[conf_col], errors="coerce") > 0].copy()
print(f"Total rows with class [2] > 0: {len(df_filtered)}\n")

# Get position columns
pos_x_col = "TrAi_DynamicObject_t\posXInM_fl32"
pos_y_col = "TrAi_DynamicObject_t\posYInM_fl32"
status_id_col = "TrAi_DynamicObject_t\statusObjectId_u16"

# Convert to numeric
df_filtered[pos_x_col] = pd.to_numeric(df_filtered[pos_x_col], errors="coerce")
df_filtered[pos_y_col] = pd.to_numeric(df_filtered[pos_y_col], errors="coerce")

# Group by statusObjectId and compute statistics
grouped = df_filtered.groupby(status_id_col).agg({
    pos_x_col: ['count', 'mean', 'std'],
    pos_y_col: ['std']
}).round(3)

# Flatten column names
grouped.columns = ['detections', 'mean_posX', 'std_posX', 'std_posY']
grouped = grouped.reset_index()
grouped.columns = ['statusObjectId', 'detections', 'mean_posX', 'std_posX', 'std_posY']

# Sort by detection count descending
grouped = grouped.sort_values('detections', ascending=False).reset_index(drop=True)

# Print results
print("=== Statistics per statusObjectId (sorted by detection count) ===\n")
print(f"{'Obj ID':>8} {'Detections':>12} {'Mean X (m)':>12} {'StdDev X (m)':>14} {'StdDev Y (m)':>14}")
print("-" * 62)
for _, row in grouped.iterrows():
    obj_id = int(row['statusObjectId'])
    detections = int(row['detections'])
    mean_x = row['mean_posX']
    std_x = row['std_posX']
    std_y = row['std_posY']
    print(f"{obj_id:8d} {detections:12d} {mean_x:12.2f} {std_x:14.2f} {std_y:14.2f}")

print(f"\nTotal unique objects: {len(grouped)}")
