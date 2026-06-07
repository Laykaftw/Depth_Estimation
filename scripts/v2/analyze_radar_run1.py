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

# Get posXInM column
pos_x_col = "TrAi_DynamicObject_t\posXInM_fl32"
pos_x = pd.to_numeric(df_filtered[pos_x_col], errors="coerce")

# Statistics
print("=== posXInM Statistics ===")
print(f"Minimum: {pos_x.min():.2f}m")
print(f"Maximum: {pos_x.max():.2f}m")
print(f"Mean: {pos_x.mean():.2f}m")
print(f"Median: {pos_x.median():.2f}m")

# Histogram in 5m buckets
print("\n=== posXInM Histogram (5m buckets) ===")
bins = [0, 5, 10, 15, 20, 25, np.inf]
labels = ["0-5m", "5-10m", "10-15m", "15-20m", "20-25m", "25+m"]
hist, _ = np.histogram(pos_x, bins=bins)
for label, count in zip(labels, hist):
    pct = (count / len(pos_x)) * 100
    print(f"{label:8s}: {count:5d} rows ({pct:5.1f}%)")

# Unique statusObjectId values
status_id_col = "TrAi_DynamicObject_t\statusObjectId_u16"
unique_ids = df_filtered[status_id_col].nunique()
print(f"\n=== Unique statusObjectId values: {unique_ids} ===")

# 5 most frequent statusObjectId and their average posXInM
print("\n=== Top 5 Most Frequent statusObjectId (with average posXInM) ===")
top_5 = df_filtered[status_id_col].value_counts().head(5)
for obj_id, count in top_5.items():
    avg_x = df_filtered[df_filtered[status_id_col] == obj_id][pos_x_col].astype(float).mean()
    print(f"Object ID {obj_id:3d}: {count:5d} detections, avg posXInM = {avg_x:6.2f}m")
