import pandas as pd
import numpy as np

# Load radar 
radar_df = pd.read_csv('radar_csv/20260429_144725_TM63HRO_7G2USSR_dummy_3m_CAM-Doc-B_FC_objlist.csv')

# Convert to relative seconds
radar_df['radar_time_s'] = (radar_df['Timestamp'] - radar_df['Timestamp'].min()) / 1e9

# Load depth
depth_df = pd.read_csv('outputs/v2/csv/1_rectified_data.csv')

print("Radar time range (relative seconds):")
print(f"  Min: {radar_df['radar_time_s'].min()}")
print(f"  Max: {radar_df['radar_time_s'].max()}")

print("\nDepth time range:")
print(f"  Min: {depth_df['timestamp_s'].min()}")
print(f"  Max: {depth_df['timestamp_s'].max()}")

# Find overlap region
overlap_start = max(radar_df['radar_time_s'].min(), depth_df['timestamp_s'].min())
overlap_end = min(radar_df['radar_time_s'].max(), depth_df['timestamp_s'].max())

print(f"\nOverlap range: {overlap_start} to {overlap_end} seconds")
print(f"Overlap duration: {overlap_end - overlap_start} seconds")

# Count how many radar rows are in the overlap
radar_in_overlap = radar_df[(radar_df['radar_time_s'] >= overlap_start) & (radar_df['radar_time_s'] <= overlap_end)].shape[0]
print(f"Radar rows in overlap: {radar_in_overlap} / {len(radar_df)}")

# Filter by class [2] > 0 and count those in overlap
conf_col = 'TrAi_DynamicObject_t\\infoDynamicObjectClassificationTypeConfidence_au8\\[2]'
radar_pedestrian = radar_df[pd.to_numeric(radar_df[conf_col], errors='coerce') > 0]
radar_ped_in_overlap = radar_pedestrian[(radar_pedestrian['radar_time_s'] >= overlap_start) & (radar_pedestrian['radar_time_s'] <= overlap_end)].shape[0]
print(f"Radar pedestrians in overlap: {radar_ped_in_overlap}")
