import os
import sys
import glob
import numpy as np
import pandas as pd


DEPTH_DIR = os.path.join("outputs", "v2", "csv")
RADAR_DIR = "radar_csv"

EXPECTED_DEPTH_FILES = [
    "1_rectified_data.csv",
    "2_rectified_data.csv",
    "3_rectified_data.csv",
    "4_rectified_data.csv",
]

RADAR_FILES = [
    "20260429_144725_TM63HRO_7G2USSR_dummy_3m_CAM-Doc-B_FC_objlist.csv",
    "20260429_144825_TM63HRO_7G2USSR_dummy_3m_CAM-Doc-B_FC_objlist.csv",
    "20260429_144925_TM63HRO_7G2USSR_dummy_3m_CAM-Doc-B_FC_objlist.csv",
    "20260429_145025_TM63HRO_7G2USSR_dummy_3m_CAM-Doc-B_FC_objlist.csv",
]


def find_depth_file(dirpath, expected_name):
    # Accept exact name or any file starting with the expected prefix (robust)
    candidate = os.path.join(dirpath, expected_name)
    if os.path.isfile(candidate):
        return candidate
    # fallback: look for files containing the prefix
    prefix = expected_name.split(".")[0]
    matches = [p for p in glob.glob(os.path.join(dirpath, "*")) if prefix in os.path.basename(p)]
    return matches[0] if matches else None


def detect_timestamp_col(df):
    for col in df.columns:
        ser = pd.to_numeric(df[col], errors="coerce")
        if ser.dropna().gt(1e18).any():
            return col
    return None


def find_col_by_substr(cols, substrs):
    for c in cols:
        lname = c.lower()
        if all(s.lower() in lname for s in substrs):
            return c
    # fallback: find any that contains any of substrs
    for c in cols:
        lname = c.lower()
        if any(s.lower() in lname for s in substrs):
            return c
    return None


def load_radar_csv(path):
    # Radar CSVs are comma-delimited
    try:
        df = pd.read_csv(path, sep=",", header=0)
    except Exception:
        df = pd.read_csv(path, sep=",", header=0)
    return df


def main():
    base = os.getcwd()

    depth_dir = os.path.join(base, DEPTH_DIR)
    radar_dir = os.path.join(base, RADAR_DIR)

    # Verify files exist
    missing = []
    depth_paths = []
    for fn in EXPECTED_DEPTH_FILES:
        p = find_depth_file(depth_dir, fn)
        if not p:
            missing.append(os.path.join(depth_dir, fn))
        else:
            depth_paths.append(p)

    radar_paths = [os.path.join(radar_dir, f) for f in RADAR_FILES]
    for p in radar_paths:
        if not os.path.isfile(p):
            missing.append(p)

    if missing:
        print("Missing files:")
        for m in missing:
            print(m)
        print("Exiting due to missing files.")
        sys.exit(1)

    # Load and validate first radar CSV
    first_radar = radar_paths[0]
    df0 = load_radar_csv(first_radar)
    print(f"First radar CSV: {os.path.basename(first_radar)}")
    print(f"Total rows loaded: {len(df0)}")
    print(f"Column names (first 5):")
    for c in df0.columns[:5]:
        print(f"  {c}")
    
    # Check class [2] column for pedestrian detections
    conf_col_name = None
    for col in df0.columns:
        if "classificationtypeconfidence" in col.lower() and "[2]" in col:
            conf_col_name = col
            break
    
    if conf_col_name:
        class_2_vals = pd.to_numeric(df0[conf_col_name], errors="coerce").dropna()
        class_2_gt_0 = (class_2_vals > 0).sum()
        print(f"Rows where class [2] > 0: {class_2_gt_0}")
        if class_2_gt_0 < len(df0) * 0.05:  # Less than 5%
            print(f"WARNING: Very few pedestrian detections. Unique values in class [2]:")
            unique_vals = sorted(df0[conf_col_name].unique())
            print(f"  {unique_vals[:20]}")
    else:
        print("Could not find class [2] confidence column for validation")

    merged_all = []
    summary_rows = []

    for run_idx in range(4):
        run_id = run_idx + 1
        depth_path = depth_paths[run_idx]
        radar_path = radar_paths[run_idx]

        # Load depth (auto-detect delimiter)
        depth_df = pd.read_csv(depth_path, sep=None, engine="python")
        # Validation: required columns
        for col in ["timestamp_s", "pos_x_m", "pos_y_m", "class"]:
            if col not in depth_df.columns:
                print(f"Run {run_id}: Depth CSV missing required column: {col}")
                print("Exiting.")
                sys.exit(1)
        
        # Validation printing (after loading)
        unique_object_ids = depth_df["object_id"].nunique() if "object_id" in depth_df.columns else 0
        pos_x_min, pos_x_max = depth_df["pos_x_m"].min(), depth_df["pos_x_m"].max()
        print(f"Run {run_id} depth CSV: {len(depth_df)} rows, {unique_object_ids} unique object_ids, pos_x_m range: [{pos_x_min:.2f}, {pos_x_max:.2f}]")

        # Load radar
        radar_df = load_radar_csv(radar_path)

        # Radar timestamp col
        ts_col = detect_timestamp_col(radar_df)
        if ts_col is None:
            print(f"Run {run_id}: Could not find radar timestamp column (values > 1e18).")
            print("Exiting.")
            sys.exit(1)

        # find pos columns
        col_x = find_col_by_substr(radar_df.columns, ["posx", "inm"] ) or find_col_by_substr(radar_df.columns, ["posx"])
        col_y = find_col_by_substr(radar_df.columns, ["posy", "inm"] ) or find_col_by_substr(radar_df.columns, ["posy"])
        
        # IMPORTANT: Look for class [2] pedestrian confidence, not [0]
        conf_col = None
        for col in radar_df.columns:
            if "classificationtypeconfidence" in col.lower() and "[2]" in col:
                conf_col = col
                break
        # Fallback: generic search
        if conf_col is None:
            conf_col = find_col_by_substr(radar_df.columns, ["classificationtypeconfidence", "confidence"]) or find_col_by_substr(radar_df.columns, ["confidence"])

        if run_idx == 0:  # Diagnostics for Run 1
            print(f"Detected columns:")
            print(f"  X position: {col_x}")
            print(f"  Y position: {col_y}")
            print(f"  Confidence (class [2] pedestrian): {conf_col}")
            if conf_col:
                print(f"  Sample values from {conf_col[:50]}...: {radar_df[conf_col].unique()[:5]}")
            
        if col_x is None or col_y is None:
            print(f"Run {run_id}: Radar CSV missing posXInM/posYInM column names.")
            print("Exiting.")
            sys.exit(1)

        # Convert timestamp to numeric
        radar_df[ts_col] = pd.to_numeric(radar_df[ts_col], errors="coerce")
        radar_df = radar_df.dropna(subset=[ts_col])
        radar_df["radar_time_s"] = (radar_df[ts_col] - radar_df[ts_col].min()) / 1e9

        # Filter to pedestrian only
        if conf_col is None:
            print(f"Run {run_id}: Could not find radar confidence column; proceeding but results may be incorrect.")
            radar_df["conf_val"] = 1.0
        else:
            radar_df[conf_col] = pd.to_numeric(radar_df[conf_col], errors="coerce").fillna(0)
            radar_df = radar_df.rename(columns={conf_col: "conf_val"})

        # Keep only conf_val > 0
        radar_filtered = radar_df[radar_df["conf_val"] > 0].copy()
        if radar_filtered.shape[0] == 0:
            print(f"Run {run_id}: Radar found no pedestrian-class objects — check CSV content")
        
        # Ghost object filter: remove stationary phantom detections (stdX < 0.1m)
        # Group by statusObjectId and compute std dev of posXInM
        status_id_col = "TrAi_DynamicObject_t\statusObjectId_u16"
        radar_filtered[col_x] = pd.to_numeric(radar_filtered[col_x], errors="coerce")
        radar_filtered[col_y] = pd.to_numeric(radar_filtered[col_y], errors="coerce")
        
        if status_id_col in radar_filtered.columns:
            object_stats = radar_filtered.groupby(status_id_col)[col_x].std()
            ghosts = object_stats[object_stats < 0.1].index.tolist()
            real_objects = object_stats[object_stats >= 0.1].index.tolist()
            
            # Remove ghost object rows
            radar_before_ghost = len(radar_filtered)
            radar_filtered = radar_filtered[~radar_filtered[status_id_col].isin(ghosts)].copy()
            radar_after_ghost = len(radar_filtered)
            
            if len(ghosts) > 0 or len(real_objects) > 0:
                print(f"Run {run_id} ghost filter: removed {len(ghosts)} ghosts {ghosts}, kept {len(real_objects)} real objects {real_objects}")
                print(f"  Radar rows before ghost filter: {radar_before_ghost}, after: {radar_after_ghost}")
            
            if len(radar_filtered) == 0:
                print(f"Run {run_id}: Ghost filter removed all objects — lower threshold may be needed")
        
        # Identify status/object id column if present
        status_id_col = find_col_by_substr(radar_filtered.columns, ["statusobjectid", "status_object_id", "objectid"]) or "TrAi_DynamicObject_t\\statusObjectId_u16"
        radar_filtered[ts_col] = pd.to_numeric(radar_filtered[ts_col], errors="coerce")

        # Step 4: Depth filtering and outlier removal
        depth_person = depth_df[depth_df["class"].astype(str).str.lower() == "person"].copy()
        if depth_person.shape[0] == 0:
            print(f"Run {run_id}: Depth CSV has no person detections")
        
        depth_before_outlier = len(depth_person)
        if len(depth_person) > 0:
            # Remove outliers in pos_x_m
            median_x = depth_person["pos_x_m"].median()
            std_x = depth_person["pos_x_m"].std()
            mask_x = np.abs(depth_person["pos_x_m"] - median_x) <= 2 * std_x
            depth_person = depth_person[mask_x].copy()
            
            # Remove outliers in pos_y_m
            median_y = depth_person["pos_y_m"].median()
            std_y = depth_person["pos_y_m"].std()
            mask_y = np.abs(depth_person["pos_y_m"] - median_y) <= 2 * std_y
            depth_person = depth_person[mask_y].copy()
        
        outliers_removed = depth_before_outlier - len(depth_person)
        if outliers_removed > 0:
            outlier_pct = (outliers_removed / depth_before_outlier) * 100
            if outlier_pct > 10.0:
                print(f"Run {run_id}: WARNING - More than 10% of depth rows removed as outliers ({outlier_pct:.1f}%) — review data")
            if len(depth_person) < 20:
                print(f"Run {run_id}: Too few depth rows after outlier removal ({len(depth_person)} remaining) — threshold may be too aggressive")

        # Step 5: Depth-guided radar track stitching
        # For each unique radar timestamp, find nearest depth and select closest radar object to depth pos_x
        depth_times = pd.to_numeric(depth_person["timestamp_s"], errors="coerce").to_numpy()
        depth_pos_x = depth_person["pos_x_m"].to_numpy()
        depth_pos_y = depth_person["pos_y_m"].to_numpy()
        
        merged_rows = []
        selected_object_ids = []  # Track which objects were used across the stitched track
        
        if len(depth_times) > 0 and len(radar_filtered) > 0:
            # Create sorted index for quick nearest depth search
            depth_idx_sorted = np.argsort(depth_times)
            depth_times_sorted = depth_times[depth_idx_sorted]
            
            # For each unique radar timestamp
            for radar_ts_val in sorted(radar_filtered[ts_col].unique()):
                # Get all surviving objects at this radar timestamp
                radar_rows_at_ts = radar_filtered[radar_filtered[ts_col] == radar_ts_val].copy()
                
                if len(radar_rows_at_ts) == 0:
                    continue
                
                # Convert radar timestamp to relative seconds
                radar_time_s = (radar_ts_val - radar_df[ts_col].min()) / 1e9
                
                # Find nearest depth timestamp within 0.1 seconds
                pos = np.searchsorted(depth_times_sorted, radar_time_s)
                best_depth_idx = None
                best_dt = None
                
                cand_idxs = []
                if pos > 0:
                    cand_idxs.append(pos - 1)
                if pos < len(depth_times_sorted):
                    cand_idxs.append(pos)
                
                for ci in cand_idxs:
                    dt = abs(depth_times_sorted[ci] - radar_time_s)
                    if dt <= 0.1:
                        if best_dt is None or dt < best_dt:
                            best_dt = dt
                            best_depth_idx = depth_idx_sorted[ci]
                
                # If no depth match within 0.1s, skip this radar timestamp
                if best_depth_idx is None:
                    continue
                
                depth_ref_x = depth_pos_x[int(best_depth_idx)]
                depth_ref_y = depth_pos_y[int(best_depth_idx)]
                
                # Among all surviving objects at this timestamp, select the one closest to depth_ref_x
                radar_rows_at_ts[col_x] = pd.to_numeric(radar_rows_at_ts[col_x], errors="coerce")
                radar_rows_at_ts[col_y] = pd.to_numeric(radar_rows_at_ts[col_y], errors="coerce")
                radar_rows_at_ts["distance_to_depth"] = (radar_rows_at_ts[col_x] - depth_ref_x).abs()
                best_radar_row_idx = radar_rows_at_ts["distance_to_depth"].idxmin()
                best_radar_row = radar_rows_at_ts.loc[best_radar_row_idx]
                
                # Get the selected object ID
                selected_oid = best_radar_row[status_id_col] if status_id_col in best_radar_row.index else -1
                selected_object_ids.append(selected_oid)
                
                # Record the match
                merged_rows.append({
                    "run_id": run_id,
                    "time_s": radar_time_s,
                    "radar_x": float(best_radar_row[col_x]),
                    "radar_y": float(best_radar_row[col_y]),
                    "depth_x": float(depth_ref_x),
                    "depth_y": float(depth_ref_y),
                    "selected_object_id": int(selected_oid) if pd.notna(selected_oid) else -1,
                })
        
        # Print stitching statistics
        if len(merged_rows) > 0:
            unique_oids = list(set(selected_object_ids))
            oid_counts = {}
            for oid in unique_oids:
                oid_counts[oid] = sum(1 for o in selected_object_ids if o == oid)
            most_used_oid = max(oid_counts, key=oid_counts.get)
            most_used_pct = (oid_counts[most_used_oid] / len(merged_rows)) * 100
            
            print(f"Stitched track: {len(merged_rows)} matched timestamps, {len(unique_oids)} unique object IDs used")
            print(f"Most used object ID: {most_used_oid} ({most_used_pct:.1f}% of timestamps)")
        else:
            print(f"Run {run_id}: No matched timestamps after stitching")

        merged_df_run = pd.DataFrame(merged_rows)
        merged_all.append(merged_df_run)

        # KPIs
        if merged_df_run.shape[0] == 0:
            print(f"Run {run_id}: WARNING: 0 matched points after stitching")
            KPI1_MAE = np.nan
            KPI1_RMSE = np.nan
            KPI2_radar_std = np.nan
            KPI2_depth_std = np.nan
            KPI3_radar_det_pct = 0.0
            KPI3_depth_det_pct = 0.0
            KPI4_lateral_bias = np.nan
            matched_n = 0
        else:
            dx = merged_df_run["depth_x"].to_numpy() - merged_df_run["radar_x"].to_numpy()
            
            KPI1_MAE = np.nanmean(np.abs(dx))
            KPI1_RMSE = np.sqrt(np.nanmean(dx[~np.isnan(dx)] ** 2)) if (~np.isnan(dx)).any() else np.nan
            KPI2_radar_std = np.std(merged_df_run["radar_x"].to_numpy(), ddof=0)
            KPI2_depth_std = np.nanstd(merged_df_run["depth_x"].to_numpy(), ddof=0)
            matched_n = merged_df_run.shape[0]
            KPI4_lateral_bias = np.nanmean(merged_df_run["depth_y"] - merged_df_run["radar_y"])

            # Detection rates
            total_radar_ts = radar_df[ts_col].nunique()
            # radar_detect_ts = unique timestamps with at least one surviving ped detection
            radar_detect_ts = radar_filtered[ts_col].nunique()
            KPI3_radar_det_pct = (radar_detect_ts / total_radar_ts) * 100 if total_radar_ts > 0 else 0.0

            total_depth_frames = depth_df["frame_number"].nunique() if "frame_number" in depth_df.columns else depth_df["timestamp_s"].nunique()
            depth_detect_frames = depth_person["frame_number"].nunique() if "frame_number" in depth_person.columns else depth_person["timestamp_s"].nunique()
            KPI3_depth_det_pct = (depth_detect_frames / total_depth_frames) * 100 if total_depth_frames > 0 else 0.0

        # Print run summary
        print(f"=== Run {run_id} ===")
        print(f"Depth outliers removed: {outliers_removed} rows")
        print(f"KPI1: MAE={KPI1_MAE}m, RMSE={KPI1_RMSE}m")
        print(f"KPI2: Radar STD={KPI2_radar_std}m, Depth STD={KPI2_depth_std}m")
        print(f"KPI3: Radar detection={KPI3_radar_det_pct}%, Depth detection={KPI3_depth_det_pct}%")
        print(f"KPI4: Lateral bias={KPI4_lateral_bias}m (positive=depth reads more left, negative=more right)")
        print(f"Matched points used: {matched_n}")
        if matched_n < 50:
            print(f"  WARNING: Matched points < 50 threshold, results may be unreliable")

        summary_rows.append({
            "run_id": run_id,
            "KPI1_MAE": KPI1_MAE,
            "KPI1_RMSE": KPI1_RMSE,
            "KPI2_radar_std": KPI2_radar_std,
            "KPI2_depth_std": KPI2_depth_std,
            "KPI3_radar_det_pct": KPI3_radar_det_pct,
            "KPI3_depth_det_pct": KPI3_depth_det_pct,
            "KPI4_lateral_bias_m": KPI4_lateral_bias,
        })

    # Concatenate and save outputs
    merged_all_df = pd.concat(merged_all, ignore_index=True) if merged_all and any(not df.empty for df in merged_all) else pd.DataFrame(columns=["run_id", "time_s", "radar_x", "radar_y", "depth_x", "depth_y", "selected_object_id"]) 

    out_merged_path = os.path.join(depth_dir, "kpi_merged.csv")
    out_summary_path = os.path.join(depth_dir, "kpi_summary.csv")

    merged_all_df.to_csv(out_merged_path, index=False)
    pd.DataFrame(summary_rows).to_csv(out_summary_path, index=False)

    print(f"Saved merged points to: {out_merged_path}")
    print(f"Saved KPI summary to: {out_summary_path}")


if __name__ == "__main__":
    main()
