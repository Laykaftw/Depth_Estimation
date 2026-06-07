from __future__ import annotations

import math
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
MAPPING = ROOT / "outputs" / "v3" / "session_mapping.json"
OUTPUT_DIR = ROOT / "outputs" / "v3" / "videos"

# Session 1 inputs
TS = "20260309_165310"
FRONT_VIDEO = ROOT / "data" / "V3" / "videos" / "20260309_165310-TM02HRO-StabilityTest_CAM-Doc-L_rectified.mp4"
REAR_VIDEO = ROOT / "data" / "V3" / "videos" / "20260309_165310-TM02HRO-StabilityTest_CAM-Doc-B_rectified.mp4"

FC_RADAR = ROOT / "outputs" / "v3" / "radar_cleaned" / f"{TS}_FC_cleaned.csv"
RL_RADAR = ROOT / "outputs" / "v3" / "radar_cleaned" / f"{TS}_RL_cleaned.csv"
RR_RADAR = ROOT / "outputs" / "v3" / "radar_cleaned" / f"{TS}_RR_cleaned.csv"

FRONT_DET = ROOT / "outputs" / "v3" / "detections" / f"{TS}_front_detections.csv"
REAR_DET = ROOT / "outputs" / "v3" / "detections" / f"{TS}_rear_detections.csv"

OUTPUT_FRONT = OUTPUT_DIR / f"{TS}_front_annotated.mp4"
OUTPUT_REAR = OUTPUT_DIR / f"{TS}_rear_annotated.mp4"

# Camera params
FX = 336.296
FY = 335.481
CX = 649.672
CY = 483.029

# Front
CAM_Z_FRONT = 1.26
CAM_PITCH_FRONT = math.radians(27.0)
CAM_ROLL_FRONT = math.radians(0.0)
FPS_FRONT = 30

# Rear
CAM_Z_REAR = 1.24
CAM_PITCH_REAR = math.radians(35.0)
CAM_ROLL_REAR = math.radians(14.0)  # apply +14 deg
FPS_REAR = 20


def project_radar_to_image(pos_x_m, pos_y_m, cam_z, cam_pitch_rad, cam_roll_rad, fx, fy, cx, cy):
    if pos_x_m <= 0 or math.isnan(pos_x_m) or math.isnan(pos_y_m):
        return None, None

    u_raw = cx - (pos_y_m / pos_x_m) * fx
    angle_to_point = math.atan(cam_z / pos_x_m)
    v_raw = cy + fy * math.tan(cam_pitch_rad - angle_to_point)

    u_off = u_raw - cx
    v_off = v_raw - cy
    u = cx + u_off * math.cos(cam_roll_rad) - v_off * math.sin(cam_roll_rad)
    v = cy + u_off * math.sin(cam_roll_rad) + v_off * math.cos(cam_roll_rad)

    if not (-50 < u < 1330 and -50 < v < 1010):
        return None, None
    return int(u), int(v)


def validate_inputs(paths: list[Path]):
    ok = True
    for p in paths:
        if not p.exists():
            print(f"MISSING: {p}")
            ok = False
        else:
            print(f"OK: {p.name}")
    return ok


def load_dataframes():
    fc = pd.read_csv(FC_RADAR) if FC_RADAR.exists() else pd.DataFrame()
    rl = pd.read_csv(RL_RADAR) if RL_RADAR.exists() else pd.DataFrame()
    rr = pd.read_csv(RR_RADAR) if RR_RADAR.exists() else pd.DataFrame()
    det_f = pd.read_csv(FRONT_DET) if FRONT_DET.exists() else pd.DataFrame()
    det_r = pd.read_csv(REAR_DET) if REAR_DET.exists() else pd.DataFrame()
    return fc, rl, rr, det_f, det_r


def annotate(video_path: Path, detections_df: pd.DataFrame, radars: list[tuple[pd.DataFrame, str]],
             cam_z, cam_pitch, cam_roll, fx, fy, cx, cy, fps, out_path: Path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        print(f"ERROR: cannot open video {video_path}")
        return False

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    out_fps = fps

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(out_path), fourcc, out_fps, (w, h))

    # precompute detection groups by frame
    det_by_frame = {}
    if not detections_df.empty:
        for _, row in detections_df.iterrows():
            fn = int(row.get("frame_number", 0))
            det_by_frame.setdefault(fn, []).append(row)

    frame_idx = 0
    last_report = time.time()
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        timestamp_s = frame_idx / fps

        # get yolo detections for this frame
        yolo_rows = det_by_frame.get(frame_idx, [])
        yolo_boxes = []
        for r in yolo_rows:
            x1, y1, x2, y2 = float(r["x1"]), float(r["y1"]), float(r["x2"]), float(r["y2"]) if "x2" in r else (float(r["x1"])+1)
            cx_box = (x1 + x2) / 2.0
            cy_box = (y1 + y2) / 2.0
            yolo_boxes.append({"x1": x1, "y1": y1, "x2": x2, "y2": y2, "cx": cx_box, "cy": cy_box,
                               "class": r.get("yolo_class_name", ""), "pos_x_m": r.get("pos_x_m", None)})

        # collect radar points from provided radar dfs within 0.1s
        radar_points = []
        for df, code in radars:
            if df is None or df.empty:
                continue
            # find nearest timestamps
            mask = (df["radar_time_s"] - timestamp_s).abs() <= 0.1
            sub = df[mask]
            for _, row in sub.iterrows():
                px = float(row.get("pos_x_m", math.nan))
                py = float(row.get("pos_y_m", math.nan))
                if px != px or py != py:
                    continue
                radar_points.append({"px": px, "py": py, "vel_x": row.get("vel_x"), "code": code})

        # project radar points
        projected = []
        for rp in radar_points:
            if rp["code"] == "FC":
                u, v = project_radar_to_image(rp["px"], rp["py"], cam_z, cam_pitch, cam_roll, fx, fy, cx, cy)
            else:
                u, v = project_radar_to_image(rp["px"], rp["py"], cam_z, cam_pitch, cam_roll, fx, fy, cx, cy)
            if u is None:
                continue
            projected.append({"u": u, "v": v, "px": rp["px"], "py": rp["py"], "code": rp["code"]})

        # association: match radar->nearest yolo box
        matched_pairs = []
        unmatched_radar = []
        unmatched_yolo = set(range(len(yolo_boxes)))

        # compute distances
        dist_list = []
        for i_r, r in enumerate(projected):
            best_d = float("inf")
            best_j = None
            for j, y in enumerate(yolo_boxes):
                d = math.hypot(r["u"] - y["cx"], r["v"] - y["cy"])
                if d < best_d:
                    best_d = d
                    best_j = j
            dist_list.append((best_d, i_r, best_j))

        dist_list.sort(key=lambda x: x[0])
        for best_d, i_r, best_j in dist_list:
            if best_j is None or best_d >= 150:
                unmatched_radar.append(i_r)
                continue
            if best_j not in unmatched_yolo:
                unmatched_radar.append(i_r)
                continue
            # match
            matched_pairs.append((i_r, best_j))
            unmatched_yolo.remove(best_j)

        # drawing
        vis = frame.copy()
        # draw matched yolo boxes green, unmatched white
        for idx, y in enumerate(yolo_boxes):
            x1, y1, x2, y2 = int(y["x1"]), int(y["y1"]), int(y["x2"]), int(y["y2"])
            label = f"{y['class']} {y.get('pos_x_m','') }m"
            color = (255, 255, 255)  # white
            for _, j in matched_pairs:
                if j == idx:
                    color = (0, 255, 0)
                    break
            cv2.rectangle(vis, (x1, y1), (x2, y2), color, 2)
            cv2.putText(vis, label, (x1, max(y1 - 6, 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        # draw radar dots and association lines
        for i, p in enumerate(projected):
            code = p["code"]
            if any(i == mp[0] for mp in matched_pairs):
                # matched
                if code == "FC": col = (0, 255, 0)
                elif code == "RL": col = (255, 255, 0)  # cyan-ish? OpenCV BGR
                elif code == "RR": col = (255, 0, 255)
            else:
                if code == "FC": col = (0, 255, 255)  # yellow
                else: col = (0, 165, 255)  # orange

            cv2.circle(vis, (p["u"], p["v"]), 6, col, -1)
            cv2.putText(vis, f"{p['px']:.1f}m", (p["u"] + 6, p["v"] - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, col, 1)

        for (i_r, j) in matched_pairs:
            p = projected[i_r]
            y = yolo_boxes[j]
            cx_box = int(y["cx"])
            cy_box = int(y["cy"])
            # color by radar code
            code = p["code"]
            if code == "FC": col = (0, 255, 0)
            elif code == "RL": col = (255, 255, 0)
            else: col = (255, 0, 255)
            cv2.line(vis, (p["u"], p["v"]), (cx_box, cy_box), col, 1)

        # legend
        overlay = vis.copy()
        cv2.rectangle(overlay, (10, 10), (320, 120), (0, 0, 0), -1)
        alpha = 0.6
        vis = cv2.addWeighted(overlay, alpha, vis, 1 - alpha, 0)
        cv2.putText(vis, "FC Radar (matched)", (20, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        cv2.putText(vis, "FC Radar (unmatched)", (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
        cv2.putText(vis, "RL Radar (matched)", (20, 70), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1)
        cv2.putText(vis, "RR Radar (matched)", (20, 90), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 255), 1)

        # frame info
        info = f"Frame: {frame_idx}/{total} | Time: {timestamp_s:.2f}s"
        cv2.putText(vis, info, (800, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)

        writer.write(vis)

        if frame_idx % 100 == 0:
            print(f"Frame {frame_idx}/{total} processed")

    cap.release()
    writer.release()
    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"Saved: {out_path.name} — {size_mb:.1f} MB")
    return True


def main():
    inputs = [FRONT_VIDEO, REAR_VIDEO, FC_RADAR, RL_RADAR, RR_RADAR, FRONT_DET, REAR_DET]
    print("Validating inputs:")
    ok = validate_inputs(inputs)
    if not ok:
        print("Validation failed; aborting")
        return

    fc, rl, rr, det_f, det_r = load_dataframes()

    # Front: FC radar + front detections
    print("Starting front annotation...")
    annotate(FRONT_VIDEO, det_f, [(fc, "FC")], CAM_Z_FRONT, CAM_PITCH_FRONT, CAM_ROLL_FRONT, FX, FY, CX, CY, FPS_FRONT, OUTPUT_FRONT)

    # Rear: RL+RR + rear detections
    print("Starting rear annotation...")
    annotate(REAR_VIDEO, det_r, [(rl, "RL"), (rr, "RR")], CAM_Z_REAR, CAM_PITCH_REAR, CAM_ROLL_REAR, FX, FY, CX, CY, FPS_REAR, OUTPUT_REAR)


if __name__ == "__main__":
    main()
