from pathlib import Path
import glob
import os

import cv2
import numpy as np
import torch
from PIL import Image

os.environ["USE_TF"] = "0"
os.environ["TRANSFORMERS_NO_TF"] = "1"

from transformers import pipeline


PROJECT_ROOT = Path(r"C:\Users\MSI\Desktop\project\depth_estimation")
VIDEOS_DIR = PROJECT_ROOT / "videos"
OUTPUT_DIR = PROJECT_ROOT / "outputs" / "frames"
MODEL_NAME = "depth-anything/Depth-Anything-V2-Small-hf"
FRAME_INDEX = 100


def select_video() -> Path:
    video_paths = sorted(glob.glob(str(VIDEOS_DIR / "*.mp4")))
    if not video_paths:
        raise FileNotFoundError(f"No .mp4 files found in {VIDEOS_DIR}")
    selected_video = Path(video_paths[0])
    print(f"Selected video: {selected_video.name}")
    return selected_video


def extract_frame(video_path: Path) -> tuple[np.ndarray, int]:
    capture = cv2.VideoCapture(str(video_path))
    if not capture.isOpened():
        raise RuntimeError(f"Failed to open video: {video_path}")

    frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    if frame_count <= 0:
        capture.release()
        raise RuntimeError(f"Invalid frame count for video: {video_path}")

    if frame_count >= FRAME_INDEX + 1:
        frame_number_used = FRAME_INDEX
    else:
        frame_number_used = frame_count // 2

    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_number_used)
    success, frame_bgr = capture.read()
    capture.release()

    if not success or frame_bgr is None:
        print(f"Frame extraction failed. Frame count: {frame_count}")
        raise RuntimeError(f"Failed to extract frame {frame_number_used} from {video_path}")

    print(f"Frame number used: {frame_number_used}")
    return frame_bgr, frame_number_used


def main() -> None:
    video_path = select_video()
    frame_bgr, frame_number_used = extract_frame(video_path)

    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    original_height, original_width = frame_rgb.shape[:2]

    depth_estimator = pipeline(
        task="depth-estimation",
        model=MODEL_NAME,
        device=0,
    )

    pil_image = Image.fromarray(frame_rgb)
    prediction = depth_estimator(pil_image)
    predicted_depth = prediction["predicted_depth"]

    if isinstance(predicted_depth, torch.Tensor):
        depth_array = predicted_depth.squeeze().detach().cpu().numpy()
    else:
        depth_array = np.asarray(predicted_depth).squeeze()

    depth_min = float(np.min(depth_array))
    depth_max = float(np.max(depth_array))
    if depth_max > depth_min:
        depth_normalized = ((depth_array - depth_min) / (depth_max - depth_min) * 255.0).astype(np.uint8)
    else:
        depth_normalized = np.zeros_like(depth_array, dtype=np.uint8)

    depth_colormap = cv2.applyColorMap(depth_normalized, cv2.COLORMAP_INFERNO)
    depth_colormap = cv2.resize(depth_colormap, (original_width, original_height), interpolation=cv2.INTER_CUBIC)

    original_bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
    side_by_side = np.hstack([original_bgr, depth_colormap])

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    output_path = OUTPUT_DIR / f"{video_path.stem}_frame{frame_number_used}_depth.png"
    cv2.imwrite(str(output_path), side_by_side)

    saved_image = Image.open(output_path)
    print(f"Output path: {output_path}")
    print(f"Saved PNG size: {saved_image.size}")


if __name__ == "__main__":
    main()
