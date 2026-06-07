from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
VIDEO_PATH = ROOT / "data" / "V2" / "videos" / "2_rectified.mp4"
OUTPUT_DIR = ROOT / "outputs" / "depth_comparison"
TEST_FRAME_PATH = OUTPUT_DIR / "test_frame.jpg"
DEPTH_PRO_CHECKPOINT = ROOT / "checkpoints" / "depth_pro.pt"
DEPTH_PRO_MANUAL_URL = "https://ml-models.cdn-apple.com/depth_pro/v1/depth_pro.pt"


def extract_test_frame(frame_index: int = 100) -> Path:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    capture = cv2.VideoCapture(str(VIDEO_PATH))
    if not capture.isOpened():
        raise RuntimeError(f"Could not open video: {VIDEO_PATH}")

    capture.set(cv2.CAP_PROP_POS_FRAMES, frame_index)
    success, frame_bgr = capture.read()
    capture.release()

    if not success or frame_bgr is None:
        raise RuntimeError(f"Could not read frame {frame_index} from {VIDEO_PATH}")

    cv2.imwrite(str(TEST_FRAME_PATH), frame_bgr)
    return TEST_FRAME_PATH


def load_test_image(image_path: Path) -> Image.Image:
    return Image.open(image_path).convert("RGB")


def run_marigold(image: Image.Image) -> None:
    from diffusers import MarigoldDepthPipeline

    pipeline = MarigoldDepthPipeline.from_pretrained(
        "prs-eth/marigold-depth-lcm-v1-0",
        variant="fp16",
        torch_dtype=torch.float16,
    ).to("cuda")

    start_time = time.perf_counter()
    try:
        output = pipeline(
            image,
            num_inference_steps=4,
            processing_resolution=384,
            match_input_resolution=True,
            output_type="np",
        )
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        pipeline = MarigoldDepthPipeline.from_pretrained(
            "prs-eth/marigold-depth-lcm-v1-0",
            variant="fp16",
            torch_dtype=torch.float16,
        ).to("cuda")
        output = pipeline(
            image,
            num_inference_steps=4,
            processing_resolution=384,
            match_input_resolution=True,
            output_type="np",
        )
    elapsed = time.perf_counter() - start_time

    depth = np.asarray(output.prediction).squeeze()
    print("Marigold")
    print(f"  depth shape: {depth.shape}")
    print(f"  min depth: {float(np.min(depth)):.6f}")
    print(f"  max depth: {float(np.max(depth)):.6f}")
    print(f"  inference time: {elapsed:.3f} s")


def run_depth_pro(image_path: Path) -> None:
    import depth_pro

    if not DEPTH_PRO_CHECKPOINT.exists():
        print(f"Depth Pro checkpoint not found: {DEPTH_PRO_CHECKPOINT}")
        print(f"Manual download URL: {DEPTH_PRO_MANUAL_URL}")
        raise SystemExit(1)

    try:
        model, transform = depth_pro.create_model_and_transforms(
            device=torch.device("cuda"),
            precision=torch.float16,
        )
    except FileNotFoundError:
        print(f"Depth Pro checkpoint not found: {DEPTH_PRO_CHECKPOINT}")
        print(f"Manual download URL: {DEPTH_PRO_MANUAL_URL}")
        raise SystemExit(1)

    model = model.to("cuda").eval()
    image, _, f_px = depth_pro.load_rgb(image_path)
    tensor = transform(image)

    start_time = time.perf_counter()
    try:
        prediction = model.infer(tensor, f_px=f_px)
    except torch.cuda.OutOfMemoryError:
        torch.cuda.empty_cache()
        model, transform = depth_pro.create_model_and_transforms(
            device=torch.device("cuda"),
            precision=torch.float16,
        )
        model = model.to("cuda").eval()
        tensor = transform(image)
        prediction = model.infer(tensor, f_px=f_px)
    elapsed = time.perf_counter() - start_time

    depth = prediction["depth"].detach().cpu().numpy().squeeze()
    focal_length = prediction["focallength_px"]
    focal_value = float(focal_length.detach().cpu().item()) if focal_length is not None else float("nan")

    print("Depth Pro")
    print(f"  depth shape: {depth.shape}")
    print(f"  min depth: {float(np.min(depth)):.6f}")
    print(f"  max depth: {float(np.max(depth)):.6f}")
    print(f"  focal length used: {focal_value:.3f}")
    print(f"  inference time: {elapsed:.3f} s")


def print_versions() -> None:
    import diffusers
    import transformers
    import depth_pro

    print("Package versions")
    print(f"  diffusers: {diffusers.__version__}")
    print(f"  transformers: {transformers.__version__}")
    print(f"  depth_pro: {getattr(depth_pro, '__version__', 'unknown')}")
    print(f"  torch: {torch.__version__}")


def main() -> None:
    frame_path = extract_test_frame(100)
    image = load_test_image(frame_path)
    run_marigold(image)
    run_depth_pro(frame_path)
    print_versions()


if __name__ == "__main__":
    main()