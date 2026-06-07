try:
    import torch
    import transformers
    import cv2
    import numpy as np
    import PIL
except Exception as exc:
    failed_module = None
    for name in ["torch", "transformers", "cv2", "numpy", "PIL"]:
        if name not in globals():
            failed_module = name
            break
    print(f"IMPORT FAILED: {failed_module}: {exc}")
    raise SystemExit(1)

print(torch.__version__)
print(torch.cuda.is_available())
if torch.cuda.is_available():
    print(torch.cuda.get_device_name(0))
else:
    print("WARNING: CUDA not found — will run on CPU")
print("ALL IMPORTS OK")
