from pathlib import Path
import cv2
v=Path(r"C:\Users\MSI\Desktop\project\depth_estimation\videos\20260309_170510-TM02HRO-StabilityTest_CAM-Doc-F_rectified.mp4")
out=Path(r"C:\Users\MSI\Desktop\project\depth_estimation\outputs\frames\screenshot_170510_frame100.png")
cap=cv2.VideoCapture(str(v))
if not cap.isOpened():
    print('FAILED: could not open video')
    raise SystemExit(1)
frame_idx=100
cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
ok,frame=cap.read()
if not ok or frame is None:
    print('FAILED: could not read frame', frame_idx)
    raise SystemExit(1)
cv2.imwrite(str(out), frame)
print('SAVED:', out)
cap.release()
