"""Run the trained model on a video and save a custom-styled output.

Usage:
    python src/predict_video.py --weights runs/license_plate_training/yolov8m_license_plate/weights/best.pt \
        --source "License Plate Detection Test.mp4" --output outputs/license_plate_output.mp4

Add --h264 to also write a browser-playable copy with ffmpeg (needed for notebooks and GitHub previews).
"""
import argparse
import shutil
import subprocess
from pathlib import Path

import cv2
from ultralytics import YOLO

from draw import draw_plate


def run(weights, source, output, conf=0.25):
    model = YOLO(weights)
    cap = cv2.VideoCapture(str(source))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {source}")
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    out = cv2.VideoWriter(str(output), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    frames = detections = 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames += 1
        for box in model.predict(source=frame, conf=conf, verbose=False)[0].boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            label = f"{model.names[int(box.cls[0])]} {float(box.conf[0]):.2f}"
            draw_plate(frame, x1, y1, x2, y2, label)
            detections += 1
        out.write(frame)
    cap.release()
    out.release()
    print(f"Saved {output}: {frames} frames, {detections} detections")
