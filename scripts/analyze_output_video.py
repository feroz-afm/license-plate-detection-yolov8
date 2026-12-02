"""Measure the detections drawn in the output video and save them as a CSV.

The output video contains yellow boxes with a 'license-plate 0.87' label for every detection.
This script finds those boxes in each frame, reads the confidence from the label with Tesseract OCR,
and writes one row per detection:

    frame, time_s, x1, y1, x2, y2, width, height, cx, cy, confidence

Usage:
    python scripts/analyze_output_video.py --video "outputs/license_plate_detection_output.mp4"
"""
import argparse
import csv
import re
from pathlib import Path

import cv2
import numpy as np

try:
    import pytesseract
except ImportError:  # confidence column will be empty
    pytesseract = None

NUM = re.compile(r"(0?\.\d{2}|1\.00)")


def yellow_mask(frame):
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)
    return ((h >= 22) & (h <= 38) & (s >= 140) & (v >= 170)).astype(np.uint8)


def read_confidence(frame, x, y, w, label_h):
    if pytesseract is None or label_h < 8:
        return None
    crop = frame[y:y + label_h, x:x + w]
    crop = cv2.resize(crop, None, fx=3, fy=3, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    text = pytesseract.image_to_string(bw, config="--psm 7")
    m = NUM.findall(text.replace(" ", ""))
    if not m:
        return None
    val = float(m[-1] if not m[-1].startswith(".") else "0" + m[-1])
    return val if 0.0 < val <= 1.0 else None
