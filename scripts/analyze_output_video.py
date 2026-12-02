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


def find_boxes(frame, min_area=150):
    """Return (x1, y1, x2, y2, label_x, label_y, label_w, label_h) for every drawn detection."""
    mask = yellow_mask(frame)
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    out = []
    for k in range(1, n):
        x, y, w, h, area = stats[k]
        if area < min_area or h < 20 or w < 20:
            continue
        comp = mask[y:y + h, x:x + w]
        fill = comp.mean(axis=1)
        top = int(np.argmax(fill > 0.5))                # first row of the solid label band
        if fill[top] <= 0.5:
            continue
        below = np.where(fill[top + 15:] < 0.25)[0]     # label ends where the row fill drops
        if len(below) == 0:
            continue
        label_h = 15 + int(below[0])
        if label_h > 60:                                # too tall -> not a drawn label (e.g. yellow vehicle)
            continue
        y += top
        h -= top
        comp = comp[top:]
        body = comp[label_h:]
        cols = np.where(body.any(axis=0))[0]
        if body.shape[0] < 6 or len(cols) == 0:
            continue
        interior = body[3:-3, cols[0] + 3:cols[-1] - 3]
        if interior.size and interior.mean() > 0.35:   # filled blob, not a hollow box
            continue
        out.append((x + cols[0], y + label_h, x + cols[-1], y + h - 1, x, y, w, label_h))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default="outputs/license_plate_detection_output.mp4")
    ap.add_argument("--out", default="results/detections.csv")
    ap.add_argument("--frames-out", default="results/frames.csv")
    args = ap.parse_args()

    cap = cv2.VideoCapture(args.video)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as fd, open(args.frames_out, "w", newline="") as ff:
        det = csv.writer(fd)
        det.writerow(["frame", "time_s", "x1", "y1", "x2", "y2", "width", "height", "cx", "cy", "confidence"])
        frm = csv.writer(ff)
        frm.writerow(["frame", "time_s", "plates"])
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            i += 1
            boxes = find_boxes(frame)
            t = round((i - 1) / fps, 3)
            frm.writerow([i, t, len(boxes)])
            for x1, y1, x2, y2, lx, ly, lw, lh in boxes:
                conf = read_confidence(frame, lx, ly, lw, lh)
                det.writerow([i, t, x1, y1, x2, y2, x2 - x1, y2 - y1, (x1 + x2) // 2, (y1 + y2) // 2,
                              "" if conf is None else conf])
    print(f"Analysed {i} frames -> {args.out}, {args.frames_out}")


if __name__ == "__main__":
    main()
