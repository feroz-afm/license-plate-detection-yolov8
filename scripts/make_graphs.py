"""Create the analysis graphs from results/detections.csv and results/frames.csv.

Usage:
    python scripts/make_graphs.py
    python scripts/make_graphs.py --video "outputs/license_plate_detection_output.mp4"

The optional --video is only used as a dimmed background for the position heatmap.
"""
import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
OUT = ROOT / "assets" / "graphs"

ORANGE, BLUE, MUTED, TEXT, GRID = "#f47230", "#257de0", "#9a9a9a", "#191919", "#e6e6e6"
plt.rcParams.update({
    "font.size": 11, "axes.edgecolor": GRID, "axes.labelcolor": "#555555", "xtick.color": "#555555",
    "ytick.color": "#555555", "axes.titlecolor": TEXT, "axes.titleweight": "bold", "axes.titlelocation": "left",
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.8, "legend.frameon": False, "savefig.dpi": 150, "savefig.bbox": "tight",
})


def timeline(frames, fps):
    fig, ax = plt.subplots(figsize=(11, 3.8))
    t = frames["time_s"]
    ax.plot(t, frames["plates"], color=MUTED, linewidth=0.8, label="Plates in frame")
    ax.plot(t, frames["plates"].rolling(int(fps), center=True, min_periods=1).mean(), color=ORANGE,
            linewidth=2.2, label="1-second average")
    ax.set_title("Detected license plates per frame")
    ax.set_xlabel("Video time (s)")
    ax.set_ylabel("Plates")
    ax.set_yticks(range(int(frames["plates"].max()) + 1))
    ax.set_xlim(0, t.max())
    ax.legend(loc="upper right", ncol=2)
    fig.savefig(OUT / "detections_timeline.png")
    plt.close(fig)


def per_frame_distribution(frames):
    counts = frames["plates"].value_counts().sort_index()
    fig, ax = plt.subplots(figsize=(7, 3.8))
    bars = ax.bar(counts.index.astype(str), counts.values, color=ORANGE, width=0.6)
    for b, v in zip(bars, counts.values, strict=True):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v}\n({v / len(frames):.0%})", ha="center", va="bottom",
                fontsize=10, color=TEXT)
    ax.set_title("How many plates were detected in each frame")
    ax.set_xlabel("Plates in a frame")
    ax.set_ylabel("Number of frames")
    ax.set_ylim(0, counts.max() * 1.25)
    ax.set_axisbelow(True)
    ax.grid(axis="x", visible=False)
    fig.savefig(OUT / "plates_per_frame.png")
    plt.close(fig)


def confidence_hist(det):
    c = det["confidence"].dropna()
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.hist(c, bins=np.arange(0.25, 1.0001, 0.05), color=ORANGE, edgecolor="white", linewidth=2)
    med = c.median()
    ax.axvline(med, color=TEXT, linewidth=1.2, linestyle="--")
    ax.text(med, ax.get_ylim()[1] * 0.95, f"  median {med:.2f}", color=TEXT, va="top")
    ax.axvline(0.25, color=MUTED, linewidth=1.2)
    ax.text(0.255, ax.get_ylim()[1] * 0.80, "threshold\n0.25", color=MUTED, va="top", fontsize=9)
    ax.set_title("Confidence of all detections")
    ax.set_xlabel("Confidence score")
    ax.set_ylabel("Detections")
    ax.set_xlim(0.2, 1.0)
    ax.set_axisbelow(True)
    ax.grid(axis="x", visible=False)
    fig.savefig(OUT / "confidence_histogram.png")
    plt.close(fig)


def size_vs_conf(det):
    d = det.dropna(subset=["confidence"])
    fig, ax = plt.subplots(figsize=(8, 4.4))
    ax.scatter(d["width"], d["confidence"], s=9, color=BLUE, alpha=0.18, linewidths=0, label="Detection")
    bins = np.arange(40, d["width"].max() + 10, 10)
    d = d.assign(b=pd.cut(d["width"], bins))
    g = d.groupby("b", observed=True)["confidence"].agg(["median", "count"])
    med = g[g["count"] >= 30]["median"]          # skip sparse bins (plates cut off at the frame edge)
    mids = [iv.mid for iv in med.index]
    ax.plot(mids, med.values, color=ORANGE, linewidth=2.4, marker="o", markersize=7,
            markeredgecolor="white", markeredgewidth=2, label="Median per 10 px")
    ax.set_title("Bigger (closer) plates get higher confidence")
    ax.set_xlabel("Box width in pixels (1920×1080 video)")
    ax.set_ylabel("Confidence")
    ax.set_ylim(0.2, 1.0)
    leg = ax.legend(loc="lower right")
    leg.legend_handles[0].set_alpha(0.8)
    fig.savefig(OUT / "size_vs_confidence.png")
    plt.close(fig)


def position_heatmap(det, video=None, w=1920, h=1080):
    fig, ax = plt.subplots(figsize=(9.6, 5.4))
    if video:
        import cv2
        cap = cv2.VideoCapture(video)
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
        ok, frame = cap.read()
        if ok:
            ax.imshow(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), cmap="gray", extent=(0, w, h, 0), alpha=0.45)
    hist, xe, ye = np.histogram2d(det["cx"], det["cy"], bins=[48, 27], range=[[0, w], [0, h]])
    hist = np.ma.masked_where(hist == 0, hist)
    im = ax.imshow(hist.T, extent=(0, w, h, 0), cmap="Oranges", alpha=0.85, interpolation="bilinear")
    ax.set_xlim(0, w)
    ax.set_ylim(h, 0)
    ax.grid(False)
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title("Where plates appear in the frame")
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
    cb.set_label("Detections")
    cb.outline.set_visible(False)
    fig.savefig(OUT / "position_heatmap.png")
    plt.close(fig)


def summary(det, frames, fps):
    c = det["confidence"].dropna()
    small = det[det["width"] < 80]["confidence"].median()
    large = det[det["width"] >= 100]["confidence"].median()
    s = {
        "frames": int(len(frames)),
        "fps": fps,
        "duration_s": round(len(frames) / fps, 1),
        "total_detections": int(len(det)),
        "frames_with_detection_pct": round(100 * (frames["plates"] > 0).mean(), 1),
        "avg_plates_per_frame": round(frames["plates"].mean(), 2),
        "max_plates_in_frame": int(frames["plates"].max()),
        "confidence_read": int(len(c)),
        "confidence_mean": round(c.mean(), 3),
        "confidence_median": round(c.median(), 3),
        "confidence_ge_0_5_pct": round(100 * (c >= 0.5).mean(), 1),
        "confidence_ge_0_8_pct": round(100 * (c >= 0.8).mean(), 1),
        "box_width_median_px": int(det["width"].median()),
        "box_height_median_px": int(det["height"].median()),
        "median_conf_width_lt_80px": round(float(small), 3),
        "median_conf_width_ge_100px": round(float(large), 3),
    }
    (RES / "summary.json").write_text(json.dumps(s, indent=2))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", default=None)
    ap.add_argument("--fps", type=float, default=30.0)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    det = pd.read_csv(RES / "detections.csv")
    frames = pd.read_csv(RES / "frames.csv")
    timeline(frames, args.fps)
    per_frame_distribution(frames)
    confidence_hist(det)
    size_vs_conf(det)
    position_heatmap(det, args.video)
    print(json.dumps(summary(det, frames, args.fps), indent=2))


if __name__ == "__main__":
    main()
