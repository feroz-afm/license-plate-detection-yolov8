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
