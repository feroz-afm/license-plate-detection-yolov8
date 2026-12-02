# Results and Graph Analysis

## Output
| Item | Value |
|---|---|
| Output video | [`outputs/license_plate_detection_output.mp4`](../outputs/license_plate_detection_output.mp4) |
| Length | 60 s, 1,800 frames, 30 FPS, 1920×1080 |
| Total detections | **3,448** plate boxes |
| Frames with at least one plate | **94.9 %** (1,709 of 1,800) |
| Plates per frame | 1.92 on average, up to 4 |
| Confidence | mean **0.74**, median **0.80**; 85 % ≥ 0.5, 52 % ≥ 0.8 |
| Typical plate box | 98 × 51 px (median) |

All numbers come from [`results/summary.json`](../results/summary.json). The per-detection data is in
[`results/detections.csv`](../results/detections.csv), and the per-frame data is in [`results/frames.csv`](../results/frames.csv).

| Several plates at once | Plates under headlights | Close-up |
|---|---|---|
| ![](../assets/frames/frame_multi_plates.jpg) | ![](../assets/frames/frame_headlights.jpg) | ![](../assets/frames/frame_close_up.jpg) |

---

## Why make graphs at all?
A good-looking video does not prove that a model is reliable. Each frame shows only a moment, so problems like
flicker, missed distant plates and low-confidence boxes are hard to notice by eye. The graphs turn 1,800 frames
into a few numbers. Each graph answers one question, and the answer tells us what to improve next.

---

### 1. Detections over time
![Detections per frame](../assets/graphs/detections_timeline.png)

| | |
|---|---|
| **What it shows** | The number of plates detected in every frame (grey), and the 1-second average (orange) |
| **Why it was made** | To check whether detection is **stable** over time, or whether boxes appear and disappear (flicker) |
| **Finding** | The count changes about 5 times per second. Most drops last only a few frames. The longest gap with no plates is around 34–37 s. There, the plates near the camera are hidden by the vehicles in front, and the remaining plates are too far away. |
| **How it helps** | Short drops are **flicker**. Adding a **tracker** (ByteTrack) or temporal smoothing would keep a plate's box alive across those frames. This is also needed later to **vote on the OCR result over several frames**. |

### 2. Plates per frame
![Plates per frame](../assets/graphs/plates_per_frame.png)

| | |
|---|---|
| **What it shows** | How many frames contained 0, 1, 2, 3 or 4 detected plates |
| **Why it was made** | To measure **coverage**: how often the system sees *something* to read |
| **Finding** | 95 % of frames have at least one plate, and 63 % have two or more. Only 5 % have none. |
| **How it helps** | It shows the model handles **several vehicles at once**. For an OCR stage, it gives the load to expect: about 2 plate crops per frame. |

### 3. Confidence distribution
![Confidence histogram](../assets/graphs/confidence_histogram.png)

| | |
|---|---|
| **What it shows** | A histogram of the confidence score of every detection |
| **Why it was made** | To see **how sure** the model is, and to choose sensible **thresholds** |
| **Finding** | The bars are skewed to the right: the median is 0.80, and the biggest bar is 0.90–0.95. There is also a long low tail between 0.25 and 0.5, which is 15 % of the boxes. |
| **How it helps** | The **0.25** threshold keeps weak boxes that are useful for coverage. For **OCR**, it is better to read only boxes with confidence ≥ 0.6–0.7, which removes most blurry or partial plates and saves OCR time. |

### 4. Plate size vs confidence
![Size vs confidence](../assets/graphs/size_vs_confidence.png)

| | |
|---|---|
| **What it shows** | Each dot is one detection: box width in pixels against confidence. The orange line is the median for each 10 px bin. |
| **Why it was made** | To find the **smallest plate the model handles reliably** |
| **Finding** | The median confidence rises from **0.59** for plates under 80 px wide to **0.86** for plates 100 px or wider. The dip after 120 px comes from plates **cut off at the bottom edge** of the frame. |
| **How it helps** | It explains the low-confidence tail. **Small, distant plates** are the weak spot. Training at **imgsz 640** instead of 416 (more pixels per plate), and adding more far-away plates to the dataset, are the most direct fixes. It also gives an **OCR rule**: crops narrower than about 80 px are usually too small to read. |

### 5. Where plates appear
![Position heatmap](../assets/graphs/position_heatmap.png)

| | |
|---|---|
| **What it shows** | A heatmap of box centres over the camera view |
| **Why it was made** | To find the **region of interest** and to spot **blind areas** |
| **Finding** | 98 % of detections are in the lower half of the frame. They form two bands that follow the two nearest lanes. Plates in the upper half (distant traffic) are almost never detected. |
| **How it helps** | 1. Confirms the size finding: distant plates are missed. 2. For a fixed camera, processing only the **lower region** would speed up inference and OCR. 3. Shows where to place a **counting line** if vehicle counting is added. |

---

## Limitations
- **Training metrics are not available.** The uploaded notebook does not contain the Ultralytics training outputs
  (`results.png`, PR curve, confusion matrix, mAP). `src/train.py` saves and prints them on the next run.
- The output analysis measures **what was drawn**. It has no ground truth, so it cannot count plates that were
  missed entirely (false negatives) or boxes on non-plates (false positives).
- Only 10 epochs at 416 px were trained. A longer run should improve confidence on small plates.

## Next steps
1. Retrain for 50+ epochs at 640 px and report mAP50 / mAP50-95 on the test split
2. Add ByteTrack to remove flicker and give each plate an ID
3. Add OCR (EasyOCR / PaddleOCR) on high-confidence crops, with a zoomed plate view in the video
4. Vote on the OCR text across frames for each tracked plate
