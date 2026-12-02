<div align="center">

# 🚘 License Plate Detection with YOLOv8

**A custom license plate detector, built end to end: Roboflow dataset → YOLOv8 fine-tuning → video inference →
output analysis.**

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![YOLOv8](https://img.shields.io/badge/YOLOv8m-Ultralytics-111F68)
![Roboflow](https://img.shields.io/badge/Dataset-Roboflow-6706CE?logo=roboflow&logoColor=white)
![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?logo=opencv&logoColor=white)
![Kaggle](https://img.shields.io/badge/Kaggle-Tesla%20T4-20BEFF?logo=kaggle&logoColor=white)
![Lint](https://github.com/feroz-afm/license-plate-detection-yolov8/actions/workflows/lint.yml/badge.svg)
![License](https://img.shields.io/badge/License-Apache%202.0-blue)

<img src="assets/demo.gif" width="760" alt="License plate detection demo">

</div>

## 📌 Overview

This project detects vehicle **license plates** in road video. The whole workflow was built from scratch:

1. Collect images and annotate the plates in **Roboflow**.
2. Fine-tune **YOLOv8m** on that custom dataset.
3. Run the model on a highway video with a **custom box style**.
4. Measure the output to understand where the model is strong and where it is weak.

| 🎯 Detections | 🎞️ Coverage | 📈 Median confidence | 🚗 Max plates in one frame |
|:---:|:---:|:---:|:---:|
| **3,448** | **94.9 %** of frames | **0.80** | **4** |

🔗 **Kaggle notebook:** [yolov8-license-plate-detection](https://www.kaggle.com/code/ferozahmedds/yolov8-license-plate-detection)

## 🧭 Project Journey

| Step | Status |
|---|:---:|
| 1. Custom dataset creation in Roboflow | ✅ |
| 2. License plate annotation and YOLO-format export | ✅ |
| 3. YOLOv8 training with Ultralytics | ✅ |
| 4. License plate detection on video | ✅ |
| 5. Custom bounding box output | ✅ |
| 6. Output analysis with graphs | ✅ |
| 7. OCR: crop, read and show the plate text in a zoomed view | 🔜 next version |

The project teaches the full object-detection workflow, starting from basic dataset preparation and moving
toward training and video-based detection.

## 📚 Related Work

| Work | Approach | Result |
|---|---|---|
| Laroca et al., IJCNN 2018 | YOLO-based multi-stage ALPR, UFPR-ALPR dataset (4,500 images) | 78.33 % recognition at 35 FPS |
| Silva & Jung, ECCV 2018 | WPOD-NET, plate detection with rectification | Robust on tilted plates |
| Xu et al., ECCV 2018 | CCPD dataset (250k+ images), end-to-end RPnet | Large-scale benchmark |
| Moussaoui et al., Sci. Reports 2024 | YOLOv8 + image processing + OCR | 99 % detection, 98 % recognition |
| Amin et al., arXiv 2025 | YOLOv8 variants for plates and characters | YOLOv8n: P 0.964, mAP50 0.918 |
| **This project** | **YOLOv8m on a self-made Roboflow dataset + output-video analysis** | **94.9 % frame coverage, median conf 0.80** |

These works confirm that YOLO detectors are a strong choice for real-time plate detection, and that OCR plus
temporal voting are the natural next steps. Full comparison: [docs/RELATED_WORK.md](docs/RELATED_WORK.md)

## 🧠 Methodology

```mermaid
flowchart LR
    A[Collect images] --> B[Annotate plates<br/>Roboflow]
    B --> C[Export YOLOv8<br/>train/valid/test]
    C --> D[Fix data.yaml]
    D --> E[Fine-tune YOLOv8m<br/>COCO weights]
    E --> F[best.pt]
    F --> G[Video inference<br/>conf 0.25]
    G --> H[Custom yellow<br/>boxes + labels]
    H --> I[H.264 video]
    I --> J[Analysis<br/>+ graphs]
```

| Setting | Value |
|---|---|
| Base model | `yolov8m.pt` (COCO pretrained, transfer learning) |
| Classes | 1, `license-plate` |
| Epochs / image size / batch | 10 / 416 / 16 |
| Hardware | Kaggle, NVIDIA Tesla T4 |
| Inference | `conf=0.25`, frame by frame with OpenCV, then ffmpeg H.264 conversion |
| Test video | 60 s highway clip, 1920×1080, 30 FPS (not used in training) |

Details: [docs/METHODOLOGY.md](docs/METHODOLOGY.md) · Dataset: [docs/DATASET.md](docs/DATASET.md)

## 📊 Results

| Metric (output video) | Value |
|---|---|
| Frames analysed | 1,800 (60 s) |
| Plate detections | 3,448 |
| Frames with ≥ 1 plate | 94.9 % |
| Average plates per frame | 1.92 (max 4) |
| Confidence | mean 0.74, median 0.80 |
| Detections with confidence ≥ 0.5 / ≥ 0.8 | 85 % / 52 % |
| Median plate box | 98 × 51 px |

| Several plates at once | Plates under headlights | Close-up |
|---|---|---|
| ![](assets/frames/frame_multi_plates.jpg) | ![](assets/frames/frame_headlights.jpg) | ![](assets/frames/frame_close_up.jpg) |

> The uploaded notebook did not keep the Ultralytics training metrics (mAP, PR curve), so these numbers were
> **measured from the output video** with [`scripts/analyze_output_video.py`](scripts/analyze_output_video.py).
> The next training run with [`src/train.py`](src/train.py) saves and reports them.

## 📈 Graphs: Why They Were Made and How They Help

A video that looks good does not prove the model is reliable. These graphs turn 1,800 frames into a few clear answers.

| Graph | Question it answers | Finding | How it helps |
|---|---|---|---|
| <img src="assets/graphs/detections_timeline.png" width="330"> | Is detection **stable** over time? | Most drops last only a few frames. The longest gap (34–37 s) happens when nearby plates are hidden. | Shows **flicker**. A tracker (ByteTrack) would keep plates alive and allow OCR voting across frames. |
| <img src="assets/graphs/plates_per_frame.png" width="330"> | How often is there a plate to read? | 95 % of frames have ≥ 1 plate, and 63 % have ≥ 2. | Proves multi-vehicle handling. It sets the OCR load at about 2 crops per frame. |
| <img src="assets/graphs/confidence_histogram.png" width="330"> | How **sure** is the model? | Median 0.80, with a low tail: 15 % of boxes are below 0.5. | Helps choose thresholds. Only crops with confidence ≥ 0.6–0.7 should be sent to OCR. |
| <img src="assets/graphs/size_vs_confidence.png" width="330"> | What is the **smallest reliable plate**? | Median confidence is 0.59 for plates under 80 px wide and 0.86 for plates 100 px or wider. | Small plates are the weak spot. Fix by training at 640 px and adding more distant plates. Skip OCR on crops under 80 px. |
| <img src="assets/graphs/position_heatmap.png" width="330"> | **Where** are plates found? | 98 % are in the lower half, along the two nearest lanes. | Distant traffic is a blind spot. Cropping to a region of interest would speed up inference and OCR on a fixed camera. |

The full explanation of every graph is in [docs/RESULTS.md](docs/RESULTS.md).

## ⚙️ Installation & Usage

```bash
git clone https://github.com/feroz-afm/license-plate-detection-yolov8.git
cd license-plate-detection-yolov8
pip install -r requirements.txt
```

```bash
# 1. Fix the Roboflow data.yaml paths
python src/prepare_data.py --dataset "path/to/License Plate Detection.v1-...yolov8" --out data_fixed.yaml

# 2. Train (defaults from configs/train.yaml: yolov8m, 10 epochs, 416 px)
python src/train.py --data data_fixed.yaml
python src/train.py --data data_fixed.yaml --epochs 50 --imgsz 640      # recommended longer run

# 3. Detect plates in a video (with a browser-playable H.264 copy)
python src/predict_video.py --weights runs/license_plate_training/yolov8m_license_plate/weights/best.pt \
    --source "License Plate Detection Test.mp4" --output outputs/my_output.mp4 --h264

# 4. Analyse an output video and redraw the graphs
python scripts/analyze_output_video.py --video outputs/license_plate_detection_output.mp4
python scripts/make_graphs.py --video outputs/license_plate_detection_output.mp4
```

Prefer Kaggle? See [notebooks/README.md](notebooks/README.md).

## 🗂️ Project Structure

```
license-plate-detection-yolov8/
├── notebooks/
│   ├── yolov8-license-plate-detection.ipynb   # original Kaggle notebook
│   └── README.md                              # how to run it on Kaggle
├── src/
│   ├── prepare_data.py       # fix Roboflow data.yaml paths
│   ├── train.py              # fine-tune YOLOv8 and print mAP / P / R
│   ├── predict_video.py      # video inference + ffmpeg H.264 copy
│   └── draw.py               # yellow box + label style
├── scripts/
│   ├── analyze_output_video.py   # measure boxes and confidence in the output video
│   └── make_graphs.py            # create the analysis graphs
├── configs/train.yaml        # training and inference settings
├── outputs/
│   └── license_plate_detection_output.mp4   # final detection video (60 s, 1080p)
├── results/
│   ├── detections.csv        # one row per detection (box, size, confidence)
│   ├── frames.csv            # plates per frame
│   └── summary.json          # headline numbers
├── assets/
│   ├── demo.gif
│   ├── frames/               # sample output frames
│   └── graphs/               # analysis graphs
├── docs/                     # dataset, methodology, related work, results
├── requirements.txt
├── CITATION.cff
├── CHANGELOG.md
└── LICENSE
```

## ⚠️ Limitations & 🗺️ Roadmap

**Limitations**
- Training metrics (mAP, PR curve, confusion matrix) were not saved in the uploaded notebook.
- The output analysis has no ground truth, so it cannot count plates that were missed entirely or false boxes.
- The model was trained for only 10 epochs at 416 px. Small, distant plates get low confidence or are missed.

**Roadmap**
- [ ] Retrain for 50+ epochs at 640 px and report mAP50 / mAP50-95 on the test split
- [ ] ByteTrack tracking to remove flicker and give each plate an ID
- [ ] OCR (EasyOCR / PaddleOCR) on high-confidence crops, with a large zoomed plate view in the video
- [ ] Vote on the OCR text across frames for each tracked plate
- [ ] Bangla plate support (see my [YOLOv9 Bangla license plate project](https://github.com/feroz-afm/Bangla-License-Plate-Detection-using-YOLOv9))

## 📖 References
1. R. Laroca et al., "A Robust Real-Time Automatic License Plate Recognition Based on the YOLO Detector," *IJCNN 2018*. [arXiv:1802.09567](https://arxiv.org/abs/1802.09567)
2. S. M. Silva and C. R. Jung, "License Plate Detection and Recognition in Unconstrained Scenarios," *ECCV 2018*.
3. Z. Xu et al., "Towards End-to-End License Plate Detection and Recognition: A Large Dataset and Baseline," *ECCV 2018*.
4. H. Moussaoui, N. El Akkad and M. Benslimane, "Enhancing automated vehicle identification by integrating YOLO v8 and OCR techniques for high-precision license plate detection and recognition," *Scientific Reports* 14, 14389, 2024. [doi:10.1038/s41598-024-65272-1](https://doi.org/10.1038/s41598-024-65272-1)
5. A. Amin, R. Mumtaz, M. J. Bashir and S. M. H. Zaidi, "Next-Generation License Plate Detection and Recognition System using YOLOv8," 2025. [arXiv:2512.16826](https://arxiv.org/abs/2512.16826)
6. "Efficient License Plate Recognition via Pseudo-Labeled Supervision with Grounding DINO and YOLOv8," 2025. [arXiv:2510.25032](https://arxiv.org/abs/2510.25032)
7. G. Jocher et al., Ultralytics YOLOv8. [github.com/ultralytics/ultralytics](https://github.com/ultralytics/ultralytics)

## 👤 Author
**Md Feroz Ahmed** · AI Engineer & Researcher · CSE, Pundra University of Science & Technology
[GitHub](https://github.com/feroz-afm) · [Kaggle](https://www.kaggle.com/ferozahmedds) · [Portfolio](https://feroz-portfolio-h82y.vercel.app)

Released under the [Apache License 2.0](LICENSE). ⭐ Star the repo if it helped you!
