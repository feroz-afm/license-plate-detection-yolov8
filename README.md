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
