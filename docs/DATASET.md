# Dataset

The dataset was built from scratch for this project with **Roboflow**.

| Step | What was done |
|---|---|
| 1. Collect | Road and traffic images that contain vehicle license plates |
| 2. Annotate | One bounding box drawn around every visible plate in Roboflow |
| 3. Organise | The images split into `train/`, `valid/` and `test/` sets |
| 4. Export | Exported in **YOLOv8 format**: one `.txt` per image with `class cx cy w h`, normalised 0–1 |

- **Roboflow export:** `License Plate Detection.v1-license-plate-detection-yolo26-v1.yolov8`
- **Kaggle dataset:** [`ferozahmedds/license-plate-detection-yolo26`](https://www.kaggle.com/datasets/ferozahmedds/license-plate-detection-yolo26)
- **Classes:** 1, `license-plate`
- **Test video:** `License Plate Detection Test.mp4`, a 60 s highway clip at 1920×1080 and 30 FPS, not used for training

## Folder layout
```
License Plate Detection.v1-.../
├── data.yaml
├── train/  images/  labels/
├── valid/  images/  labels/
└── test/   images/  labels/
```

## Label example
```
0 0.512 0.734 0.061 0.032
```
This line means class 0 (`license-plate`), with the box centre at 51.2 % of the width and 73.4 % of the
height. The box is 6.1 % of the image wide and 3.2 % tall.

## Why fix `data.yaml`?
Roboflow writes relative paths such as `../train/images`. On Kaggle the dataset is mounted read-only,
and those paths do not resolve. `src/prepare_data.py` writes a new `data_fixed.yaml` with absolute paths.
