# Notebook

[`yolov8-license-plate-detection.ipynb`](yolov8-license-plate-detection.ipynb) is the original Kaggle notebook
([live version](https://www.kaggle.com/code/ferozahmedds/yolov8-license-plate-detection)).

## Run it on Kaggle
1. Open the notebook on Kaggle and click **Copy & Edit**
2. **Settings → Accelerator → GPU T4**
3. **Add Input → Datasets**, then search for `ferozahmedds/license-plate-detection-yolo26`
4. **Run All**

## Sections
| # | Section | What it does |
|---|---|---|
| 1 | Install Required Libraries | `pip install ultralytics opencv-python` |
| 2 | Import Libraries and Set Dataset Paths | Points to the Roboflow export and the test video |
| 3 | Prepare Fixed YOLO Data Configuration | Rewrites `data.yaml` with absolute paths |
| 4 | Train YOLOv8 License Plate Detection Model | Fine-tunes `yolov8m.pt`: 10 epochs, 416 px, batch 16 |
| 5 | Load and Verify the Trained Model | Checks that `best.pt` exists |
| 6 | Generate Custom License Plate Detection Video | Yellow boxes with confidence labels, frame by frame |
| 7 | Convert and Display Browser-Compatible Output Video | ffmpeg H.264 conversion and preview |

The same steps are available as scripts in [`../src`](../src).
