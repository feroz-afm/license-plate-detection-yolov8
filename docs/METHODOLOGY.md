# Methodology

```mermaid
flowchart LR
    A[Collect images] --> B[Annotate plates<br/>Roboflow]
    B --> C[Export YOLOv8 format<br/>train / valid / test]
    C --> D[Fix data.yaml paths]
    D --> E[Fine-tune YOLOv8m<br/>COCO weights]
    E --> F[best.pt]
    F --> G[Frame-by-frame<br/>inference on video]
    G --> H[Custom boxes + labels]
    H --> I[H.264 output video]
    I --> J[Output analysis<br/>+ graphs]
```

## 1. Model: YOLOv8m
- YOLOv8 is a one-stage, anchor-free detector from Ultralytics.
- The **medium (m)** size is a balance between accuracy and speed on a free Kaggle GPU.
- Training starts from **COCO-pretrained** weights (`yolov8m.pt`), so the model already recognises edges,
  text-like textures and vehicles. It only needs to learn the new `license-plate` class (transfer learning).

## 2. Training setup

| Setting | Value | Why |
|---|---|---|
| Base weights | `yolov8m.pt` (COCO) | Transfer learning works with a small custom dataset |
| Epochs | 10 | A quick first version to check the full pipeline end to end |
| Image size | 416 | Faster training. Note that small, distant plates lose detail at this size (see Results) |
| Batch | 16 | Fits in T4 memory at 416 px |
| Optimizer / LR | Ultralytics `auto` | Default schedule with warm-up |
| Augmentation | Ultralytics defaults | Mosaic, HSV jitter, flips, scaling |
| Hardware | Kaggle, NVIDIA Tesla T4 | Free GPU |

## 3. Inference on video
- Every frame of the test video is passed to `model.predict(conf=0.25)`.
- For each detection, a **yellow box** is drawn, along with a filled label `license-plate 0.87` in black text.
  This style is easy to read on both dark and bright cars (see `src/draw.py`).
- Frames are written with OpenCV (`mp4v`), then converted with ffmpeg to **H.264 / yuv420p / faststart**,
  so the video plays in browsers and notebooks.

## 4. Output analysis
- The notebook did not keep the training metric files, so the result was measured directly on the output video.
- `scripts/analyze_output_video.py` finds every drawn box (yellow colour mask, then a filled label band, then a
  hollow box check) and reads the confidence from the label with Tesseract OCR.
- `scripts/make_graphs.py` turns those measurements into the graphs in [RESULTS.md](RESULTS.md).
- **Validation of the analysis:**
  - The lowest confidence read is exactly 0.25, which equals the inference threshold.
  - Sample frames match the labels that are visible in the video.
  - 3,388 of the 3,448 labels (98.3 %) were read successfully.
