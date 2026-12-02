"""Fine-tune YOLOv8 on the custom license plate dataset.

Usage:
    python src/prepare_data.py --dataset "<dataset folder>" --out data_fixed.yaml
    python src/train.py --data data_fixed.yaml
    python src/train.py --data data_fixed.yaml --epochs 50 --imgsz 640     # recommended longer run

Ultralytics saves weights and training graphs (results.png, PR_curve.png, confusion_matrix.png, ...)
in runs/license_plate_training/yolov8m_license_plate/.
"""
import argparse

import yaml
from ultralytics import YOLO


def main():
    cfg = yaml.safe_load(open("configs/train.yaml"))
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--model", default=cfg["model"])
    ap.add_argument("--epochs", type=int, default=cfg["epochs"])
    ap.add_argument("--imgsz", type=int, default=cfg["imgsz"])
    ap.add_argument("--batch", type=int, default=cfg["batch"])
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    model = YOLO(args.model)
    model.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz, batch=args.batch, device=args.device,
                project=cfg["project"], name=cfg["name"], exist_ok=True, plots=True)
    metrics = model.val(data=args.data, split="test" if "test" in yaml.safe_load(open(args.data)) else "val")
    print(f"mAP50={metrics.box.map50:.3f}  mAP50-95={metrics.box.map:.3f}  "
          f"P={metrics.box.mp:.3f}  R={metrics.box.mr:.3f}")


if __name__ == "__main__":
    main()
