"""Rewrite the Roboflow data.yaml with absolute split paths.

Roboflow exports use relative paths such as ../train/images, which break when the dataset is
mounted read-only (for example on Kaggle). This writes a fixed copy that points to the real folders.

Usage:
    python src/prepare_data.py --dataset "path/to/License Plate Detection.v1-...yolov8" --out data_fixed.yaml
"""
import argparse
from pathlib import Path

import yaml


def fix_data_yaml(dataset_dir, out_path):
    dataset_dir = Path(dataset_dir)
    with open(dataset_dir / "data.yaml") as f:
        data = yaml.safe_load(f)
    data["train"] = str(dataset_dir / "train" / "images")
    data["val"] = str(dataset_dir / "valid" / "images")
    if (dataset_dir / "test" / "images").exists():
        data["test"] = str(dataset_dir / "test" / "images")
    with open(out_path, "w") as f:
        yaml.dump(data, f)
    return data


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, help="folder that contains data.yaml, train/, valid/ (and test/)")
    ap.add_argument("--out", default="data_fixed.yaml")
    args = ap.parse_args()
    data = fix_data_yaml(args.dataset, args.out)
    print(f"Saved {args.out}: classes={data.get('names')}")
