#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Train an Ultralytics YOLO object detection model from a JSON config file.

Usage
-----
  python train_yolo_detect.py data/train_detect_finetune_small.json

Config notes
------------
- `model_fpath`
  - Fine-tuning: use a pretrained `.pt` checkpoint such as `models/yolo26n.pt`.
  - True scratch training: use a model architecture `.yaml`, for example
    `C:/Python/Python313/Lib/site-packages/ultralytics/cfg/models/26/yolo26.yaml`.

- `dataset_fpath`
  - Path to the combined dataset YAML you want to train on.

- `epochs`
  - Small fine-tuning job with about 2000 new images: start around 50 to 100.
  - Larger retraining job: start around 200 to 300 and adjust from validation curves.

- `batch`
  - Integer like `8` or `16` for a fixed batch size.
  - `-1` for Ultralytics auto-batch at about 60% GPU memory usage.
  - `0.70` for auto-batch at about 70% GPU memory usage.

- `pretrained`
  - `true` when fine-tuning from existing pretrained weights.
  - `false` for true scratch training.

- `freeze`
  - Usually keep `null` first.
  - For small-data fine-tuning, only test values like `10` if validation overfits early
    and the new data is still visually close to COCO.
  - For scratch training, keep this `null`.

- `optimizer`
  - Fine-tuning on small data: `AdamW` is a reasonable starting point.
  - Larger retraining or scratch: `auto` is the safest baseline.

- `lr0`
  - Fine-tuning with AdamW/Adam: start around `0.001`.
  - Scratch with SGD-style defaults: start around `0.01`.

- `patience`
  - Small fine-tuning: use something lower like `20`.
  - Long retraining runs: use something higher like `50`.

- `close_mosaic`
  - Short fine-tuning: around `5`.
  - Longer runs: around `10`.

- `cache`
  - `disk` is a practical default.
  - `ram` is faster if you have enough memory.
  - `false` disables caching.

- `amp`
  - Usually leave `true` on modern CUDA GPUs unless you are debugging instability.


When training stops
- training stops when validation fitness has not improved for patience epochs
- this is not “detect overfitting” in a strict sense, it is “no validation improvement for N epochs”
- the best checkpoint is automatically saved as best.pt
- the latest checkpoint is always saved as last.pt

"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


DEFAULT_CONFIG_PATH = Path("data/train_detect_finetune_small.json")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train an Ultralytics YOLO object detection model from a JSON config file."
    )
    parser.add_argument(
        "config_fpath",
        type=Path,
        nargs="?",
        default=DEFAULT_CONFIG_PATH,
        help=f"Path to the training JSON config. Default: {DEFAULT_CONFIG_PATH.as_posix()}",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def parse_batch(value: int | float | str) -> int | float:
    parsed = float(value)
    if parsed.is_integer():
        return int(parsed)
    return parsed


def parse_freeze(value: None | int | list[int] | str) -> None | int | list[int]:
    if value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, list):
        return [int(part) for part in value]
    if isinstance(value, str) and "," in value:
        return [int(part.strip()) for part in value.split(",") if part.strip()]
    return int(value)


def cache_arg(value: bool | str) -> bool | str:
    if value is False:
        return False
    if value is True:
        return True
    if value == "false":
        return False
    if value == "ram":
        return True
    return value


def resolve_path(path_str: str, base_dir: Path) -> Path:
    path = Path(path_str)
    if path.is_absolute():
        return path.resolve()
    return (base_dir / path).resolve()


def build_train_kwargs(config: dict[str, Any], config_dir: Path) -> tuple[Path, Path, dict[str, Any]]:
    required_keys = ("model_fpath", "dataset_fpath")
    missing = [key for key in required_keys if key not in config]
    if missing:
        raise ValueError(f"Training config is missing required keys: {missing}")

    model_fpath = resolve_path(str(config["model_fpath"]), config_dir)
    dataset_fpath = resolve_path(str(config["dataset_fpath"]), config_dir)

    if not model_fpath.exists():
        raise FileNotFoundError(f"Model file not found: {model_fpath}")
    if not dataset_fpath.exists():
        raise FileNotFoundError(f"Dataset YAML file not found: {dataset_fpath}")

    train_kwargs = {
        "data": str(dataset_fpath),
        "epochs": int(config.get("epochs", 100)),
        "imgsz": int(config.get("imgsz", 640)),
        "batch": parse_batch(config.get("batch", 16)),
        "device": config.get("device", "cuda:0"),
        "workers": int(config.get("workers", 8)),
        "project": config.get("project", "runs/detect"),
        "name": config.get("name", "combined_test"),
        "cache": cache_arg(config.get("cache", "disk")),
        "patience": int(config.get("patience", 50)),
        "pretrained": bool(config.get("pretrained", False)),
        "resume": bool(config.get("resume", False)),
        "close_mosaic": int(config.get("close_mosaic", 10)),
        "freeze": parse_freeze(config.get("freeze")),
        "optimizer": config.get("optimizer", "auto"),
        "lr0": float(config.get("lr0", 0.01)),
        "lrf": float(config.get("lrf", 0.01)),
        "weight_decay": float(config.get("weight_decay", 0.0005)),
        "cos_lr": bool(config.get("cos_lr", False)),
        "amp": bool(config.get("amp", True)),
    }
    return model_fpath, dataset_fpath, train_kwargs


def main(config_fpath = None) -> None:
    if config_fpath is None:
        args = parse_args()
        config_fpath = args.config_fpath.resolve()
    else:
        config_fpath = Path(config_fpath).resolve()

    if not config_fpath.exists():
        raise FileNotFoundError(f"Training config file not found: {config_fpath}")

    config = load_json(config_fpath)
    model_fpath, dataset_fpath, train_kwargs = build_train_kwargs(config, config_fpath.parent)

    from ultralytics import YOLO

    print(f"Config:   {config_fpath}")
    print(f"Model:    {model_fpath}")
    print(f"Dataset:  {dataset_fpath}")
    print(f"Project:  {train_kwargs['project']}")
    print(f"Run name: {train_kwargs['name']}")

    model = YOLO(str(model_fpath))
    results = model.train(**train_kwargs)

    save_dir = getattr(results, "save_dir", None)
    if save_dir:
        print(f"Training finished. Artifacts: {save_dir}")
    else:
        print("Training finished.")


if __name__ == "__main__":
    main()
