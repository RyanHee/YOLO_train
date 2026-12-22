# -*- coding: utf-8 -*-
import sys,os,json
from pathlib import Path

def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_config(path: Path) -> tuple[Path, Path, tuple[str, ...]]:
    config = load_json(path)
    return (
        Path(config["COCO_DATASET_DIR"]),
        Path(config["COCO_YOLO_DATASET_DIR"]),
        tuple(config["SPLITS"]),
    )
