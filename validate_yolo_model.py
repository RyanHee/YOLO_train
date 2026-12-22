#!/usr/bin/env python3
# -*- coding: utf-8 -*-

from __future__ import annotations

"""Validate a YOLO model on a dataset YAML file."""

"""
example output:
yolo26n.pt val dataset.yaml --imgsz 640 --batch 16 --device cuda:0
val: New cache created: E:\\COCO_YOLO\\labels\\val2017.cache
                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95):
                   all        300       1524      0.646      0.505      0.557      0.433
                person         10         32      0.393      0.875      0.677      0.525
               bicycle         10         19      0.583      0.368      0.459      0.292
                   car         10         34      0.451      0.529        0.5      0.321
            motorcycle         10         22      0.676      0.571      0.689      0.561
              airplane         10         14      0.718      0.714      0.805      0.652
                   bus         10         27       0.96      0.556      0.661      0.446
                 train         10         12      0.966       0.75      0.782      0.582
                 truck         10         19      0.399       0.28      0.377       0.27
                  boat         10         52      0.637      0.236      0.325      0.153
         traffic light         10         34      0.543      0.353      0.371      0.207
          fire hydrant         10         11      0.987      0.727       0.86      0.654
             stop sign         10         11      0.742      0.364      0.539       0.46
         parking meter         10         27      0.813      0.484      0.659      0.496
                 bench         10         23      0.706      0.261      0.313      0.248
                  bird         10         33      0.743      0.273      0.309       0.24
                   cat         10         11      0.703          1      0.968      0.916
                   dog         10         17      0.724      0.941      0.918      0.798
                 horse         10         24      0.838        0.5      0.698      0.564
                 sheep         10         58      0.627      0.655      0.695      0.465
                   cow         10         42       0.51      0.548      0.597      0.404
              elephant         10         31      0.847      0.871      0.935      0.702
                  bear         10         13      0.808      0.923      0.957      0.834
                 zebra         10         22      0.754      0.836      0.901      0.733
               giraffe         10         20      0.888        0.7      0.813      0.687
              backpack          4          4      0.428        0.5      0.414      0.314
              umbrella         10         13      0.782       0.28      0.308      0.281
               handbag          5          5      0.412        0.2      0.202      0.179
                   tie          3          4          1          0      0.475      0.328
              suitcase         10         17      0.515      0.471      0.515       0.48
               frisbee          9         12      0.551      0.667      0.691       0.52
             snowboard          1          1      0.914          1      0.995      0.398
           sports ball          5          7      0.826      0.571      0.683      0.622
                  kite          8         22      0.462      0.682      0.666      0.505
          baseball bat          1          1          1          0          0          0
        baseball glove          1          1          1          0          0          0
            skateboard          3          4          1      0.712      0.755      0.692
             surfboard          5         22          1       0.43      0.528      0.439
         tennis racket          1          1      0.643          1      0.995      0.895
                bottle         10         14      0.259      0.286      0.211      0.148
            wine glass          4          4      0.428        0.5      0.515      0.462
                   cup         10         23      0.249      0.217      0.247      0.156
                  fork         10         10      0.753        0.6      0.656      0.605
                 knife         10         25      0.478       0.16      0.199      0.124
                 spoon         10         15      0.232      0.142      0.105     0.0791
                  bowl         10         21      0.253      0.238      0.228      0.165
                banana         10         26      0.487        0.5      0.527      0.343
                 apple         10         32      0.553      0.375      0.436      0.312
              sandwich         10         20      0.736        0.8      0.818      0.712
                orange         10         37      0.403      0.189      0.271      0.193
              broccoli         10         35      0.691      0.486      0.661      0.374
                carrot         10         36      0.441      0.657      0.562      0.413
               hot dog          9         10        0.4        0.3      0.518      0.403
                 pizza         10         14      0.472      0.786      0.609      0.562
                 donut         10         71       0.65        0.6      0.649       0.53
                  cake         10         17       0.35      0.412      0.411      0.354
                 chair         10         26      0.551      0.423      0.425      0.298
                 couch          8          9      0.652      0.627      0.752      0.495
          potted plant         10         29      0.295      0.103      0.129     0.0871
                   bed         10         12      0.512      0.833      0.758      0.625
          dining table         10         13      0.113      0.308      0.275       0.24
                toilet         10         11      0.785          1      0.981      0.913
                    tv         10         18       0.72      0.667      0.802      0.619
                laptop         10         11      0.748      0.818      0.811      0.744
                 mouse         10         12      0.492        0.5       0.58      0.514
                remote          9         11      0.737      0.364      0.437      0.409
              keyboard         10         14      0.528      0.429      0.553      0.382
            cell phone         10         14      0.443      0.429      0.412      0.287
             microwave         10         11      0.836      0.818      0.854      0.653
                  oven         10         16      0.501      0.438      0.472       0.35
               toaster          8          9          1      0.402      0.827      0.562
                  sink         10         10      0.489        0.5      0.481       0.38
          refrigerator         10         15      0.933      0.933      0.973      0.873
                  book         10         71      0.498      0.155       0.27      0.142
                 clock         10         11      0.727      0.545      0.583      0.446
                  vase         10         23      0.591      0.739       0.64      0.463
              scissors         10         14          1          0      0.118     0.0917
            teddy bear         10         16      0.504      0.438      0.553      0.426
            hair drier          9         11          1          0     0.0732      0.022
            toothbrush          4          5          1      0.377      0.562      0.409
Speed: 7.7ms preprocess, 11.3ms inference, 0.0ms loss, 1.2ms postprocess per image
Results saved to E:\\COCO_proc\\runs\\detect\\val
Validation finished.
mAP50-95: 0.433324
mAP50:    0.556673
mAP75:    0.461425
Precision:0.646004
Recall:   0.505330
Speed (ms/image):
  preprocess: 7.670373
  inference: 11.341137
  loss: 0.001369
  postprocess: 1.150139
Artifacts: E:\\COCO_proc\\runs\\detect\\val
"""



import argparse
import os
from pathlib import Path

import zutils

CONFIG_PATH = Path(__file__).with_name("cfg.json")

COCO_DATASET_DIR, COCO_YOLO_DATASET_DIR, SPLITS = zutils.load_config(CONFIG_PATH)

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate a YOLO model with Ultralytics."
    )
    parser.add_argument(
        "model_fpath",
        type=Path,
        help="Path to the YOLO model file, for example yolo11n.pt.",
    )
    parser.add_argument(
        "dataset_fpath",
        type=Path,
        help="Path to the dataset YAML file.",
    )
    parser.add_argument(
        "--split",
        default="val",
        help="Dataset split to validate. Default: val.",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Inference image size. Default: 640.",
    )
    parser.add_argument(
        "--batch",
        type=int,
        default=16,
        help="Validation batch size. Default: 16.",
    )
    parser.add_argument(
        "--device",
        default=None,
        help="Device passed to Ultralytics, for example cpu, 0, or 0,1.",
    )
    return parser.parse_args()


def validate_paths(model_fpath: Path, dataset_fpath: Path) -> tuple[Path, Path]:
    model_fpath = model_fpath.resolve()
    dataset_fpath = dataset_fpath.resolve()

    if not model_fpath.exists():
        raise FileNotFoundError(f"Model file not found: {model_fpath}")
    if not dataset_fpath.exists():
        raise FileNotFoundError(f"Dataset YAML file not found: {dataset_fpath}")

    return model_fpath, dataset_fpath


def metric_value(value: object) -> str:
    if value is None:
        return "n/a"
    if isinstance(value, (int, float)):
        return f"{value:.6f}"
    return str(value)


def print_metrics(results: object) -> None:
    box_metrics = getattr(results, "box", None)
    speed = getattr(results, "speed", None)

    print("Validation finished.")
    if box_metrics is not None:
        print(f"mAP50-95: {metric_value(getattr(box_metrics, 'map', None))}")
        print(f"mAP50:    {metric_value(getattr(box_metrics, 'map50', None))}")
        print(f"mAP75:    {metric_value(getattr(box_metrics, 'map75', None))}")
        print(f"Precision:{metric_value(getattr(box_metrics, 'mp', None))}")
        print(f"Recall:   {metric_value(getattr(box_metrics, 'mr', None))}")

    if isinstance(speed, dict) and speed:
        print("Speed (ms/image):")
        for key, value in speed.items():
            print(f"  {key}: {metric_value(value)}")

    save_dir = getattr(results, "save_dir", None)
    if save_dir:
        print(f"Artifacts: {save_dir}")


def main(iparams=None) -> None:
    if iparams is None:
        args = parse_args()
        model_fpath = args.model_fpath
        dataset_fpath = args.dataset_fpath
        split = args.split
        imgsz = args.imgsz
        batch = args.batch
        device = args.device
    else:
        model_fpath = Path(iparams["model_fpath"]) if "model_fpath" in iparams else iparams.get("model_fpath")
        dataset_fpath = Path(iparams["dataset_fpath"]) if "dataset_fpath" in iparams else iparams.get("dataset_fpath")
        split = iparams.get("split", "val")
        imgsz = iparams.get("imgsz", 640)
        batch = iparams.get("batch", 16)
        device = iparams.get("device")

    model_fpath, dataset_fpath = validate_paths(model_fpath, dataset_fpath)

    from ultralytics import YOLO

    model = YOLO(str(model_fpath))
    results = model.val(
        data=str(dataset_fpath),
        split=split,
        imgsz=imgsz,
        batch=batch,
        device=device,
    )
    print_metrics(results)


dft_iparams = {
    # 'model_fpath': 'models\\yolo26n.pt', 
    'model_fpath': 'models\\yolo26n_finetune_indoor_20260315.pt', 
    "dataset_fpath": os.path.join(COCO_YOLO_DATASET_DIR,'dataset.yaml'),
    "imgsz": 640,
    "batch": 16,
    "device": "cuda:0", # cpu, cuda:0, 
    "split": "val",
}

if __name__ == "__main__":
    # main(iparams=dft_iparams)
    main()


