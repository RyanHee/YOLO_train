# User Guide: COCO Subset to Custom YOLO Detection Training

This guide shows how to:

1. convert a subset of COCO into YOLO format with [convert_coco_to_yolo.py](/E:/COCO_proc/convert_coco_to_yolo.py)
2. combine it with a custom YOLO dataset with [combine_yolo_datasets.py](/E:/COCO_proc/combine_yolo_datasets.py)
3. train an object detection model with [train_yolo_detect.py](/E:/COCO_proc/train_yolo_detect.py)

This workflow is for `detect` only.

## Before I Start

I need:

- a Python environment that can run `ultralytics`
- a local COCO dataset with the usual layout:
  `images/train2017`, `images/val2017`, `annotations/instances_train2017.json`, `annotations/instances_val2017.json`
- my custom dataset already in YOLO detection format with a valid `dataset.yaml`

The COCO location is read from [cfg.json](/E:/COCO_proc/cfg.json), so I should check that first.

Example:

```json
{
  "COCO_DATASET_DIR": "E:\\COCO",
  "COCO_YOLO_DATASET_DIR": "E:\\COCO_YOLO",
  "SPLITS": ["train2017", "val2017"]
}
```

## Step 1: Convert a COCO Subset to YOLO

If I want a smaller COCO dataset instead of the full dataset, I can cap how many images are kept per class.

Example:

```powershell
python convert_coco_to_yolo.py --task detect --output-dir E:\COCO_YOLO_subset --n-train-imgs-per-class 200 --n-val-imgs-per-class 50
```

What this does:

- reads COCO from `cfg.json`
- converts COCO detection annotations into YOLO `.txt` labels
- copies only the selected images into the output dataset
- writes `dataset.yaml` in the output directory

Expected output layout:

```text
E:\COCO_YOLO_subset
|-- dataset.yaml
|-- images
|   |-- train2017
|   `-- val2017
`-- labels
    |-- train2017
    `-- val2017
```

Notes:

- the image limit is per class, not a global dataset size
- one image can satisfy multiple classes, so the final image count is not simply `num_classes x limit`
- for detection, use `--task detect`

## Step 2: Prepare the Combined Dataset Config

The combine script expects every input dataset to already be a YOLO dataset with its own `dataset.yaml`.

I usually put the larger or more stable dataset first, because:

- class order starts from the first dataset
- new classes from later datasets are appended
- later datasets are more likely to need remapped proxy labels if class ids change

Create a JSON config, for example [data/combine_yolo_config.my_project.json](/E:/COCO_proc/data/combine_yolo_config.my_project.json):

```json
{
  "output_dir": "E:/COCO_proc/data/combined_yolo_customer",
  "datasets": [
    {
      "name": "coco_subset",
      "yaml": "E:/COCO_YOLO_subset/dataset.yaml"
    },
    {
      "name": "customer",
      "yaml": "E:/CUSTOMER_DS/dataset.yaml",
      "rename": {
        "aeroplane": "airplane",
        "tv": "tvmonitor"
      }
    }
  ]
}
```

Use `rename` when my custom dataset uses a different class name for the same object. If a class name is not renamed and does not already exist, it becomes a new class in the merged dataset.

## Step 3: Combine the COCO Subset and My Custom Dataset

Run:

```powershell
python combine_yolo_datasets.py data\combine_yolo_config.my_project.json --clean
```

What this does:

- writes a merged `dataset.yaml`
- writes `train.txt` and `val.txt`
- reuses original paths when possible
- creates proxy labels or linked images only when class remapping is needed

Expected output:

```text
E:\COCO_proc\data\combined_yolo_customer
|-- dataset.yaml
|-- train.txt
|-- val.txt
`-- merge_summary.json
```

`--clean` removes previously generated files in `output_dir` before rebuilding.

## Step 4: Create a Training Config

The training script reads a JSON config. The easiest starting point is to copy [data/train_detect_finetune_small.json](/E:/COCO_proc/data/train_detect_finetune_small.json) and edit it for my dataset.

Example: [data/train_detect_customer.json](/E:/COCO_proc/data/train_detect_customer.json)

```json
{
  "model_fpath": "../models/yolo26n.pt",
  "dataset_fpath": "combined_yolo_customer/dataset.yaml",
  "epochs": 80,
  "imgsz": 640,
  "batch": -1,
  "device": "cuda:0",
  "workers": 8,
  "project": "runs/detect",
  "name": "customer_ft",
  "cache": "disk",
  "patience": 20,
  "pretrained": true,
  "resume": false,
  "close_mosaic": 5,
  "freeze": null,
  "optimizer": "AdamW",
  "lr0": 0.001,
  "lrf": 0.01,
  "weight_decay": 0.0005,
  "cos_lr": false,
  "amp": true
}
```

Important path rule:

- paths in the training JSON are resolved relative to the JSON file itself
- because this config lives in `data/`, `combined_yolo_customer/dataset.yaml` points to `E:\COCO_proc\data\combined_yolo_customer\dataset.yaml`

Fine-tuning vs scratch:

- fine-tuning: use a pretrained `.pt` model and set `"pretrained": true`
- scratch training: use a model `.yaml` architecture file and set `"pretrained": false`

## Step 5: Train the Detection Model

Run:

```powershell
python train_yolo_detect.py data\train_detect_customer.json
```

The script prints:

- the config path
- model path
- dataset path
- run project and run name

Training artifacts are saved under the configured `project` and `name`, usually under `runs/detect/...`.

The most important outputs are usually:

- `best.pt`
- `last.pt`
- training curves and metrics saved by Ultralytics

## Optional Checks

Inspect labels before training:

```powershell
python show_yolo_bboxes.py E:\COCO_YOLO_subset\images\train2017 E:\COCO_YOLO_subset\labels\train2017
```

Validate a trained model after training:

```powershell
python validate_yolo_model.py --model-fpath runs\detect\customer_ft\weights\best.pt --dataset-fpath E:\COCO_proc\data\combined_yolo_customer\dataset.yaml
```

## Practical Recommendations

- start with a small COCO subset first to verify the pipeline
- keep class names consistent across datasets whenever possible
- use `rename` only for true synonyms, not for different objects
- check merged labels before long training runs
- start with fine-tuning from a pretrained `.pt` model unless I have a strong reason to train from scratch

## Minimal End-to-End Example

```powershell
python convert_coco_to_yolo.py --task detect --output-dir E:\COCO_YOLO_subset --n-train-imgs-per-class 200 --n-val-imgs-per-class 50
python combine_yolo_datasets.py data\combine_yolo_config.my_project.json --clean
python train_yolo_detect.py data\train_detect_customer.json
```
