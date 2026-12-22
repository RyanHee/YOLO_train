# Training instructions

Training requirements:
- Use one model per customer
- Include the COCO dataset to support generalization

## Prepare a COCO subset

Select a COCO subset (200 training and 50 validation images per class) and convert it to YOLO format

**Perform this step only once**

Purpose:
- Include original COCO images in training to maintain generalization
- Use a subset instead of the full dataset to accelerate training

```
python convert_coco_to_yolo.py --task detect --output-dir c:\Projects\COCO_YOLO_200 --n-train-imgs-per-class 200 --n-val-imgs-per-class 50
```

Arguments:
- --output-dir: Output directory


---

## Combine datasets for training

Combine one or more custom datasets with the COCO YOLO dataset for joint training

Command
```
python combine_yolo_datasets.py data\combine_yolo_ds_cfg.json --clean
```

combine_yolo_ds_cfg.json settings
```
{
  "output_dir": "C:/Projects/combined_yolo_ds_1",  # Output dataset directory
  "datasets": [ # Datasets to combine
    { # The first must be the COCO dataset in YOLO format
      "name": "coco",
      "yaml": "C:/Projects/COCO_YOLO_200/dataset.yaml"
    },
    { # Subsequent entries are custom datasets
      "name": "train_other",
      "yaml": "C:/Projects/trains/train_other/dataset.yaml",
      "rename": { # Configure label renaming here if needed (mask -> face mask)
        "mask": "face mask"
      },
	  "overlap_classes": ["person","dining table"], # List class names shared with COCO
	  "new_classes": ["hat", "mask", "apron", "bk_logo"], # List new classes absent from COCO
	  "description": "new_classes are classes not in COCO; overlap_classes are classes in COCO"
    },
    { # Second custom dataset
      "name": "train_pedestrain2",
      "yaml": "C:/Projects/trains/train_pedestrain2/dataset.yaml",
	  "overlap_classes": ["person"] # This dataset has one class, already present in COCO
    }
  ]
}
```

---

## Training

Command:
```
python train_yolo_detect.py data\train_detect_customer.json
```

train_detect_customer.json contains the training parameters
```
{
  "model_fpath": "../models/yolo26n.pt",                    # Initial model type
  "dataset_fpath": "../../combined_yolo_ds_1/dataset.yaml", # Combined dataset
  "epochs": 80,
  "imgsz": 640,
  "batch": -1,
  "device": "cuda:0",
  "workers": 8,
  "project": "./",                                          # Output model directory, runs/detect/fdt_small_2k_i ...
  "name": "ft_small_2k",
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

---

## Validation

```
python validate_yolo_model.py runs\detect\ft_small_2k\weights\best.pt C:\Projects\combined_yolo_ds_1\dataset.yaml --imgsz 640 --batch 16 --device cuda:0 --split val
```

Notes:
- The first two arguments are the trained model path and dataset path

---

## Inspect predictions visually

```
python quick_try_detect_pred.py --model-fpath runs\detect\ft_small_2k\weights\best.pt --image-dir-path C:\Projects\trains\train_pedestrain\datasets\images\val
```
