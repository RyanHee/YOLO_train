# run web for auto label

```
python .\annotator_web\preview_server.py --host 0.0.0.0 --port 8123 --reload
```

---

# COCO Proc

Utilities in this workspace are centered around Ultralytics YOLO data preparation, visualization, validation, and training.

## Main Workflow

1. Convert a COCO-format dataset into YOLO format.
2. Optionally combine multiple YOLO datasets into one unified class space.
3. Inspect labels and quick-test models.
4. Train or validate a detection model with Ultralytics.

User-facing walkthrough:

- [USER_DETECT_WORKFLOW.md](E:\COCO_proc\USER_DETECT_WORKFLOW.md): Step-by-step guide for converting a COCO subset to YOLO, combining it with a custom YOLO dataset, and training a detection model.

## Python Scripts

- [combine_yolo_datasets.py](E:\COCO_proc\combine_yolo_datasets.py): Combines multiple YOLO datasets into one Ultralytics-ready dataset, supports class remapping, writes a unified `dataset.yaml`, and avoids true image duplication by using original paths or proxy links when needed.
- [convert_coco_to_yolo.py](E:\COCO_proc\convert_coco_to_yolo.py): Converts a COCO-format detection dataset into a YOLO directory layout with `images/`, `labels/`, and `dataset.yaml`.
- [quick_try_obb_pred.py](E:\COCO_proc\quick_try_obb_pred.py): Runs an oriented bounding box YOLO model on one image and shows the result in a GUI window.
- [quick_try_pose_pred.py](E:\COCO_proc\quick_try_pose_pred.py): Runs a pose YOLO model on one image and shows the detected keypoints in a GUI window.
- [quick_try_seg_pred.py](E:\COCO_proc\quick_try_seg_pred.py): Runs a segmentation YOLO model on one image and shows the mask result in a GUI window.
- [sample_video_to_images.py](E:\COCO_proc\sample_video_to_images.py): Samples frames from a video at a specified fps and writes images to an output directory, with optional maximum image count.
- [show_yolo_bboxes.py](E:\COCO_proc\show_yolo_bboxes.py): Visualizes YOLO detection labels one bounding box at a time to help inspect annotation quality.
- [train_yolo_detect.py](E:\COCO_proc\train_yolo_detect.py): Trains an Ultralytics object detection model from a JSON config file. Includes guidance for fine-tuning, freezing, and scratch training.
- [train_yolo_seg.py](E:\COCO_proc\train_yolo_seg.py): Trains an Ultralytics segmentation model from a JSON config file.
- [train_yolo_pose.py](E:\COCO_proc\train_yolo_pose.py): Trains an Ultralytics pose model from a JSON config file.
- [validate_yolo_model.py](E:\COCO_proc\validate_yolo_model.py): Runs Ultralytics validation on a dataset YAML and prints detection metrics such as mAP, precision, and recall.
- [YOLOE_grounding_to_yolo.py](E:\COCO_proc\YOLOE_grounding_to_yolo.py): Uses YOLOE visual prompts from a reference image to detect the same object categories in other images and exports YOLO labels, prediction JSON, and visualization images.
- [volcengine_grounding_to_yolo.py](E:\COCO_proc\volcengine_grounding_to_yolo.py): Calls a Volcengine Ark multimodal grounding-capable model on an image or sampled video frames, writes YOLO labels, stores raw model responses, and can preview boxes in a GUI viewer.
- [zutils.py](E:\COCO_proc\zutils.py): Small shared helpers for loading local JSON config values such as dataset paths and split names.

## Config and Data Files

- [cfg.json](E:\COCO_proc\cfg.json): Local path config used by some scripts, including the COCO source directory and the YOLO output directory.
- [data/combine_yolo_config.example.json](E:\COCO_proc\data\combine_yolo_config.example.json): Example config for merging multiple YOLO datasets into one combined dataset.
- [data/train_detect_finetune_small.json](E:\COCO_proc\data\train_detect_finetune_small.json): Example training config for small-data fine-tuning from pretrained weights.
- [data/train_detect_finetune_small_freeze10.json](E:\COCO_proc\data\train_detect_finetune_small_freeze10.json): Example fine-tuning config that freezes the first 10 layers for comparison.
- [data/train_detect_scratch_large.json](E:\COCO_proc\data\train_detect_scratch_large.json): Example training config for a larger scratch-training run.
- [data/train_detect_retrain_large_pretrained.json](E:\COCO_proc\data\train_detect_retrain_large_pretrained.json): Example training config for a larger retraining run that still starts from pretrained weights.
- [data/train_seg_finetune_small.json](E:\COCO_proc\data\train_seg_finetune_small.json): Example segmentation fine-tuning config.
- [data/train_seg_scratch_large.json](E:\COCO_proc\data\train_seg_scratch_large.json): Example segmentation scratch-training config.
- [data/train_pose_finetune_small.json](E:\COCO_proc\data\train_pose_finetune_small.json): Example pose fine-tuning config.
- [data/train_pose_scratch_large.json](E:\COCO_proc\data\train_pose_scratch_large.json): Example pose scratch-training config.

## Typical Commands

Convert COCO to YOLO:

```powershell
python convert_coco_to_yolo.py
```

Combine datasets:

```powershell
python combine_yolo_datasets.py data\combine_yolo_config.example.json --clean
```

Train detection model from JSON config:

```powershell
python train_yolo_detect.py data\train_detect_finetune_small.json
```

Validate a trained model:

```powershell
python validate_yolo_model.py
```

Ground an image or video with Volcengine Ark and export YOLO labels:

```powershell
python volcengine_grounding_to_yolo.py seed.json path\to\input.mp4 --sample-fps 1 --output-dir runs\grounding_demo --prompt "Mark all helmets" --object-id helmet --show
```

Use YOLOE visual prompts from a reference image and export YOLO labels:

```powershell
python YOLOE_grounding_to_yolo.py --model-fpath yoloe-11s-seg.pt --refer-image data\ref.jpg --visual-prompts-fpath data\visual_prompts.json --input-path data\target_images --output-dir runs\yoloe_grounding --recursive --show
```

Example `visual_prompts.json`:

```json
{
  "bboxes": [[120, 180, 300, 420]],
  "cls": [0],
  "labels": ["target_object"]
}
```

Or pass a JSON config file that contains the script args:

```powershell
python YOLOE_grounding_to_yolo.py data\yoloe_grounding_cfg.json
```

Sample frames from a video:

```powershell
python sample_video_to_images.py path\to\video.mp4 output\sampled_frames --fps 0.1 --max-n-imgs 100
```
