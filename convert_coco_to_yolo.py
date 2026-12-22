#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Convert a COCO dataset into a YOLO dataset layout.

Supported tasks:
- detect: COCO instances -> YOLO detection labels
- seg: COCO instances -> YOLO segmentation labels
- pose: COCO person keypoints -> YOLO pose labels

Notes:
- Original COCO does not provide OBB annotations, so `obb` is not supported here.
- Optional per-class caps can be applied independently to train and val splits.
"""

from __future__ import annotations

import argparse
import json
import shutil
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import DefaultDict, Iterable

import numpy as np
from ultralytics.data.converter import merge_multi_segment

import zutils

CONFIG_PATH = Path(__file__).with_name("cfg.json")

COCO_DATASET_DIR, COCO_YOLO_DATASET_DIR, SPLITS = zutils.load_config(CONFIG_PATH)

POSE_KPT_SHAPE = [17, 3]
POSE_FLIP_IDX = [0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15]
POSE_KPT_NAMES = [
    "nose",
    "left_eye",
    "right_eye",
    "left_ear",
    "right_ear",
    "left_shoulder",
    "right_shoulder",
    "left_elbow",
    "right_elbow",
    "left_wrist",
    "right_wrist",
    "left_hip",
    "right_hip",
    "left_knee",
    "right_knee",
    "left_ankle",
    "right_ankle",
]


@dataclass(frozen=True)
class ImageRecord:
    id: int
    file_name: str
    width: int
    height: int


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert COCO annotations and images into YOLO format."
    )
    parser.add_argument(
        "--task",
        choices=("detect", "seg", "pose", "obb"),
        default="detect",
        help=(
            "Task type. `detect`, `seg`, and `pose` are supported from original COCO. "
            "`obb` is rejected because vanilla COCO has no rotated-box labels. Default: detect."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Output YOLO dataset directory. Default: derived from task and cfg.json.",
    )
    parser.add_argument(
        "--n-train-imgs-per-class",
        type=positive_int,
        default=None,
        help="Convert at most this many train images per class. Default: all.",
    )
    parser.add_argument(
        "--n-val-imgs-per-class",
        type=positive_int,
        default=None,
        help="Convert at most this many val images per class. Default: all.",
    )
    parser.add_argument(
        "--n-train-negative-images-for-pose",
        type=non_negative_int,
        default=0,
        help=(
            "For `pose` only, also keep up to this many train images that contain no valid pose labels "
            "and write empty label files. Default: 0."
        ),
    )
    parser.add_argument(
        "--n-val-negative-images-for-pose",
        type=non_negative_int,
        default=0,
        help=(
            "For `pose` only, also keep up to this many val images that contain no valid pose labels "
            "and write empty label files. Default: 0."
        ),
    )
    return parser.parse_args()


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("Value must be a positive integer.")
    return parsed


def non_negative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("Value must be a non-negative integer.")
    return parsed


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def default_output_dir(task: str) -> Path:
    if task == "detect":
        return COCO_YOLO_DATASET_DIR
    return COCO_YOLO_DATASET_DIR.with_name(f"{COCO_YOLO_DATASET_DIR.name}_{task}")


def annotation_path_for_task(dataset_dir: Path, split: str, task: str) -> Path:
    if task in {"detect", "seg"}:
        return dataset_dir / "annotations" / f"instances_{split}.json"
    if task == "pose":
        return dataset_dir / "annotations" / f"person_keypoints_{split}.json"
    if task == "obb":
        raise NotImplementedError("Original COCO does not contain OBB annotations.")
    raise ValueError(f"Unsupported task: {task}")


def build_category_mapping(*datasets: dict) -> tuple[dict[int, int], list[str]]:
    categories: dict[int, str] = {}
    for dataset in datasets:
        for category in dataset["categories"]:
            existing = categories.get(category["id"])
            if existing is not None and existing != category["name"]:
                raise ValueError(
                    f"Conflicting category name for id {category['id']}: "
                    f"{existing!r} vs {category['name']!r}"
                )
            categories[category["id"]] = category["name"]

    ordered_category_ids = sorted(categories)
    category_id_to_yolo = {
        category_id: index for index, category_id in enumerate(ordered_category_ids)
    }
    class_names = [categories[category_id] for category_id in ordered_category_ids]
    return category_id_to_yolo, class_names


def build_pose_category_mapping(*datasets: dict) -> tuple[dict[int, int], list[str]]:
    person_category_id: int | None = None
    for dataset in datasets:
        for category in dataset["categories"]:
            if category["name"] == "person":
                person_category_id = int(category["id"])
                break
        if person_category_id is not None:
            break

    if person_category_id is None:
        raise ValueError("COCO pose annotations do not contain a 'person' category.")

    return {person_category_id: 0}, ["person"]


def validate_categories(
    categories: list[dict],
    class_names: list[str],
    category_id_to_yolo: dict[int, int],
) -> None:
    for category in categories:
        yolo_id = category_id_to_yolo.get(category["id"])
        if yolo_id is None:
            continue
        if class_names[yolo_id] != category["name"]:
            raise ValueError(
                f"Category mismatch for id {category['id']}: "
                f"{class_names[yolo_id]!r} vs {category['name']!r}"
            )


def coco_bbox_to_yolo(bbox: list[float], width: int, height: int) -> list[float] | None:
    if width <= 0 or height <= 0:
        return None

    x_min, y_min, box_width, box_height = bbox
    if box_width <= 0 or box_height <= 0:
        return None

    x_min = max(0.0, min(float(x_min), float(width)))
    y_min = max(0.0, min(float(y_min), float(height)))
    x_max = max(0.0, min(x_min + float(box_width), float(width)))
    y_max = max(0.0, min(y_min + float(box_height), float(height)))
    clipped_width = x_max - x_min
    clipped_height = y_max - y_min

    if clipped_width <= 0 or clipped_height <= 0:
        return None

    x_center = x_min + clipped_width / 2.0
    y_center = y_min + clipped_height / 2.0
    return [
        x_center / float(width),
        y_center / float(height),
        clipped_width / float(width),
        clipped_height / float(height),
    ]


def coco_segmentation_to_yolo(segmentation: list, width: int, height: int) -> list[float] | None:
    if not segmentation or width <= 0 or height <= 0:
        return None

    if len(segmentation) > 1:
        merged = merge_multi_segment(segmentation)
        segment = np.concatenate(merged, axis=0)
    else:
        raw = segmentation[0]
        if len(raw) < 6 or len(raw) % 2 != 0:
            return None
        segment = np.array(raw, dtype=np.float64).reshape(-1, 2)

    if len(segment) < 3:
        return None

    normalized = (segment / np.array([width, height], dtype=np.float64)).reshape(-1).tolist()
    return [float(value) for value in normalized]


def coco_keypoints_to_yolo(keypoints: list[float], width: int, height: int) -> list[float] | None:
    if not keypoints:
        return None
    array = np.array(keypoints, dtype=np.float64).reshape(-1, 3)
    if array.shape != (POSE_KPT_SHAPE[0], POSE_KPT_SHAPE[1]):
        return None
    normalized = (array / np.array([width, height, 1], dtype=np.float64)).reshape(-1).tolist()
    return [float(value) for value in normalized]


def has_valid_pose_keypoints(annotation: dict) -> bool:
    keypoints = annotation.get("keypoints")
    if not keypoints:
        return False

    array = np.array(keypoints, dtype=np.float64).reshape(-1, 3)
    if array.shape != (POSE_KPT_SHAPE[0], POSE_KPT_SHAPE[1]):
        return False

    visible_count = int(np.count_nonzero(array[:, 2] > 0))
    if annotation.get("num_keypoints", visible_count) <= 0:
        return False

    return visible_count > 0


def format_yolo_line(values: Iterable[int | float]) -> str:
    formatted: list[str] = []
    for value in values:
        if isinstance(value, int):
            formatted.append(str(value))
        elif float(value).is_integer():
            formatted.append(str(int(value)))
        else:
            formatted.append(f"{float(value):.6f}")
    return " ".join(formatted)


def parse_split(
    dataset_dir: Path,
    split: str,
    task: str,
    category_id_to_yolo: dict[int, int],
    class_names: list[str],
) -> tuple[list[ImageRecord], dict[int, list[str]], dict[int, set[int]]]:
    annotation_path = annotation_path_for_task(dataset_dir, split, task)
    dataset = load_json(annotation_path)

    images = [
        ImageRecord(
            id=image["id"],
            file_name=image["file_name"],
            width=image["width"],
            height=image["height"],
        )
        for image in dataset["images"]
    ]
    images_by_id = {image.id: image for image in images}

    label_lines_by_image: DefaultDict[int, list[str]] = defaultdict(list)
    image_class_ids: DefaultDict[int, set[int]] = defaultdict(set)

    for annotation in dataset["annotations"]:
        if annotation.get("iscrowd", 0):
            continue

        image = images_by_id.get(annotation["image_id"])
        if image is None:
            continue

        yolo_class_id = category_id_to_yolo.get(annotation["category_id"])
        if yolo_class_id is None:
            continue

        bbox = annotation.get("bbox")
        normalized_bbox = coco_bbox_to_yolo(bbox, image.width, image.height) if bbox else None

        if task == "detect":
            if normalized_bbox is None:
                continue
            line = format_yolo_line([yolo_class_id, *normalized_bbox])
        elif task == "seg":
            normalized_segment = coco_segmentation_to_yolo(
                annotation.get("segmentation", []),
                image.width,
                image.height,
            )
            if normalized_segment is None:
                continue
            line = format_yolo_line([yolo_class_id, *normalized_segment])
        elif task == "pose":
            if not has_valid_pose_keypoints(annotation):
                continue
            normalized_keypoints = coco_keypoints_to_yolo(
                annotation.get("keypoints", []),
                image.width,
                image.height,
            )
            if normalized_bbox is None or normalized_keypoints is None:
                continue
            line = format_yolo_line([yolo_class_id, *normalized_bbox, *normalized_keypoints])
        else:
            raise ValueError(f"Unsupported task: {task}")

        label_lines_by_image[image.id].append(line)
        image_class_ids[image.id].add(yolo_class_id)

    validate_categories(dataset["categories"], class_names, category_id_to_yolo)
    return images, dict(label_lines_by_image), dict(image_class_ids)


def select_image_ids(
    images: list[ImageRecord],
    image_class_ids: dict[int, set[int]],
    per_class_limit: int | None,
    class_names: list[str],
) -> tuple[set[int], dict[int, int]]:
    if per_class_limit is None:
        return {image.id for image in images if image_class_ids.get(image.id)}, count_selected_classes(image_class_ids)

    candidate_image_ids = [
        image.id for image in sorted(images, key=lambda item: item.file_name) if image_class_ids.get(image.id)
    ]
    class_to_images: DefaultDict[int, set[int]] = defaultdict(set)
    for image_id in candidate_image_ids:
        for class_id in image_class_ids[image_id]:
            class_to_images[class_id].add(image_id)

    selected_image_ids: set[int] = set()
    class_counts = {class_id: 0 for class_id in range(len(class_names))}

    ordered_class_ids = sorted(
        range(len(class_names)),
        key=lambda class_id: (len(class_to_images.get(class_id, set())), class_names[class_id]),
    )

    progress = True
    while progress:
        progress = False
        for class_id in ordered_class_ids:
            while class_counts[class_id] < per_class_limit:
                best_image_id = choose_best_image(
                    class_id=class_id,
                    class_counts=class_counts,
                    per_class_limit=per_class_limit,
                    selected_image_ids=selected_image_ids,
                    image_class_ids=image_class_ids,
                    candidate_image_ids=candidate_image_ids,
                )
                if best_image_id is None:
                    break

                selected_image_ids.add(best_image_id)
                for present_class_id in image_class_ids[best_image_id]:
                    class_counts[present_class_id] += 1
                progress = True

    return selected_image_ids, class_counts


def choose_best_image(
    class_id: int,
    class_counts: dict[int, int],
    per_class_limit: int,
    selected_image_ids: set[int],
    image_class_ids: dict[int, set[int]],
    candidate_image_ids: list[int],
) -> int | None:
    best_score: tuple[int, int, int] | None = None
    best_image_id: int | None = None

    for image_id in candidate_image_ids:
        if image_id in selected_image_ids:
            continue

        classes_in_image = image_class_ids[image_id]
        if class_id not in classes_in_image:
            continue
        if any(class_counts[present_class_id] >= per_class_limit for present_class_id in classes_in_image):
            continue

        uncovered_gain = sum(
            1 for present_class_id in classes_in_image if class_counts[present_class_id] < per_class_limit
        )
        remaining_budget = sum(
            per_class_limit - class_counts[present_class_id] for present_class_id in classes_in_image
        )
        score = (uncovered_gain, remaining_budget, -image_id)
        if best_score is None or score > best_score:
            best_score = score
            best_image_id = image_id

    return best_image_id


def count_selected_classes(image_class_ids: dict[int, set[int]]) -> dict[int, int]:
    counts: DefaultDict[int, int] = defaultdict(int)
    for class_ids in image_class_ids.values():
        for class_id in class_ids:
            counts[class_id] += 1
    return dict(counts)


def reset_output_split(output_dir: Path, split: str) -> tuple[Path, Path]:
    images_dir = output_dir / "images" / split
    labels_dir = output_dir / "labels" / split

    for target in (images_dir, labels_dir):
        if target.exists():
            shutil.rmtree(target)
        target.mkdir(parents=True, exist_ok=True)

    return images_dir, labels_dir


def write_split(
    dataset_dir: Path,
    output_dir: Path,
    split: str,
    images: list[ImageRecord],
    label_lines_by_image: dict[int, list[str]],
    selected_image_ids: set[int],
) -> None:
    images_dir, labels_dir = reset_output_split(output_dir, split)

    selected_images = sorted(
        (image for image in images if image.id in selected_image_ids),
        key=lambda item: item.file_name,
    )
    for image in selected_images:
        source_image = dataset_dir / split / image.file_name
        if not source_image.exists():
            raise FileNotFoundError(f"Missing source image: {source_image}")
        target_image = images_dir / image.file_name
        target_image.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_image, target_image)

        target_label = labels_dir / Path(image.file_name).with_suffix(".txt")
        target_label.parent.mkdir(parents=True, exist_ok=True)
        write_label_file(target_label, label_lines_by_image.get(image.id, []))


def write_label_file(path: Path, label_lines: list[str]) -> None:
    path.write_text("\n".join(label_lines), encoding="utf-8")


def write_dataset_yaml(output_dir: Path, class_names: list[str], task: str) -> None:
    lines = [
        f"path: {output_dir.as_posix()}",
        "train: images/train2017",
        "val: images/val2017",
    ]
    if task == "pose":
        lines.extend(
            [
                f"kpt_shape: {POSE_KPT_SHAPE}",
                f"flip_idx: {POSE_FLIP_IDX}",
            ]
        )
    lines.append("names:")
    for class_id, class_name in enumerate(class_names):
        lines.append(f"  {class_id}: {class_name}")
    if task == "pose":
        lines.append("kpt_names:")
        lines.append("  0:")
        for keypoint_name in POSE_KPT_NAMES:
            lines.append(f"    - {keypoint_name}")
    (output_dir / "dataset.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def summarize_split(
    split: str,
    total_images: int,
    selected_image_ids: set[int],
    class_names: list[str],
    class_counts: dict[int, int],
    per_class_limit: int | None,
) -> None:
    print(
        f"{split}: selected {len(selected_image_ids)} of {total_images} images"
        + (f" with per-class cap {per_class_limit}" if per_class_limit is not None else "")
    )
    if per_class_limit is None:
        return

    non_zero_classes = [
        f"{class_names[class_id]}={class_counts.get(class_id, 0)}"
        for class_id in range(len(class_names))
        if class_counts.get(class_id, 0) > 0
    ]
    print("  class coverage: " + ", ".join(non_zero_classes))


def build_mapping_for_task(task: str, train_dataset: dict, val_dataset: dict) -> tuple[dict[int, int], list[str]]:
    if task == "pose":
        return build_pose_category_mapping(train_dataset, val_dataset)
    if task in {"detect", "seg"}:
        return build_category_mapping(train_dataset, val_dataset)
    if task == "obb":
        raise NotImplementedError("Original COCO does not contain OBB annotations.")
    raise ValueError(f"Unsupported task: {task}")


def main(iparams=None) -> None:
    if iparams is None:
        args = parse_args()
        task = args.task
        output_dir = args.output_dir.resolve() if args.output_dir else default_output_dir(task)
        n_train_imgs_per_class = args.n_train_imgs_per_class
        n_val_imgs_per_class = args.n_val_imgs_per_class
        n_train_negative_images_for_pose = args.n_train_negative_images_for_pose
        n_val_negative_images_for_pose = args.n_val_negative_images_for_pose
    else:
        task = iparams.get("task", "detect")
        output_dir = Path(iparams["output_dir"]).resolve() if iparams.get("output_dir") else default_output_dir(task)
        n_train_imgs_per_class = iparams.get("n_train_imgs_per_class")
        n_val_imgs_per_class = iparams.get("n_val_imgs_per_class")
        n_train_negative_images_for_pose = int(iparams.get("n_train_negative_images_for_pose", 0))
        n_val_negative_images_for_pose = int(iparams.get("n_val_negative_images_for_pose", 0))

    if task == "obb":
        raise NotImplementedError(
            "Original COCO does not include oriented bounding box annotations. "
            "Use a dataset with OBB labels instead."
        )

    train_dataset = load_json(annotation_path_for_task(COCO_DATASET_DIR, "train2017", task))
    val_dataset = load_json(annotation_path_for_task(COCO_DATASET_DIR, "val2017", task))
    category_id_to_yolo, class_names = build_mapping_for_task(task, train_dataset, val_dataset)

    split_limits = {
        "train2017": n_train_imgs_per_class,
        "val2017": n_val_imgs_per_class,
    }
    split_negative_limits = {
        "train2017": n_train_negative_images_for_pose,
        "val2017": n_val_negative_images_for_pose,
    }

    output_dir.mkdir(parents=True, exist_ok=True)

    for split in SPLITS:
        images, label_lines_by_image, image_class_ids = parse_split(
            dataset_dir=COCO_DATASET_DIR,
            split=split,
            task=task,
            category_id_to_yolo=category_id_to_yolo,
            class_names=class_names,
        )
        selected_image_ids, class_counts = select_image_ids(
            images=images,
            image_class_ids=image_class_ids,
            per_class_limit=split_limits[split],
            class_names=class_names,
        )
        if task == "pose" and split_negative_limits[split] > 0:
            negative_image_ids = [
                image.id for image in sorted(images, key=lambda item: item.file_name)
                if image.id not in image_class_ids
            ]
            selected_image_ids = selected_image_ids | set(negative_image_ids[: split_negative_limits[split]])
        write_split(
            dataset_dir=COCO_DATASET_DIR,
            output_dir=output_dir,
            split=split,
            images=images,
            label_lines_by_image=label_lines_by_image,
            selected_image_ids=selected_image_ids,
        )
        summarize_split(
            split=split,
            total_images=len(images),
            selected_image_ids=selected_image_ids,
            class_names=class_names,
            class_counts=class_counts,
            per_class_limit=split_limits[split],
        )

    write_dataset_yaml(output_dir, class_names, task)
    print(f"Wrote {task} YOLO dataset to {output_dir}")


iparams_detect = {
    "task": "detect",
    "output_dir": 'E:\\COCO_YOLO',
    "n_train_imgs_per_class": 10,
    "n_val_imgs_per_class": 10
}

iparams_seg = {
    "task": "seg",
    "output_dir": 'E:\\COCO_YOLO_SEG',
    "n_train_imgs_per_class": 10,
    "n_val_imgs_per_class": 10
}

iparams_pose = {
    "task": "pose",
    "output_dir": 'E:\\COCO_YOLO_POSE',
    "n_train_imgs_per_class": 1000,
    "n_val_imgs_per_class": 200,
    "n_train_negative_images_for_pose": 200,
    "n_val_negative_images_for_pose": 20,
}

if __name__ == "__main__":
    # main(iparams=iparams_pose)
    main(iparams=iparams_seg)
