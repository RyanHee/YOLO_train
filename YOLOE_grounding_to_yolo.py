#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Use YOLOE visual prompts to predict same objects in other images and export YOLO labels.

Seems fairly good.
Manually draw first bbox, and found the rest!
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

try:
    from PIL import ImageTk
except ImportError:
    ImageTk = None

try:
    import tkinter as tk
    from tkinter import messagebox
except ImportError:
    tk = None
    messagebox = None


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}
CANVAS_WIDTH = 1200
CANVAS_HEIGHT = 800


@dataclass(frozen=True)
class SourceImage:
    src_path: Path
    relative_stem: Path
    output_image_path: Path
    output_label_path: Path
    output_pred_path: Path
    output_vis_path: Path


@dataclass(frozen=True)
class Detection:
    class_id: int
    class_name: str
    confidence: float | None
    x1: float
    y1: float
    x2: float
    y2: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Use YOLOE visual prompts from a reference image to detect the same objects in other images "
            "and export YOLO labels."
        )
    )
    parser.add_argument(
        "cfg_fpath",
        nargs="?",
        type=Path,
        default='data\\YOLOE_grounding_ex2_dir.json',
        help="Optional JSON config path. When provided, it can contain all other args.",
    )
    parser.add_argument(
        "--model-fpath",
        type=Path,
        default=None,
        help="YOLOE model path, typically a segmentation checkpoint such as yoloe-11s-seg.pt.",
    )
    parser.add_argument(
        "--input-path",
        type=Path,
        default=None,
        help="Input image path or directory of images to predict.",
    )
    parser.add_argument(
        "--refer-image",
        type=Path,
        default=None,
        help="Reference image used to build visual prompts.",
    )
    parser.add_argument(
        "--visual-prompts-fpath",
        type=Path,
        default=None,
        help="JSON file with visual prompts. Must include 'bboxes' and 'cls'.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory where images, labels, predictions, and visualizations will be written.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=None,
        help="Confidence threshold for YOLOE prediction. Default: 0.25",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=None,
        help="Inference image size passed to Ultralytics. Default: 640",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Ultralytics device string, such as cpu, 0, or 0,1. Default: auto",
    )
    parser.add_argument(
        "--max-n-imgs",
        type=int,
        default=None,
        help="Process at most this many images. Default: no limit",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        default=None,
        help="Recursively scan images when --input-path is a directory.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        default=None,
        help="If set, open a GUI viewer and show output images one by one with predicted boxes.",
    )
    return parser.parse_args()


def build_runtime_args(args: argparse.Namespace) -> argparse.Namespace:
    cfg_data: dict[str, Any] = {}
    if args.cfg_fpath is not None:
        cfg_path = args.cfg_fpath.resolve()
        if not cfg_path.exists():
            raise FileNotFoundError(f"cfg path not found: {cfg_path}")
        cfg_data = load_json(cfg_path)

    merged = argparse.Namespace(**vars(args))
    merged.cfg_fpath = args.cfg_fpath.resolve() if args.cfg_fpath is not None else None

    path_fields = (
        "model_fpath",
        "input_path",
        "refer_image",
        "visual_prompts_fpath",
        "output_dir",
    )
    scalar_defaults = {
        "conf": 0.25,
        "imgsz": 640,
        "device": None,
        "max_n_imgs": None,
        "recursive": False,
        "show": False,
    }

    for field in path_fields:
        cli_value = getattr(args, field)
        cfg_value = cfg_data.get(field)
        value = cli_value if cli_value is not None else cfg_value
        setattr(merged, field, Path(value) if value is not None else None)

    for field, default_value in scalar_defaults.items():
        cli_value = getattr(args, field)
        cfg_value = cfg_data.get(field)
        value = cli_value if cli_value is not None else cfg_value
        if value is None:
            value = default_value
        setattr(merged, field, value)

    required_fields = path_fields
    missing_fields = [field for field in required_fields if getattr(merged, field) is None]
    if missing_fields:
        raise ValueError(
            "Missing required args after config merge: "
            + ", ".join(missing_fields)
        )

    return merged


def validate_paths(args: argparse.Namespace) -> tuple[Path, Path, Path, Path, Path]:
    model_fpath = args.model_fpath.resolve()
    input_path = args.input_path.resolve()
    refer_image = args.refer_image.resolve()
    visual_prompts_fpath = args.visual_prompts_fpath.resolve()
    output_dir = args.output_dir.resolve()

    for path, label in (
        (model_fpath, "model"),
        (input_path, "input"),
        (refer_image, "refer_image"),
        (visual_prompts_fpath, "visual_prompts"),
    ):
        if not path.exists():
            raise FileNotFoundError(f"{label} path not found: {path}")

    return model_fpath, input_path, refer_image, visual_prompts_fpath, output_dir


def ensure_output_layout(output_dir: Path) -> dict[str, Path]:
    images_dir = output_dir / "images"
    labels_dir = output_dir / "labels"
    predictions_dir = output_dir / "predictions"
    vis_dir = output_dir / "vis"
    for path in (output_dir, images_dir, labels_dir, predictions_dir, vis_dir):
        path.mkdir(parents=True, exist_ok=True)
    return {
        "images_dir": images_dir,
        "labels_dir": labels_dir,
        "predictions_dir": predictions_dir,
        "vis_dir": vis_dir,
    }


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _to_float_box(item: Any) -> list[float] | None:
    if not isinstance(item, list) or len(item) != 4:
        return None
    try:
        values = [float(value) for value in item]
    except (TypeError, ValueError):
        return None
    return values


def load_visual_prompts(path: Path) -> tuple[dict[str, list], dict[int, str]]:
    payload = load_json(path)
    if "bboxes" not in payload or "cls" not in payload:
        raise KeyError("visual prompts JSON must include 'bboxes' and 'cls'.")

    bboxes = payload["bboxes"]
    cls_list = payload["cls"]
    if not isinstance(bboxes, list) or not isinstance(cls_list, list):
        raise TypeError("'bboxes' and 'cls' must both be lists.")
    if len(bboxes) != len(cls_list):
        raise ValueError("visual prompts 'bboxes' and 'cls' must have the same length.")

    normalized_boxes: list[list[float]] = []
    normalized_cls: list[int] = []
    for box_item, cls_item in zip(bboxes, cls_list):
        box = _to_float_box(box_item)
        if box is None:
            raise ValueError(f"Invalid bbox in visual prompts: {box_item}")
        try:
            cls_value = int(cls_item)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"visual prompts cls must be integers, got: {cls_item}") from exc
        normalized_boxes.append(box)
        normalized_cls.append(cls_value)

    unique_cls = sorted(set(normalized_cls))
    expected_cls = list(range(len(unique_cls)))
    if unique_cls != expected_cls:
        raise ValueError(
            f"visual prompts cls must be contiguous integers starting at 0, got {unique_cls}"
        )

    label_map = build_label_map(payload=payload, unique_cls=unique_cls)

    visual_prompts: dict[str, list] = {
        "bboxes": normalized_boxes,
        "cls": normalized_cls,
    }
    if "masks" in payload:
        if not isinstance(payload["masks"], list):
            raise TypeError("visual prompts 'masks' must be a list when provided.")
        visual_prompts["masks"] = payload["masks"]

    return visual_prompts, label_map


def build_label_map(payload: dict[str, Any], unique_cls: list[int]) -> dict[int, str]:
    if "labels" not in payload:
        return {class_id: f"class_{class_id}" for class_id in unique_cls}

    labels_payload = payload["labels"]
    if isinstance(labels_payload, list):
        if len(labels_payload) != len(unique_cls):
            raise ValueError(
                f"'labels' list length must match number of classes, got {len(labels_payload)} and {len(unique_cls)}"
            )
        return {
            class_id: str(labels_payload[class_id])
            for class_id in unique_cls
        }

    if isinstance(labels_payload, dict):
        label_map: dict[int, str] = {}
        for class_id in unique_cls:
            key = str(class_id)
            if key in labels_payload:
                label_map[class_id] = str(labels_payload[key])
            elif class_id in labels_payload:
                label_map[class_id] = str(labels_payload[class_id])
            else:
                label_map[class_id] = f"class_{class_id}"
        return label_map

    raise TypeError("'labels' must be a list or dict when provided.")


def collect_source_paths(input_path: Path, recursive: bool) -> list[Path]:
    if input_path.is_file():
        if input_path.suffix.lower() not in IMAGE_EXTENSIONS:
            raise ValueError(f"Unsupported image file: {input_path}")
        return [input_path]

    if not input_path.is_dir():
        raise ValueError(f"input path must be an image file or directory: {input_path}")

    iterator = input_path.rglob("*") if recursive else input_path.glob("*")
    image_paths = sorted(
        path for path in iterator
        if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    if not image_paths:
        raise ValueError(f"No images found under input path: {input_path}")
    return image_paths


def build_source_images(
    image_paths: list[Path],
    input_root: Path,
    output_dirs: dict[str, Path],
) -> list[SourceImage]:
    source_images: list[SourceImage] = []
    for path in image_paths:
        relative_path = path.name if input_root.is_file() else path.relative_to(input_root)
        relative_stem = Path(relative_path).with_suffix("")
        output_image_path = output_dirs["images_dir"] / relative_path
        output_label_path = output_dirs["labels_dir"] / relative_stem.with_suffix(".txt")
        output_pred_path = output_dirs["predictions_dir"] / relative_stem.with_suffix(".json")
        output_vis_path = output_dirs["vis_dir"] / relative_path
        output_image_path.parent.mkdir(parents=True, exist_ok=True)
        output_label_path.parent.mkdir(parents=True, exist_ok=True)
        output_pred_path.parent.mkdir(parents=True, exist_ok=True)
        output_vis_path.parent.mkdir(parents=True, exist_ok=True)
        source_images.append(
            SourceImage(
                src_path=path,
                relative_stem=relative_stem,
                output_image_path=output_image_path,
                output_label_path=output_label_path,
                output_pred_path=output_pred_path,
                output_vis_path=output_vis_path,
            )
        )
    return source_images


def copy_source_image(source_image: SourceImage) -> None:
    if source_image.src_path.resolve() != source_image.output_image_path.resolve():
        shutil.copy2(source_image.src_path, source_image.output_image_path)


def save_dataset_yaml(output_dir: Path, label_map: dict[int, str]) -> Path:
    dataset_yaml_path = output_dir / "dataset.yaml"
    lines = [
        f"path: {output_dir.as_posix()}",
        "train: images",
        "val: images",
        "names:",
    ]
    for class_id in sorted(label_map):
        lines.append(f"  {class_id}: {label_map[class_id]}")
    lines.append("")
    dataset_yaml_path.write_text("\n".join(lines), encoding="utf-8")
    return dataset_yaml_path


def result_to_detections(result: Any, label_map: dict[int, str]) -> list[Detection]:
    boxes = getattr(result, "boxes", None)
    if boxes is None or boxes.xyxy is None:
        return []

    xyxy_values = boxes.xyxy.cpu().tolist()
    cls_values = boxes.cls.int().cpu().tolist() if boxes.cls is not None else []
    conf_values = boxes.conf.cpu().tolist() if boxes.conf is not None else []

    detections: list[Detection] = []
    for index, bbox in enumerate(xyxy_values):
        if len(bbox) != 4:
            continue
        class_id = int(cls_values[index]) if index < len(cls_values) else 0
        confidence = float(conf_values[index]) if index < len(conf_values) else None
        class_name = label_map.get(class_id, f"class_{class_id}")
        detections.append(
            Detection(
                class_id=class_id,
                class_name=class_name,
                confidence=confidence,
                x1=float(bbox[0]),
                y1=float(bbox[1]),
                x2=float(bbox[2]),
                y2=float(bbox[3]),
            )
        )
    return detections


def detection_to_yolo_line(detection: Detection, image_width: int, image_height: int) -> str:
    center_x = ((detection.x1 + detection.x2) / 2.0) / image_width
    center_y = ((detection.y1 + detection.y2) / 2.0) / image_height
    width = (detection.x2 - detection.x1) / image_width
    height = (detection.y2 - detection.y1) / image_height
    return (
        f"{detection.class_id} "
        f"{center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}"
    )


def save_yolo_label(output_path: Path, detections: list[Detection], image_size: tuple[int, int]) -> None:
    width, height = image_size
    lines = [detection_to_yolo_line(item, width, height) for item in detections]
    output_path.write_text("\n".join(lines), encoding="utf-8")


def draw_detections(image_path: Path, detections: list[Detection]) -> Image.Image:
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    line_width = max(2, round(min(image.size) / 250))

    for detection in detections:
        draw.rectangle(
            ((detection.x1, detection.y1), (detection.x2, detection.y2)),
            outline=(255, 0, 0),
            width=line_width,
        )
        label_text = detection.class_name
        if detection.confidence is not None:
            label_text = f"{label_text} {detection.confidence:.2f}"
        draw_label(draw, label_text, detection.x1, detection.y1)

    return image


def draw_label(draw: ImageDraw.ImageDraw, text: str, x: float, y: float) -> None:
    left, top, right, bottom = draw.textbbox((x, y), text)
    padding = 4
    draw.rectangle(
        (left - padding, top - padding, right + padding, bottom + padding),
        fill=(0, 0, 0),
    )
    draw.text((x, y), text, fill=(255, 0, 0))


def fit_image(image: Image.Image, max_width: int, max_height: int) -> Image.Image:
    scale = min(max_width / image.width, max_height / image.height, 1.0)
    new_size = (
        max(1, int(image.width * scale)),
        max(1, int(image.height * scale)),
    )
    return image.resize(new_size, Image.Resampling.LANCZOS)


class DetectionViewer:
    def __init__(
        self,
        root: tk.Tk,
        records: list[tuple[SourceImage, list[Detection]]],
    ) -> None:
        self.root = root
        self.records = records
        self.index = 0
        self.photo_image: ImageTk.PhotoImage | None = None
        self._resize_after_id: str | None = None

        self.root.title("YOLOE Grounding Viewer")
        self.root.geometry(f"{CANVAS_WIDTH}x{CANVAS_HEIGHT + 80}")

        self.info_label = tk.Label(root, anchor="w", justify="left")
        self.info_label.pack(fill="x", padx=10, pady=(10, 0))

        self.canvas = tk.Canvas(
            root,
            width=CANVAS_WIDTH,
            height=CANVAS_HEIGHT,
            background="black",
            highlightthickness=0,
        )
        self.canvas.pack(fill="both", expand=True, padx=10, pady=10)

        button_frame = tk.Frame(root)
        button_frame.pack(fill="x", padx=10, pady=(0, 10))

        self.prev_button = tk.Button(button_frame, text="Previous", width=12, command=self.show_previous)
        self.prev_button.pack(side="left")

        self.next_button = tk.Button(button_frame, text="Next", width=12, command=self.show_next)
        self.next_button.pack(side="right")

        self.root.bind("<Left>", lambda _event: self.show_previous())
        self.root.bind("<Right>", lambda _event: self.show_next())
        self.canvas.bind("<Configure>", self.on_canvas_resize)

        self.render_current()

    def on_canvas_resize(self, _event: tk.Event) -> None:
        if self._resize_after_id is not None:
            self.root.after_cancel(self._resize_after_id)
        self._resize_after_id = self.root.after(100, self.render_current)

    def show_previous(self) -> None:
        if self.index > 0:
            self.index -= 1
            self.render_current()

    def show_next(self) -> None:
        if self.index < len(self.records) - 1:
            self.index += 1
            self.render_current()

    def render_current(self) -> None:
        source_image, detections = self.records[self.index]
        image = draw_detections(source_image.output_image_path, detections)
        canvas_width = max(100, self.canvas.winfo_width())
        canvas_height = max(100, self.canvas.winfo_height())
        display_image = fit_image(image, canvas_width, canvas_height)

        self.photo_image = ImageTk.PhotoImage(display_image)
        self.canvas.delete("all")
        self.canvas.create_image(
            canvas_width // 2,
            canvas_height // 2,
            image=self.photo_image,
            anchor="center",
        )

        self.info_label.config(
            text=(
                f"{self.index + 1} / {len(self.records)}"
                f" | image={source_image.output_image_path.name}"
                f" | detections={len(detections)}"
            )
        )
        self.prev_button.config(state=("normal" if self.index > 0 else "disabled"))
        self.next_button.config(state=("normal" if self.index < len(self.records) - 1 else "disabled"))


def show_records(records: list[tuple[SourceImage, list[Detection]]]) -> None:
    if tk is None or ImageTk is None or messagebox is None:
        raise RuntimeError("`--show` requires tkinter and Pillow ImageTk support.")
    root = tk.Tk()
    try:
        viewer = DetectionViewer(root=root, records=records)
        root.mainloop()
    except Exception as exc:
        messagebox.showerror("YOLOE Grounding Viewer", str(exc))
        raise
    finally:
        if "viewer" in locals():
            viewer.photo_image = None


def write_prediction_json(
    output_path: Path,
    source_image: SourceImage,
    image_size: tuple[int, int],
    detections: list[Detection],
    label_map: dict[int, str],
) -> None:
    payload = {
        "source_path": str(source_image.src_path),
        "output_image_path": str(source_image.output_image_path),
        "label_path": str(source_image.output_label_path),
        "image_width": image_size[0],
        "image_height": image_size[1],
        "names": {str(class_id): label for class_id, label in sorted(label_map.items())},
        "detections": [
            {
                "class_id": item.class_id,
                "class_name": item.class_name,
                "confidence": item.confidence,
                "bbox_xyxy": [item.x1, item.y1, item.x2, item.y2],
            }
            for item in detections
        ],
    }
    output_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def write_run_summary(
    output_dir: Path,
    args: argparse.Namespace,
    source_images: list[SourceImage],
    records: list[tuple[SourceImage, list[Detection]]],
    label_map: dict[int, str],
) -> Path:
    summary_path = output_dir / "run_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "model_fpath": str(args.model_fpath.resolve()),
                "input_path": str(args.input_path.resolve()),
                "refer_image": str(args.refer_image.resolve()),
                "visual_prompts_fpath": str(args.visual_prompts_fpath.resolve()),
                "conf": args.conf,
                "imgsz": args.imgsz,
                "device": args.device,
                "max_n_imgs": args.max_n_imgs,
                "n_images": len(source_images),
                "n_detections": sum(len(detections) for _, detections in records),
                "names": {str(class_id): label for class_id, label in sorted(label_map.items())},
                "items": [
                    {
                        "image_path": str(source_image.output_image_path),
                        "label_path": str(source_image.output_label_path),
                        "prediction_path": str(source_image.output_pred_path),
                        "vis_path": str(source_image.output_vis_path),
                        "n_detections": len(detections),
                    }
                    for source_image, detections in records
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return summary_path


def main() -> None:
    args = build_runtime_args(parse_args())
    model_fpath, input_path, refer_image, visual_prompts_fpath, output_dir = validate_paths(args)
    if args.max_n_imgs is not None and args.max_n_imgs <= 0:
        raise ValueError("--max-n-imgs must be > 0 when provided.")

    output_dirs = ensure_output_layout(output_dir)
    visual_prompts, label_map = load_visual_prompts(visual_prompts_fpath)
    image_paths = collect_source_paths(input_path=input_path, recursive=args.recursive)
    if args.max_n_imgs is not None:
        image_paths = image_paths[:args.max_n_imgs]
    source_images = build_source_images(
        image_paths=image_paths,
        input_root=input_path,
        output_dirs=output_dirs,
    )
    dataset_yaml_path = save_dataset_yaml(output_dir=output_dir, label_map=label_map)

    from ultralytics import YOLOE
    from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor

    model = YOLOE(str(model_fpath))

    records: list[tuple[SourceImage, list[Detection]]] = []
    print(f"Processing {len(source_images)} image(s) with model={model_fpath.name}")

    for index, source_image in enumerate(source_images, start=1):
        print(f"[{index}/{len(source_images)}] {source_image.src_path.name}")
        copy_source_image(source_image)
        image = Image.open(source_image.src_path).convert("RGB")
        image_size = image.size
        image.close()

        results = model.predict(
            source=str(source_image.src_path),
            refer_image=str(refer_image),
            visual_prompts=visual_prompts,
            predictor=YOLOEVPSegPredictor,
            conf=args.conf,
            imgsz=args.imgsz,
            device=args.device,
            verbose=False,
        )
        if not results:
            detections: list[Detection] = []
        else:
            detections = result_to_detections(results[0], label_map=label_map)

        save_yolo_label(source_image.output_label_path, detections=detections, image_size=image_size)
        vis_image = draw_detections(source_image.output_image_path, detections)
        vis_image.save(source_image.output_vis_path)
        write_prediction_json(
            output_path=source_image.output_pred_path,
            source_image=source_image,
            image_size=image_size,
            detections=detections,
            label_map=label_map,
        )
        records.append((source_image, detections))

    summary_path = write_run_summary(
        output_dir=output_dir,
        args=args,
        source_images=source_images,
        records=records,
        label_map=label_map,
    )
    print(f"dataset yaml written to: {dataset_yaml_path}")
    print(f"run summary written to: {summary_path}")
    print(f"total detections: {sum(len(detections) for _, detections in records)}")

    if args.show:
        show_records(records)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        raise
