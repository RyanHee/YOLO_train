#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Visualize YOLO labels one bounding box at a time."""

from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
from pathlib import Path

import tkinter as tk
from tkinter import messagebox

from PIL import Image, ImageDraw, ImageTk

import os

import zutils

CONFIG_PATH = Path(__file__).with_name("cfg.json")

COCO_DATASET_DIR, COCO_YOLO_DATASET_DIR, SPLITS = zutils.load_config(CONFIG_PATH)

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")
CANVAS_WIDTH = 1200
CANVAS_HEIGHT = 800


@dataclass(frozen=True)
class AnnotationEntry:
    image_path: Path
    label_path: Path
    label_line_index: int
    class_id: int
    x_center: float
    y_center: float
    width: float
    height: float


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Show YOLO bounding boxes one at a time."
    )
    parser.add_argument("image_dir", type=Path, help="Directory that contains images.")
    parser.add_argument("label_dir", type=Path, help="Directory that contains YOLO .txt labels.")
    return parser.parse_args()


def collect_annotations(image_dir: Path, label_dir: Path) -> list[AnnotationEntry]:
    annotations: list[AnnotationEntry] = []
    for label_path in sorted(label_dir.rglob("*.txt")):
        relative_stem = label_path.relative_to(label_dir).with_suffix("")
        image_path = find_matching_image(image_dir, relative_stem)
        if image_path is None:
            continue

        for line_index, raw_line in enumerate(
            label_path.read_text(encoding="utf-8").splitlines(),
            start=1,
        ):
            line = raw_line.strip()
            if not line:
                continue

            fields = line.split()
            if len(fields) != 5:
                continue

            class_id, x_center, y_center, width, height = fields
            annotations.append(
                AnnotationEntry(
                    image_path=image_path,
                    label_path=label_path,
                    label_line_index=line_index,
                    class_id=int(class_id),
                    x_center=float(x_center),
                    y_center=float(y_center),
                    width=float(width),
                    height=float(height),
                )
            )

    return annotations


def find_matching_image(image_dir: Path, relative_stem: Path) -> Path | None:
    for extension in IMAGE_EXTENSIONS:
        candidate = image_dir / relative_stem.with_suffix(extension)
        if candidate.exists():
            return candidate

    matches = []
    stem_name = relative_stem.name.lower()
    parent_dir = image_dir / relative_stem.parent
    if parent_dir.exists():
        for candidate in parent_dir.iterdir():
            if candidate.is_file() and candidate.suffix.lower() in IMAGE_EXTENSIONS:
                if candidate.stem.lower() == stem_name:
                    matches.append(candidate)

    if len(matches) == 1:
        return matches[0]
    return None


class AnnotationViewer:
    def __init__(
        self,
        root: tk.Tk,
        annotations: list[AnnotationEntry],
        class_names: dict[int, str],
    ) -> None:
        self.root = root
        self.annotations = annotations
        self.class_names = class_names
        self.index = 0
        self.photo_image: ImageTk.PhotoImage | None = None
        self._resize_after_id: str | None = None

        self.root.title("YOLO Bounding Box Viewer")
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

        self.prev_button = tk.Button(
            button_frame,
            text="Previous",
            width=12,
            command=self.show_previous,
        )
        self.prev_button.pack(side="left")

        self.next_button = tk.Button(
            button_frame,
            text="Next",
            width=12,
            command=self.show_next,
        )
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
        if self.index < len(self.annotations) - 1:
            self.index += 1
            self.render_current()

    def render_current(self) -> None:
        entry = self.annotations[self.index]
        image = Image.open(entry.image_path).convert("RGB")
        label_text = f"{entry.label_path.name}:{entry.label_line_index}"
        class_name = self.class_names.get(entry.class_id, f"class_{entry.class_id}")

        x1, y1, x2, y2 = yolo_to_pixels(entry, image.width, image.height)
        draw = ImageDraw.Draw(image)
        draw.rectangle((x1, y1, x2, y2), outline="red", width=max(2, image.width // 300))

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

        self.root.title(f"YOLO Bounding Box Viewer | {class_name}")
        self.info_label.config(
            text=(
                f"{self.index + 1} / {len(self.annotations)}"
                f" | class={class_name}"
                f" | image={entry.image_path.name}"
                f" | label_txt={label_text}"
            )
        )

        self.prev_button.config(state=("normal" if self.index > 0 else "disabled"))
        self.next_button.config(
            state=("normal" if self.index < len(self.annotations) - 1 else "disabled")
        )


def yolo_to_pixels(
    entry: AnnotationEntry,
    image_width: int,
    image_height: int,
) -> tuple[float, float, float, float]:
    box_width = entry.width * image_width
    box_height = entry.height * image_height
    center_x = entry.x_center * image_width
    center_y = entry.y_center * image_height

    x1 = max(0.0, center_x - box_width / 2.0)
    y1 = max(0.0, center_y - box_height / 2.0)
    x2 = min(float(image_width), center_x + box_width / 2.0)
    y2 = min(float(image_height), center_y + box_height / 2.0)
    return x1, y1, x2, y2


def fit_image(image: Image.Image, max_width: int, max_height: int) -> Image.Image:
    scale = min(max_width / image.width, max_height / image.height, 1.0)
    new_size = (
        max(1, int(image.width * scale)),
        max(1, int(image.height * scale)),
    )
    return image.resize(new_size, Image.Resampling.LANCZOS)


def load_class_names(label_dir: Path) -> dict[int, str]:
    dataset_yaml_candidates = []
    for parent in label_dir.parents:
        dataset_yaml_candidates.append(parent / "dataset.yaml")
    dataset_yaml_candidates.append(COCO_YOLO_DATASET_DIR / "dataset.yaml")

    seen_paths: set[Path] = set()
    for dataset_yaml_path in dataset_yaml_candidates:
        if dataset_yaml_path in seen_paths:
            continue
        seen_paths.add(dataset_yaml_path)
        if dataset_yaml_path.exists():
            class_names = parse_dataset_yaml_names(dataset_yaml_path)
            if class_names:
                return class_names
    return {}


def parse_dataset_yaml_names(dataset_yaml_path: Path) -> dict[int, str]:
    lines = dataset_yaml_path.read_text(encoding="utf-8").splitlines()
    names: dict[int, str] = {}
    in_names_block = False

    for raw_line in lines:
        line = raw_line.rstrip()
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue

        if stripped.startswith("names:"):
            inline_value = stripped[len("names:"):].strip()
            if inline_value:
                return parse_inline_names(inline_value)
            in_names_block = True
            continue

        if in_names_block:
            if not raw_line.startswith((" ", "\t")):
                break
            item = stripped
            if ":" not in item:
                continue
            key_text, value_text = item.split(":", 1)
            key_text = key_text.strip()
            value_text = value_text.strip().strip("'\"")
            if key_text.isdigit():
                names[int(key_text)] = value_text

    return names


def parse_inline_names(inline_value: str) -> dict[int, str]:
    try:
        parsed = ast.literal_eval(inline_value)
    except (ValueError, SyntaxError):
        return {}

    if isinstance(parsed, dict):
        result: dict[int, str] = {}
        for key, value in parsed.items():
            try:
                result[int(key)] = str(value)
            except (TypeError, ValueError):
                continue
        return result

    if isinstance(parsed, list):
        return {index: str(value) for index, value in enumerate(parsed)}

    return {}


def main(iparams=None) -> None:
    if iparams is not None:
        image_dir = Path(iparams["image_dir"])
        label_dir = Path(iparams["label_dir"])
    else:
        args = parse_args()
        image_dir = args.image_dir.resolve()
        label_dir = args.label_dir.resolve()

    if not image_dir.exists():
        raise FileNotFoundError(f"Image directory not found: {image_dir}")
    if not label_dir.exists():
        raise FileNotFoundError(f"Label directory not found: {label_dir}")

    annotations = collect_annotations(image_dir, label_dir)
    class_names = load_class_names(label_dir)
    if not annotations:
        raise ValueError(
            f"No valid YOLO annotations found for image_dir={image_dir} label_dir={label_dir}"
        )

    root = tk.Tk()
    try:
        viewer = AnnotationViewer(root, annotations, class_names)
        root.mainloop()
    except Exception as exc:
        messagebox.showerror("YOLO Bounding Box Viewer", str(exc))
        raise
    finally:
        if "viewer" in locals():
            viewer.photo_image = None


# keep it 
dft_iparams = {
    'image_dir': os.path.join(COCO_YOLO_DATASET_DIR, 'images', SPLITS[0]),
    'label_dir': os.path.join(COCO_YOLO_DATASET_DIR, 'labels', SPLITS[0]),
}

if __name__ == "__main__":
    main(iparams=dft_iparams)
