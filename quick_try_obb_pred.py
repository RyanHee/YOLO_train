#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run an OBB model on an image and show the result in a GUI window."""

from __future__ import annotations

import argparse
from pathlib import Path

import tkinter as tk
from tkinter import messagebox

from PIL import Image, ImageDraw, ImageFont, ImageTk


CANVAS_WIDTH = 1200
CANVAS_HEIGHT = 800
DEFAULT_MODEL_FPATH = Path("models/yolo26n-obb.pt")
DEFAULT_IMAGE_FPATH = Path("data/boats.jpg")
SUPPORTED_IMAGE_SUFFIXES = {
    ".bmp",
    ".jpeg",
    ".jpg",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run OBB prediction and show oriented boxes in a GUI window."
    )
    parser.add_argument(
        "--model-fpath",
        type=Path,
        default=DEFAULT_MODEL_FPATH,
        help=f"OBB model path. Default: {DEFAULT_MODEL_FPATH.as_posix()}",
    )
    parser.add_argument(
        "--image-fpath",
        type=Path,
        default=DEFAULT_IMAGE_FPATH,
        help=f"Image path. Default: {DEFAULT_IMAGE_FPATH.as_posix()}",
    )
    parser.add_argument(
        "--image-dir-path",
        type=Path,
        default=None,
        help="Directory of images to browse. If provided, --image-fpath is ignored.",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold for inference. Default: 0.25.",
    )
    return parser.parse_args()


def collect_image_paths(image_dir_path: Path) -> list[Path]:
    image_paths = sorted(
        path for path in image_dir_path.iterdir()
        if path.is_file() and path.suffix.lower() in SUPPORTED_IMAGE_SUFFIXES
    )
    if not image_paths:
        supported = ", ".join(sorted(SUPPORTED_IMAGE_SUFFIXES))
        raise FileNotFoundError(
            f"No supported images found in directory: {image_dir_path} (supported: {supported})"
        )
    return image_paths


def validate_inputs(
    model_fpath: Path,
    image_fpath: Path,
    image_dir_path: Path | None,
) -> tuple[Path, list[Path]]:
    model_fpath = model_fpath.resolve()

    if not model_fpath.exists():
        raise FileNotFoundError(f"Model file not found: {model_fpath}")

    if image_dir_path is not None:
        image_dir_path = image_dir_path.resolve()
        if not image_dir_path.exists():
            raise FileNotFoundError(f"Image directory not found: {image_dir_path}")
        if not image_dir_path.is_dir():
            raise NotADirectoryError(f"Image directory path is not a directory: {image_dir_path}")
        return model_fpath, collect_image_paths(image_dir_path)

    image_fpath = image_fpath.resolve()
    if not image_fpath.exists():
        raise FileNotFoundError(f"Image file not found: {image_fpath}")
    if not image_fpath.is_file():
        raise IsADirectoryError(f"Image path is not a file: {image_fpath}")

    return model_fpath, [image_fpath]


def render_obb_image(result: object) -> tuple[Image.Image, int]:
    image = Image.fromarray(result.orig_img[:, :, ::-1]).convert("RGB")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default()

    obb = getattr(result, "obb", None)
    if obb is None or obb.xyxyxyxy is None:
        return image, 0

    polygons = obb.xyxyxyxy.cpu().tolist()
    class_ids = obb.cls.int().cpu().tolist() if obb.cls is not None else []
    confidences = obb.conf.cpu().tolist() if obb.conf is not None else []
    names = getattr(result, "names", {})

    detections_drawn = 0
    line_width = max(2, round(min(image.size) / 250))

    for index, polygon in enumerate(polygons):
        if len(polygon) != 4:
            continue

        detections_drawn += 1
        flattened_points = [(float(x_coord), float(y_coord)) for x_coord, y_coord in polygon]
        polygon_path = flattened_points + [flattened_points[0]]
        draw.line(polygon_path, fill=(0, 255, 0), width=line_width)

        class_id = int(class_ids[index]) if index < len(class_ids) else -1
        confidence = float(confidences[index]) if index < len(confidences) else None
        class_name = names.get(class_id, str(class_id)) if isinstance(names, dict) else str(class_id)
        label_text = class_name
        if confidence is not None:
            label_text = f"{class_name} {confidence:.2f}"

        anchor_x = min(point[0] for point in flattened_points)
        anchor_y = min(point[1] for point in flattened_points)
        draw_label(
            draw=draw,
            font=font,
            text=label_text,
            anchor_x=anchor_x,
            anchor_y=anchor_y,
        )

    return image, detections_drawn


def draw_label(
    draw: ImageDraw.ImageDraw,
    font: ImageFont.ImageFont | ImageFont.FreeTypeFont,
    text: str,
    anchor_x: float,
    anchor_y: float,
) -> None:
    left, top, right, bottom = draw.textbbox((anchor_x, anchor_y), text, font=font)
    padding = 4
    box = (
        left - padding,
        top - padding,
        right + padding,
        bottom + padding,
    )
    draw.rectangle(box, fill=(0, 0, 0))
    draw.text((anchor_x, anchor_y), text, fill=(255, 255, 0), font=font)


def fit_image(image: Image.Image, max_width: int, max_height: int) -> Image.Image:
    scale = min(max_width / image.width, max_height / image.height, 1.0)
    new_size = (
        max(1, int(image.width * scale)),
        max(1, int(image.height * scale)),
    )
    return image.resize(new_size, Image.Resampling.LANCZOS)


class OBBViewer:
    def __init__(
        self,
        root: tk.Tk,
        model: object,
        model_fpath: Path,
        image_fpaths: list[Path],
        conf: float,
    ) -> None:
        self.root = root
        self.model = model
        self.model_fpath = model_fpath
        self.image_fpaths = image_fpaths
        self.conf = conf
        self.current_index = 0
        self.source_image: Image.Image | None = None
        self.image_fpath: Path | None = None
        self.detections_drawn = 0
        self.photo_image: ImageTk.PhotoImage | None = None
        self._resize_after_id: str | None = None

        self.root.geometry(f"{CANVAS_WIDTH}x{CANVAS_HEIGHT + 120}")

        self.info_label = tk.Label(root, anchor="w", justify="left")
        self.info_label.pack(fill="x", padx=10, pady=(10, 0))

        controls_frame = tk.Frame(root)
        controls_frame.pack(fill="x", padx=10, pady=(8, 0))

        self.prev_button = tk.Button(controls_frame, text="Prev", command=self.show_prev_image)
        self.prev_button.pack(side="left")

        self.position_label = tk.Label(controls_frame, anchor="center")
        self.position_label.pack(side="left", padx=10)

        self.next_button = tk.Button(controls_frame, text="Next", command=self.show_next_image)
        self.next_button.pack(side="left")

        self.canvas = tk.Canvas(
            root,
            width=CANVAS_WIDTH,
            height=CANVAS_HEIGHT,
            background="black",
            highlightthickness=0,
        )
        self.canvas.pack(fill="both", expand=True, padx=10, pady=10)
        self.canvas.bind("<Configure>", self.on_canvas_resize)
        self.root.bind("<Left>", self.show_prev_image)
        self.root.bind("<Right>", self.show_next_image)

        self.load_image_at_index(0, raise_on_error=True)

    def on_canvas_resize(self, _event: tk.Event) -> None:
        if self._resize_after_id is not None:
            self.root.after_cancel(self._resize_after_id)
        self._resize_after_id = self.root.after(100, self.render_image)

    def update_ui_state(self) -> None:
        if self.image_fpath is None:
            return

        total_images = len(self.image_fpaths)
        self.root.title(f"OBB Prediction | {self.image_fpath.name}")
        self.info_label.config(
            text=(
                f"model={self.model_fpath.name}"
                f" | image={self.image_fpath.name}"
                f" | obb_detections={self.detections_drawn}"
            )
        )
        self.position_label.config(text=f"{self.current_index + 1} / {total_images}")
        self.prev_button.config(state="normal" if self.current_index > 0 else "disabled")
        self.next_button.config(
            state="normal" if self.current_index < total_images - 1 else "disabled"
        )

    def predict_image(self, image_fpath: Path) -> tuple[Image.Image, int]:
        results = self.model.predict(source=str(image_fpath), conf=self.conf, verbose=False)
        if not results:
            raise ValueError(f"No prediction results returned for image: {image_fpath}")
        return render_obb_image(results[0])

    def load_image_at_index(self, index: int, raise_on_error: bool = False) -> None:
        image_fpath = self.image_fpaths[index]
        try:
            rendered_image, detections_drawn = self.predict_image(image_fpath)
        except Exception as exc:
            if raise_on_error:
                raise
            messagebox.showerror("OBB Prediction", str(exc))
            return

        self.current_index = index
        self.image_fpath = image_fpath
        self.source_image = rendered_image
        self.detections_drawn = detections_drawn
        self.update_ui_state()
        self.render_image()

    def show_prev_image(self, _event: tk.Event | None = None) -> None:
        if self.current_index <= 0:
            return
        self.load_image_at_index(self.current_index - 1)

    def show_next_image(self, _event: tk.Event | None = None) -> None:
        if self.current_index >= len(self.image_fpaths) - 1:
            return
        self.load_image_at_index(self.current_index + 1)

    def render_image(self) -> None:
        if self.source_image is None:
            return

        canvas_width = max(100, self.canvas.winfo_width())
        canvas_height = max(100, self.canvas.winfo_height())
        display_image = fit_image(self.source_image, canvas_width, canvas_height)

        self.photo_image = ImageTk.PhotoImage(display_image)
        self.canvas.delete("all")
        self.canvas.create_image(
            canvas_width // 2,
            canvas_height // 2,
            image=self.photo_image,
            anchor="center",
        )


def main() -> None:
    args = parse_args()
    model_fpath, image_fpaths = validate_inputs(
        args.model_fpath,
        args.image_fpath,
        args.image_dir_path,
    )

    from ultralytics import YOLO

    model = YOLO(str(model_fpath))

    root = tk.Tk()
    try:
        viewer = OBBViewer(
            root=root,
            model=model,
            model_fpath=model_fpath,
            image_fpaths=image_fpaths,
            conf=args.conf,
        )
        root.mainloop()
    except Exception as exc:
        messagebox.showerror("OBB Prediction", str(exc))
        raise
    finally:
        if "viewer" in locals():
            viewer.photo_image = None


if __name__ == "__main__":
    main()
