#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Run a pose model on an image and show the result in a GUI window."""

from __future__ import annotations

import argparse
from pathlib import Path

import tkinter as tk
from tkinter import messagebox

from PIL import Image, ImageDraw, ImageTk


CANVAS_WIDTH = 1200
CANVAS_HEIGHT = 800
DEFAULT_MODEL_FPATH = Path("models/yolo26n-pose.pt")
# DEFAULT_IMAGE_FPATH = Path("data/bus.jpg")
DEFAULT_IMAGE_FPATH = Path("data/outdoor_1.jpg")
SUPPORTED_IMAGE_SUFFIXES = {
    ".bmp",
    ".jpeg",
    ".jpg",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
}

# COCO 17-keypoint skeleton, converted to 0-based indices.
# pair means draw a line between two key points, i.e.
# 16 left_angle, 14 left_knee
COCO_SKELETON = (
    (16, 14),
    (14, 12),
    (17, 15),
    (15, 13),
    (12, 13),
    (6, 12),
    (7, 13),
    (6, 7),
    (6, 8),
    (7, 9),
    (8, 10),
    (9, 11),
    (2, 3),
    (1, 2),
    (1, 3),
    (2, 4),
    (3, 5),
    (4, 6),
    (5, 7),
)
COCO_SKELETON = tuple((a - 1, b - 1) for a, b in COCO_SKELETON)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run pose prediction and show keypoints in a GUI window."
    )
    parser.add_argument(
        "--model-fpath",
        type=Path,
        default=DEFAULT_MODEL_FPATH,
        help=f"Pose model path. Default: {DEFAULT_MODEL_FPATH.as_posix()}",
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
    parser.add_argument(
        "--kpt-conf",
        type=float,
        default=0.5,
        help="Minimum keypoint confidence to draw. Default: 0.5.",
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


def render_pose_image(result: object, keypoint_conf: float) -> tuple[Image.Image, int]:
    image = Image.fromarray(result.orig_img[:, :, ::-1]).convert("RGB")
    draw = ImageDraw.Draw(image)

    keypoints = getattr(result, "keypoints", None)
    if keypoints is None or keypoints.data is None:
        return image, 0

    keypoint_data = keypoints.data.cpu().tolist()
    detections_drawn = 0
    line_width = max(2, round(min(image.size) / 250))
    point_radius = max(3, round(min(image.size) / 120))

    for detection in keypoint_data:
        visible_points: list[tuple[float, float, float | None]] = []
        for point in detection:
            x_coord = float(point[0])
            y_coord = float(point[1])
            confidence = float(point[2]) if len(point) > 2 else None
            visible_points.append((x_coord, y_coord, confidence))

        if not any(is_keypoint_visible(point, keypoint_conf) for point in visible_points):
            continue

        detections_drawn += 1
        for start_index, end_index in COCO_SKELETON:
            if start_index >= len(visible_points) or end_index >= len(visible_points):
                continue
            start_point = visible_points[start_index]
            end_point = visible_points[end_index]
            if not is_keypoint_visible(start_point, keypoint_conf):
                continue
            if not is_keypoint_visible(end_point, keypoint_conf):
                continue
            draw.line(
                (start_point[0], start_point[1], end_point[0], end_point[1]),
                fill=(0, 255, 0),
                width=line_width,
            )

        for x_coord, y_coord, confidence in visible_points:
            if not is_keypoint_visible((x_coord, y_coord, confidence), keypoint_conf):
                continue
            draw.ellipse(
                (
                    x_coord - point_radius,
                    y_coord - point_radius,
                    x_coord + point_radius,
                    y_coord + point_radius,
                ),
                fill=(255, 80, 80),
                outline=(255, 255, 255),
                width=max(1, point_radius // 3),
            )

    return image, detections_drawn


def is_keypoint_visible(
    point: tuple[float, float, float | None], keypoint_conf: float
) -> bool:
    x_coord, y_coord, confidence = point
    if x_coord <= 0 or y_coord <= 0:
        return False
    if confidence is None:
        return True
    return confidence >= keypoint_conf


def fit_image(image: Image.Image, max_width: int, max_height: int) -> Image.Image:
    scale = min(max_width / image.width, max_height / image.height, 1.0)
    new_size = (
        max(1, int(image.width * scale)),
        max(1, int(image.height * scale)),
    )
    return image.resize(new_size, Image.Resampling.LANCZOS)


class PoseViewer:
    def __init__(
        self,
        root: tk.Tk,
        model: object,
        model_fpath: Path,
        image_fpaths: list[Path],
        conf: float,
        keypoint_conf: float,
    ) -> None:
        self.root = root
        self.model = model
        self.model_fpath = model_fpath
        self.image_fpaths = image_fpaths
        self.conf = conf
        self.keypoint_conf = keypoint_conf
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
        self.root.title(f"Pose Prediction | {self.image_fpath.name}")
        self.info_label.config(
            text=(
                f"model={self.model_fpath.name}"
                f" | image={self.image_fpath.name}"
                f" | poses={self.detections_drawn}"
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
        return render_pose_image(results[0], self.keypoint_conf)

    def load_image_at_index(self, index: int, raise_on_error: bool = False) -> None:
        image_fpath = self.image_fpaths[index]
        try:
            rendered_image, detections_drawn = self.predict_image(image_fpath)
        except Exception as exc:
            if raise_on_error:
                raise
            messagebox.showerror("Pose Prediction", str(exc))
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
        viewer = PoseViewer(
            root=root,
            model=model,
            model_fpath=model_fpath,
            image_fpaths=image_fpaths,
            conf=args.conf,
            keypoint_conf=args.kpt_conf,
        )
        root.mainloop()
    except Exception as exc:
        messagebox.showerror("Pose Prediction", str(exc))
        raise
    finally:
        if "viewer" in locals():
            viewer.photo_image = None


if __name__ == "__main__":
    main()
