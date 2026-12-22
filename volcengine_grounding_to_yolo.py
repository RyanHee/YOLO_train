#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
reference: https://www.volcengine.com/docs/82379/1616136?lang=zh

Use Volcengine Ark multimodal grounding to write YOLO labels for an image or a video.

force it to output its raw coordindates (default is 1000x1000), and I convert it to original image coordinates.
"""

from __future__ import annotations

import argparse
import base64
import json
import mimetypes
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

g_model_img_size = [1000,1000]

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
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".m4v"}
CANVAS_WIDTH = 1200
CANVAS_HEIGHT = 800


@dataclass(frozen=True)
class FrameItem:
    index: int
    image_path: Path
    label_path: Path
    response_path: Path
    source_name: str
    timestamp_seconds: float | None


@dataclass(frozen=True)
class Detection:
    x1: float
    y1: float
    x2: float
    y2: float
    score: float | None
    phrase: str | None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Call a Volcengine Ark multimodal model for visual grounding and export YOLO labels."
        )
    )
    parser.add_argument(
        "--cfg_fpath",
        type=Path,
        default=Path("seed.json"),
        help="JSON config path with api_key_env/url/model_name.",
    )
    parser.add_argument(
        "--input_fpath",
        type=Path,
        default = Path("data/input.mp4"),
        help="Input image or video path.",
    )
    parser.add_argument(
        "--sample-fps",
        type=float,
        default=1.0,
        help="Sampling fps when input_fpath is a video. Default: 1.0",
    )
    parser.add_argument(
        "--max-n-imgs",
        type=int,
        default=3,
        help="Process at most this many images after image loading or video frame sampling. Default: no limit",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("output"),
        help="Directory where images, labels, and raw responses will be written.",
    )
    parser.add_argument(
        "--prompt",
        type=str,
        default="Locate the brown cardboard packaging boxes in the image and return bounding box coordinates",
        help="Prompt that describes what to ground.",
    )
    parser.add_argument(
        "--object-id",
        type=str,
        default="cardboard_box",
        help="Label name to store in dataset.yaml. All detections are class 0 for this run.",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        default=True,
        help="If set, open a GUI viewer and show output images one by one.",
    )
    parser.add_argument(
        "--request-timeout",
        type=float,
        default=120.0,
        help="HTTP timeout in seconds for each API request. Default: 120",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=2,
        help="Retry count when the model returns non-JSON or transient request failures. Default: 2",
    )
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def validate_paths(cfg_fpath: Path, input_fpath: Path, output_dir: Path) -> tuple[Path, Path, Path]:
    cfg_fpath = cfg_fpath.resolve()
    input_fpath = input_fpath.resolve()
    output_dir = output_dir.resolve()

    if not cfg_fpath.exists():
        raise FileNotFoundError(f"Config file not found: {cfg_fpath}")
    if not input_fpath.exists():
        raise FileNotFoundError(f"Input file not found: {input_fpath}")

    return cfg_fpath, input_fpath, output_dir


def resolve_api_key(raw_value: str) -> str:
    candidate = os.getenv(raw_value)
    if candidate:
        return candidate
    if raw_value.strip():
        return raw_value.strip()
    raise ValueError("cfg['api_key_env'] is empty.")


def load_runtime_cfg(cfg_fpath: Path) -> dict[str, str]:
    global g_model_img_size
    cfg = load_json(cfg_fpath)
    required_fields = ("api_key_env", "url", "model_name")
    missing_fields = [field for field in required_fields if field not in cfg]
    if missing_fields:
        raise KeyError(f"Missing config keys: {missing_fields}")

    if 'model_img_size' in cfg and isinstance(cfg['model_img_size'], list) and len(cfg['model_img_size']) == 2:
        g_model_img_size = cfg['model_img_size']
        for i in range(2):
            if not isinstance(cfg['model_img_size'][i], int) or cfg['model_img_size'][i] <= 0:
                raise ValueError("model_img_size must be a list of two valid integers")

    return {
        "api_key": resolve_api_key(str(cfg["api_key_env"])),
        "url": str(cfg["url"]).rstrip("/"),
        "model_name": str(cfg["model_name"]),
    }


def ensure_output_layout(output_dir: Path) -> dict[str, Path]:
    images_dir = output_dir / "images"
    labels_dir = output_dir / "labels"
    responses_dir = output_dir / "raw_responses"
    vis_dir = output_dir / "vis"
    output_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)
    responses_dir.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)
    return {
        "images_dir": images_dir,
        "labels_dir": labels_dir,
        "responses_dir": responses_dir,
        "vis_dir": vis_dir,
    }


def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTENSIONS


def is_video_file(path: Path) -> bool:
    return path.suffix.lower() in VIDEO_EXTENSIONS


def prepare_items(input_fpath: Path, output_dirs: dict[str, Path], sample_fps: float) -> list[FrameItem]:
    if is_image_file(input_fpath):
        return [prepare_single_image(input_fpath, output_dirs)]
    if is_video_file(input_fpath):
        return extract_video_frames(input_fpath, output_dirs, sample_fps)
    raise ValueError(
        f"Unsupported input file type: {input_fpath.suffix}. "
        f"Expected image extensions {sorted(IMAGE_EXTENSIONS)} or video extensions {sorted(VIDEO_EXTENSIONS)}."
    )


def prepare_single_image(input_fpath: Path, output_dirs: dict[str, Path]) -> FrameItem:
    target_image_path = output_dirs["images_dir"] / input_fpath.name
    if input_fpath.resolve() != target_image_path.resolve():
        shutil.copy2(input_fpath, target_image_path)

    return FrameItem(
        index=0,
        image_path=target_image_path,
        label_path=output_dirs["labels_dir"] / f"{input_fpath.stem}.txt",
        response_path=output_dirs["responses_dir"] / f"{input_fpath.stem}.json",
        source_name=input_fpath.name,
        timestamp_seconds=None,
    )


def extract_video_frames(
    input_fpath: Path,
    output_dirs: dict[str, Path],
    sample_fps: float,
) -> list[FrameItem]:
    if sample_fps <= 0:
        raise ValueError("--sample-fps must be > 0 when input is a video.")

    try:
        import cv2
    except ImportError as exc:
        raise ImportError(
            "Video input requires opencv-python. Install it with `pip install opencv-python`."
        ) from exc

    capture = cv2.VideoCapture(str(input_fpath))
    if not capture.isOpened():
        raise ValueError(f"Failed to open video: {input_fpath}")

    video_fps = float(capture.get(cv2.CAP_PROP_FPS))
    if video_fps <= 0:
        capture.release()
        raise ValueError(f"Failed to read FPS for video: {input_fpath}")

    items: list[FrameItem] = []
    frame_index = 0
    export_index = 0
    next_sample_time = 0.0
    sample_interval = 1.0 / sample_fps

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            timestamp_seconds = frame_index / video_fps
            if timestamp_seconds + 1e-9 < next_sample_time:
                frame_index += 1
                continue

            image_name = f"{input_fpath.stem}_frame_{export_index:06d}.jpg"
            image_path = output_dirs["images_dir"] / image_name
            ok_encode, encoded = cv2.imencode(".jpg", frame)
            if not ok_encode:
                raise ValueError(f"Failed to encode frame image: {image_path}")
            try:
                encoded.tofile(str(image_path))
            except OSError as exc:
                raise ValueError(f"Failed to write frame image: {image_path}") from exc
            if not image_path.exists():
                raise ValueError(f"Failed to write frame image: {image_path}")

            items.append(
                FrameItem(
                    index=export_index,
                    image_path=image_path,
                    label_path=output_dirs["labels_dir"] / f"{image_path.stem}.txt",
                    response_path=output_dirs["responses_dir"] / f"{image_path.stem}.json",
                    source_name=input_fpath.name,
                    timestamp_seconds=timestamp_seconds,
                )
            )

            export_index += 1
            next_sample_time += sample_interval
            frame_index += 1
    finally:
        capture.release()

    if not items:
        raise ValueError(f"No frames were exported from video: {input_fpath}")
    return items


def build_system_prompt() -> str:
    return (
        "You are a visual grounding assistant."
        "Find all objects in the image matching the user prompt and target class, and return strict JSON."
        "Do not output Markdown, explanations, or code fences."
        'The response format must be {"detections":[{"bbox":[x1,y1,x2,y2],"score":0.0,"phrase":"..."}]}.'
        "Return raw bbox coordinates without converting them to original-image coordinates!"
        "If no objects are found, return an empty detections array."
        "Keep only boxes matching the requested object_id."
    )


def build_user_prompt(prompt: str, object_id: str, image_width: int, image_height: int) -> str:
    return (
        f"Target class object_id: {object_id}\n"
        f"Task prompt: {prompt}\n"
        f"Original image size: width={image_width}, height={image_height}\n"
        "Requirements:\n"
        "1. Return only one JSON object.\n"
        "2. Each bbox in detections must be [x1, y1, x2, y2], using raw output coordinates without conversion\n"
        "3. score must be between 0 and 1.\n"
        "4. If the target is absent, return detections as [].\n"
        "5. Do not return classes that do not match object_id.\n"
    )


def encode_image_as_data_uri(image_path: Path) -> str:
    mime_type, _ = mimetypes.guess_type(str(image_path))
    mime_type = mime_type or "image/jpeg"
    image_bytes = image_path.read_bytes()
    encoded = base64.b64encode(image_bytes).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def request_chat_completion(
    api_url: str,
    api_key: str,
    model_name: str,
    image_data_uri: str,
    system_prompt: str,
    user_prompt: str,
    timeout_seconds: float,
) -> dict[str, Any]:
    payload = {
        "model": model_name,
        "temperature": 0,
        "messages": [
            {"role": "system", "content": system_prompt},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": user_prompt},
                    {"type": "image_url", "image_url": {"url": image_data_uri}},
                ],
            },
        ],
    }

    body = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(
        url=f"{api_url}/chat/completions",
        data=body,
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )

    try:
        with urllib.request.urlopen(request, timeout=timeout_seconds) as response:
            return json.loads(response.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        error_text = exc.read().decode("utf-8", errors="replace")
        raise RuntimeError(
            f"Ark API request failed with HTTP {exc.code}: {error_text}"
        ) from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"Ark API request failed: {exc}") from exc


def extract_message_text(response_data: dict[str, Any]) -> str:
    choices = response_data.get("choices")
    if not isinstance(choices, list) or not choices:
        raise ValueError(f"Unexpected response payload, missing choices: {response_data}")

    message = choices[0].get("message", {})
    content = message.get("content")
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if not isinstance(item, dict):
                continue
            text_value = item.get("text")
            if isinstance(text_value, str):
                parts.append(text_value)
        joined = "\n".join(part for part in parts if part.strip()).strip()
        if joined:
            return joined
    raise ValueError(f"Unexpected response content format: {message}")


def strip_code_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines:
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()
    return cleaned


def extract_first_json_object(text: str) -> str:
    text = strip_code_fences(text)
    start_index = text.find("{")
    if start_index < 0:
        raise ValueError(f"Model response does not contain a JSON object: {text}")

    depth = 0
    in_string = False
    escape = False
    for index in range(start_index, len(text)):
        char = text[index]
        if in_string:
            if escape:
                escape = False
            elif char == "\\":
                escape = True
            elif char == '"':
                in_string = False
            continue

        if char == '"':
            in_string = True
        elif char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[start_index:index + 1]

    raise ValueError(f"Failed to locate a complete JSON object in model response: {text}")


def to_float(value: Any) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return None
        try:
            return float(text)
        except ValueError:
            return None
    return None


def normalize_bbox(
    raw_bbox: list[Any],
    image_width: int,
    image_height: int,
) -> tuple[float, float, float, float] | None:
    global g_model_img_size

    if len(raw_bbox) != 4:
        return None

    values = [to_float(item) for item in raw_bbox]
    if any(value is None for value in values):
        return None

    x1, y1, x2, y2 = [float(value) for value in values if value is not None]
    max_value = max(abs(x1), abs(y1), abs(x2), abs(y2))

    # Ark grounding responses often use a 1000x1000 normalized grid even when
    # coord_mode is mislabeled as "pixel". Detect that pattern before clipping.
    # mode in {"normalized_1000", "grid1000", "thousand"}:
    x1 = x1 / g_model_img_size[0] * image_width
    x2 = x2 / g_model_img_size[0] * image_width
    y1 = y1 / g_model_img_size[1] * image_height
    y2 = y2 / g_model_img_size[1] * image_height

    left = min(x1, x2)
    top = min(y1, y2)
    right = max(x1, x2)
    bottom = max(y1, y2)

    left = max(0.0, min(float(image_width), left))
    top = max(0.0, min(float(image_height), top))
    right = max(0.0, min(float(image_width), right))
    bottom = max(0.0, min(float(image_height), bottom))

    if right - left < 1.0 or bottom - top < 1.0:
        return None

    return left, top, right, bottom


def parse_detections(
    response_text: str,
    image_width: int,
    image_height: int,
) -> tuple[dict[str, Any], list[Detection]]:
    json_text = extract_first_json_object(response_text)
    payload = json.loads(json_text)
    if not isinstance(payload, dict):
        raise ValueError(f"Model JSON must be an object: {payload}")

    raw_detections = payload.get("detections", [])
    if not isinstance(raw_detections, list):
        raise ValueError(f"Field 'detections' must be a list: {payload}")

    detections: list[Detection] = []
    for item in raw_detections:
        if not isinstance(item, dict):
            continue

        bbox_value = item.get("bbox")
        if not isinstance(bbox_value, list):
            continue

        normalized = normalize_bbox(
            raw_bbox=bbox_value,
            image_width=image_width,
            image_height=image_height,
        )
        if normalized is None:
            continue

        score_value = to_float(item.get("score"))
        phrase_value = item.get("phrase")
        phrase = str(phrase_value).strip() if phrase_value is not None else None
        detections.append(
            Detection(
                x1=normalized[0],
                y1=normalized[1],
                x2=normalized[2],
                y2=normalized[3],
                score=score_value,
                phrase=phrase or None,
            )
        )

    return payload, detections


def detection_to_yolo_line(detection: Detection, image_width: int, image_height: int) -> str:
    center_x = ((detection.x1 + detection.x2) / 2.0) / image_width
    center_y = ((detection.y1 + detection.y2) / 2.0) / image_height
    width = (detection.x2 - detection.x1) / image_width
    height = (detection.y2 - detection.y1) / image_height
    return f"0 {center_x:.6f} {center_y:.6f} {width:.6f} {height:.6f}"


def save_yolo_label(label_path: Path, detections: list[Detection], image_width: int, image_height: int) -> None:
    lines = [detection_to_yolo_line(item, image_width, image_height) for item in detections]
    label_path.write_text("\n".join(lines), encoding="utf-8")


def save_dataset_yaml(output_dir: Path, object_id: str) -> Path:
    dataset_yaml_path = output_dir / "dataset.yaml"
    dataset_yaml_path.write_text(
        "\n".join(
            [
                f"path: {output_dir.as_posix()}",
                "train: images",
                "val: images",
                "names:",
                f"  0: {object_id}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return dataset_yaml_path


def draw_detections(image_path: Path, detections: list[Detection], object_id: str) -> Image.Image:
    image = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(image)
    line_width = max(2, round(min(image.size) / 250))

    for detection in detections:
        draw.rectangle(
            ((detection.x1, detection.y1), (detection.x2, detection.y2)),
            outline=(255, 0, 0),
            width=line_width,
        )
        label = object_id
        if detection.score is not None:
            label = f"{object_id} {detection.score:.2f}"
        draw_label(draw, label, detection.x1, detection.y1)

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
        records: list[tuple[FrameItem, list[Detection]]],
        object_id: str,
    ) -> None:
        self.root = root
        self.records = records
        self.object_id = object_id
        self.index = 0
        self.photo_image: ImageTk.PhotoImage | None = None
        self._resize_after_id: str | None = None

        self.root.title("Volcengine Grounding Viewer")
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
        frame_item, detections = self.records[self.index]
        image = draw_detections(frame_item.image_path, detections, self.object_id)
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

        ts_text = (
            f" | t={frame_item.timestamp_seconds:.2f}s"
            if frame_item.timestamp_seconds is not None
            else ""
        )
        self.info_label.config(
            text=(
                f"{self.index + 1} / {len(self.records)}"
                f" | image={frame_item.image_path.name}"
                f"{ts_text}"
                f" | detections={len(detections)}"
            )
        )
        self.prev_button.config(state=("normal" if self.index > 0 else "disabled"))
        self.next_button.config(state=("normal" if self.index < len(self.records) - 1 else "disabled"))


def show_records(records: list[tuple[FrameItem, list[Detection]]], object_id: str) -> None:
    if tk is None or ImageTk is None or messagebox is None:
        raise RuntimeError("`--show` requires tkinter and Pillow ImageTk support.")
    root = tk.Tk()
    try:
        viewer = DetectionViewer(root=root, records=records, object_id=object_id)
        root.mainloop()
    except Exception as exc:
        messagebox.showerror("Volcengine Grounding Viewer", str(exc))
        raise
    finally:
        if "viewer" in locals():
            viewer.photo_image = None


def run_one_item(
    item: FrameItem,
    runtime_cfg: dict[str, str],
    prompt: str,
    object_id: str,
    request_timeout: float,
    max_retries: int,
    vis_dir: Path,
) -> tuple[list[Detection], dict[str, Any]]:
    image = Image.open(item.image_path)
    image_width, image_height = image.size
    image.close()

    system_prompt = build_system_prompt()
    base_user_prompt = build_user_prompt(
        prompt=prompt,
        object_id=object_id,
        image_width=image_width,
        image_height=image_height,
    )
    image_data_uri = encode_image_as_data_uri(item.image_path)

    last_error: Exception | None = None
    response_payload: dict[str, Any] | None = None
    parsed_payload: dict[str, Any] | None = None
    detections: list[Detection] | None = None
    response_text = ""

    for attempt in range(max_retries + 1):
        try:
            retry_hint = ""
            if attempt > 0:
                retry_hint = (
                    "\nThe previous response was invalid JSON or contained an unparseable bbox."
                    "Return only strict JSON and ensure each bbox in detections can be parsed directly."
                )

            response_payload = request_chat_completion(
                api_url=runtime_cfg["url"],
                api_key=runtime_cfg["api_key"],
                model_name=runtime_cfg["model_name"],
                image_data_uri=image_data_uri,
                system_prompt=system_prompt,
                user_prompt=base_user_prompt + retry_hint,
                timeout_seconds=request_timeout,
            )
            response_text = extract_message_text(response_payload)
            parsed_payload, detections = parse_detections(
                response_text=response_text,
                image_width=image_width,
                image_height=image_height,
            )
            break
        except Exception as exc:
            last_error = exc
            if attempt >= max_retries:
                raise
            time.sleep(1.0)

    if response_payload is None or parsed_payload is None or detections is None:
        if last_error is not None:
            raise last_error
        raise RuntimeError(f"Unexpected empty response state for item: {item.image_path}")

    save_yolo_label(item.label_path, detections, image_width, image_height)
    vis_image = draw_detections(item.image_path, detections, object_id)
    vis_path = vis_dir / item.image_path.name
    vis_image.save(vis_path)

    meta_payload = {
        "source_name": item.source_name,
        "image_path": str(item.image_path),
        "label_path": str(item.label_path),
        "response_text": response_text,
        "response_payload": response_payload,
        "parsed_payload": parsed_payload,
        "detections": [
            {
                "bbox": [det.x1, det.y1, det.x2, det.y2],
                "score": det.score,
                "phrase": det.phrase,
            }
            for det in detections
        ],
        "image_width": image_width,
        "image_height": image_height,
        "timestamp_seconds": item.timestamp_seconds,
    }
    item.response_path.write_text(
        json.dumps(meta_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return detections, meta_payload


def write_run_summary(
    output_dir: Path,
    args: argparse.Namespace,
    runtime_cfg: dict[str, str],
    items: list[FrameItem],
    detections_per_item: list[list[Detection]],
) -> Path:
    summary_path = output_dir / "run_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "cfg_fpath": str(Path(args.cfg_fpath).resolve()),
                "input_fpath": str(Path(args.input_fpath).resolve()),
                "model_name": runtime_cfg["model_name"],
                "base_url": runtime_cfg["url"],
                "prompt": args.prompt,
                "object_id": args.object_id,
                "sample_fps": args.sample_fps,
                "max_n_imgs": args.max_n_imgs,
                "n_images": len(items),
                "n_detections": sum(len(group) for group in detections_per_item),
                "items": [
                    {
                        "image_path": str(item.image_path),
                        "label_path": str(item.label_path),
                        "response_path": str(item.response_path),
                        "timestamp_seconds": item.timestamp_seconds,
                        "n_detections": len(detections),
                    }
                    for item, detections in zip(items, detections_per_item)
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    return summary_path


def main() -> None:
    args = parse_args()
    cfg_fpath, input_fpath, output_dir = validate_paths(
        cfg_fpath=args.cfg_fpath,
        input_fpath=args.input_fpath,
        output_dir=args.output_dir,
    )

    runtime_cfg = load_runtime_cfg(cfg_fpath)
    output_dirs = ensure_output_layout(output_dir)
    items = prepare_items(
        input_fpath=input_fpath,
        output_dirs=output_dirs,
        sample_fps=args.sample_fps,
    )
    if args.max_n_imgs is not None:
        if args.max_n_imgs <= 0:
            raise ValueError("--max-n-imgs must be > 0 when provided.")
        items = items[:args.max_n_imgs]
    dataset_yaml_path = save_dataset_yaml(output_dir=output_dir, object_id=args.object_id)

    processed_records: list[tuple[FrameItem, list[Detection]]] = []
    detections_per_item: list[list[Detection]] = []
    print(
        f"Processing {len(items)} item(s) with model={runtime_cfg['model_name']} "
        f"and object_id={args.object_id}"
    )

    for index, item in enumerate(items, start=1):
        print(f"[{index}/{len(items)}] {item.image_path.name}")
        detections, _meta_payload = run_one_item(
            item=item,
            runtime_cfg=runtime_cfg,
            prompt=args.prompt,
            object_id=args.object_id,
            request_timeout=args.request_timeout,
            max_retries=args.max_retries,
            vis_dir=output_dirs["vis_dir"],
        )
        processed_records.append((item, detections))
        detections_per_item.append(detections)

    summary_path = write_run_summary(
        output_dir=output_dir,
        args=args,
        runtime_cfg=runtime_cfg,
        items=items,
        detections_per_item=detections_per_item,
    )

    print(f"dataset yaml written to: {dataset_yaml_path}")
    print(f"run summary written to: {summary_path}")
    print(f"total detections: {sum(len(group) for group in detections_per_item)}")

    if args.show:
        show_records(records=processed_records, object_id=args.object_id)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        raise
