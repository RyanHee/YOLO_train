#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""FastAPI app for the local semi-auto annotation tool."""

from __future__ import annotations

import json
import re
import shutil
import threading
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from PIL import Image

from sample_video_to_images import sample_video
from YOLOE_grounding_to_yolo import (
    Detection,
    SourceImage,
    build_source_images,
    collect_source_paths,
    draw_detections,
    ensure_output_layout,
    result_to_detections,
    save_dataset_yaml,
    save_yolo_label,
    write_prediction_json,
)


APP_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = APP_DIR.parent
WEB_DIR = APP_DIR / "preview"
SESSION_PATH = APP_DIR / "session.json"
DEFAULT_MODEL_PATH = (PROJECT_ROOT / "Models" / "yoloe-26x-seg.pt").resolve()
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


class OpenSourceRequest(BaseModel):
    source_type: str = Field(pattern="^(directory|video)$")
    input_path: str
    frames_dir: str | None = None
    output_dir: str | None = None
    fps: float = 0.1
    recursive: bool = False
    model_path: str | None = None
    conf: float = 0.25
    imgsz: int = 640
    device: str | None = None


class ClassPayload(BaseModel):
    id: int
    name: str


class BoxPayload(BaseModel):
    id: str | None = None
    class_id: int
    x1: float
    y1: float
    x2: float
    y2: float
    confidence: float | None = None


class SaveReferenceRequest(BaseModel):
    reference_id: str | None = None
    image_id: str
    classes: list[ClassPayload]
    boxes: list[BoxPayload]


class SelectReferenceRequest(BaseModel):
    reference_id: str


class SelectImageRequest(BaseModel):
    image_id: str


class SaveImageRequest(BaseModel):
    image_id: str
    boxes: list[BoxPayload]


class AutoLabelRequest(BaseModel):
    reference_id: str | None = None
    selection_spec: str | None = None
    model_path: str | None = None
    conf: float | None = None
    imgsz: int | None = None
    device: str | None = None


class CreateReferenceFromImageRequest(BaseModel):
    image_id: str


class PathDialogRequest(BaseModel):
    dialog_type: str = Field(pattern="^(input_path|directory|model_path)$")
    source_type: str | None = Field(default=None, pattern="^(directory|video)$")
    current_path: str | None = None


class SessionStore:
    def __init__(self, session_path: Path) -> None:
        self.session_path = session_path
        self.lock = threading.Lock()
        self.state = self._load_or_default()

    def _default_state(self) -> dict[str, Any]:
        return {
            "version": 1,
            "source": None,
            "settings": {
                "model_path": str(DEFAULT_MODEL_PATH),
                "conf": 0.25,
                "imgsz": 640,
                "device": "",
                "recursive": False,
            },
            "classes": [{"id": 0, "name": "class_0"}],
            "references": [],
            "current_reference_id": None,
            "images": [],
            "current_image_id": None,
            "batches": [],
            "status_message": "No image directory or video is open.",
        }

    def _load_or_default(self) -> dict[str, Any]:
        if not self.session_path.exists():
            return self._default_state()
        try:
            return json.loads(self.session_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return self._default_state()

    def save(self) -> None:
        self.session_path.write_text(
            json.dumps(self.state, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def with_lock(self, func):
        with self.lock:
            result = func()
            self.save()
            return result


store = SessionStore(SESSION_PATH)
MODEL_CACHE: dict[str, Any] = {}


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


def dialog_initial_dir(current_path: str | None) -> str:
    if not current_path:
        return str(PROJECT_ROOT)
    path = Path(current_path).expanduser()
    if path.exists():
        return str(path if path.is_dir() else path.parent)
    if path.parent.exists():
        return str(path.parent)
    return str(PROJECT_ROOT)


def ask_path_dialog(request: PathDialogRequest) -> str | None:
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError as exc:  # pragma: no cover
        raise HTTPException(status_code=500, detail="Native path selection dialogs are unavailable in this environment.") from exc

    initial_dir = dialog_initial_dir(request.current_path)
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    root.update()
    try:
        if request.dialog_type == "input_path":
            if request.source_type == "video":
                return filedialog.askopenfilename(
                    title="Select video file",
                    initialdir=initial_dir,
                    filetypes=[
                        ("Video files", "*.mp4 *.avi *.mov *.mkv *.wmv *.flv *.webm *.m4v"),
                        ("All files", "*.*"),
                    ],
                ) or None
            return filedialog.askdirectory(
                title="Select image directory",
                initialdir=initial_dir,
                mustexist=True,
            ) or None

        if request.dialog_type == "model_path":
            return filedialog.askopenfilename(
                title="Select model file",
                initialdir=initial_dir,
                filetypes=[
                    ("PyTorch model", "*.pt"),
                    ("All files", "*.*"),
                ],
            ) or None

        return filedialog.askdirectory(
            title="SelectDirectory",
            initialdir=initial_dir,
            mustexist=False,
        ) or None
    finally:
        root.destroy()


def resolve_existing_path(path_str: str) -> Path:
    path = Path(path_str).expanduser().resolve()
    if not path.exists():
        raise HTTPException(status_code=400, detail=f"Path does not exist: {path}")
    return path


def ensure_parent(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


def image_size(image_path: Path) -> tuple[int, int]:
    image = Image.open(image_path).convert("RGB")
    size = image.size
    image.close()
    return size


def source_image_from_entry(entry: dict[str, Any]) -> SourceImage:
    return SourceImage(
        src_path=Path(entry["path"]),
        relative_stem=Path(entry["relative_stem"]),
        output_image_path=Path(entry["output_image_path"]),
        output_label_path=Path(entry["label_path"]),
        output_pred_path=Path(entry["prediction_path"]),
        output_vis_path=Path(entry["vis_path"]),
    )


def normalize_classes(classes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    normalized: list[dict[str, Any]] = []
    for index, item in enumerate(classes):
        name = str(item.get("name", f"class_{index}")).strip() or f"class_{index}"
        normalized.append({"id": index, "name": name})
    return normalized or [{"id": 0, "name": "class_0"}]


def normalize_boxes(
    boxes: list[dict[str, Any]],
    classes: list[dict[str, Any]],
    width: int,
    height: int,
) -> list[dict[str, Any]]:
    max_class_id = len(classes) - 1
    normalized: list[dict[str, Any]] = []
    for item in boxes:
        x1 = max(0.0, min(float(item["x1"]), width))
        y1 = max(0.0, min(float(item["y1"]), height))
        x2 = max(0.0, min(float(item["x2"]), width))
        y2 = max(0.0, min(float(item["y2"]), height))
        if abs(x2 - x1) < 2 or abs(y2 - y1) < 2:
            continue
        normalized.append(
            {
                "id": str(item.get("id") or uuid.uuid4()),
                "class_id": max(0, min(int(item["class_id"]), max_class_id)),
                "x1": min(x1, x2),
                "y1": min(y1, y2),
                "x2": max(x1, x2),
                "y2": max(y1, y2),
                "confidence": (
                    None if item.get("confidence") is None else float(item["confidence"])
                ),
            }
        )
    return normalized


def classes_map(classes: list[dict[str, Any]]) -> dict[int, str]:
    return {int(item["id"]): str(item["name"]) for item in classes}


def write_dataset_yaml_for_state(state: dict[str, Any]) -> None:
    source = state.get("source")
    if not source:
        return
    save_dataset_yaml(Path(source["output_dir"]), classes_map(state["classes"]))


def ensure_output_image(entry: dict[str, Any]) -> None:
    src = Path(entry["path"])
    out = Path(entry["output_image_path"])
    ensure_parent(out)
    if not out.exists():
        shutil.copy2(src, out)


def detections_from_boxes(
    boxes: list[dict[str, Any]],
    classes: list[dict[str, Any]],
) -> list[Detection]:
    label_map = classes_map(classes)
    detections: list[Detection] = []
    for box in boxes:
        detections.append(
            Detection(
                class_id=int(box["class_id"]),
                class_name=label_map.get(int(box["class_id"]), f"class_{box['class_id']}"),
                confidence=box.get("confidence"),
                x1=float(box["x1"]),
                y1=float(box["y1"]),
                x2=float(box["x2"]),
                y2=float(box["y2"]),
            )
        )
    return detections


def write_annotation_outputs(
    image_entry: dict[str, Any],
    boxes: list[dict[str, Any]],
    classes: list[dict[str, Any]],
) -> None:
    ensure_output_image(image_entry)
    source_image = source_image_from_entry(image_entry)
    label_map = classes_map(classes)
    detections = detections_from_boxes(boxes, classes)
    size = (int(image_entry["width"]), int(image_entry["height"]))
    save_yolo_label(Path(image_entry["label_path"]), detections, size)
    write_prediction_json(
        output_path=Path(image_entry["prediction_path"]),
        source_image=source_image,
        image_size=size,
        detections=detections,
        label_map=label_map,
    )
    vis_image = draw_detections(Path(image_entry["path"]), detections)
    ensure_parent(Path(image_entry["vis_path"]))
    vis_image.save(image_entry["vis_path"])


def file_number_from_name(path: Path) -> int | None:
    matches = re.findall(r"(\d+)", path.stem)
    if not matches:
        return None
    return int(matches[-1])


def default_output_dir(input_path: Path, kind: str) -> Path:
    if kind == "directory":
        return (input_path / "annotator_output").resolve()
    return (input_path.parent / f"{input_path.stem}_output").resolve()


def default_frames_dir(video_path: Path) -> Path:
    return (video_path.parent / f"{video_path.stem}_frames").resolve()


def build_image_entries(
    input_root: Path,
    output_dir: Path,
    recursive: bool,
) -> list[dict[str, Any]]:
    output_dirs = ensure_output_layout(output_dir)
    image_paths = collect_source_paths(input_root, recursive=recursive)
    source_images = build_source_images(image_paths, input_root, output_dirs)
    entries: list[dict[str, Any]] = []
    for source_image in source_images:
        ensure_parent(source_image.output_image_path)
        if not source_image.output_image_path.exists():
            shutil.copy2(source_image.src_path, source_image.output_image_path)
        width, height = image_size(source_image.src_path)
        entries.append(
            {
                "id": uuid.uuid4().hex,
                "path": str(source_image.src_path),
                "file_name": source_image.src_path.name,
                "relative_path": str(
                    source_image.src_path.name
                    if input_root.is_file()
                    else source_image.src_path.relative_to(input_root)
                ),
                "relative_stem": str(source_image.relative_stem),
                "file_number": file_number_from_name(source_image.src_path),
                "width": width,
                "height": height,
                "output_image_path": str(source_image.output_image_path),
                "label_path": str(source_image.output_label_path),
                "prediction_path": str(source_image.output_pred_path),
                "vis_path": str(source_image.output_vis_path),
                "annotations": [],
                "annotation_source": "empty",
                "last_batch_id": None,
            }
        )
    return entries


def make_reference_entry(
    image_entry: dict[str, Any],
    boxes: list[dict[str, Any]] | None,
    created_from: str,
) -> dict[str, Any]:
    return {
        "id": uuid.uuid4().hex,
        "image_id": image_entry["id"],
        "name": image_entry["file_name"],
        "boxes": boxes or [],
        "created_from": created_from,
        "created_at": now_iso(),
    }


def get_state() -> dict[str, Any]:
    return store.state


def get_image_entry(image_id: str) -> dict[str, Any]:
    for item in get_state()["images"]:
        if item["id"] == image_id:
            return item
    raise HTTPException(status_code=404, detail=f"Image not found: {image_id}")


def get_reference_entry(reference_id: str) -> dict[str, Any]:
    for item in get_state()["references"]:
        if item["id"] == reference_id:
            return item
    raise HTTPException(status_code=404, detail=f"Reference image not found: {reference_id}")


def get_current_reference() -> dict[str, Any] | None:
    state = get_state()
    current_reference_id = state.get("current_reference_id")
    if current_reference_id is None:
        return None
    return get_reference_entry(current_reference_id)


def get_current_image() -> dict[str, Any] | None:
    state = get_state()
    current_image_id = state.get("current_image_id")
    if current_image_id is None:
        return None
    return get_image_entry(current_image_id)


def image_payload(entry: dict[str, Any]) -> dict[str, Any]:
    return {
        "id": entry["id"],
        "file_name": entry["file_name"],
        "file_number": entry["file_number"],
        "width": entry["width"],
        "height": entry["height"],
        "annotation_count": len(entry["annotations"]),
        "annotation_source": entry["annotation_source"],
        "last_batch_id": entry["last_batch_id"],
    }


def current_image_payload(entry: dict[str, Any]) -> dict[str, Any]:
    payload = image_payload(entry)
    payload.update(
        {
            "boxes": entry["annotations"],
            "source_url": f"/api/images/{entry['id']}/source",
            "vis_url": f"/api/images/{entry['id']}/vis?ts={entry['last_batch_id'] or 'manual'}",
            "label_path": entry["label_path"],
            "prediction_path": entry["prediction_path"],
        }
    )
    return payload


def reference_payload(entry: dict[str, Any]) -> dict[str, Any]:
    image_entry = get_image_entry(entry["image_id"])
    return {
        "id": entry["id"],
        "image_id": entry["image_id"],
        "name": entry["name"],
        "created_from": entry["created_from"],
        "created_at": entry["created_at"],
        "box_count": len(entry["boxes"]),
        "source_url": f"/api/images/{image_entry['id']}/source",
        "boxes": entry["boxes"],
    }


def session_payload() -> dict[str, Any]:
    state = get_state()
    current_reference = get_current_reference()
    current_image = get_current_image()
    return {
        "source": state["source"],
        "settings": state["settings"],
        "classes": state["classes"],
        "references": [
            {
                "id": item["id"],
                "image_id": item["image_id"],
                "name": item["name"],
                "created_from": item["created_from"],
                "created_at": item["created_at"],
                "box_count": len(item["boxes"]),
            }
            for item in state["references"]
        ],
        "images": [image_payload(item) for item in state["images"]],
        "batches": state["batches"],
        "current_reference_id": state["current_reference_id"],
        "current_image_id": state["current_image_id"],
        "current_reference": None if current_reference is None else reference_payload(current_reference),
        "current_image": None if current_image is None else current_image_payload(current_image),
        "status_message": state["status_message"],
    }


def get_model(model_path: str):
    key = str(Path(model_path).expanduser().resolve())
    if key not in MODEL_CACHE:
        from ultralytics import YOLOE

        MODEL_CACHE[key] = YOLOE(key)
    return MODEL_CACHE[key]


def visual_prompts_from_reference(reference: dict[str, Any]) -> dict[str, list[Any]]:
    boxes = reference["boxes"]
    if not boxes:
        raise HTTPException(status_code=400, detail="The current reference image has no boxes.")
    return {
        "bboxes": [[box["x1"], box["y1"], box["x2"], box["y2"]] for box in boxes],
        "cls": [int(box["class_id"]) for box in boxes],
    }


def filter_images_by_selector(images: list[dict[str, Any]], selector: str | None) -> list[dict[str, Any]]:
    selector = (selector or "").strip()
    if not selector:
        return images
    values: set[int] = set()
    for part in selector.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            left, right = part.split("-", 1)
            start = int(left.strip())
            end = int(right.strip())
            if end < start:
                start, end = end, start
            values.update(range(start, end + 1))
        else:
            values.add(int(part))
    filtered = [item for item in images if item["file_number"] in values]
    if not filtered:
        raise HTTPException(status_code=400, detail=f"No images match the selected ID range: {selector}")
    return filtered


def update_settings_from_request(state: dict[str, Any], request: OpenSourceRequest | AutoLabelRequest) -> None:
    if getattr(request, "model_path", None):
        state["settings"]["model_path"] = str(Path(request.model_path).expanduser().resolve())
    if getattr(request, "conf", None) is not None:
        state["settings"]["conf"] = float(request.conf)
    if getattr(request, "imgsz", None) is not None:
        state["settings"]["imgsz"] = int(request.imgsz)
    if getattr(request, "device", None) is not None:
        state["settings"]["device"] = request.device or ""


def auto_label_images(request: AutoLabelRequest) -> dict[str, Any]:
    state = get_state()
    if not state["source"]:
        raise HTTPException(status_code=400, detail="Open an image directory or video first.")

    update_settings_from_request(state, request)
    model_path = state["settings"].get("model_path")
    if not model_path:
        raise HTTPException(status_code=400, detail="Enter the YOLOE model path first.")

    reference = get_reference_entry(request.reference_id or state["current_reference_id"])
    reference_image = get_image_entry(reference["image_id"])
    target_images = filter_images_by_selector(state["images"], request.selection_spec)
    visual_prompts = visual_prompts_from_reference(reference)
    label_map = classes_map(state["classes"])
    model = get_model(model_path)
    from ultralytics.models.yolo.yoloe import YOLOEVPSegPredictor

    batch_id = uuid.uuid4().hex[:10]
    for image_entry in target_images:
        results = model.predict(
            source=image_entry["path"],
            refer_image=reference_image["path"],
            visual_prompts=visual_prompts,
            predictor=YOLOEVPSegPredictor,
            conf=float(state["settings"]["conf"]),
            imgsz=int(state["settings"]["imgsz"]),
            device=state["settings"]["device"] or None,
            verbose=False,
        )
        detections = [] if not results else result_to_detections(results[0], label_map=label_map)
        image_entry["annotations"] = [
            {
                "id": uuid.uuid4().hex,
                "class_id": det.class_id,
                "x1": det.x1,
                "y1": det.y1,
                "x2": det.x2,
                "y2": det.y2,
                "confidence": det.confidence,
            }
            for det in detections
        ]
        image_entry["annotation_source"] = "auto"
        image_entry["last_batch_id"] = batch_id
        write_annotation_outputs(image_entry, image_entry["annotations"], state["classes"])

    batch = {
        "id": batch_id,
        "created_at": now_iso(),
        "reference_id": reference["id"],
        "reference_name": reference["name"],
        "selector": (request.selection_spec or "").strip() or "All",
        "image_ids": [item["id"] for item in target_images],
        "n_images": len(target_images),
    }
    state["batches"].insert(0, batch)
    state["current_image_id"] = target_images[0]["id"]
    state["status_message"] = f"Automatic annotation complete: {len(target_images)} images, reference {reference['name']}."
    write_dataset_yaml_for_state(state)
    return {
        "batch": batch,
        "current_image": current_image_payload(get_current_image()),
        "session": session_payload(),
    }


app = FastAPI(title="Annotator Web")
app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/")
def root() -> FileResponse:
    return FileResponse(WEB_DIR / "index.html")


@app.get("/api/session")
def api_session() -> dict[str, Any]:
    with store.lock:
        return session_payload()


@app.post("/api/dialog/path")
def api_dialog_path(request: PathDialogRequest) -> dict[str, Any]:
    selected_path = ask_path_dialog(request)
    return {"path": selected_path}


@app.post("/api/open-source")
def api_open_source(request: OpenSourceRequest) -> dict[str, Any]:
    def _run() -> dict[str, Any]:
        source_path = resolve_existing_path(request.input_path)
        if request.source_type == "directory" and not source_path.is_dir():
            raise HTTPException(status_code=400, detail=f"Not an image directory: {source_path}")
        if request.source_type == "video" and not source_path.is_file():
            raise HTTPException(status_code=400, detail=f"Not a video file: {source_path}")

        if request.source_type == "video":
            frames_dir = Path(request.frames_dir).expanduser().resolve() if request.frames_dir else default_frames_dir(source_path)
            frames_dir.mkdir(parents=True, exist_ok=True)
            if request.fps <= 0:
                raise HTTPException(status_code=400, detail="fps must be greater than 0.")
            sample_video(
                input_video_fpath=source_path,
                output_dir=frames_dir,
                sample_fps=request.fps,
                max_n_imgs=None,
            )
            image_root = frames_dir
        else:
            image_root = source_path
            frames_dir = None

        output_dir = Path(request.output_dir).expanduser().resolve() if request.output_dir else default_output_dir(source_path, request.source_type)
        images = build_image_entries(image_root, output_dir, recursive=request.recursive)
        if not images:
            raise HTTPException(status_code=400, detail="No images available for processing.")

        first_image = images[0]
        state = store._default_state()
        state["source"] = {
            "source_type": request.source_type,
            "input_path": str(source_path),
            "image_dir": str(image_root),
            "frames_dir": None if frames_dir is None else str(frames_dir),
            "output_dir": str(output_dir),
            "fps": request.fps,
            "recursive": request.recursive,
        }
        state["images"] = images
        state["classes"] = [{"id": 0, "name": "class_0"}]
        reference = make_reference_entry(first_image, boxes=[], created_from="Default reference image on first open")
        state["references"] = [reference]
        state["current_reference_id"] = reference["id"]
        state["current_image_id"] = first_image["id"]
        state["status_message"] = f"Opened {len(images)} images; default reference: {first_image['file_name']}."
        update_settings_from_request(state, request)
        store.state = state
        write_dataset_yaml_for_state(state)
        return session_payload()

    return store.with_lock(_run)


@app.post("/api/reference/select")
def api_select_reference(request: SelectReferenceRequest) -> dict[str, Any]:
    def _run() -> dict[str, Any]:
        reference = get_reference_entry(request.reference_id)
        state = get_state()
        state["current_reference_id"] = reference["id"]
        state["current_image_id"] = reference["image_id"]
        state["status_message"] = f"Switched reference image: {reference['name']}"
        return {
            "reference": reference_payload(reference),
            "current_image": current_image_payload(get_image_entry(reference["image_id"])),
            "session": session_payload(),
        }

    return store.with_lock(_run)


@app.post("/api/reference/save")
def api_save_reference(request: SaveReferenceRequest) -> dict[str, Any]:
    def _run() -> dict[str, Any]:
        state = get_state()
        image_entry = get_image_entry(request.image_id)
        state["classes"] = normalize_classes([item.model_dump() for item in request.classes])
        boxes = normalize_boxes(
            [item.model_dump() for item in request.boxes],
            state["classes"],
            image_entry["width"],
            image_entry["height"],
        )
        if request.reference_id:
            reference = get_reference_entry(request.reference_id)
            reference["image_id"] = image_entry["id"]
            reference["name"] = image_entry["file_name"]
            reference["boxes"] = boxes
            reference["created_at"] = now_iso()
        else:
            reference = make_reference_entry(image_entry, boxes=boxes, created_from="Manually saved reference image")
            state["references"].insert(0, reference)
        state["current_reference_id"] = reference["id"]
        state["status_message"] = f"Saved reference image: {reference['name']}, {len(boxes)} boxes."
        write_dataset_yaml_for_state(state)
        return {
            "reference": reference_payload(reference),
            "session": session_payload(),
        }

    return store.with_lock(_run)


@app.post("/api/reference/from-image")
def api_reference_from_image(request: CreateReferenceFromImageRequest) -> dict[str, Any]:
    def _run() -> dict[str, Any]:
        state = get_state()
        image_entry = get_image_entry(request.image_id)
        reference = make_reference_entry(
            image_entry,
            boxes=[dict(item) for item in image_entry["annotations"]],
            created_from="Created from review results",
        )
        state["references"].insert(0, reference)
        state["current_reference_id"] = reference["id"]
        state["current_image_id"] = image_entry["id"]
        state["status_message"] = f"Set {image_entry['file_name']} as the new reference image."
        return {
            "reference": reference_payload(reference),
            "session": session_payload(),
        }

    return store.with_lock(_run)


@app.post("/api/image/select")
def api_select_image(request: SelectImageRequest) -> dict[str, Any]:
    def _run() -> dict[str, Any]:
        image_entry = get_image_entry(request.image_id)
        state = get_state()
        state["current_image_id"] = image_entry["id"]
        state["status_message"] = f"Switched to image: {image_entry['file_name']}"
        return {
            "image": current_image_payload(image_entry),
            "session": session_payload(),
        }

    return store.with_lock(_run)


@app.post("/api/image/save")
def api_save_image(request: SaveImageRequest) -> dict[str, Any]:
    def _run() -> dict[str, Any]:
        state = get_state()
        image_entry = get_image_entry(request.image_id)
        image_entry["annotations"] = normalize_boxes(
            [item.model_dump() for item in request.boxes],
            state["classes"],
            image_entry["width"],
            image_entry["height"],
        )
        image_entry["annotation_source"] = "manual"
        write_annotation_outputs(image_entry, image_entry["annotations"], state["classes"])
        state["current_image_id"] = image_entry["id"]
        state["status_message"] = f"Saved annotations for {image_entry['file_name']}."
        write_dataset_yaml_for_state(state)
        return {
            "image": current_image_payload(image_entry),
            "session": session_payload(),
        }

    return store.with_lock(_run)


@app.post("/api/auto-label/run")
def api_auto_label(request: AutoLabelRequest) -> dict[str, Any]:
    return store.with_lock(lambda: auto_label_images(request))


@app.get("/api/images/{image_id}/source")
def api_image_source(image_id: str) -> FileResponse:
    entry = get_image_entry(image_id)
    return FileResponse(entry["path"])


@app.get("/api/images/{image_id}/vis")
def api_image_vis(image_id: str) -> FileResponse:
    entry = get_image_entry(image_id)
    vis_path = Path(entry["vis_path"])
    path = vis_path if vis_path.exists() else Path(entry["path"])
    return FileResponse(path)

