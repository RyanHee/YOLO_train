#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Sample frames from a video at a target fps and dump them to an output directory."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sample frames from a video at the specified fps and save them as images."
    )
    parser.add_argument(
        "--input_video_fpath",
        type=Path,
        default = "data/input.mp4",
        help="Input video file path.",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default = "data\\YOLOE_ex2_test_imgs",
        help="Directory where sampled images will be written.",
    )
    parser.add_argument(
        "--fps",
        type=float,
        default = 1,
        help="Sampling fps. For example, 0.1 means one image every 10 seconds.",
    )
    parser.add_argument(
        "--max-n-imgs",
        type=int,
        default=None,
        help="Write at most this many sampled images. Default: no limit",
    )
    return parser.parse_args()


def validate_args(args: argparse.Namespace) -> tuple[Path, Path, float, int | None]:
    input_video_fpath = args.input_video_fpath.resolve()
    output_dir = args.output_dir.resolve()
    fps = float(args.fps)
    max_n_imgs = args.max_n_imgs

    if not input_video_fpath.exists():
        raise FileNotFoundError(f"Input video not found: {input_video_fpath}")
    if not input_video_fpath.is_file():
        raise ValueError(f"Input video path is not a file: {input_video_fpath}")
    if fps <= 0:
        raise ValueError("--fps must be > 0.")
    if max_n_imgs is not None and max_n_imgs <= 0:
        raise ValueError("--max-n-imgs must be > 0 when provided.")

    output_dir.mkdir(parents=True, exist_ok=True)
    return input_video_fpath, output_dir, fps, max_n_imgs


def sample_video(
    input_video_fpath: Path,
    output_dir: Path,
    sample_fps: float,
    max_n_imgs: int | None,
) -> int:
    try:
        import cv2
    except ImportError as exc:
        raise ImportError(
            "This script requires opencv-python. Install it with `pip install opencv-python`."
        ) from exc

    capture = cv2.VideoCapture(str(input_video_fpath))
    if not capture.isOpened():
        raise ValueError(f"Failed to open video: {input_video_fpath}")

    video_fps = float(capture.get(cv2.CAP_PROP_FPS))
    if video_fps <= 0:
        capture.release()
        raise ValueError(f"Failed to read FPS from video: {input_video_fpath}")

    sample_interval_seconds = 1.0 / sample_fps
    next_sample_time = 0.0
    frame_index = 0
    export_index = 0
    video_stem = input_video_fpath.stem

    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break

            timestamp_seconds = frame_index / video_fps
            if timestamp_seconds + 1e-9 < next_sample_time:
                frame_index += 1
                continue

            image_name = f"{video_stem}_frame_{export_index:06d}.jpg"
            image_path = output_dir / image_name

            ok_encode, encoded = cv2.imencode(".jpg", frame)
            if not ok_encode:
                raise ValueError(f"Failed to encode frame image: {image_path}")
            try:
                encoded.tofile(str(image_path))
            except OSError as exc:
                raise ValueError(f"Failed to write frame image: {image_path}") from exc
            if not image_path.exists():
                raise ValueError(f"Failed to write frame image: {image_path}")

            export_index += 1
            next_sample_time += sample_interval_seconds
            frame_index += 1

            if max_n_imgs is not None and export_index >= max_n_imgs:
                break
    finally:
        capture.release()

    return export_index


def main() -> None:
    args = parse_args()
    input_video_fpath, output_dir, sample_fps, max_n_imgs = validate_args(args)
    n_images = sample_video(
        input_video_fpath=input_video_fpath,
        output_dir=output_dir,
        sample_fps=sample_fps,
        max_n_imgs=max_n_imgs,
    )
    print(f"input_video_fpath={input_video_fpath}")
    print(f"output_dir={output_dir}")
    print(f"fps={sample_fps}")
    print(f"max_n_imgs={max_n_imgs}")
    print(f"n_images={n_images}")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(str(exc), file=sys.stderr)
        raise
