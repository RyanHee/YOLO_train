#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Combine multiple YOLO datasets into one Ultralytics dataset without copying images.

This script creates:
  - a unified dataset.yaml
  - train.txt / val.txt / test.txt manifests
  - remapped proxy labels only where class IDs must change
  - linked proxy images only for datasets that need remapped labels

The default class order is:
  1. all classes from the first dataset, in its existing order
  2. unseen classes from later datasets, appended in encounter order

Config example:
{
  "output_dir": "E:/COCO_proc/data/combined_yolo",
  "datasets": [
    {
      "name": "coco",
      "yaml": "E:/COCO_YOLO/dataset.yaml"
    },
    {
      "name": "extra10",
      "yaml": "E:/EXTRA10_YOLO/dataset.yaml",
      "rename": {
        "aeroplane": "airplane"
      }
    }
  ]
}

NOTE: 
- first datasets should be the largest 
- later datasets will be copied since class ids may be remapped and label files have to be re-written
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import shutil
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

import zutils

IMG_SUFFIXES = {
    ".bmp",
    ".dng",
    ".jpeg",
    ".jpg",
    ".mpo",
    ".png",
    ".tif",
    ".tiff",
    ".webp",
    ".pfm",
    ".heic",
}
SPLIT_KEYS = ("train", "val", "test")


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    yaml_path: Path
    rename: dict[str, str]
    splits: tuple[str, ...]
    use_original_paths_if_possible: bool


@dataclass
class LoadedDataset:
    spec: DatasetSpec
    root: Path
    split_sources: dict[str, str | list[str]]
    local_names: list[str]
    canonical_names: list[str]
    local_to_global: dict[int, int]
    requires_proxy: bool = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Combine multiple YOLO datasets for Ultralytics without copying images."
    )
    parser.add_argument(
        "config",
        type=Path,
        help="Path to a JSON config file.",
    )
    parser.add_argument(
        "--link-mode",
        choices=("auto", "hardlink", "symlink", "copy"),
        default="auto",
        help=(
            "How to materialize proxy images for remapped datasets. "
            "Default: auto (hardlink, then symlink, then fail)."
        ),
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="Remove previously generated files in output_dir before rebuilding.",
    )
    return parser.parse_args()


def parse_names(raw_names: Any) -> list[str]:
    if isinstance(raw_names, list):
        return [str(name) for name in raw_names]
    if isinstance(raw_names, dict):
        indexed_names = {int(key): str(value) for key, value in raw_names.items()}
        return [indexed_names[index] for index in sorted(indexed_names)]
    raise ValueError("dataset yaml must contain 'names' as a list or dict")


def resolve_dataset_root(dataset_yaml_path: Path, data: dict[str, Any]) -> Path:
    raw_path = data.get("path")
    if raw_path:
        root = Path(raw_path)
        if not root.is_absolute():
            root = (dataset_yaml_path.parent / root).resolve()
        else:
            root = root.resolve()
        return root
    return dataset_yaml_path.parent.resolve()


def resolve_split_source(root: Path, value: str | list[str]) -> str | list[str]:
    if isinstance(value, str):
        return str(resolve_source_path(root, value))
    if isinstance(value, list):
        return [str(resolve_source_path(root, item)) for item in value]
    raise ValueError(f"Unsupported split value: {value!r}")


def resolve_source_path(root: Path, raw_value: str) -> Path:
    path = Path(raw_value)
    if path.is_absolute():
        return path.resolve()
    return (root / path).resolve()


def load_dataset_spec(raw_spec: dict[str, Any]) -> DatasetSpec:
    if "name" not in raw_spec or "yaml" not in raw_spec:
        raise ValueError("Each dataset entry must contain 'name' and 'yaml'.")
    splits = raw_spec.get("splits", ["train", "val"])
    for split in splits:
        if split not in SPLIT_KEYS:
            raise ValueError(f"Unsupported split {split!r}; use any of {SPLIT_KEYS}.")
    return DatasetSpec(
        name=str(raw_spec["name"]),
        yaml_path=Path(raw_spec["yaml"]).resolve(),
        rename={str(k): str(v) for k, v in raw_spec.get("rename", {}).items()},
        splits=tuple(str(split) for split in splits),
        use_original_paths_if_possible=bool(raw_spec.get("use_original_paths_if_possible", True)),
    )


def load_dataset(spec: DatasetSpec) -> LoadedDataset:
    with spec.yaml_path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle)

    if "names" not in data:
        raise ValueError(f"{spec.yaml_path} does not define 'names'.")

    root = resolve_dataset_root(spec.yaml_path, data)
    local_names = parse_names(data["names"])
    canonical_names = [spec.rename.get(name, name) for name in local_names]

    split_sources: dict[str, str | list[str]] = {}
    for split in spec.splits:
        if split not in data:
            raise ValueError(f"{spec.yaml_path} does not define split '{split}'.")
        split_sources[split] = resolve_split_source(root, data[split])

    return LoadedDataset(
        spec=spec,
        root=root,
        split_sources=split_sources,
        local_names=local_names,
        canonical_names=canonical_names,
        local_to_global={},
    )


def build_global_names(config: dict[str, Any], datasets: list[LoadedDataset]) -> list[str]:
    explicit_names = config.get("global_names")
    if explicit_names is not None:
        return [str(name) for name in explicit_names]

    global_names: list[str] = []
    seen: set[str] = set()
    for dataset in datasets:
        for name in dataset.canonical_names:
            if name not in seen:
                seen.add(name)
                global_names.append(name)
    return global_names


def assign_class_mappings(datasets: list[LoadedDataset], global_names: list[str]) -> None:
    global_index = {name: idx for idx, name in enumerate(global_names)}
    if len(global_index) != len(global_names):
        raise ValueError("global_names contains duplicates.")

    for dataset in datasets:
        dataset.local_to_global = {
            local_idx: global_index[canonical_name]
            for local_idx, canonical_name in enumerate(dataset.canonical_names)
        }
        dataset.requires_proxy = any(local_idx != global_idx for local_idx, global_idx in dataset.local_to_global.items())


def iter_image_files(source: str | list[str]) -> list[Path]:
    paths = source if isinstance(source, list) else [source]
    image_files: list[Path] = []

    for raw_path in paths:
        path = Path(raw_path)
        if path.is_dir():
            matches = glob.glob(str(path / "**" / "*.*"), recursive=True)
            image_files.extend(
                Path(match).resolve()
                for match in matches
                if Path(match).suffix.lower() in IMG_SUFFIXES
            )
            continue

        if path.is_file() and path.suffix.lower() in IMG_SUFFIXES:
            image_files.append(path.resolve())
            continue

        if path.is_file():
            with path.open("r", encoding="utf-8") as handle:
                for raw_line in handle:
                    line = raw_line.strip()
                    if not line:
                        continue
                    if line.startswith("./"):
                        resolved = (path.parent / line[2:]).resolve()
                    else:
                        resolved = Path(line)
                        if not resolved.is_absolute():
                            resolved = (path.parent / resolved).resolve()
                    if resolved.suffix.lower() in IMG_SUFFIXES:
                        image_files.append(resolved)
            continue

        raise FileNotFoundError(f"Image source does not exist: {path}")

    return sorted(image_files)


def img_to_label_path(image_path: Path) -> Path:
    parts = list(image_path.parts)
    for index in range(len(parts) - 1, -1, -1):
        if parts[index].lower() == "images":
            parts[index] = "labels"
            return Path(*parts).with_suffix(".txt")
    raise ValueError(f"Cannot infer label path for image without an 'images' directory: {image_path}")


def relative_under_images(image_path: Path) -> Path:
    parts = list(image_path.parts)
    for index in range(len(parts) - 1, -1, -1):
        if parts[index].lower() == "images":
            return Path(*parts[index + 1 :])
    return Path(image_path.name)


def ensure_clean_output(output_dir: Path) -> None:
    if output_dir.exists():
        for name in ("images", "labels", "train.txt", "val.txt", "test.txt", "dataset.yaml", "merge_summary.json"):
            target = output_dir / name
            if target.is_dir():
                shutil.rmtree(target)
            elif target.exists():
                target.unlink()


def materialize_link(src: Path, dst: Path, link_mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return

    if link_mode == "hardlink":
        os.link(src, dst)
        return

    if link_mode == "symlink":
        os.symlink(src, dst)
        return

    if link_mode == "copy":
        shutil.copy2(src, dst)
        return

    if link_mode == "auto":
        errors: list[str] = []
        for name, fn in (
            ("hardlink", lambda: os.link(src, dst)),
            ("symlink", lambda: os.symlink(src, dst)),
        ):
            try:
                fn()
                return
            except OSError as exc:
                errors.append(f"{name}: {exc}")
        joined = "; ".join(errors)
        raise OSError(
            f"Unable to create a proxy image for {src} -> {dst}. "
            f"Tried hardlink and symlink without copying. Details: {joined}"
        )

    raise ValueError(f"Unsupported link mode: {link_mode}")


def remap_label_file(src: Path, dst: Path, local_to_global: dict[int, int]) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)

    if not src.exists():
        dst.write_text("", encoding="utf-8")
        return

    raw_text = src.read_text(encoding="utf-8").strip()
    if not raw_text:
        dst.write_text("", encoding="utf-8")
        return

    remapped_lines: list[str] = []
    for line_number, line in enumerate(raw_text.splitlines(), start=1):
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        try:
            local_class_id = int(parts[0])
        except ValueError as exc:
            raise ValueError(f"{src}:{line_number} does not start with an integer class id.") from exc

        if local_class_id not in local_to_global:
            raise ValueError(f"{src}:{line_number} uses unknown class id {local_class_id}.")

        parts[0] = str(local_to_global[local_class_id])
        remapped_lines.append(" ".join(parts))

    dst.write_text("\n".join(remapped_lines) + "\n", encoding="utf-8")


def build_split_manifest(
    dataset: LoadedDataset,
    split: str,
    output_dir: Path,
    link_mode: str,
) -> list[str]:
    source = dataset.split_sources[split]
    image_files = iter_image_files(source)
    manifest_lines: list[str] = []

    if not dataset.requires_proxy and dataset.spec.use_original_paths_if_possible:
        return [str(path) for path in image_files]

    for image_path in image_files:
        relative_path = relative_under_images(image_path)
        proxy_image_path = output_dir / "images" / dataset.spec.name / relative_path
        proxy_label_path = output_dir / "labels" / dataset.spec.name / relative_path.with_suffix(".txt")
        source_label_path = img_to_label_path(image_path)

        materialize_link(image_path, proxy_image_path, link_mode=link_mode)
        remap_label_file(source_label_path, proxy_label_path, dataset.local_to_global)
        manifest_lines.append(str(proxy_image_path))

    return manifest_lines


def write_manifest(path: Path, entries: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(entries) + "\n", encoding="utf-8")


def write_dataset_yaml(output_dir: Path, split_entries: dict[str, list[str]], global_names: list[str]) -> None:
    lines = [f"path: {output_dir.as_posix()}"]
    for split in SPLIT_KEYS:
        if split in split_entries:
            lines.append(f"{split}: {split}.txt")
    lines.append("names:")
    for idx, name in enumerate(global_names):
        lines.append(f"  {idx}: {name}")
    (output_dir / "dataset.yaml").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_summary(output_dir: Path, datasets: list[LoadedDataset], global_names: list[str]) -> None:
    summary = {
        "global_names": global_names,
        "datasets": [
            {
                "name": dataset.spec.name,
                "yaml": str(dataset.spec.yaml_path),
                "requires_proxy": dataset.requires_proxy,
                "use_original_paths_if_possible": dataset.spec.use_original_paths_if_possible,
                "local_names": dataset.local_names,
                "canonical_names": dataset.canonical_names,
                "local_to_global": dataset.local_to_global,
            }
            for dataset in datasets
        ],
    }
    (output_dir / "merge_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def main(iparams=None) -> None:
    if iparams is None:
        args = parse_args()
        config = zutils.load_json(args.config)
        to_clean = args.clean
        link_mode = args.link_mode
    else:
        config = zutils.load_json(Path(iparams['config']))
        to_clean = iparams.get('clean', False)
        link_mode = iparams.get('link_mode', 'auto')

    raw_datasets = config.get("datasets")
    if not raw_datasets:
        raise ValueError("Config must contain a non-empty 'datasets' list.")

    output_dir = Path(config["output_dir"]).resolve()
    datasets = [load_dataset(load_dataset_spec(raw_spec)) for raw_spec in raw_datasets]
    global_names = build_global_names(config, datasets)
    assign_class_mappings(datasets, global_names)

    if to_clean:
        ensure_clean_output(output_dir)

    output_dir.mkdir(parents=True, exist_ok=True)

    split_entries: dict[str, list[str]] = {}
    for split in SPLIT_KEYS:
        entries: list[str] = []
        for dataset in datasets:
            if split not in dataset.split_sources:
                continue
            entries.extend(build_split_manifest(dataset, split, output_dir, link_mode))
        if entries:
            split_entries[split] = entries
            write_manifest(output_dir / f"{split}.txt", entries)

    if "train" not in split_entries or "val" not in split_entries:
        raise ValueError("Combined dataset must contain at least train and val entries.")

    write_dataset_yaml(output_dir, split_entries, global_names)
    write_summary(output_dir, datasets, global_names)

    print(f"Wrote combined dataset to {output_dir}")
    print(f"dataset.yaml: {output_dir / 'dataset.yaml'}")
    print(f"Class count: {len(global_names)}")
    for dataset in datasets:
        mode = "proxy labels/images" if dataset.requires_proxy else "original images/labels"
        print(f"- {dataset.spec.name}: {mode}")


dft_params = {
    'config': 'data\\combine_yolo_config.example.json',
    'clean': False,
    'link_mode': 'auto'
}

if __name__ == "__main__":
    main(iparams=dft_params)
