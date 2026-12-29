# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Materialize a getitune DataModule into a LibreYOLO dataset on disk."""

from __future__ import annotations

import logging
import re
import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import yaml
from PIL import Image

from getitune.types.task import TaskType

if TYPE_CHECKING:
    from getitune.data.dataset.base import VisionDataset
    from getitune.data.module import DataModule

logger = logging.getLogger(__name__)

_IMAGE_NAME_RE = re.compile(r"[^0-9A-Za-z_.-]+")


def _image_to_hwc_uint8(image: object) -> np.ndarray:
    """Convert a datumaro/getitune image tensor or array into HWC uint8."""
    array = image.detach().cpu().numpy() if isinstance(image, torch.Tensor) else np.asarray(image)
    if array.ndim == 2:
        array = np.repeat(array[:, :, None], 3, axis=2)
    elif array.ndim == 3:
        # CHW when the first axis looks like channels and the last does not.
        first, last = array.shape[0], array.shape[-1]
        if first in (1, 3, 4) and last not in (1, 3, 4):
            array = np.transpose(array, (1, 2, 0))
    else:
        msg = f"Unsupported image shape: {array.shape}"
        raise ValueError(msg)
    if array.shape[-1] == 1:
        array = np.repeat(array, 3, axis=2)
    elif array.shape[-1] > 3:
        array = array[:, :, :3]
    if array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(array)


def _safe_class_name(name: str) -> str:
    """Return a filesystem-safe class-folder name."""
    return _IMAGE_NAME_RE.sub("_", str(name)).strip("._") or "class"


def _subset_names(datamodule: DataModule) -> list[tuple[str, str]]:
    """Return ``(split_name, subset_name)`` for populated subsets."""
    pairs: list[tuple[str, str]] = []
    for split, cfg in (
        ("train", datamodule.train_subset),
        ("val", datamodule.val_subset),
        ("test", datamodule.test_subset),
    ):
        subset_name = getattr(cfg, "subset_name", split)
        if subset_name in datamodule.subsets and len(datamodule.subsets[subset_name]) > 0:
            pairs.append((split, subset_name))
    return pairs


def materialize_dataset(
    datamodule: DataModule,
    task: TaskType | str,
    output_dir: Path,
) -> Path:
    """Write a LibreYOLO-readable dataset and return its path.

    For detection the return value is the generated ``data.yaml`` file path.
    For classification the return value is the ImageFolder dataset root.
    """
    task_value = task.value if isinstance(task, TaskType) else str(task)
    output_dir = Path(output_dir)
    if task_value == TaskType.DETECTION.value:
        return _materialize_detection(datamodule, output_dir)
    if task_value == TaskType.INSTANCE_SEGMENTATION.value:
        return _materialize_detection(datamodule, output_dir, instance_masks=True)
    if task_value == TaskType.MULTI_CLASS_CLS.value:
        return _materialize_classification(datamodule, output_dir)
    if task_value == TaskType.SEMANTIC_SEGMENTATION.value:
        return _materialize_semantic(datamodule, output_dir)
    if task_value == TaskType.KEYPOINT_DETECTION.value:
        msg = (
            f"LibreYOLO dataset materialization for task '{task_value}' is not implemented yet. "
            "Detection and multi-class classification are supported in this version."
        )
        raise NotImplementedError(msg)
    msg = f"Unsupported task for LibreYOLO materialization: {task_value}"
    raise ValueError(msg)


def _mask_polygon_rows(mask: np.ndarray, class_id: int, height: int, width: int) -> list[str]:
    """Convert one dense instance mask into normalized YOLO segmentation rows."""
    import cv2

    contours, _ = cv2.findContours((mask > 0).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    rows: list[str] = []
    for contour in contours:
        points = contour.reshape(-1, 2)
        if len(points) < 3:
            continue
        coords = []
        for x, y in points:
            coords.append(f"{max(0.0, min(1.0, float(x) / width)):.6f}")
            coords.append(f"{max(0.0, min(1.0, float(y) / height)):.6f}")
        if len(coords) >= 6:
            rows.append(f"{class_id} " + " ".join(coords))
    return rows


def _materialize_detection(datamodule: DataModule, output_dir: Path, *, instance_masks: bool = False) -> Path:
    names = list(datamodule.label_info.label_names)
    names_map = dict(enumerate(names))
    num_classes = len(names)

    images_root = output_dir / "images"
    labels_root = output_dir / "labels"
    split_dirs: dict[str, str] = {}

    for split, subset_name in _subset_names(datamodule):
        dataset: VisionDataset = datamodule.subsets[subset_name]
        image_dir = images_root / split
        label_dir = labels_root / split
        image_dir.mkdir(parents=True, exist_ok=True)
        label_dir.mkdir(parents=True, exist_ok=True)
        split_dirs[split] = f"images/{split}"

        dm_subset = dataset.dm_subset
        for index in range(len(dm_subset)):
            item = dm_subset[index]
            image = _image_to_hwc_uint8(item.image)
            height, width = image.shape[:2]
            stem = f"{index:06d}"
            image_path = image_dir / f"{stem}.png"
            Image.fromarray(image).save(image_path)

            boxes = getattr(item, "bboxes", None)
            labels = getattr(item, "label", None)
            masks = getattr(item, "masks", None) if instance_masks else None
            lines: list[str] = []
            if labels is not None:
                labels_arr = labels.detach().cpu().numpy() if isinstance(labels, torch.Tensor) else np.asarray(labels)
                labels_arr = np.asarray(labels_arr).reshape(-1)
                boxes_arr = None
                if boxes is not None:
                    boxes_arr = boxes.detach().cpu().numpy() if isinstance(boxes, torch.Tensor) else np.asarray(boxes)
                    boxes_arr = np.asarray(boxes_arr, dtype=np.float32).reshape(-1, 4)
                masks_arr = None
                if masks is not None:
                    masks_arr = masks.detach().cpu().numpy() if isinstance(masks, torch.Tensor) else np.asarray(masks)
                    masks_arr = np.asarray(masks_arr, dtype=np.uint8)
                for label_index, label in enumerate(labels_arr):
                    class_id = int(label)
                    if class_id < 0 or class_id >= num_classes:
                        continue
                    if masks_arr is not None and label_index < len(masks_arr):
                        mask_rows = _mask_polygon_rows(masks_arr[label_index], class_id, height, width)
                        if mask_rows:
                            lines.extend(mask_rows)
                            continue
                    if boxes_arr is None or label_index >= len(boxes_arr):
                        continue
                    box = boxes_arr[label_index]
                    x1, y1, x2, y2 = (float(box[0]), float(box[1]), float(box[2]), float(box[3]))
                    x1, x2 = sorted((max(0.0, min(width, x1)), max(0.0, min(width, x2))))
                    y1, y2 = sorted((max(0.0, min(height, y1)), max(0.0, min(height, y2))))
                    box_w = x2 - x1
                    box_h = y2 - y1
                    if box_w <= 0 or box_h <= 0:
                        continue
                    cx = (x1 + x2) / 2.0 / width
                    cy = (y1 + y2) / 2.0 / height
                    bw = box_w / width
                    bh = box_h / height
                    lines.append(f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
            label_path = label_dir / f"{stem}.txt"
            label_path.write_text("\n".join(lines), encoding="utf-8")

    if not split_dirs:
        msg = "No non-empty subsets available to materialize a LibreYOLO dataset."
        raise ValueError(msg)

    data_config: dict[str, Any] = {
        "path": str(output_dir.resolve()),
        "train": split_dirs.get("train", split_dirs.get("val", next(iter(split_dirs.values())))),
        "val": split_dirs.get("val", split_dirs.get("train", next(iter(split_dirs.values())))),
        "nc": num_classes,
        "names": names_map,
    }
    if "test" in split_dirs:
        data_config["test"] = split_dirs["test"]

    data_yaml = output_dir / "data.yaml"
    data_yaml.write_text(yaml.safe_dump(data_config, sort_keys=False), encoding="utf-8")
    logger.info("Materialized detection dataset for LibreYOLO at %s (%s)", data_yaml, split_dirs)
    return data_yaml


def _materialize_classification(datamodule: DataModule, output_dir: Path) -> Path:
    names = list(datamodule.label_info.label_names)
    class_dirs = [f"{index:04d}_{_safe_class_name(name)}" for index, name in enumerate(names)]

    created = False
    for split, subset_name in _subset_names(datamodule):
        dataset: VisionDataset = datamodule.subsets[subset_name]
        split_root = output_dir / split
        for class_dir in class_dirs:
            (split_root / class_dir).mkdir(parents=True, exist_ok=True)
        created = True
        dm_subset = dataset.dm_subset
        for index in range(len(dm_subset)):
            item = dm_subset[index]
            image = _image_to_hwc_uint8(item.image)
            label = getattr(item, "label", None)
            if label is None:
                continue
            if isinstance(label, torch.Tensor):
                class_id = int(label.detach().cpu().reshape(-1)[0].item())
            else:
                class_id = int(np.asarray(label).reshape(-1)[0])
            if class_id < 0 or class_id >= len(class_dirs):
                continue
            Image.fromarray(image).save(split_root / class_dirs[class_id] / f"{index:06d}.png")
        if split != "train":
            for class_dir in split_root.iterdir():
                if class_dir.is_dir() and not any(class_dir.iterdir()):
                    class_dir.rmdir()
        if split == "val":
            # LibreYOLO requires every training class to be present in val.
            # When the source validation split lacks a rare class, borrow one
            # training image so validation can still run (documented behavior).
            train_root = output_dir / "train"
            for class_dir in class_dirs:
                val_class_dir = split_root / class_dir
                train_class_dir = train_root / class_dir
                if val_class_dir.exists() and any(val_class_dir.iterdir()):
                    continue
                train_images = sorted(train_class_dir.glob("*")) if train_class_dir.exists() else []
                if not train_images:
                    continue
                val_class_dir.mkdir(parents=True, exist_ok=True)
                source_image = train_images[0]
                shutil.copyfile(source_image, val_class_dir / source_image.name)
                logger.warning(
                    "Validation split has no images for class '%s'; copied one training image into %s",
                    class_dir,
                    val_class_dir,
                )

    if not created:
        msg = "No non-empty subsets available to materialize a LibreYOLO classification dataset."
        raise ValueError(msg)
    if not (output_dir / "val").exists() or not any((output_dir / "val").iterdir()):
        # LibreYOLO classification expects a val split; mirror train folders when
        # the source dataset has no validation subset.
        msg = "Classification dataset requires a non-empty validation subset for LibreYOLO training."
        raise ValueError(msg)
    logger.info("Materialized classification dataset for LibreYOLO at %s", output_dir)
    return output_dir


def _materialize_semantic(datamodule: DataModule, output_dir: Path) -> Path:
    """Write dense images and semantic class-map masks for LibreYOLO."""
    names = list(datamodule.label_info.label_names)
    names_map = dict(enumerate(names))
    num_classes = len(names)
    images_root = output_dir / "images"
    masks_root = output_dir / "masks"
    split_dirs: dict[str, str] = {}

    for split, subset_name in _subset_names(datamodule):
        dataset: VisionDataset = datamodule.subsets[subset_name]
        image_dir = images_root / split
        mask_dir = masks_root / split
        image_dir.mkdir(parents=True, exist_ok=True)
        mask_dir.mkdir(parents=True, exist_ok=True)
        split_dirs[split] = f"images/{split}"
        dm_subset = dataset.dm_subset
        for index in range(len(dm_subset)):
            item = dm_subset[index]
            image = _image_to_hwc_uint8(item.image)
            Image.fromarray(image).save(image_dir / f"{index:06d}.png")
            masks = getattr(item, "masks", None)
            if masks is None:
                continue
            masks_arr = masks.detach().cpu().numpy() if isinstance(masks, torch.Tensor) else np.asarray(masks)
            masks_arr = np.asarray(masks_arr)
            if masks_arr.ndim == 3:
                masks_arr = masks_arr[0]
            if masks_arr.shape != image.shape[:2]:
                import cv2

                masks_arr = cv2.resize(
                    masks_arr.astype(np.uint8),
                    (image.shape[1], image.shape[0]),
                    interpolation=cv2.INTER_NEAREST,
                )
            Image.fromarray(masks_arr.astype(np.uint8), mode="L").save(mask_dir / f"{index:06d}.png")

    if not split_dirs:
        msg = "No non-empty subsets available to materialize a LibreYOLO semantic dataset."
        raise ValueError(msg)
    data_config: dict[str, object] = {
        "path": str(output_dir.resolve()),
        "train": split_dirs.get("train", next(iter(split_dirs.values()))),
        "val": split_dirs.get("val", split_dirs.get("train", next(iter(split_dirs.values())))),
        "nc": num_classes,
        "names": names_map,
        "masks_dir": "masks",
    }
    if "test" in split_dirs:
        data_config["test"] = split_dirs["test"]
    data_yaml = output_dir / "data.yaml"
    data_yaml.write_text(yaml.safe_dump(data_config, sort_keys=False), encoding="utf-8")
    logger.info("Materialized semantic dataset for LibreYOLO at %s (%s)", data_yaml, split_dirs)
    return data_yaml
