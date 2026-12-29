# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Materialize Geti classification data into an Anomalib Folder layout.

Geti classification datasets store images as tensors inside the Datumaro/getidata
dataset rather than as files on disk. Anomalib's ``Folder`` datamodule expects a
directory tree with normal/abnormal image files::

    <root>/
      train/good/
      val/good/  val/bad/
      test/good/ test/bad/

This module writes the raw dataset items (without applying Geti augmentations)
to PNG files under ``<work_dir>/anomalib-dataset`` and validates the two-label
Normal/Anomaly contract.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
from collections.abc import Iterator, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from PIL import Image

from getitune.backend.anomalib.labels import resolve_normal_anomaly_indices

logger = logging.getLogger(__name__)

_MATERIALIZER_VERSION = 2


@dataclass
class MaterializedDataset:
    """Paths and metadata for a materialized Anomalib Folder dataset."""

    root: Path
    train_good: Path
    train_bad: Path
    val_good: Path
    val_bad: Path
    test_good: Path
    test_bad: Path
    label_names: tuple[str, str]
    normal_index: int
    anomaly_index: int
    counts: dict[str, int] = field(default_factory=dict)
    ground_truth_val_bad: Path | None = None
    ground_truth_test_bad: Path | None = None

    @property
    def mask_dirs(self) -> list[Path]:
        """Ground-truth mask directories for native anomaly datasets."""
        return [path for path in (self.ground_truth_val_bad, self.ground_truth_test_bad) if path is not None]

    @property
    def dirs(self) -> dict[str, Path]:
        """Directory paths keyed by split/class."""
        dirs = {
            "root": self.root,
            "train_good": self.train_good,
            "train_bad": self.train_bad,
            "val_good": self.val_good,
            "val_bad": self.val_bad,
            "test_good": self.test_good,
            "test_bad": self.test_bad,
        }
        if self.ground_truth_val_bad is not None:
            dirs["ground_truth_val_bad"] = self.ground_truth_val_bad
        if self.ground_truth_test_bad is not None:
            dirs["ground_truth_test_bad"] = self.ground_truth_test_bad
        return dirs


def _extract_label_names(candidate: object) -> list[str] | None:
    if candidate is None:
        return None
    if isinstance(candidate, Mapping):
        for key in ("label_names", "labels", "names"):
            names = candidate.get(key)
            if isinstance(names, (list, tuple)) and names:
                return [str(name) for name in names]
        return None
    for attr in ("label_names", "labels"):
        names = getattr(candidate, attr, None)
        if isinstance(names, (list, tuple)) and names:
            return [str(name) for name in names]
    label_categories = getattr(candidate, "label_categories", None)
    names = getattr(label_categories, "labels", None)
    if isinstance(names, (list, tuple)) and names:
        return [str(name) for name in names]
    return None


def resolve_label_names(data: object) -> list[str]:
    """Extract ordered label names from a Geti DataModule/dataset-like object.

    Args:
        data: A Geti ``DataModule``, a mapping of split name to dataset, or a
            dataset-like object exposing ``label_info``.

    Returns:
        Ordered label names.

    Raises:
        ValueError: If label names cannot be determined.
    """
    names = _extract_label_names(getattr(data, "label_info", None)) or _extract_label_names(data)
    if names:
        return names

    subsets = getattr(data, "subsets", None)
    if isinstance(subsets, Mapping):
        for dataset in subsets.values():
            names = _extract_label_names(getattr(dataset, "label_info", None)) or _extract_label_names(dataset)
            if names:
                return names

    if isinstance(data, Mapping):
        for dataset in data.values():
            names = _extract_label_names(getattr(dataset, "label_info", None)) or _extract_label_names(dataset)
            if names:
                return names

    msg = (
        "Could not determine label names for the Anomalib materializer. "
        "Expected a DataModule/dataset exposing label_info.label_names."
    )
    raise ValueError(msg)


def _hash_fingerprint_value(hasher: hashlib._Hash, value: object) -> None:
    if value is None:
        hasher.update(b"<none>")
        return
    if isinstance(value, torch.Tensor):
        array = value.detach().cpu().numpy()
    elif isinstance(value, Image.Image):
        array = np.asarray(value)
    elif isinstance(value, np.ndarray):
        array = value
    elif isinstance(value, (list, tuple)):
        hasher.update(f"seq:{len(value)}".encode())
        for element in value:
            _hash_fingerprint_value(hasher, element)
        return
    else:
        hasher.update(repr(value).encode())
        return

    if array.dtype == object:
        hasher.update(f"obj:{array.shape}".encode())
        for element in array.reshape(-1):
            _hash_fingerprint_value(hasher, element)
        return
    contiguous = np.ascontiguousarray(array)
    hasher.update(f"{contiguous.dtype}:{contiguous.shape}:".encode())
    hasher.update(contiguous.tobytes())


def _dataset_content_fingerprint(split_datasets: Mapping[str, object | None]) -> str:
    """Fingerprint labels, masks, and polygons so edited datasets don't reuse stale PNGs."""
    hasher = hashlib.sha256()
    for split in ("train", "val", "test"):
        dataset = split_datasets.get(split)
        hasher.update(f"split:{split}:{_split_length(dataset)}".encode())
        if dataset is None:
            continue
        for item in _iter_split_items(dataset):
            hasher.update(f"label:{_extract_item_label(item)}".encode())
            for names in (("masks", "mask", "gt_mask"), ("polygons", "polygon")):
                value = _get_item_value(item, names)
                if value is not None:
                    hasher.update(names[0].encode())
                    _hash_fingerprint_value(hasher, value)
    return hasher.hexdigest()


def _find_split_dataset(data: object, split: str) -> object | None:
    if isinstance(data, Mapping):
        if split in data:
            return data[split]
        for key, value in data.items():
            if str(key).lower() == split:
                return value
        return None

    subsets = getattr(data, "subsets", None)
    if isinstance(subsets, Mapping):
        if split in subsets:
            return subsets[split]
        for key, value in subsets.items():
            if str(key).lower() == split:
                return value
        for value in subsets.values():
            if str(getattr(value, "subset_name", "")).lower() == split:
                return value
        return None

    for attr in (f"{split}_dataset", f"{split}_data", f"{split}_subset_dataset"):
        dataset = getattr(data, attr, None)
        if dataset is not None:
            return dataset

    if split == "train" and hasattr(data, "dm_subset"):
        return data
    return None


def _unwrap_dm_subset(dataset: object) -> object:
    dm_subset = getattr(dataset, "dm_subset", None)
    if dm_subset is not None:
        return dm_subset
    return dataset


def _iter_split_items(dataset: object) -> Iterator[object]:
    subset = cast("Any", _unwrap_dm_subset(dataset))
    for index in range(len(subset)):
        yield subset[index]


def _extract_item_label(item: object) -> int:
    raw = item.get("label") if isinstance(item, Mapping) else getattr(item, "label", None)
    if raw is None:
        msg = f"Dataset item is missing a 'label': {item!r}"
        raise ValueError(msg)
    if isinstance(raw, torch.Tensor):
        if raw.numel() == 0:
            msg = "Dataset item has an empty label tensor."
            raise ValueError(msg)
        return int(raw.reshape(-1)[0].item())
    if isinstance(raw, np.ndarray):
        if raw.size == 0:
            msg = "Dataset item has an empty label array."
            raise ValueError(msg)
        return int(raw.reshape(-1)[0])
    if isinstance(raw, (list, tuple)):
        if not raw:
            msg = "Dataset item has an empty label list."
            raise ValueError(msg)
        return int(raw[0])
    if hasattr(raw, "item"):
        return int(raw.item())
    return int(raw)


def _extract_item_image(item: object) -> object:
    image = item.get("image") if isinstance(item, Mapping) else getattr(item, "image", None)
    if image is None:
        msg = f"Dataset item is missing an 'image': {item!r}"
        raise ValueError(msg)
    return cast("object", image)


def _image_to_uint8(image: object) -> np.ndarray:
    """Convert a CHW/HWC tensor, ndarray, or PIL image to uint8 HWC/2D."""
    if isinstance(image, Image.Image):
        array = np.asarray(image)
    elif isinstance(image, torch.Tensor):
        array = image.detach().cpu().numpy()
    else:
        array = np.asarray(cast("Any", image))

    if array.ndim == 3:
        if array.shape[0] in (1, 3) and array.shape[-1] not in (1, 3):
            array = np.transpose(array, (1, 2, 0))
        elif array.shape[-1] in (1, 3) and array.shape[0] in (1, 3):
            # Ambiguous square-ish shapes: assume last dimension is channels.
            pass
        elif array.shape[0] in (1, 3, 4) and array.shape[-1] not in (1, 3, 4):
            array = np.transpose(array, (1, 2, 0))
    elif array.ndim != 2:
        msg = f"Expected 2D/3D image, got array shape {array.shape}"
        raise ValueError(msg)

    if array.ndim == 3 and array.shape[-1] == 1:
        array = array[..., 0]
    if array.ndim == 3 and array.shape[-1] == 4:
        array = array[..., :3]

    if array.dtype == np.bool_:
        array = array.astype(np.uint8) * 255
    elif np.issubdtype(array.dtype, np.floating):
        array = np.nan_to_num(array, nan=0.0, posinf=255.0, neginf=0.0)
        if array.size and float(np.nanmax(array)) <= 1.0 + 1e-6 and float(np.nanmin(array)) >= -1e-6:
            array = array * 255.0
        array = np.clip(array, 0.0, 255.0)
        array = np.rint(array).astype(np.uint8)
    elif array.dtype != np.uint8:
        array = np.clip(array, 0, 255).astype(np.uint8)

    return array


def save_image_as_png(image: object, path: Path) -> None:
    """Write an image tensor/ndarray/PIL image to a PNG file."""
    array = _image_to_uint8(image)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(array).save(path, format="PNG")


def _split_length(dataset: object | None) -> int:
    if dataset is None:
        return -1
    dm_subset = _unwrap_dm_subset(dataset)
    try:
        return len(cast("Any", dm_subset))
    except TypeError:
        return -1


def _build_materialized(
    root: Path,
    label_names: list[str],
    normal_index: int,
    anomaly_index: int,
    counts: dict[str, int],
    *,
    ground_truth: bool = False,
) -> MaterializedDataset:
    return MaterializedDataset(
        root=root,
        train_good=root / "train" / "good",
        train_bad=root / "train" / "bad",
        val_good=root / "val" / "good",
        val_bad=root / "val" / "bad",
        test_good=root / "test" / "good",
        test_bad=root / "test" / "bad",
        label_names=(label_names[0], label_names[1]),
        normal_index=normal_index,
        anomaly_index=anomaly_index,
        counts=counts,
        ground_truth_val_bad=root / "ground_truth" / "val" / "bad" if ground_truth else None,
        ground_truth_test_bad=root / "ground_truth" / "test" / "bad" if ground_truth else None,
    )


def _dir_has_file(path: Path) -> bool:
    return path.is_dir() and any(path.iterdir())


def _mask_dirs_match(materialized: MaterializedDataset) -> bool:
    """Validate that every abnormal image has a matching ground-truth mask file."""
    pairs = (
        (materialized.val_bad, materialized.ground_truth_val_bad),
        (materialized.test_bad, materialized.ground_truth_test_bad),
    )
    for image_dir, mask_dir in pairs:
        if mask_dir is None or not _dir_has_file(image_dir) or not _dir_has_file(mask_dir):
            return False
        image_stems = {path.stem for path in image_dir.glob("*.png")}
        mask_stems = {path.stem for path in mask_dir.glob("*.png")}
        if not image_stems or not image_stems.issubset(mask_stems):
            return False
    return True


def _try_reuse(
    root: Path,
    expected: dict[str, Any],
) -> MaterializedDataset | None:
    marker = root / ".materializer.json"
    if not marker.exists():
        return None
    try:
        stored = json.loads(marker.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if stored.get("version") != expected["version"]:
        return None
    for key in ("task", "label_names", "is_fit_only", "split_lengths", "data_root", "content_fingerprint"):
        if key in expected and stored.get(key) != expected.get(key):
            return None

    label_names = [str(name) for name in stored["label_names"]]
    normal_index = int(stored["normal_index"])
    anomaly_index = int(stored["anomaly_index"])
    counts = {str(key): int(value) for key, value in stored.get("counts", {}).items()}
    is_anomaly_task = expected.get("task") == "anomaly_detection"
    materialized = _build_materialized(
        root,
        label_names,
        normal_index,
        anomaly_index,
        counts,
        ground_truth=is_anomaly_task,
    )
    if not _dir_has_file(materialized.train_good):
        return None
    for path in (materialized.val_good, materialized.val_bad, materialized.test_good, materialized.test_bad):
        if not _dir_has_file(path):
            return None
    if is_anomaly_task and not _mask_dirs_match(materialized):
        return None
    if not expected["is_fit_only"] and counts.get("train_bad", 0) > 0 and not _dir_has_file(materialized.train_bad):
        return None
    return materialized


def _materialize_split(
    split: str,
    dm_subset: object,
    normal_index: int,
    anomaly_index: int,
    good_dir: Path,
    bad_dir: Path,
    *,
    ignore_anomalies: bool,
    counts: dict[str, int],
) -> int:
    """Write one split's items into good/bad directories. Returns skipped anomalies."""
    skipped = 0
    good_count = 0
    bad_count = 0
    subset = cast("Any", dm_subset)
    for index in range(len(subset)):
        item = subset[index]
        label_index = _extract_item_label(item)
        is_anomaly = label_index == anomaly_index
        if label_index not in (normal_index, anomaly_index):
            msg = (
                f"Unexpected label index {label_index} in split '{split}'; "
                f"expected {normal_index} (normal) or {anomaly_index} (anomaly)."
            )
            raise ValueError(msg)

        if is_anomaly and ignore_anomalies:
            skipped += 1
            continue

        if is_anomaly:
            target_dir = bad_dir
            bad_count += 1
            filename = f"{split}_bad_{bad_count - 1:06d}.png"
        else:
            target_dir = good_dir
            good_count += 1
            filename = f"{split}_good_{good_count - 1:06d}.png"

        target_dir.mkdir(parents=True, exist_ok=True)
        save_image_as_png(_extract_item_image(item), target_dir / filename)

    counts[f"{split}_good"] = good_count
    counts[f"{split}_bad"] = bad_count
    return skipped


def materialize_dataset(
    data: object,
    work_dir: str | Path,
    *,
    is_fit_only: bool = True,
    reuse: bool = True,
) -> MaterializedDataset:
    """Materialize a Geti classification dataset into an Anomalib ``Folder`` layout.

    Args:
        data: Geti ``DataModule`` (or mapping of split -> dataset / dataset-like
            object) exposing ``subsets``/``dm_subset`` and ``label_info``.
        work_dir: Engine working directory. The dataset is written under
            ``work_dir/anomalib-dataset``.
        is_fit_only: When ``True`` (one-class/fit models), anomalous training
            images are ignored with a warning. When ``False`` they are written
            to ``train/bad``.
        reuse: Reuse an existing materialization when its marker, label names,
            split lengths, and required directories still match.

    Returns:
        Materialized dataset paths and label metadata.

    Raises:
        ValueError: If the two-label contract is violated, the training subset
            has no normal images, or validation/test lack either class.
    """
    label_names = resolve_label_names(data)
    normal_index, anomaly_index = resolve_normal_anomaly_indices(label_names)

    root = Path(work_dir) / "anomalib-dataset"
    split_datasets = {split: _find_split_dataset(data, split) for split in ("train", "val", "test")}
    split_lengths = {split: _split_length(dataset) for split, dataset in split_datasets.items()}
    expected = {
        "version": _MATERIALIZER_VERSION,
        "task": "classification",
        "label_names": label_names,
        "is_fit_only": bool(is_fit_only),
        "split_lengths": split_lengths,
        "data_root": str(getattr(data, "data_root", "") or ""),
        "content_fingerprint": _dataset_content_fingerprint(split_datasets),
    }

    if reuse:
        cached = _try_reuse(root, expected)
        if cached is not None:
            logger.info("Reusing materialized Anomalib dataset at %s", root)
            return cached

    if root.exists():
        shutil.rmtree(root)

    materialized = _build_materialized(root, label_names, normal_index, anomaly_index, {})
    for path in (
        materialized.train_good,
        materialized.val_good,
        materialized.val_bad,
        materialized.test_good,
        materialized.test_bad,
    ):
        path.mkdir(parents=True, exist_ok=True)
    if not is_fit_only:
        materialized.train_bad.mkdir(parents=True, exist_ok=True)

    counts: dict[str, int] = {}

    train_subset = split_datasets["train"]
    if train_subset is None:
        msg = (
            "Anomalib materializer requires a training split, but none was found. "
            "Provide a Geti DataModule with a 'train' subset."
        )
        raise ValueError(msg)
    skipped = _materialize_split(
        "train",
        _unwrap_dm_subset(train_subset),
        normal_index,
        anomaly_index,
        materialized.train_good,
        materialized.train_bad,
        ignore_anomalies=is_fit_only,
        counts=counts,
    )
    if counts.get("train_good", 0) == 0:
        msg = (
            "The training split contains no normal/good images. Anomalib models train on "
            "normal images; add normal samples to the training subset."
        )
        raise ValueError(msg)
    if skipped:
        logger.warning(
            "Ignoring %d anomalous training image(s) for one-class/fit-only anomalib model. "
            "Only normal images from the training subset are used.",
            skipped,
        )

    for split in ("val", "test"):
        split_subset = split_datasets[split]
        if split_subset is None:
            msg = (
                f"Anomalib materializer requires a '{split}' split with both normal and anomalous "
                "images, but none was found."
            )
            raise ValueError(msg)
        _materialize_split(
            split,
            _unwrap_dm_subset(split_subset),
            normal_index,
            anomaly_index,
            getattr(materialized, f"{split}_good"),
            getattr(materialized, f"{split}_bad"),
            ignore_anomalies=False,
            counts=counts,
        )
        if counts.get(f"{split}_good", 0) == 0 or counts.get(f"{split}_bad", 0) == 0:
            msg = (
                f"The '{split}' split must contain both normal and anomalous images, got "
                f"{counts.get(f'{split}_good', 0)} normal and {counts.get(f'{split}_bad', 0)} anomalous. "
                f"Label mapping: normal={label_names[normal_index]!r}, "
                f"anomaly={label_names[anomaly_index]!r}."
            )
            raise ValueError(msg)

    materialized = _build_materialized(root, label_names, normal_index, anomaly_index, counts)
    marker_data = {
        **expected,
        "normal_index": normal_index,
        "anomaly_index": anomaly_index,
        "counts": counts,
    }
    (root / ".materializer.json").write_text(json.dumps(marker_data, indent=2), encoding="utf-8")
    logger.info(
        "Materialized Anomalib dataset at %s (counts=%s)",
        root,
        counts,
    )
    return materialized


def _get_item_value(item: object, names: tuple[str, ...]) -> object | None:
    """Read the first present attribute/key from a dataset item."""
    if isinstance(item, Mapping):
        for name in names:
            if name in item and item[name] is not None:
                return item[name]
        return None
    for name in names:
        value = getattr(item, name, None)
        if value is not None:
            return value
    return None


def _load_item_image_array(item: object) -> np.ndarray:
    """Load a native anomaly item's image as a uint8 numpy array."""
    raw = _get_item_value(item, ("image", "image_path", "path"))
    if raw is None:
        msg = f"Anomaly dataset item is missing an 'image': {item!r}"
        raise ValueError(msg)

    if isinstance(raw, (str, Path)):
        with Image.open(raw) as image:
            return _image_to_uint8(image)
    if isinstance(raw, (Image.Image, torch.Tensor, np.ndarray)):
        return _image_to_uint8(raw)

    path = getattr(raw, "path", None)
    if path is None:
        path = getattr(raw, "file_path", None)
    data = getattr(raw, "data", None)
    if data is not None and not callable(data):
        return _image_to_uint8(data)
    if callable(data):
        return _image_to_uint8(data())
    if isinstance(path, (str, Path)):
        with Image.open(path) as image:
            return _image_to_uint8(image)
    return _image_to_uint8(raw)


def _mask_array_to_binary_2d(raw_masks: object) -> np.ndarray:
    """Convert arbitrary mask tensor/array/list data to a binary HxW uint8 array."""
    if isinstance(raw_masks, torch.Tensor):
        array = raw_masks.detach().cpu().numpy()
    elif isinstance(raw_masks, np.ndarray):
        array = raw_masks
    elif isinstance(raw_masks, Image.Image):
        array = np.asarray(raw_masks)
    elif isinstance(raw_masks, (list, tuple)):
        try:
            array = np.asarray(raw_masks)
        except (TypeError, ValueError):
            array = np.asarray([], dtype=object)
        if array.dtype == object or array.size == 0:
            parts = [
                _mask_array_to_binary_2d(part) for part in raw_masks if part is not None and np.asarray(part).size > 0
            ]
            parts = [part for part in parts if part.size > 0]
            if not parts:
                return np.zeros((0, 0), dtype=np.uint8)
            result = parts[0]
            for part in parts[1:]:
                if part.shape == result.shape:
                    result = np.maximum(result, part)
            return result
    else:
        array = np.asarray(raw_masks)

    if array.ndim == 3:
        if array.shape[0] <= 4 and array.shape[1] > 4 and array.shape[2] > 4:
            array = array.max(axis=0)
        elif array.shape[-1] in (1, 3, 4) and array.shape[0] > 4 and array.shape[1] > 4:
            array = array.max(axis=-1)
        else:
            array = array.max(axis=0)
    elif array.ndim > 3:
        array = array.reshape(-1, *array.shape[-2:]).max(axis=0)
    elif array.ndim < 2:
        return np.zeros((0, 0), dtype=np.uint8)

    if array.dtype == np.bool_:
        binary = array
    elif np.issubdtype(array.dtype, np.floating):
        max_value = float(np.nanmax(array)) if array.size else 0.0
        binary = array > (0.5 if max_value <= 1.0 else 0.0)
    else:
        binary = array > 0
    return binary.astype(np.uint8) * 255


def _polygon_points_from_array(array: np.ndarray) -> list[np.ndarray]:
    if array.size == 0:
        return []
    if array.ndim == 1:
        if array.size >= 6 and array.size % 2 == 0:
            return [array.reshape(-1, 2)]
        return []
    if array.ndim == 2:
        if array.shape[1] == 2:
            return [array]
        if array.shape[0] == 2 and array.shape[1] >= 3:
            return [array.T]
        return []
    if array.ndim == 3 and array.shape[-1] == 2:
        return [polygon for polygon in array if polygon.shape[0] >= 3]
    if array.shape[-1] == 2:
        return [polygon for polygon in array.reshape(-1, *array.shape[-2:]) if polygon.shape[0] >= 3]
    return []


def _is_point(value: object) -> bool:
    if not isinstance(value, (list, tuple, np.ndarray)):
        return False
    if len(value) != 2:
        return False
    first = value[0]
    return not isinstance(first, (list, tuple, np.ndarray)) or (isinstance(first, np.ndarray) and first.ndim == 0)


def _iter_polygon_points(raw_polygons: object) -> list[np.ndarray]:
    """Normalize polygon containers into a list of (N, 2) coordinate arrays."""
    if raw_polygons is None:
        return []
    if isinstance(raw_polygons, torch.Tensor):
        raw_polygons = raw_polygons.detach().cpu().numpy()
    if isinstance(raw_polygons, np.ndarray):
        if raw_polygons.dtype == object:
            try:
                array = np.asarray(raw_polygons, dtype=np.float64)
            except (TypeError, ValueError):
                polygons: list[np.ndarray] = []
                for element in raw_polygons.reshape(-1):
                    polygons.extend(_iter_polygon_points(element))
                return polygons
        else:
            array = np.asarray(raw_polygons, dtype=np.float64)
        return _polygon_points_from_array(array)
    if isinstance(raw_polygons, (list, tuple)):
        if not raw_polygons:
            return []
        if all(_is_point(point) for point in raw_polygons):
            points = np.asarray(raw_polygons, dtype=np.float64)
            return [points] if points.shape[0] >= 3 else []
        polygons = []
        for element in raw_polygons:
            polygons.extend(_iter_polygon_points(element))
        return polygons
    return _polygon_points_from_array(np.asarray(raw_polygons, dtype=np.float64))


def _rasterize_polygons(polygons: object, height: int, width: int) -> np.ndarray:
    """Rasterize polygons into a binary 0/255 mask."""
    canvas = Image.new("L", (width, height), 0)
    draw = None
    for polygon in _iter_polygon_points(polygons):
        if polygon.shape[0] < 3:
            continue
        if draw is None:
            from PIL import ImageDraw

            draw = ImageDraw.Draw(canvas)
        draw.polygon([(float(x), float(y)) for x, y in polygon], fill=255)
    return np.asarray(canvas, dtype=np.uint8)


def _extract_item_mask(item: object, height: int, width: int) -> np.ndarray:
    """Extract a ground-truth mask for an anomalous item, defaulting to zeros."""
    raw_masks = _get_item_value(item, ("masks", "mask", "gt_mask"))
    if raw_masks is not None:
        mask_array = _mask_array_to_binary_2d(raw_masks)
        if mask_array.size > 0:
            if mask_array.shape != (height, width):
                mask_image = Image.fromarray(mask_array, mode="L")
                mask_array = np.asarray(
                    mask_image.resize((width, height), resample=Image.Resampling.NEAREST),
                    dtype=np.uint8,
                )
            return mask_array

    raw_polygons = _get_item_value(item, ("polygons", "polygon"))
    if raw_polygons is not None:
        mask_array = _rasterize_polygons(raw_polygons, height, width)
        if mask_array.max() > 0:
            return mask_array

    return np.zeros((height, width), dtype=np.uint8)


def _save_mask_as_png(mask: np.ndarray, path: Path) -> None:
    """Write a binary uint8 mask to a PNG file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(mask.astype(np.uint8), mode="L").save(path, format="PNG")


def _resolve_anomaly_label_names(data: object) -> list[str]:
    """Resolve label names for a native anomaly dataset with a two-label fallback."""
    try:
        names = resolve_label_names(data)
    except ValueError:
        names = []
    if len(names) == 2:
        return names
    if names:
        logger.warning(
            "Expected two labels for anomaly detection but got %s; using ('Normal', 'Anomaly').",
            names,
        )
    return ["Normal", "Anomaly"]


def materialize_anomaly_dataset(
    data: object,
    work_dir: str | Path,
    *,
    is_fit_only: bool = True,
    reuse: bool = True,
) -> MaterializedDataset:
    """Materialize a Geti native anomaly dataset into an Anomalib ``Folder`` layout.

    Args:
        data: Geti ``DataModule`` (or mapping of split -> dataset / dataset-like
            object) with ``subsets``/``dm_subset``. Items expose ``image``,
            scalar label ``0`` (normal) / ``1`` (anomalous), and optional
            ``masks``/``polygons`` for anomalous images.
        work_dir: Engine working directory. The dataset is written under
            ``work_dir/anomalib-dataset``.
        is_fit_only: Recorded in the reuse marker for parity with the
            classification materializer; anomalous training images are always
            ignored for native anomaly detection.
        reuse: Reuse an existing materialization when its marker, label names,
            split lengths, directories, and ground-truth masks still match.

    Returns:
        Materialized dataset paths (including ground-truth mask directories),
        label metadata, and image/mask counts.

    Raises:
        ValueError: If labels are outside 0/1, the training split has no normal
            images, or validation/test lack either class.
    """
    label_names = _resolve_anomaly_label_names(data)
    normal_index, anomaly_index = 0, 1
    root = Path(work_dir) / "anomalib-dataset"
    split_datasets = {split: _find_split_dataset(data, split) for split in ("train", "val", "test")}
    split_lengths = {split: _split_length(dataset) for split, dataset in split_datasets.items()}
    expected = {
        "version": _MATERIALIZER_VERSION,
        "task": "anomaly_detection",
        "label_names": label_names,
        "is_fit_only": bool(is_fit_only),
        "split_lengths": split_lengths,
        "data_root": str(getattr(data, "data_root", "") or ""),
        "content_fingerprint": _dataset_content_fingerprint(split_datasets),
    }

    if reuse:
        cached = _try_reuse(root, expected)
        if cached is not None:
            logger.info("Reusing materialized Anomalib dataset at %s", root)
            return cached

    if root.exists():
        shutil.rmtree(root)

    materialized = _build_materialized(root, label_names, normal_index, anomaly_index, {}, ground_truth=True)
    for path in (
        materialized.train_good,
        materialized.val_good,
        materialized.val_bad,
        materialized.test_good,
        materialized.test_bad,
        materialized.ground_truth_val_bad,
        materialized.ground_truth_test_bad,
    ):
        if path is not None:
            path.mkdir(parents=True, exist_ok=True)

    counts: dict[str, int] = {
        "train_good": 0,
        "train_bad": 0,
        "val_good": 0,
        "val_bad": 0,
        "test_good": 0,
        "test_bad": 0,
    }
    train_subset = split_datasets["train"]
    if train_subset is None:
        msg = (
            "Anomalib materializer requires a training split, but none was found. "
            "Provide a Geti DataModule with a 'train' subset."
        )
        raise ValueError(msg)

    skipped_train = 0
    for item in _iter_split_items(train_subset):
        label_index = _extract_item_label(item)
        if label_index == anomaly_index:
            skipped_train += 1
            continue
        if label_index != normal_index:
            msg = (
                f"Unexpected label index {label_index} in split 'train'; "
                "anomaly detection labels must be 0 (normal) or 1 (anomalous)."
            )
            raise ValueError(msg)
        image = _load_item_image_array(item)
        filename = f"train_good_{counts['train_good']:06d}.png"
        save_image_as_png(image, materialized.train_good / filename)
        counts["train_good"] += 1

    if counts["train_good"] == 0:
        msg = (
            "The training split contains no normal/good images. Anomalib models train on "
            "normal images; add normal samples to the training subset."
        )
        raise ValueError(msg)
    if skipped_train:
        logger.warning(
            "Ignoring %d anomalous training image(s) for native anomaly detection. "
            "Only normal images from the training subset are used.",
            skipped_train,
        )

    for split in ("val", "test"):
        split_subset = split_datasets[split]
        if split_subset is None:
            msg = (
                f"Anomalib materializer requires a '{split}' split with both normal and anomalous "
                "images, but none was found."
            )
            raise ValueError(msg)
        good_dir = cast("Path", getattr(materialized, f"{split}_good"))
        bad_dir = cast("Path", getattr(materialized, f"{split}_bad"))
        mask_dir = cast(
            "Path", materialized.ground_truth_val_bad if split == "val" else materialized.ground_truth_test_bad
        )
        for item in _iter_split_items(split_subset):
            label_index = _extract_item_label(item)
            if label_index == normal_index:
                image = _load_item_image_array(item)
                filename = f"{split}_good_{counts[f'{split}_good']:06d}.png"
                save_image_as_png(image, good_dir / filename)
                counts[f"{split}_good"] += 1
            elif label_index == anomaly_index:
                image = _load_item_image_array(item)
                filename = f"{split}_bad_{counts[f'{split}_bad']:06d}.png"
                save_image_as_png(image, bad_dir / filename)
                height, width = image.shape[:2]
                mask = _extract_item_mask(item, height, width)
                _save_mask_as_png(mask, mask_dir / filename)
                counts[f"{split}_bad"] += 1
            else:
                msg = (
                    f"Unexpected label index {label_index} in split '{split}'; "
                    "anomaly detection labels must be 0 (normal) or 1 (anomalous)."
                )
                raise ValueError(msg)
        if counts[f"{split}_good"] == 0 or counts[f"{split}_bad"] == 0:
            msg = (
                f"The '{split}' split must contain both normal and anomalous images, got "
                f"{counts.get(f'{split}_good', 0)} normal and {counts.get(f'{split}_bad', 0)} anomalous. "
                "Anomaly detection uses label 0 for normal and label 1 for anomalous images."
            )
            raise ValueError(msg)

    materialized = _build_materialized(
        root,
        label_names,
        normal_index,
        anomaly_index,
        counts,
        ground_truth=True,
    )
    marker_data = {
        **expected,
        "normal_index": normal_index,
        "anomaly_index": anomaly_index,
        "counts": counts,
    }
    (root / ".materializer.json").write_text(json.dumps(marker_data, indent=2), encoding="utf-8")
    logger.info("Materialized Anomalib anomaly dataset at %s (counts=%s)", root, counts)
    return materialized


materialize = materialize_dataset
materialize_anomaly = materialize_anomaly_dataset

__all__ = [
    "MaterializedDataset",
    "materialize",
    "materialize_anomaly",
    "materialize_anomaly_dataset",
    "materialize_dataset",
    "resolve_label_names",
    "save_image_as_png",
]
