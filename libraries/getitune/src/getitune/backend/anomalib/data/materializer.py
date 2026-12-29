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

import json
import logging
import shutil
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from PIL import Image

from getitune.backend.anomalib.labels import resolve_normal_anomaly_indices

logger = logging.getLogger(__name__)

_MATERIALIZER_VERSION = 1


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

    @property
    def dirs(self) -> dict[str, Path]:
        """Directory paths keyed by split/class."""
        return {
            "root": self.root,
            "train_good": self.train_good,
            "train_bad": self.train_bad,
            "val_good": self.val_good,
            "val_bad": self.val_bad,
            "test_good": self.test_good,
            "test_bad": self.test_bad,
        }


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
    )


def _dir_has_file(path: Path) -> bool:
    return path.is_dir() and any(path.iterdir())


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
    for key in ("label_names", "is_fit_only", "split_lengths", "data_root"):
        if stored.get(key) != expected.get(key):
            return None

    label_names = [str(name) for name in stored["label_names"]]
    normal_index = int(stored["normal_index"])
    anomaly_index = int(stored["anomaly_index"])
    counts = {str(key): int(value) for key, value in stored.get("counts", {}).items()}
    materialized = _build_materialized(root, label_names, normal_index, anomaly_index, counts)
    if not _dir_has_file(materialized.train_good):
        return None
    for path in (materialized.val_good, materialized.val_bad, materialized.test_good, materialized.test_bad):
        if not _dir_has_file(path):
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
        "label_names": label_names,
        "is_fit_only": bool(is_fit_only),
        "split_lengths": split_lengths,
        "data_root": str(getattr(data, "data_root", "") or ""),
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


materialize = materialize_dataset

__all__ = [
    "MaterializedDataset",
    "materialize",
    "materialize_dataset",
    "resolve_label_names",
    "save_image_as_png",
]
