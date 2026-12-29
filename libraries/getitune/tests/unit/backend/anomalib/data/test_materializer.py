# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the Anomalib Folder dataset materializer."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pytest
import torch
from PIL import Image

from getitune.backend.anomalib.data import materializer
from getitune.backend.anomalib.data.materializer import materialize_dataset
from getitune.backend.anomalib.labels import resolve_normal_anomaly_indices


@dataclass
class FakeItem:
    image: Any
    label: torch.Tensor


class FakeDataset:
    def __init__(self, items: list[FakeItem], label_names: list[str]) -> None:
        self.dm_subset = items
        self.label_info = type("Info", (), {"label_names": label_names})()


class FakeDataModule:
    def __init__(self, subsets: dict[str, FakeDataset], label_names: list[str]) -> None:
        self.subsets = subsets
        self.label_info = type("Info", (), {"label_names": label_names})()
        self.data_root = "fake-dataset"


def _item(label: int, *, fill: int = 10, shape: tuple[int, ...] = (3, 8, 8)) -> FakeItem:
    image = torch.full(shape, fill, dtype=torch.uint8)
    return FakeItem(image=image, label=torch.tensor(label))


def _data_module(
    label_names: list[str],
    *,
    train: list[FakeItem] | None = None,
    val: list[FakeItem] | None = None,
    test: list[FakeItem] | None = None,
) -> FakeDataModule:
    return FakeDataModule(
        {
            "train": FakeDataset(train or [], label_names),
            "val": FakeDataset(val or [], label_names),
            "test": FakeDataset(test or [], label_names),
        },
        label_names,
    )


def _files(path: Path) -> list[Path]:
    return sorted(path.glob("*.png"))


def test_resolve_normal_anomaly_indices_by_names_and_fallback(
    caplog: pytest.LogCaptureFixture,
) -> None:
    assert resolve_normal_anomaly_indices(["Normal", "Anomaly"]) == (0, 1)
    assert resolve_normal_anomaly_indices(["Anomaly", "Normal"]) == (1, 0)
    assert resolve_normal_anomaly_indices(["good", "defect"]) == (0, 1)
    assert resolve_normal_anomaly_indices(["background", "bad"]) == (0, 1)
    assert resolve_normal_anomaly_indices(["healthy", "abnormal"]) == (0, 1)
    assert resolve_normal_anomaly_indices(["abnormal", "ok"]) == (1, 0)

    with caplog.at_level(logging.WARNING):
        assert resolve_normal_anomaly_indices(["cat", "dog"]) == (0, 1)
    assert "falling back" in caplog.text

    with pytest.raises(ValueError, match="exactly two labels"):
        resolve_normal_anomaly_indices(["Normal", "Anomaly", "Other"])


def test_materialize_creates_folder_layout_and_ignores_anomalous_train(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    data = _data_module(
        ["Normal", "Anomaly"],
        train=[_item(0), _item(0), _item(1)],
        val=[_item(0), _item(1)],
        test=[_item(0), _item(1), _item(1)],
    )

    with caplog.at_level(logging.WARNING):
        materialized = materialize_dataset(data, tmp_path, is_fit_only=True)

    assert materialized.root == tmp_path / "anomalib-dataset"
    assert materialized.label_names == ("Normal", "Anomaly")
    assert materialized.normal_index == 0
    assert materialized.anomaly_index == 1
    assert materialized.counts == {
        "train_good": 2,
        "train_bad": 0,
        "val_good": 1,
        "val_bad": 1,
        "test_good": 1,
        "test_bad": 2,
    }
    assert len(_files(materialized.train_good)) == 2
    assert not materialized.train_bad.exists()
    assert len(_files(materialized.val_good)) == 1
    assert len(_files(materialized.val_bad)) == 1
    assert len(_files(materialized.test_good)) == 1
    assert len(_files(materialized.test_bad)) == 2
    assert materialized.dirs["root"] == materialized.root
    assert "Ignoring 1 anomalous training image" in caplog.text


def test_materialize_maps_reversed_label_order(tmp_path: Path) -> None:
    data = _data_module(
        ["Anomaly", "Normal"],
        train=[_item(1), _item(1), _item(0)],
        val=[_item(1), _item(0)],
        test=[_item(1), _item(0)],
    )

    materialized = materialize_dataset(data, tmp_path, is_fit_only=True)

    assert materialized.normal_index == 1
    assert materialized.anomaly_index == 0
    assert len(_files(materialized.train_good)) == 2
    assert len(_files(materialized.val_good)) == 1
    assert len(_files(materialized.val_bad)) == 1


def test_materialize_ambiguous_names_fall_back_to_indices(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    data = _data_module(
        ["cat", "dog"],
        train=[_item(0)],
        val=[_item(0), _item(1)],
        test=[_item(0), _item(1)],
    )
    with caplog.at_level(logging.WARNING):
        materialized = materialize_dataset(data, tmp_path)
    assert materialized.normal_index == 0
    assert materialized.anomaly_index == 1
    assert "falling back" in caplog.text


def test_materialize_rejects_non_two_labels(tmp_path: Path) -> None:
    data = _data_module(
        ["Normal", "Anomaly", "Scratch"],
        train=[_item(0)],
        val=[_item(0), _item(1)],
        test=[_item(0), _item(1)],
    )
    with pytest.raises(ValueError, match="exactly two labels"):
        materialize_dataset(data, tmp_path)


def test_materialize_requires_both_classes_in_val_and_test(tmp_path: Path) -> None:
    missing_val_anomaly = _data_module(
        ["Normal", "Anomaly"],
        train=[_item(0)],
        val=[_item(0)],
        test=[_item(0), _item(1)],
    )
    with pytest.raises(ValueError, match="The 'val' split must contain both normal and anomalous"):
        materialize_dataset(missing_val_anomaly, tmp_path)

    missing_test_normal = _data_module(
        ["Normal", "Anomaly"],
        train=[_item(0)],
        val=[_item(0), _item(1)],
        test=[_item(1)],
    )
    with pytest.raises(ValueError, match="The 'test' split must contain both normal and anomalous"):
        materialize_dataset(missing_test_normal, tmp_path)


def test_materialize_requires_normal_training_images(tmp_path: Path) -> None:
    data = _data_module(
        ["Normal", "Anomaly"],
        train=[_item(1)],
        val=[_item(0), _item(1)],
        test=[_item(0), _item(1)],
    )
    with pytest.raises(ValueError, match="training split contains no normal"):
        materialize_dataset(data, tmp_path)


def test_materialize_writes_anomalous_train_for_non_fit_when_requested(tmp_path: Path) -> None:
    data = _data_module(
        ["Normal", "Anomaly"],
        train=[_item(0), _item(1)],
        val=[_item(0), _item(1)],
        test=[_item(0), _item(1)],
    )
    materialized = materialize_dataset(data, tmp_path, is_fit_only=False)
    assert materialized.counts["train_bad"] == 1
    assert len(_files(materialized.train_bad)) == 1


def test_materialize_converts_hwc_float_and_chw_uint8_to_png(tmp_path: Path) -> None:
    hwc_float = torch.full((8, 8, 3), 0.5, dtype=torch.float32)
    chw_uint8 = torch.full((3, 8, 8), 255, dtype=torch.uint8)
    data = _data_module(
        ["Normal", "Anomaly"],
        train=[
            FakeItem(image=hwc_float, label=torch.tensor(0)),
            FakeItem(image=chw_uint8, label=torch.tensor(0)),
        ],
        val=[_item(0), _item(1)],
        test=[_item(0), _item(1)],
    )
    materialized = materialize_dataset(data, tmp_path)
    files = _files(materialized.train_good)
    assert len(files) == 2
    with Image.open(files[0]) as image:
        assert image.size == (8, 8)
        assert image.mode == "RGB"
        assert image.getpixel((0, 0)) == pytest.approx((128, 128, 128), abs=1)
    with Image.open(files[1]) as image:
        assert image.size == (8, 8)
        assert image.getpixel((0, 0)) == (255, 255, 255)


def test_materialize_reuses_cached_dataset(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = _data_module(
        ["Normal", "Anomaly"],
        train=[_item(0)],
        val=[_item(0), _item(1)],
        test=[_item(0), _item(1)],
    )
    first = materialize_dataset(data, tmp_path)

    def fail_if_written(image: object, path: Path) -> None:
        del image, path
        msg = "image should not be rewritten when reusing cached materialization"
        raise AssertionError(msg)

    monkeypatch.setattr(materializer, "save_image_as_png", fail_if_written)
    second = materialize_dataset(data, tmp_path, reuse=True)
    assert second.counts == first.counts
    assert second.root == first.root


def test_materialize_invalidates_cache_when_labels_change(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = _data_module(
        ["Normal", "Anomaly"],
        train=[_item(0)],
        val=[_item(0), _item(1)],
        test=[_item(0), _item(1)],
    )
    materialize_dataset(data, tmp_path)

    data.subsets["val"] = FakeDataset([_item(1), _item(0)], ["Normal", "Anomaly"])
    calls: list[int] = []
    original = materializer.save_image_as_png

    def spy(image: object, path: Path) -> None:
        calls.append(1)
        original(image, path)

    monkeypatch.setattr(materializer, "save_image_as_png", spy)
    second = materialize_dataset(data, tmp_path, reuse=True)

    assert calls, "changed labels must trigger re-materialization"
    assert second.counts == {
        "train_good": 1,
        "train_bad": 0,
        "val_good": 1,
        "val_bad": 1,
        "test_good": 1,
        "test_bad": 1,
    }
