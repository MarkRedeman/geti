# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for the native anomaly detection materializer."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from getitune.backend.anomalib.data import materializer
from getitune.backend.anomalib.data.materializer import materialize_anomaly_dataset


@dataclass
class FakeItem:
    image: object
    label: torch.Tensor
    masks: object | None = None
    polygons: object | None = None


class FakeDataset:
    def __init__(self, items: list[FakeItem], label_names: list[str]) -> None:
        self.dm_subset = items
        self.label_info = SimpleNamespace(label_names=label_names)


class FakeDataModule:
    def __init__(self, subsets: dict[str, FakeDataset], label_names: list[str]) -> None:
        self.subsets = subsets
        self.label_info = SimpleNamespace(label_names=label_names)
        self.data_root = "fake-anomaly-dataset"


def _item(
    label: int,
    *,
    masks: object | None = None,
    polygons: object | None = None,
    image: object | None = None,
    shape: tuple[int, int, int] = (3, 8, 8),
    fill: int = 20,
) -> FakeItem:
    resolved_image = image if image is not None else torch.full(shape, fill, dtype=torch.uint8)
    return FakeItem(image=resolved_image, label=torch.tensor(label), masks=masks, polygons=polygons)


def _data_module(
    *,
    train: list[FakeItem] | None = None,
    val: list[FakeItem] | None = None,
    test: list[FakeItem] | None = None,
    label_names: list[str] | None = None,
) -> FakeDataModule:
    names = label_names or ["Normal", "Anomaly"]
    return FakeDataModule(
        {
            "train": FakeDataset(train or [_item(0)], names),
            "val": FakeDataset(val or [_item(0), _item(1)], names),
            "test": FakeDataset(test or [_item(0), _item(1)], names),
        },
        names,
    )


def _files(path: Path) -> list[Path]:
    return sorted(path.glob("*.png"))


def _square_polygon(x0: int = 1, y0: int = 1, x1: int = 4, y1: int = 4) -> np.ndarray:
    return np.array([np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], dtype=np.float32)], dtype=object)


def test_materialize_anomaly_layout_masks_and_unique_stems(tmp_path: Path) -> None:
    mask = torch.zeros((1, 8, 8), dtype=torch.uint8)
    mask[:, 2:5, 2:5] = 1
    data = _data_module(
        train=[_item(0), _item(0, fill=30), _item(1)],
        val=[_item(0), _item(1, masks=mask)],
        test=[_item(0), _item(1, polygons=_square_polygon())],
    )

    with pytest.MonkeyPatch.context() as mp:
        messages: list[str] = []
        mp.setattr(
            materializer.logger,
            "warning",
            lambda message, *args: messages.append((message % args) if args else str(message)),
        )
        materialized = materialize_anomaly_dataset(data, tmp_path)

    assert materialized.root == tmp_path / "anomalib-dataset"
    assert materialized.mask_dirs == [
        materialized.root / "ground_truth" / "val" / "bad",
        materialized.root / "ground_truth" / "test" / "bad",
    ]
    assert materialized.dirs["ground_truth_val_bad"] == materialized.ground_truth_val_bad
    assert materialized.dirs["ground_truth_test_bad"] == materialized.ground_truth_test_bad
    assert materialized.counts == {
        "train_good": 2,
        "train_bad": 0,
        "val_good": 1,
        "val_bad": 1,
        "test_good": 1,
        "test_bad": 1,
    }
    assert not materialized.train_bad.exists()

    val_images = _files(materialized.val_bad)
    test_images = _files(materialized.test_bad)
    assert [path.name for path in val_images] == ["val_bad_000000.png"]
    assert [path.name for path in test_images] == ["test_bad_000000.png"]
    assert [path.name for path in _files(materialized.ground_truth_val_bad)] == ["val_bad_000000.png"]
    assert [path.name for path in _files(materialized.ground_truth_test_bad)] == ["test_bad_000000.png"]

    val_mask = np.asarray(Image.open(materialized.ground_truth_val_bad / "val_bad_000000.png"))
    assert val_mask.shape == (8, 8)
    assert set(np.unique(val_mask).tolist()) == {0, 255}
    assert int(val_mask[3, 3]) == 255
    test_mask = np.asarray(Image.open(materialized.ground_truth_test_bad / "test_bad_000000.png"))
    assert int(test_mask[2, 2]) == 255
    assert "Ignoring 1 anomalous training image" in messages[0]


def test_materialize_anomaly_writes_zero_mask_when_annotation_missing(tmp_path: Path) -> None:
    data = _data_module(
        val=[_item(0), _item(1)],
        test=[_item(0), _item(1, masks=torch.zeros((1, 8, 8), dtype=torch.uint8))],
    )
    materialized = materialize_anomaly_dataset(data, tmp_path)
    val_mask = np.asarray(Image.open(materialized.ground_truth_val_bad / "val_bad_000000.png"))
    test_mask = np.asarray(Image.open(materialized.ground_truth_test_bad / "test_bad_000000.png"))
    assert val_mask.shape == (8, 8)
    assert int(val_mask.max()) == 0
    assert int(test_mask.max()) == 0


def test_materialize_anomaly_accepts_image_path_and_lazy_like_object(tmp_path: Path) -> None:
    image_path = tmp_path / "disk.png"
    Image.fromarray(np.full((6, 4, 3), 77, dtype=np.uint8)).save(image_path)
    lazy = SimpleNamespace(data=np.full((6, 4, 3), 55, dtype=np.uint8))
    data = _data_module(
        train=[_item(0, image=str(image_path)), _item(0, image=lazy)],
        val=[
            _item(0),
            _item(
                1,
                image=torch.zeros(3, 6, 4, dtype=torch.uint8),
                masks=torch.ones((1, 6, 4), dtype=torch.uint8),
            ),
        ],
        test=[_item(0), _item(1)],
    )
    materialized = materialize_anomaly_dataset(data, tmp_path)
    assert len(_files(materialized.train_good)) == 2
    with Image.open(sorted(_files(materialized.train_good))[0]) as image:
        assert image.size == (4, 6)
    mask = np.asarray(Image.open(materialized.ground_truth_val_bad / "val_bad_000000.png"))
    assert mask.shape == (6, 4)
    assert int(mask.min()) == 255


def test_materialize_anomaly_validates_splits(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="training split contains no normal"):
        materialize_anomaly_dataset(_data_module(train=[_item(1)]), tmp_path)

    with pytest.raises(ValueError, match="The 'val' split must contain both normal and anomalous"):
        materialize_anomaly_dataset(_data_module(val=[_item(0)]), tmp_path)

    with pytest.raises(ValueError, match="The 'test' split must contain both normal and anomalous"):
        materialize_anomaly_dataset(_data_module(test=[_item(1)]), tmp_path)

    with pytest.raises(ValueError, match="Unexpected label index"):
        materialize_anomaly_dataset(
            _data_module(train=[FakeItem(torch.zeros(3, 8, 8, dtype=torch.uint8), torch.tensor(2))]), tmp_path
        )


def test_materialize_anomaly_reuses_and_invalidates_when_mask_missing(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = _data_module(
        train=[_item(0)],
        val=[_item(0), _item(1, masks=torch.ones((1, 8, 8), dtype=torch.uint8))],
        test=[_item(0), _item(1)],
    )
    first = materialize_anomaly_dataset(data, tmp_path)
    mask_path = first.ground_truth_val_bad / "val_bad_000000.png"
    assert mask_path.exists()

    calls: list[Path] = []
    original_save_mask = materializer._save_mask_as_png

    def recording_save_mask(mask: np.ndarray, path: Path) -> None:
        calls.append(path)
        original_save_mask(mask, path)

    monkeypatch.setattr(materializer, "_save_mask_as_png", recording_save_mask)

    second = materialize_anomaly_dataset(data, tmp_path)
    assert second.counts == first.counts
    assert calls == []

    mask_path.unlink()
    third = materialize_anomaly_dataset(data, tmp_path)
    assert third.counts == first.counts
    assert mask_path.exists()
    assert len(calls) == 2


def test_materialize_anomaly_defaults_label_names_without_label_info(tmp_path: Path) -> None:
    class NoLabelData:
        def __init__(self) -> None:
            self.subsets = {
                "train": FakeDataset([_item(0)], []),
                "val": FakeDataset([_item(0), _item(1)], []),
                "test": FakeDataset([_item(0), _item(1)], []),
            }

        def __getattr__(self, name: str) -> object:
            raise AttributeError(name)

    materialized = materialize_anomaly_dataset(NoLabelData(), tmp_path)
    assert materialized.label_names == ("Normal", "Anomaly")
    assert materialized.normal_index == 0
    assert materialized.anomaly_index == 1
