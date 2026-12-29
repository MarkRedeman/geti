# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for AnomalyDetectionDataset, factory routing, and default data config."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from getidata import Dataset
from getidata.categories import LabelCategories
from getidata.fields import ImageInfo as DmImageInfo
from getidata.fields import Subset
from torchvision import tv_tensors

from getitune.config.data import SubsetConfig
from getitune.data.dataset.anomaly_detection import AnomalyDetectionDataset
from getitune.data.entity.sample import AnomalyDetectionSample
from getitune.data.factory import DatasetFactory
from getitune.data.module import DataModule
from getitune.types.task import TaskType


def _polygons() -> np.ndarray:
    out = np.empty(1, dtype=object)
    out[0] = np.array([[1, 1], [4, 1], [4, 4], [1, 4]], dtype=np.float32)
    return out


def _sample(label: int, subset: Subset = Subset.TESTING) -> AnomalyDetectionSample:
    return AnomalyDetectionSample(
        image=tv_tensors.Image(torch.zeros(3, 8, 8, dtype=torch.uint8)),
        label=torch.tensor(label, dtype=torch.uint16),
        polygons=_polygons() if label == 1 else None,
        dm_image_info=DmImageInfo(width=8, height=8),
        subset=subset,
    )


def _dataset(labels: tuple[str, ...] = ("Normal", "Anomaly")) -> Dataset:
    dataset = Dataset(AnomalyDetectionSample, categories={"label": LabelCategories(labels=labels)})
    dataset.append(_sample(0))
    dataset.append(_sample(1))
    return dataset


class TestAnomalyDetectionDataset:
    def test_conversion_label_info_and_task_type(self) -> None:
        dataset = AnomalyDetectionDataset(dm_subset=_dataset(), transforms=[])

        assert dataset.task_type == TaskType.ANOMALY_DETECTION
        assert dataset.label_info.label_names == ["Normal", "Anomaly"]
        assert dataset.label_info.label_groups == [["Normal", "Anomaly"]]
        assert dataset.label_info.label_ids == ["0", "1"]
        assert len(dataset) == 2

        item = dataset[0]
        assert isinstance(item, AnomalyDetectionSample)
        assert item.masks.shape == (1, 8, 8)
        assert not item.masks.any()

        anomalous = dataset[1]
        assert isinstance(anomalous, AnomalyDetectionSample)
        assert anomalous.masks.shape == (1, 8, 8)
        assert anomalous.masks.any()

        assert dataset.get_idx_list_per_classes() == {0: [0], 1: [1]}
        assert dataset.get_idx_list_per_classes(use_string_label=True) == {"Normal": [0], "Anomaly": [1]}

    def test_requires_exactly_two_labels(self) -> None:
        dataset = Dataset(AnomalyDetectionSample, categories={"label": LabelCategories(labels=("Anomaly",))})
        dataset.append(_sample(0))

        with pytest.raises(ValueError, match="exactly two labels"):
            AnomalyDetectionDataset(dm_subset=dataset, transforms=[])

    def test_dataset_factory_routes_anomaly_task(self) -> None:
        cfg_subset = SubsetConfig(batch_size=1, num_workers=0, augmentations_cpu=[])
        dataset = DatasetFactory.create(
            task=TaskType.ANOMALY_DETECTION,
            dm_subset=_dataset(),
            cfg_subset=cfg_subset,
        )

        assert isinstance(dataset, AnomalyDetectionDataset)
        assert dataset.task_type == TaskType.ANOMALY_DETECTION

    def test_default_data_config_parses_for_anomaly_task(self) -> None:
        datamodule = DataModule.__new__(DataModule)
        datamodule.task = TaskType.ANOMALY_DETECTION

        subsets = datamodule.get_default_subset_configs()

        assert [subsets[f"{name}_subset"].num_workers for name in ("train", "val", "test")] == [2, 2, 1]
        for subset in subsets.values():
            assert subset.input_size == (256, 256)
            assert any("Resize" in aug["class_path"] for aug in subset.augmentations_cpu)
            assert any("Normalize" in aug["class_path"] for aug in subset.augmentations_gpu)
