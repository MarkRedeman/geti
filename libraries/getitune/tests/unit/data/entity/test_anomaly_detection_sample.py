# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for AnomalyDetectionSample mask rasterization."""

from __future__ import annotations

import numpy as np
import torch
from getidata.fields import ImageInfo as DmImageInfo
from getidata.fields import Subset
from torchvision import tv_tensors

from getitune.data.entity.sample import AnomalyDetectionSample


def _polygons(*polygons: np.ndarray) -> np.ndarray:
    out = np.empty(len(polygons), dtype=object)
    for index, polygon in enumerate(polygons):
        out[index] = polygon
    return out


def _square(x: int, y: int, size: int = 3) -> np.ndarray:
    return np.array([[x, y], [x + size, y], [x + size, y + size], [x, y + size]], dtype=np.float32)


class TestAnomalyDetectionSample:
    def test_anomalous_sample_rasterizes_union_of_polygons(self) -> None:
        image = tv_tensors.Image(torch.zeros(3, 10, 12, dtype=torch.uint8))
        sample = AnomalyDetectionSample(
            image=image,
            label=torch.tensor(1, dtype=torch.uint16),
            polygons=_polygons(_square(1, 1), _square(8, 5, size=2)),
            dm_image_info=DmImageInfo(width=12, height=10),
            subset=Subset.TESTING,
        )

        assert isinstance(sample.masks, tv_tensors.Mask)
        assert sample.masks.shape == (1, 10, 12)
        assert sample.masks.dtype == torch.uint8
        assert sample.masks[0, 1:4, 1:4].all()
        assert sample.masks[0, 5:7, 8:10].all()
        assert int(sample.masks.sum()) == 9 + 4
        assert sample.img_info.img_shape == (10, 12)

    def test_missing_or_empty_polygons_produce_zero_mask(self) -> None:
        image = tv_tensors.Image(torch.zeros(3, 8, 8, dtype=torch.uint8))
        no_polygons = AnomalyDetectionSample(
            image=image,
            label=torch.tensor(1, dtype=torch.uint16),
            polygons=None,
            dm_image_info=DmImageInfo(width=8, height=8),
            subset=Subset.TESTING,
        )
        empty_polygons = AnomalyDetectionSample(
            image=image,
            label=torch.tensor(1, dtype=torch.uint16),
            polygons=np.empty(0, dtype=object),
            dm_image_info=DmImageInfo(width=8, height=8),
            subset=Subset.TESTING,
        )

        assert no_polygons.masks.shape == (1, 8, 8)
        assert not no_polygons.masks.any()
        assert empty_polygons.masks.shape == (1, 8, 8)
        assert not empty_polygons.masks.any()

    def test_normal_label_forces_zero_mask(self) -> None:
        image = tv_tensors.Image(torch.zeros(3, 8, 8, dtype=torch.uint8))
        sample = AnomalyDetectionSample(
            image=image,
            label=torch.tensor(0, dtype=torch.uint16),
            polygons=_polygons(_square(1, 1)),
            dm_image_info=DmImageInfo(width=8, height=8),
            subset=Subset.TRAINING,
        )

        assert sample.masks.shape == (1, 8, 8)
        assert sample.masks.dtype == torch.uint8
        assert not sample.masks.any()
