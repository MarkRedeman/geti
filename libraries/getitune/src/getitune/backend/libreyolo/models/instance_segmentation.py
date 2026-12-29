# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""LibreYOLO instance segmentation model."""

from __future__ import annotations

from typing import ClassVar

from getitune.backend.lightning.models.base import DataInputParams

from .base import LibreYOLOModel


class LibreYOLOInstSegModel(LibreYOLOModel):
    """LibreYOLO instance segmentation model."""

    libreyolo_task: ClassVar[str] = "segment"
    task_type = "instance_segmentation"
    model_type = "LibreYOLOInstanceSegmentation"

    metric_keys: ClassVar[dict[str, str]] = {
        "metrics/mAP50(M)": "val/map_50",
        "metrics/mAP50-95(M)": "val/map",
        "metrics/precision(M)": "val/precision",
        "metrics/recall(M)": "val/recall",
        "metrics/mAP50(B)": "val/map_50_bbox",
        "metrics/mAP50-95(B)": "val/map_bbox",
        "train/loss": "train/total_loss",
    }

    @property
    def _default_preprocessing_params(self) -> DataInputParams:
        """Default 640px preprocessing parameters."""
        return DataInputParams(
            input_size=(640, 640),
            mean=(0.0, 0.0, 0.0),
            std=(1.0, 1.0, 1.0),
        )
