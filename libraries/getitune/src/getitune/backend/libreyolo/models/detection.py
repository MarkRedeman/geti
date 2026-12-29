# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""LibreYOLO detection model."""

from __future__ import annotations

from typing import ClassVar

from getitune.backend.lightning.models.base import DataInputParams

from .base import LibreYOLOModel


class LibreYOLODetectionModel(LibreYOLOModel):
    """LibreYOLO object detection model."""

    libreyolo_task: ClassVar[str] = "detect"
    task_type = "detection"
    model_type = "LibreYOLODetection"

    metric_keys: ClassVar[dict[str, str]] = {
        "metrics/mAP50": "val/map_50",
        "metrics/mAP50-95": "val/map",
        "metrics/precision": "val/precision",
        "metrics/recall": "val/recall",
        "train/loss": "train/total_loss",
    }

    @property
    def _default_preprocessing_params(self) -> DataInputParams:
        return DataInputParams(
            input_size=(640, 640),
            mean=(0.0, 0.0, 0.0),
            std=(1.0, 1.0, 1.0),
        )
