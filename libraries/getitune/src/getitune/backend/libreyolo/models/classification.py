# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""LibreYOLO classification model."""

from __future__ import annotations

from typing import ClassVar, Literal

from getitune.backend.lightning.models.base import DataInputParams
from getitune.types.export import TaskLevelExportParameters

from .base import LibreYOLOModel


class LibreYOLOClassificationModel(LibreYOLOModel):
    """LibreYOLO multi-class classification model."""

    libreyolo_task: ClassVar[str] = "classify"
    task_type = "classification"
    model_type = "LibreYOLOClassification"

    metric_keys: ClassVar[dict[str, str]] = {
        "metrics/accuracy_top1": "val/accuracy",
        "metrics/accuracy_top5": "val/accuracy_top5",
        "train/loss": "train/total_loss",
    }

    @property
    def _default_preprocessing_params(self) -> DataInputParams:
        """Default 224px ImageNet-style preprocessing parameters."""
        return DataInputParams(
            input_size=(224, 224),
            mean=(0.0, 0.0, 0.0),
            std=(1.0, 1.0, 1.0),
        )

    @property
    def resize_mode(self) -> Literal["crop", "standard", "fit_to_window", "fit_to_window_letterbox"]:
        """Classification exports use standard resize metadata."""
        return "standard"

    @property
    def pad_value(self) -> int:
        """Classification exports do not pad."""
        return 0

    @property
    def _export_parameters(self) -> TaskLevelExportParameters:
        """Multi-class classification export parameters."""
        return TaskLevelExportParameters(
            model_type=self.model_type,
            model_name=self.model_name,
            task_type=self.task_type,
            label_info=self.label_info,
            optimization_config=self._optimization_config,
            confidence_threshold=None,
            multilabel=False,
            iou_threshold=None,
            nms_execute=False,
        )
