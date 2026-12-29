# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""LibreYOLO semantic segmentation model."""

from __future__ import annotations

from typing import ClassVar, Literal

from getitune.backend.lightning.models.base import DataInputParams
from getitune.types.export import TaskLevelExportParameters
from getitune.types.label import LabelInfo, LabelInfoTypes, SegLabelInfo

from .base import LibreYOLOModel


class LibreYOLOSemanticSegmentationModel(LibreYOLOModel):
    """LibreYOLO semantic segmentation model (for example SegFormer)."""

    libreyolo_task: ClassVar[str] = "semantic"
    task_type = "segmentation"
    model_type = "LibreYOLOSemanticSegmentation"

    metric_keys: ClassVar[dict[str, str]] = {
        "metrics/mIoU": "val/mIoU",
        "metrics/pixel_acc": "val/pixel_accuracy",
        "metrics/dice": "val/dice",
        "train/loss": "train/total_loss",
    }

    @staticmethod
    def _dispatch_label_info(label_info: LabelInfoTypes) -> SegLabelInfo:
        """Normalize label_info to a ``SegLabelInfo`` instance."""
        if isinstance(label_info, SegLabelInfo):
            return label_info
        if isinstance(label_info, dict):
            return SegLabelInfo(**label_info)
        if isinstance(label_info, int):
            return SegLabelInfo.from_num_classes(num_classes=label_info)
        if isinstance(label_info, (list, tuple)) and all(isinstance(name, str) for name in label_info):
            names = list(label_info)
            return SegLabelInfo(
                label_names=names,
                label_groups=[names],
                label_ids=[str(i) for i in range(len(names))],
            )
        if isinstance(label_info, LabelInfo):
            return SegLabelInfo(
                label_names=label_info.label_names,
                label_groups=label_info.label_groups,
                label_ids=label_info.label_ids,
            )
        raise TypeError(label_info)

    @property
    def _default_preprocessing_params(self) -> DataInputParams:
        """Default 512px semantic preprocessing parameters."""
        return DataInputParams(
            input_size=(512, 512),
            mean=(0.0, 0.0, 0.0),
            std=(1.0, 1.0, 1.0),
        )

    @property
    def resize_mode(self) -> Literal["crop", "standard", "fit_to_window", "fit_to_window_letterbox"]:
        """Semantic exports use top-left letterbox metadata."""
        return "fit_to_window"

    @property
    def pad_value(self) -> int:
        """Padding value used by semantic preprocessing."""
        return 114

    @property
    def _export_parameters(self) -> TaskLevelExportParameters:
        """Semantic segmentation export parameters."""
        return TaskLevelExportParameters(
            model_type=self.model_type,
            model_name=self.model_name,
            task_type="segmentation",
            label_info=self.label_info,
            optimization_config=self._optimization_config,
            confidence_threshold=0.0,
            return_soft_prediction=True,
            blur_strength=-1,
            nms_execute=False,
        )
