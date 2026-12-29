# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Anomalib native anomaly detection model wrapper (Option B)."""

from __future__ import annotations

from typing import Any, ClassVar

from getitune.backend.anomalib.labels import resolve_normal_anomaly_indices
from getitune.backend.lightning.models.base import DataInputParams
from getitune.types.export import TaskLevelExportParameters
from getitune.types.label import LabelInfoTypes

from .base import AnomalibModel


class AnomalibAnomalyDetectionModel(AnomalibModel):
    """Native anomaly detection wrapper for Anomalib image anomaly models.

    The Geti project label contract is two labels ordered or named
    Normal/Anomaly (see :func:`getitune.backend.anomalib.labels.resolve_normal_anomaly_indices`).
    Anomaly scores are normalized to a probability with the calibrated
    threshold and normalization scale embedded in exported metadata, and the
    model exposes anomaly maps/masks for pixel-level evaluation.
    """

    task: ClassVar[str] = "anomaly_detection"

    def __init__(
        self,
        model_name: str,
        label_info: LabelInfoTypes | dict[str, Any],
        data_input_params: DataInputParams | dict[str, Any] | None = None,
        *,
        pretrained: bool = True,
        imgsz: int = 256,
        model_kwargs: dict[str, Any] | None = None,
        extra_overrides: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            model_name=model_name,
            label_info=label_info,
            data_input_params=data_input_params,
            pretrained=pretrained,
            imgsz=imgsz,
            model_kwargs=model_kwargs,
            extra_overrides=extra_overrides,
        )
        normal_index, anomaly_index = resolve_normal_anomaly_indices(self.label_info.label_names)
        if (normal_index, anomaly_index) != (0, 1):
            msg = f"Anomaly detection requires labels ordered [normal, anomaly], got {self.label_info.label_names}."
            raise ValueError(msg)

    @property
    def _export_parameters(self) -> TaskLevelExportParameters:
        """Task-level export parameters for native anomaly detection."""
        confidence_threshold = self._export_args.get("confidence_threshold")
        confidence_threshold = float(confidence_threshold) if confidence_threshold is not None else 0.5
        return TaskLevelExportParameters(
            model_type="AnomalibAnomalyDetection",
            model_name=self.model_name,
            task_type="anomaly_detection",
            label_info=self.label_info,
            optimization_config={},
            confidence_threshold=confidence_threshold,
            multilabel=None,
            nms_execute=False,
        )


__all__ = ["AnomalibAnomalyDetectionModel"]
