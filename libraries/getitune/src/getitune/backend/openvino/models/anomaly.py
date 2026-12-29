# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""OpenVINO anomaly detection model wrapper."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
from torch.nn import functional
from torchvision import tv_tensors

from getitune.backend.openvino.models.base import OVModel
from getitune.data.entity.sample import PredictionBatch, SampleBatch
from getitune.metrics import MetricInput
from getitune.metrics.anomaly import AnomalyDetectionMetricCallable
from getitune.types.task import TaskType

if TYPE_CHECKING:
    from model_api.models.result import AnomalyResult, Result

    from getitune.metrics import MetricCallable
    from getitune.types import PathLike

_ANOMALY_LABEL_TOKENS = ("anomal", "defect", "bad", "abnormal")
_NORMAL_LABEL_TOKENS = ("normal", "good", "background", "ok", "healthy")
_ANOMALY_LABEL_INDEX = 1
_NORMAL_LABEL_INDEX = 0
_ANOMALY_SCORE_THRESHOLD = 0.5


def _squeeze_mask(mask: torch.Tensor) -> torch.Tensor:
    """Return a 2D mask, removing leading channel/singleton dimensions if present."""
    tensor = torch.as_tensor(mask)
    if tensor.ndim > 2:
        tensor = tensor.reshape(-1, *tensor.shape[-2:])[0]
    return tensor


class OVAnomalyDetectionModel(OVModel):
    """OpenVINO anomaly detection model compatible with getitune evaluation."""

    def __init__(
        self,
        model_path: PathLike,
        model_type: str = "AnomalibAnomalyDetection",
        async_inference: bool = True,
        max_num_requests: int | None = None,
        use_throughput_mode: bool = False,
        model_api_configuration: dict[str, Any] | None = None,
        metric: MetricCallable = AnomalyDetectionMetricCallable,
    ) -> None:
        """Initialize the OpenVINO anomaly detection model.

        Args:
            model_path (PathLike): Path to the OpenVINO IR or ONNX model.
            model_type (str): ModelAPI wrapper name. Defaults to "AnomalibAnomalyDetection".
            async_inference (bool): Whether to enable asynchronous inference. Defaults to True.
            max_num_requests (int | None): Maximum number of inference requests. Defaults to None.
            use_throughput_mode (bool): Whether to enable throughput mode. Defaults to False.
            model_api_configuration (dict[str, Any] | None): Configuration for ModelAPI. Defaults to None.
            metric (MetricCallable): Metric callable. Defaults to AnomalyDetectionMetricCallable.
        """
        effective_configuration = dict(model_api_configuration or {})
        effective_configuration.setdefault("confidence_threshold", 0.5)
        super().__init__(
            model_path=model_path,
            model_type=model_type,
            async_inference=async_inference,
            max_num_requests=max_num_requests,
            use_throughput_mode=use_throughput_mode,
            model_api_configuration=effective_configuration,
            metric=metric,
        )
        self._task = TaskType.ANOMALY_DETECTION

    def _resolve_label_indices(self) -> tuple[int, int]:
        """Return ``(normal_index, anomaly_index)`` from the model's label names."""
        names = [str(name) for name in self.label_info.label_names]
        if len(names) != 2:
            msg = f"Anomaly detection requires exactly two labels (normal/anomaly), but got {len(names)}: {names}."
            raise ValueError(msg)
        anomaly_index = next(
            (i for i, name in enumerate(names) if any(token in name.lower() for token in _ANOMALY_LABEL_TOKENS)),
            None,
        )
        if anomaly_index is None:
            normal_index = next(
                (i for i, name in enumerate(names) if any(token in name.lower() for token in _NORMAL_LABEL_TOKENS)),
                _NORMAL_LABEL_INDEX,
            )
            anomaly_index = 1 - normal_index
            return normal_index, anomaly_index
        normal_index = next(
            (
                i
                for i, name in enumerate(names)
                if i != anomaly_index and any(token in name.lower() for token in _NORMAL_LABEL_TOKENS)
            ),
            1 - anomaly_index,
        )
        return normal_index, anomaly_index

    @staticmethod
    def _pred_label_index(
        pred_label: str | None,
        score: float,
        normal_index: int,
        anomaly_index: int,
    ) -> int:
        if pred_label is None or str(pred_label).strip() == "":
            return anomaly_index if score >= _ANOMALY_SCORE_THRESHOLD else normal_index
        lowered = str(pred_label).lower()
        if any(token in lowered for token in _ANOMALY_LABEL_TOKENS):
            return anomaly_index
        return normal_index

    def _customize_outputs(
        self,
        outputs: list[Result],
        inputs: SampleBatch,
    ) -> PredictionBatch:
        """Convert ModelAPI ``AnomalyResult`` outputs into a getitune prediction batch."""
        normal_index, anomaly_index = self._resolve_label_indices()
        scores: list[torch.Tensor] = []
        labels: list[torch.Tensor] = []
        masks: list[tv_tensors.Mask] = []

        for raw_output in outputs:
            output = cast("AnomalyResult", raw_output)
            score = float(output.pred_score) if output.pred_score is not None else 0.0
            scores.append(torch.tensor(score, dtype=torch.float32))
            label_index = self._pred_label_index(output.pred_label, score, normal_index, anomaly_index)
            labels.append(torch.tensor(label_index, dtype=torch.long))

            if output.pred_mask is None:
                anomaly_map = output.anomaly_map
                shape = tuple(np.asarray(anomaly_map).shape[-2:]) if anomaly_map is not None else (1, 1)
                mask_tensor = torch.zeros((1, *shape), dtype=torch.uint8)
            else:
                mask_tensor = torch.as_tensor(np.asarray(output.pred_mask), dtype=torch.uint8)
                if mask_tensor.ndim == 2:
                    mask_tensor = mask_tensor.unsqueeze(0)
                elif mask_tensor.ndim > 3:
                    mask_tensor = mask_tensor.reshape(-1, *mask_tensor.shape[-2:])
                mask_tensor = (mask_tensor > 0).any(dim=0, keepdim=True).to(torch.uint8)
            masks.append(tv_tensors.Mask(mask_tensor))

        saliency_items = [getattr(out, "saliency_map", None) for out in outputs]
        if saliency_items and all(item is not None for item in saliency_items):
            first_saliency = saliency_items[0]
            if first_saliency is not None and np.asarray(first_saliency).size > 1:
                predicted_s_maps = [torch.as_tensor(np.asarray(item)[0]) for item in saliency_items if item is not None]
                feature_items = [getattr(out, "feature_vector", None) for out in outputs]
                predicted_f_vectors = (
                    [torch.as_tensor(np.asarray(item)[0]) for item in feature_items if item is not None]
                    if all(item is not None for item in feature_items)
                    else []
                )
                return PredictionBatch(
                    images=inputs.images,
                    imgs_info=inputs.imgs_info,
                    scores=scores,
                    labels=labels,
                    masks=masks,
                    saliency_map=predicted_s_maps,
                    feature_vector=predicted_f_vectors,
                )

        return PredictionBatch(
            images=inputs.images,
            imgs_info=inputs.imgs_info,
            scores=scores,
            labels=labels,
            masks=masks,
        )

    def prepare_metric_inputs(
        self,
        preds: PredictionBatch,
        inputs: SampleBatch,
    ) -> MetricInput:
        """Convert anomaly predictions and ground truth into metric inputs."""
        if preds.scores is None or len(preds.scores) == 0:
            msg = "The predicted anomaly scores are not provided."
            raise ValueError(msg)

        score_list: list[torch.Tensor] = []
        for score in preds.scores:
            score_tensor = torch.as_tensor(score).reshape(-1)
            score_list.append(score_tensor[1] if score_tensor.numel() == 2 else score_tensor[0])
        pred_scores = torch.stack(score_list).float()

        if inputs.labels is None:
            msg = "The input ground truth labels are not provided."
            raise ValueError(msg)
        if isinstance(inputs.labels, torch.Tensor):
            target = inputs.labels.reshape(-1).long()
        else:
            if len(inputs.labels) == 0:
                msg = "The input ground truth labels are empty."
                raise ValueError(msg)
            target = torch.stack(
                [torch.as_tensor(label).reshape(-1)[0].long() for label in inputs.labels],
            )

        pred_masks: list[torch.Tensor] | None = None
        if preds.masks is not None and len(preds.masks) > 0:
            pred_masks = [_squeeze_mask(mask) for mask in preds.masks if mask is not None]

        target_masks: list[torch.Tensor] | None = None
        if inputs.masks is not None and len(inputs.masks) > 0:
            target_masks = [_squeeze_mask(mask) for mask in inputs.masks if mask is not None]

        if pred_masks is not None and target_masks is not None:
            resized_pred_masks: list[torch.Tensor] = []
            for pred_mask_item, target_mask in zip(pred_masks, target_masks, strict=False):
                pred_mask = pred_mask_item
                if pred_mask.shape != target_mask.shape:
                    resized = functional.interpolate(
                        pred_mask.float().unsqueeze(0).unsqueeze(0),
                        size=target_mask.shape[-2:],
                        mode="nearest",
                    )
                    pred_mask = (resized.squeeze(0).squeeze(0) > 0.5).to(torch.uint8)
                resized_pred_masks.append(pred_mask)
            pred_masks = resized_pred_masks

        return {
            "preds": pred_scores,
            "target": target,
            "pred_masks": pred_masks,
            "target_masks": target_masks,
        }
