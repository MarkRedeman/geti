# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Image-level and pixel-level anomaly detection metrics."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor
from torch.nn import functional
from torchmetrics import Metric
from torchmetrics.classification import BinaryAccuracy, BinaryAUROC, BinaryF1Score

if TYPE_CHECKING:
    from collections.abc import Sequence

    from getitune.types.label import LabelInfo


def _to_2d_mask(mask: Tensor) -> Tensor:
    """Return a 2D mask, removing leading singleton/channel dimensions if present."""
    tensor = torch.as_tensor(mask)
    if tensor.ndim > 2:
        tensor = tensor.reshape(-1, *tensor.shape[-2:])[0]
    return tensor


class AnomalyDetectionMetric(Metric):
    """Image-level and optional pixel-level metrics for anomaly detection.

    ``preds`` are anomaly probabilities in ``[0, 1]`` and ``target`` holds binary labels
    (0 = normal, 1 = anomaly). Pixel metrics are only reported when masks were provided.
    """

    def __init__(self, label_info: LabelInfo | None = None, threshold: float = 0.5) -> None:
        super().__init__()
        self.label_info = label_info
        self.threshold = threshold
        self.image_auroc = BinaryAUROC()
        self.image_f1 = BinaryF1Score(threshold=threshold)
        self.image_accuracy = BinaryAccuracy(threshold=threshold)
        self.pixel_auroc = BinaryAUROC()
        self.pixel_f1 = BinaryF1Score(threshold=threshold)
        self._has_pixel_data = False

    def update(self, *args, **kwargs) -> None:
        """Accumulate anomaly probabilities, labels, and optional masks for a batch.

        The logical signature is ``update(preds, target, pred_masks=None, target_masks=None)`` where
        ``preds`` and ``target`` are tensors and the masks are optional sequences of 2D binary masks.
        The variadic wrapper keeps the override compatible with ``torchmetrics.Metric.update``.
        """
        preds = kwargs.get("preds", args[0] if len(args) > 0 else None)
        target = kwargs.get("target", args[1] if len(args) > 1 else None)
        pred_masks = kwargs.get("pred_masks", args[2] if len(args) > 2 else None)
        target_masks = kwargs.get("target_masks", args[3] if len(args) > 3 else None)
        if preds is None or target is None:
            msg = "AnomalyDetectionMetric.update requires 'preds' and 'target'."
            raise ValueError(msg)
        self._update(
            preds=preds,
            target=target,
            pred_masks=pred_masks,
            target_masks=target_masks,
        )

    def _update(
        self,
        preds: Tensor,
        target: Tensor,
        pred_masks: Sequence[Tensor] | None = None,
        target_masks: Sequence[Tensor] | None = None,
    ) -> None:
        device = self.device
        scores = torch.as_tensor(preds, device=device)
        if scores.ndim == 2 and scores.shape[-1] == 2:
            scores = scores[:, 1]
        scores = scores.reshape(-1).to(dtype=torch.float32)
        labels = torch.as_tensor(target, device=device).reshape(-1).long()

        if scores.numel() == 0 or labels.numel() == 0:
            return

        self.image_auroc.update(scores, labels)
        self.image_f1.update(scores, labels)
        self.image_accuracy.update(scores, labels)

        if pred_masks is None or target_masks is None or len(pred_masks) == 0 or len(target_masks) == 0:
            return

        pixel_preds: list[Tensor] = []
        pixel_targets: list[Tensor] = []
        for pred_mask, target_mask in zip(pred_masks, target_masks, strict=False):
            pred_mask_2d = _to_2d_mask(pred_mask).to(device=device)
            target_mask_2d = _to_2d_mask(target_mask).to(device=device)
            if pred_mask_2d.shape != target_mask_2d.shape:
                resized = functional.interpolate(
                    pred_mask_2d.float().unsqueeze(0).unsqueeze(0),
                    size=target_mask_2d.shape[-2:],
                    mode="nearest",
                )
                pred_mask_2d = resized.squeeze(0).squeeze(0)
            pixel_preds.append(pred_mask_2d.float().reshape(-1))
            pixel_targets.append(target_mask_2d.long().reshape(-1))

        if pixel_preds:
            self.pixel_auroc.update(torch.cat(pixel_preds), torch.cat(pixel_targets))
            self.pixel_f1.update(torch.cat(pixel_preds), torch.cat(pixel_targets))
            self._has_pixel_data = True

    def compute(self) -> dict[str, Tensor]:
        """Compute image-level metrics and pixel metrics when masks were provided."""
        results: dict[str, Tensor] = {
            "image_auroc": self.image_auroc.compute(),
            "image_f1": self.image_f1.compute(),
            "image_accuracy": self.image_accuracy.compute(),
        }
        if self._has_pixel_data:
            results["pixel_auroc"] = self.pixel_auroc.compute()
            results["pixel_f1"] = self.pixel_f1.compute()
        return results

    def reset(self) -> None:
        """Reset all image- and pixel-level metric state."""
        super().reset()
        self.image_auroc.reset()
        self.image_f1.reset()
        self.image_accuracy.reset()
        self.pixel_auroc.reset()
        self.pixel_f1.reset()
        self._has_pixel_data = False


def _anomaly_detection_metric_callable(label_info: LabelInfo) -> AnomalyDetectionMetric:
    return AnomalyDetectionMetric(label_info=label_info)


AnomalyDetectionMetricCallable = _anomaly_detection_metric_callable
