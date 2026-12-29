# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for anomaly detection metrics."""

from __future__ import annotations

import torch

from getitune.metrics import AnomalyDetectionMetric, AnomalyDetectionMetricCallable
from getitune.types.label import LabelInfo


def _label_info() -> LabelInfo:
    labels = ["Normal", "Anomaly"]
    return LabelInfo(label_names=labels, label_groups=[labels], label_ids=["0", "1"])


class TestAnomalyDetectionMetric:
    def test_callable_builds_metric(self) -> None:
        metric = AnomalyDetectionMetricCallable(_label_info())
        assert isinstance(metric, AnomalyDetectionMetric)

    def test_image_metrics_without_masks(self) -> None:
        metric = AnomalyDetectionMetric(_label_info())
        preds = torch.tensor([0.1, 0.7, 0.4, 0.9])
        target = torch.tensor([0, 0, 1, 1])

        metric.update(preds, target)
        results = metric.compute()

        assert set(results) == {"image_auroc", "image_f1", "image_accuracy"}
        torch.testing.assert_close(results["image_auroc"], torch.tensor(0.75))
        torch.testing.assert_close(results["image_f1"], torch.tensor(0.5))
        torch.testing.assert_close(results["image_accuracy"], torch.tensor(0.5))

    def test_two_class_probabilities_use_anomaly_column(self) -> None:
        metric = AnomalyDetectionMetric(_label_info())
        preds = torch.tensor([[0.9, 0.1], [0.1, 0.9]])
        target = torch.tensor([0, 1])

        metric.update(preds, target)
        results = metric.compute()

        torch.testing.assert_close(results["image_accuracy"], torch.tensor(1.0))
        torch.testing.assert_close(results["image_f1"], torch.tensor(1.0))

    def test_pixel_metrics_resize_nearest_and_reset(self) -> None:
        metric = AnomalyDetectionMetric(_label_info())
        preds = torch.tensor([0.1, 0.9])
        target = torch.tensor([0, 1])
        pred_masks = [torch.zeros(1, 4, 4, dtype=torch.uint8), torch.ones(2, 2, dtype=torch.uint8)]
        target_masks = [torch.zeros(1, 4, 4, dtype=torch.uint8), torch.ones(1, 4, 4, dtype=torch.uint8)]

        metric.update(preds, target, pred_masks=pred_masks, target_masks=target_masks)
        results = metric.compute()

        assert set(results) == {"image_auroc", "image_f1", "image_accuracy", "pixel_auroc", "pixel_f1"}
        torch.testing.assert_close(results["pixel_auroc"], torch.tensor(1.0))
        torch.testing.assert_close(results["pixel_f1"], torch.tensor(1.0))

        metric.reset()
        metric.update(preds, target)
        results = metric.compute()
        assert set(results) == {"image_auroc", "image_f1", "image_accuracy"}
        torch.testing.assert_close(results["image_accuracy"], torch.tensor(1.0))

    def test_empty_or_none_masks_skip_pixel_metrics(self) -> None:
        metric = AnomalyDetectionMetric(_label_info())
        preds = torch.tensor([0.1, 0.9])
        target = torch.tensor([0, 1])

        metric.update(preds, target, pred_masks=[], target_masks=[])
        metric.update(preds, target, pred_masks=None, target_masks=[torch.zeros(2, 2, dtype=torch.uint8)])

        results = metric.compute()
        assert set(results) == {"image_auroc", "image_f1", "image_accuracy"}
