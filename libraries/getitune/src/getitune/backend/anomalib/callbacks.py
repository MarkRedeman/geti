# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Lightning callbacks used by the Anomalib engine."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import torch
from lightning.pytorch import Callback

if TYPE_CHECKING:
    from lightning.pytorch import LightningModule, Trainer


def scalar_metrics(metrics: dict[str, Any]) -> dict[str, float]:
    """Extract finite scalar metrics from a trainer metric mapping."""
    flattened: dict[str, float] = {}
    for key, value in metrics.items():
        scalar_value = value
        if isinstance(value, torch.Tensor):
            if value.numel() != 1:
                continue
            scalar_value = value.detach().cpu().item()
        if isinstance(scalar_value, bool):
            continue
        if isinstance(scalar_value, (int, float)) and math.isfinite(float(scalar_value)):
            flattened[str(key)] = float(scalar_value)
    return flattened


class MetricsRecorder(Callback):
    """Record per-epoch trainer callback metrics for CSV/progress reporting."""

    def __init__(self) -> None:
        self.records: list[dict[str, Any]] = []

    def _record(self, trainer: Trainer) -> None:
        epoch = int(getattr(trainer, "current_epoch", 0))
        metrics = scalar_metrics(dict(getattr(trainer, "callback_metrics", {}) or {}))
        if not metrics:
            return
        if self.records and self.records[-1].get("epoch") == epoch:
            self.records[-1].update(metrics)
        else:
            self.records.append({"epoch": epoch, **metrics})

    def on_validation_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Record metrics after Anomalib's evaluator has logged validation metrics."""
        del pl_module
        self._record(trainer)

    def on_train_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        """Record the final trainer metrics when training finishes."""
        del pl_module
        self._record(trainer)


__all__ = ["MetricsRecorder", "scalar_metrics"]
