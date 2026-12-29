# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Anomalib classification model wrapper (Option A: Normal vs Anomaly)."""

from __future__ import annotations

from typing import ClassVar

from .base import AnomalibModel


class AnomalibClassificationModel(AnomalibModel):
    """Two-label classification wrapper for Anomalib image anomaly models.

    The Geti project label contract is two exclusive labels ordered or named
    Normal/Anomaly (see :func:`getitune.backend.anomalib.labels.resolve_normal_anomaly_indices`).
    Anomaly scores are mapped to probabilities with the calibrated threshold and
    normalization scale embedded in exported metadata.
    """

    task: ClassVar[str] = "classification"


__all__ = ["AnomalibClassificationModel"]
