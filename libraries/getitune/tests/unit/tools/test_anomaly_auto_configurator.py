# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Unit tests for anomaly detection auto-configurator mappings."""

from __future__ import annotations

from getitune import models
from getitune.backend.openvino.models import OVAnomalyDetectionModel
from getitune.tools.auto_configurator import DEFAULT_CONFIG_PER_TASK, OVMODEL_PER_TASK, RECIPE_PATH
from getitune.types.task import TaskType


def test_anomaly_auto_configurator_mappings() -> None:
    assert OVMODEL_PER_TASK[TaskType.ANOMALY_DETECTION] == ("getitune.backend.openvino.models.OVAnomalyDetectionModel")
    assert DEFAULT_CONFIG_PER_TASK[TaskType.ANOMALY_DETECTION] == (
        RECIPE_PATH / "anomaly_detection" / "anomalib_padim.yaml"
    )
    assert models.OVAnomalyDetectionModel is OVAnomalyDetectionModel
