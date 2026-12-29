# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

import pytest
from pydantic import ValidationError

from app.api.schemas.label import LabelCreate
from app.api.schemas.project import TaskCreate
from app.models import TaskType


class TestAnomalyTaskCreate:
    @pytest.mark.parametrize(
        ("normal_name", "anomaly_name"),
        [
            ("Normal", "Anomaly"),
            ("normal", "anomaly"),
            ("Good", "Defect"),
            ("BACKGROUND", "BAD"),
            ("good", "anomalous"),
        ],
    )
    def test_valid_anomaly_labels(self, normal_name: str, anomaly_name: str) -> None:
        task = TaskCreate(
            task_type=TaskType.ANOMALY_DETECTION,
            labels=[LabelCreate(name=normal_name), LabelCreate(name=anomaly_name)],
        )

        assert [label.name for label in task.labels] == [normal_name, anomaly_name]

    @pytest.mark.parametrize(
        "names",
        [
            [],
            ["Normal"],
            ["Normal", "Anomaly", "Extra"],
            ["Anomaly", "Normal"],
            ["Normal", "Normal"],
            ["Cat", "Anomaly"],
            ["Normal", "Dog"],
            ["Anomaly", "Normal"],
            ["Anomaly", "Defect"],
        ],
    )
    def test_invalid_anomaly_labels(self, names: list[str]) -> None:
        with pytest.raises(ValidationError, match="Anomaly detection"):
            TaskCreate(
                task_type=TaskType.ANOMALY_DETECTION,
                labels=[LabelCreate(name=name) for name in names],
            )

    def test_existing_classification_rules_unchanged(self) -> None:
        with pytest.raises(ValidationError, match="Multi-class classification requires at least two labels."):
            TaskCreate(
                task_type=TaskType.CLASSIFICATION,
                exclusive_labels=True,
                labels=[LabelCreate(name="cat")],
            )
        task = TaskCreate(task_type=TaskType.DETECTION, labels=[LabelCreate(name="cat")])
        assert task.task_type is TaskType.DETECTION
