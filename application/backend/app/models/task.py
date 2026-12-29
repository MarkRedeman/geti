# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

from collections.abc import Sequence
from enum import StrEnum

from pydantic import Field

from .base import BaseEntity
from .label import Label

# Anomaly detection projects always have exactly two ordered labels: normal (index 0) and anomaly (index 1).
ANOMALY_NORMAL_LABEL_INDEX = 0
ANOMALY_ANOMALY_LABEL_INDEX = 1
ANOMALY_NORMAL_LABEL_NAMES = frozenset({"normal", "good", "background"})
ANOMALY_ANOMALY_LABEL_NAMES = frozenset({"anomaly", "anomalous", "defect", "bad"})


def validate_anomaly_label_names(names: Sequence[str]) -> None:
    """Validate the ordered label names of an anomaly detection project.

    Raises:
        ValueError: If there are not exactly two labels, or their names do not follow the
            normal/anomaly naming contract.
    """
    if len(names) != 2:
        raise ValueError(f"Anomaly detection requires exactly two labels (normal and anomaly), got {len(names)}.")
    normal_name = names[ANOMALY_NORMAL_LABEL_INDEX].strip().lower()
    anomaly_name = names[ANOMALY_ANOMALY_LABEL_INDEX].strip().lower()
    if normal_name not in ANOMALY_NORMAL_LABEL_NAMES:
        allowed = ", ".join(sorted(ANOMALY_NORMAL_LABEL_NAMES))
        raise ValueError(
            f"Anomaly detection label at index {ANOMALY_NORMAL_LABEL_INDEX} must be a normal label "
            f"({allowed}), got '{names[ANOMALY_NORMAL_LABEL_INDEX]}'."
        )
    if anomaly_name not in ANOMALY_ANOMALY_LABEL_NAMES:
        allowed = ", ".join(sorted(ANOMALY_ANOMALY_LABEL_NAMES))
        raise ValueError(
            f"Anomaly detection label at index {ANOMALY_ANOMALY_LABEL_INDEX} must be an anomaly label "
            f"({allowed}), got '{names[ANOMALY_ANOMALY_LABEL_INDEX]}'."
        )


class TaskType(StrEnum):
    """
    Enumeration of supported machine learning task types.

    Defines the available types of annotation and modeling tasks that can be configured within a project.

    Attributes:
        CLASSIFICATION: Image or object classification task where items are assigned to predefined categories.
        DETECTION: Object detection task that identifies and locates objects within images using bounding boxes.
        INSTANCE_SEGMENTATION: Instance segmentation task that identifies and delineates individual object instances at
            the pixel level.
        ANOMALY_DETECTION: Anomaly detection task with normal and anomaly labels and optional anomaly region polygons.
    """

    CLASSIFICATION = "classification"
    DETECTION = "detection"
    INSTANCE_SEGMENTATION = "instance_segmentation"
    ANOMALY_DETECTION = "anomaly_detection"


class Task(BaseEntity):
    """
    Represents a labeling task configuration within a project.

    A task defines the type of annotation work to be performed, the available labels, and whether labels are
    mutually exclusive (relevant only for classification problem).

    Attributes:
        exclusive_labels: Whether only one label can be assigned per item. Defaults to False, allowing multiple labels.
        task_type: The type of task (e.g., classification, detection, instance_segmentation, anomaly_detection).
        labels: List of available labels for annotation. Defaults to empty list.
    """

    exclusive_labels: bool = False
    task_type: TaskType
    labels: list[Label] = Field(default_factory=list)

    @property
    def is_multiclass(self) -> bool:
        return self.task_type is TaskType.CLASSIFICATION and self.exclusive_labels
