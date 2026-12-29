# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Module for AnomalyDetectionDataset."""

from __future__ import annotations

from typing import TYPE_CHECKING

from getitune import TaskType
from getitune.data.dataset.base import Transforms, VisionDataset
from getitune.data.entity.sample import AnomalyDetectionSample
from getitune.data.entity.utils import with_image_dtype
from getitune.types.label import LabelInfo

if TYPE_CHECKING:
    from getidata import Dataset


class AnomalyDetectionDataset(VisionDataset):
    """getitune Dataset for anomaly detection tasks.

    Converts Datumaro dataset items into :class:`AnomalyDetectionSample` entities with an
    image-level normal/anomaly label and a transient pixel-level anomaly mask rasterized from
    optional polygons. The dataset must define exactly two labels (for example ``Normal`` and
    ``Anomaly``).

    Args:
        dm_subset (Dataset): Datumaro dataset subset containing the data items.
        transforms (Transforms | None, optional): Transform operations to apply to the data items.
        max_refetch (int): Maximum number of retries when fetching a data item fails.
        storage_dtype (str): Storage dtype for image data (e.g. "uint8", "float32"). Defaults to "uint8".
    """

    def __init__(
        self,
        dm_subset: Dataset,
        transforms: Transforms | None = None,
        max_refetch: int = 1000,
        storage_dtype: str = "uint8",
    ) -> None:
        sample_type = with_image_dtype(AnomalyDetectionSample, storage_dtype)
        dm_subset = dm_subset.convert_to_schema(sample_type)
        label_categories = getattr(dm_subset, "label_categories", None)
        if label_categories is None:
            msg = "The anomaly detection dataset schema does not define label categories."
            raise ValueError(msg)
        labels = list(label_categories.labels)
        if len(labels) != 2:
            msg = (
                "Anomaly detection requires exactly two labels (e.g. ['Normal', 'Anomaly']), "
                f"but got {len(labels)}: {labels}."
            )
            raise ValueError(msg)
        super().__init__(
            dm_subset=dm_subset,
            transforms=transforms,
            max_refetch=max_refetch,
        )
        self.label_info = LabelInfo(
            label_names=labels,
            label_groups=[labels],
            label_ids=[str(i) for i in range(len(labels))],
        )

    def get_idx_list_per_classes(self, use_string_label: bool = False) -> dict[int | str, list[int]]:
        """Get a dictionary mapping class labels (string or int) to lists of samples.

        Args:
            use_string_label (bool): If True, use string class labels as keys.
                If False, use integer indices as keys.
        """
        idx_list_per_classes: dict[int | str, list[int]] = {}
        for idx in range(len(self)):
            item = self.dm_subset[idx]
            label_id = int(item.label.item())
            key: int | str = self.label_info.label_names[label_id] if use_string_label else label_id
            if key not in idx_list_per_classes:
                idx_list_per_classes[key] = []
            idx_list_per_classes[key].append(idx)
        return idx_list_per_classes

    @property
    def task_type(self) -> TaskType:
        """Getitune Task Type for the dataset.

        Returns:
            TaskType: The anomaly detection task type.
        """
        return TaskType.ANOMALY_DETECTION
