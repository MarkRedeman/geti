# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Helpers for the Anomalib Normal/Anomaly binary-label contract."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

logger = logging.getLogger(__name__)

NORMAL_LABEL_NAMES: frozenset[str] = frozenset({"normal", "good", "background", "ok", "healthy"})
ANOMALY_LABEL_NAMES: frozenset[str] = frozenset({"anomaly", "anomalous", "defect", "bad", "abnormal"})


def resolve_normal_anomaly_indices(label_names: Sequence[str]) -> tuple[int, int]:
    """Return ``(normal_index, anomaly_index)`` for a two-label classification task.

    Labels are matched case-insensitively by name first. When the mapping cannot
    be determined unambiguously, index ``0`` is treated as normal and index ``1``
    as anomalous and a warning is logged.

    Args:
        label_names: Ordered label names from the classification ``LabelInfo``.

    Returns:
        A tuple ``(normal_index, anomaly_index)``.

    Raises:
        ValueError: If *label_names* does not contain exactly two labels.
    """
    names = [str(name) for name in label_names]
    if len(names) != 2:
        msg = (
            "Anomalib classification requires exactly two labels (normal/anomaly), "
            f"but got {len(names)} label(s): {names}."
        )
        raise ValueError(msg)

    normalized = [name.strip().lower() for name in names]
    normal_matches = [i for i, name in enumerate(normalized) if name in NORMAL_LABEL_NAMES]
    anomaly_matches = [i for i, name in enumerate(normalized) if name in ANOMALY_LABEL_NAMES]

    if len(normal_matches) == 1 and len(anomaly_matches) == 1 and normal_matches[0] != anomaly_matches[0]:
        return normal_matches[0], anomaly_matches[0]

    logger.warning(
        "Could not identify normal/anomaly labels unambiguously from %s; "
        "falling back to index 0 = normal and index 1 = anomaly.",
        names,
    )
    return 0, 1
