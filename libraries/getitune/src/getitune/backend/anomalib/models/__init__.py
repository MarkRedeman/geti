# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Anomalib model wrappers."""

from .base import AnomalibModel
from .capabilities import ModelCapabilities, get_capabilities, get_model_class
from .classification import AnomalibClassificationModel

__all__ = [
    "AnomalibClassificationModel",
    "AnomalibModel",
    "ModelCapabilities",
    "get_capabilities",
    "get_model_class",
]
