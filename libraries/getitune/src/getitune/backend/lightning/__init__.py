# Copyright (C) 2025 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Lightning backend."""

from . import accelerators, strategies
from .accelerators.xpu import register_xpu_accelerator

__all__ = [
    "accelerators",
    "register_xpu_accelerator",
    "strategies",
]
