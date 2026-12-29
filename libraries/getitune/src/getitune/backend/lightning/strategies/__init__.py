# Copyright (C) 2024 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Lightning strategy for single XPU device."""

from .xpu_single import SingleXPUStrategy, register_xpu_strategy

__all__ = ["SingleXPUStrategy", "register_xpu_strategy"]
