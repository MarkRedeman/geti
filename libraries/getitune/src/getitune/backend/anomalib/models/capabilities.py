# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Capability registry for Anomalib image anomaly models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ModelCapabilities:
    """Static capability metadata for one Anomalib model.

    Attributes:
        model_name: Canonical Anomalib class name (e.g. ``"Padim"``).
        learning_type: ``"one_class"`` for memory-bank/fit models or
            ``"train"`` for gradient-trained models.
        is_fit_only: Whether the model is fitted in one pass instead of trained
            with optimizer epochs.
        supports_pixel: Whether the model exposes pixel-level anomaly maps.
    """

    model_name: str
    learning_type: str
    is_fit_only: bool
    supports_pixel: bool = True


# Normalized key (lowercase, no underscores/hyphens) -> capability metadata.
_MODEL_CAPABILITIES: dict[str, ModelCapabilities] = {
    "padim": ModelCapabilities("Padim", "one_class", True),
    "patchcore": ModelCapabilities("Patchcore", "one_class", True),
    "efficientad": ModelCapabilities("EfficientAd", "train", False),
    "draem": ModelCapabilities("Draem", "train", False),
    "reversedistillation": ModelCapabilities("ReverseDistillation", "train", False),
    "fastflow": ModelCapabilities("Fastflow", "train", False),
    "cfa": ModelCapabilities("Cfa", "train", False),
    "cflow": ModelCapabilities("Cflow", "train", False),
    "csflow": ModelCapabilities("Csflow", "train", False),
    "dfkde": ModelCapabilities("Dfkde", "train", False),
    "dfm": ModelCapabilities("Dfm", "train", False),
    "dsr": ModelCapabilities("Dsr", "train", False),
    "ganomaly": ModelCapabilities("Ganomaly", "train", False),
    "stfpm": ModelCapabilities("Stfpm", "train", False),
    "uflow": ModelCapabilities("Uflow", "train", False),
    "superadd": ModelCapabilities("SuperADD", "train", False),
    "supersimplenet": ModelCapabilities("Supersimplenet", "train", False),
    "rad": ModelCapabilities("Rad", "train", False),
    "glass": ModelCapabilities("Glass", "train", False),
    "dinomaly": ModelCapabilities("Dinomaly", "train", False),
}

_BLOCKED_MODELS: dict[str, str] = {
    "winclip": "WinClip",
    "anomalydino": "AnomalyDINO",
    "anomalyvfm": "AnomalyVFM",
    "vlmad": "VlmAd",
    "foundad": "FoundAD",
    "grdnet": "GRDNet",
}


def _normalize_model_name(model_name: str) -> str:
    return model_name.strip().lower().replace("_", "").replace("-", "").replace(" ", "")


def supported_model_names() -> list[str]:
    """Return the canonical names of supported Anomalib models."""
    return sorted(capability.model_name for capability in _MODEL_CAPABILITIES.values())


def blocked_model_names() -> list[str]:
    """Return the canonical names of explicitly blocked Anomalib models."""
    return sorted(_BLOCKED_MODELS.values())


def get_capabilities(model_name: str) -> ModelCapabilities:
    """Resolve capabilities for *model_name*.

    Args:
        model_name: User-facing model name such as ``"Padim"``,
            ``"patchcore"``, or ``"EfficientAd"``. Matching is
            case-insensitive and ignores underscores/hyphens.

    Returns:
        Capability metadata for the requested model.

    Raises:
        ValueError: If the model is blocked (VLM/CLIP/foundation models) or
            unknown.
    """
    key = _normalize_model_name(model_name)
    if key in _BLOCKED_MODELS:
        blocked_name = _BLOCKED_MODELS[key]
        msg = (
            f"Anomalib model '{model_name}' ({blocked_name}) is blocked: VLM/CLIP/foundation "
            "anomaly models are not supported by the Option A anomalib classification "
            f"integration yet. Supported models: {supported_model_names()}."
        )
        raise ValueError(msg)

    capabilities = _MODEL_CAPABILITIES.get(key)
    if capabilities is None:
        msg = (
            f"Unknown anomalib model '{model_name}'. Supported image anomaly models: "
            f"{supported_model_names()}. Blocked VLM/CLIP/foundation models: "
            f"{blocked_model_names()}. Names are matched case-insensitively and ignore "
            "underscores/hyphens (e.g. 'EfficientAd' or 'efficient_ad')."
        )
        raise ValueError(msg)
    return capabilities


def get_model_class(model_name: str) -> type[Any]:
    """Lazily import and return the Anomalib model class for *model_name*.

    Args:
        model_name: Anomalib model name.

    Returns:
        The Anomalib Lightning module class.

    Raises:
        ValueError: If the model name is blocked or unknown.
        ImportError: If the ``anomalib`` package is not installed.
    """
    capabilities = get_capabilities(model_name)
    try:
        from anomalib.models import image as image_models
    except ModuleNotFoundError as exc:
        if exc.name == "anomalib" or (exc.name is not None and exc.name.startswith("anomalib.")):
            msg = (
                "The 'anomalib' package is required to instantiate or load anomalib models. "
                "Install the getitune anomalib extra (e.g. 'pip install \"getitune[anomalib]\"') "
                "or add anomalib to the environment."
            )
            raise ImportError(msg) from exc
        raise

    model_cls = getattr(image_models, capabilities.model_name, None)
    if model_cls is None:
        msg = (
            f"Anomalib does not expose class '{capabilities.model_name}' under "
            "anomalib.models.image. Check the installed anomalib version."
        )
        raise ValueError(msg)
    return model_cls
