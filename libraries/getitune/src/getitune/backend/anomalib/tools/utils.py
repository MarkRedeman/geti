# Copyright (C) 2026 Intel Corporation
# SPDX-License-Identifier: Apache-2.0

"""Shared utility functions for Anomalib recipe handling."""

from __future__ import annotations

import copy
from collections.abc import Callable, Generator, Mapping
from contextlib import contextmanager
from pathlib import Path
from typing import Any, TypeAlias, cast

import yaml
from omegaconf import DictConfig, OmegaConf

from getitune.config.data import SamplerConfig, SubsetConfig
from getitune.types.task import TaskType

RECIPE_DIR: Path = Path(__file__).resolve().parents[3] / "recipe"
TASK_TO_RECIPE_SUBDIR: dict[str, str] = {
    TaskType.MULTI_CLASS_CLS.value: "classification/multi_class_cls",
    "ANOMALY_DETECTION": "anomaly_detection",
}
SUPPORTED_TASKS: frozenset[str] = frozenset(TASK_TO_RECIPE_SUBDIR)

ConfigValue: TypeAlias = str | int | float | bool | None | dict[str, "ConfigValue"] | list["ConfigValue"]


@contextmanager
def _temporary_resolver(name: str, func: Callable[..., Any]) -> Generator[None, None, None]:
    """Temporarily register an OmegaConf resolver and clear it afterwards."""
    OmegaConf.register_new_resolver(name, func, replace=True)
    try:
        yield
    finally:
        OmegaConf.clear_resolver(name)


def load_recipe(recipe_path: Path) -> dict[str, Any]:
    """Load a recipe with external data references and overrides applied.

    Args:
        recipe_path: Path to the recipe YAML file. Must exist.

    Returns:
        Fully resolved recipe dict.

    Raises:
        FileNotFoundError: If *recipe_path* does not exist.
        TypeError: If the recipe is not a YAML mapping.
    """
    if not recipe_path.exists():
        msg = f"Recipe file not found: {recipe_path}"
        raise FileNotFoundError(msg)

    recipe_dir = recipe_path.parent

    def _include_yaml(filename: str) -> DictConfig:
        path = (recipe_dir / filename).resolve()
        if not path.exists():
            msg = f"Referenced file not found: {path}"
            raise FileNotFoundError(msg)
        with path.open() as file_handle:
            data = yaml.safe_load(file_handle)
        return OmegaConf.create(data)

    with recipe_path.open() as file_handle:
        raw = yaml.safe_load(file_handle)

    if not isinstance(raw, dict):
        msg = f"Recipe must be a YAML mapping, got {type(raw).__name__}"
        raise TypeError(msg)

    if isinstance(raw.get("data"), str):
        raw["data"] = f"${{include:{raw['data']}}}"

    cfg = OmegaConf.create(raw)
    with _temporary_resolver("include", _include_yaml):
        resolved = OmegaConf.to_container(cfg, resolve=True)
        cfg = cast("dict[str, Any]", resolved)

    overrides = raw.get("overrides", {})
    if overrides:
        _deep_merge_inplace(cfg, overrides)

    cfg.pop("overrides", None)
    return cfg


def _deep_merge_inplace(base: dict[str, Any], overrides: dict[str, Any]) -> None:
    """Deep-merge *overrides* into *base* in-place."""
    for key, value in overrides.items():
        if key in base and isinstance(base[key], dict) and isinstance(value, dict):
            _deep_merge_inplace(base[key], value)
        else:
            base[key] = value


def build_subset_config(
    data_config: dict[str, Any],
    subset_name: str,
    input_size: tuple[int, int],
) -> SubsetConfig:
    """Build a SubsetConfig from a data config dict entry."""
    key = f"{subset_name}_subset"
    subset_data = copy.deepcopy(data_config[key])
    subset_data["input_size"] = input_size

    sampler_data = subset_data.pop("sampler", None)
    if isinstance(sampler_data, dict):
        sampler = SamplerConfig(**sampler_data)
    elif sampler_data is None:
        sampler = SamplerConfig()
    else:
        sampler = sampler_data

    return SubsetConfig(sampler=sampler, **subset_data)


def flatten_overrides(overrides: Mapping[str, Any], prefix: str = "") -> dict[str, Any]:
    """Flatten a nested dict into dot-separated keys."""
    flat: dict[str, Any] = {}
    for key, value in overrides.items():
        full_key = f"{prefix}.{key}" if prefix else key
        if isinstance(value, Mapping):
            flat.update(flatten_overrides(value, full_key))
        else:
            flat[full_key] = value
    return flat
